//! `--mode eval`: compare most-frac, strong and neural branching on the same
//! instances, verify the Rust MLP against the saved JAX probes, and report
//! exactness plus the first splits where neural saves the most nodes.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::Serialize;

use crate::bnb::{self, Policy, SplitRecord, FEATURE_NAMES};
use crate::instance::Instance;
use crate::model;
use crate::neural::{NeuralModel, ParityReport};
use crate::run::{HighsOptions, Row, SCHEMA};

pub const MODE_EVAL: &str = "eval";

#[derive(Debug, Clone, Copy)]
pub struct EvalParams {
    pub spins: usize,
    pub edges: usize,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalInstance {
    pub id: u64,
    pub energy: f64,
    pub highs_opt: f64,
    pub error: f64,
    pub nodes: usize,
    pub lp_solves: usize,
    /// Total search wall time.
    pub runtime_ms: f64,
    /// Time inside HiGHS LP calls (strong branching probes included).
    pub lp_ms: f64,
    /// Feature extraction plus MLP inference time.
    pub inference_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalSummary {
    pub instances: usize,
    pub optimal_count: usize,
    pub max_abs_error: f64,
    pub mean_nodes: f64,
    pub max_nodes: usize,
    pub mean_lp_solves: f64,
    pub total_lp_solves: usize,
    pub mean_runtime_ms: f64,
    pub total_runtime_ms: f64,
    pub mean_lp_ms: f64,
    pub total_lp_ms: f64,
    pub mean_inference_ms: f64,
    pub total_inference_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalPolicyReport {
    pub policy: &'static str,
    pub summary: EvalSummary,
    pub instances: Vec<EvalInstance>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub path: String,
    pub hidden: usize,
    pub features: Vec<&'static str>,
    pub probes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct NeuralVsMost {
    pub instance: u64,
    pub nodes_saved: i64,
    pub most_frac_splits: Vec<SplitRecord>,
    pub neural_splits: Vec<SplitRecord>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalParameters {
    pub spins: usize,
    pub edges: usize,
    pub count: usize,
    pub model: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalRunJson {
    pub schema: String,
    pub mode: String,
    pub seed: u64,
    pub parameters: EvalParameters,
    pub highs: HighsOptions,
    pub model: ModelInfo,
    pub parity: ParityReport,
    pub policies: Vec<EvalPolicyReport>,
    pub neural_vs_most: NeuralVsMost,
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn summarise(policy: &'static str, instances: Vec<EvalInstance>) -> EvalPolicyReport {
    let nodes: Vec<f64> = instances.iter().map(|e| e.nodes as f64).collect();
    let lp_solves: Vec<f64> = instances.iter().map(|e| e.lp_solves as f64).collect();
    let runtime: Vec<f64> = instances.iter().map(|e| e.runtime_ms).collect();
    let lp_time: Vec<f64> = instances.iter().map(|e| e.lp_ms).collect();
    let inference: Vec<f64> = instances.iter().map(|e| e.inference_ms).collect();
    EvalPolicyReport {
        policy,
        summary: EvalSummary {
            instances: instances.len(),
            optimal_count: instances.iter().filter(|e| e.error.abs() <= 1e-6).count(),
            max_abs_error: instances
                .iter()
                .map(|e| e.error.abs())
                .fold(0.0_f64, f64::max),
            mean_nodes: mean(&nodes),
            max_nodes: instances.iter().map(|e| e.nodes).max().unwrap_or(0),
            mean_lp_solves: mean(&lp_solves),
            total_lp_solves: instances.iter().map(|e| e.lp_solves).sum(),
            mean_runtime_ms: mean(&runtime),
            total_runtime_ms: runtime.iter().sum(),
            mean_lp_ms: mean(&lp_time),
            total_lp_ms: lp_time.iter().sum(),
            mean_inference_ms: mean(&inference),
            total_inference_ms: inference.iter().sum(),
        },
        instances,
    }
}

/// Run `--mode eval`, write `<out>/run.json`, and return the stdout rows.
pub fn run_eval(params: EvalParams, seed: u64, model_path: &Path, out: &Path) -> Result<Vec<Row>> {
    if params.count == 0 {
        bail!("count must be at least 1");
    }
    if params.spins < 2 {
        bail!("spins must be at least 2, got {}", params.spins);
    }
    if params.edges == 0 || params.edges > params.spins * (params.spins - 1) / 2 {
        bail!(
            "edges must be in 1..={} for {} spins, got {}",
            params.spins * (params.spins - 1) / 2,
            params.spins,
            params.edges
        );
    }

    let model_label = model_path.to_string_lossy().to_string();
    let network = NeuralModel::load(model_path)?;
    let parity = network.verify_probes()?;
    if !parity.passed {
        bail!(
            "Rust/JAX parity failed: max logit error {:.3e}, max probability error {:.3e}",
            parity.max_abs_logit_error,
            parity.max_abs_probability_error
        );
    }

    let instances: Vec<Instance> = (0..params.count)
        .map(|id| Instance::generate(seed, id as u64, params.spins, params.edges))
        .collect::<Result<_>>()?;
    let reference: Vec<f64> = instances
        .iter()
        .map(|instance| model::solve_spinglass(instance, true).map(|r| r.energy))
        .collect::<Result<_>>()?;

    let policies = [
        ("most-frac", Policy::MostFrac),
        ("strong", Policy::Strong),
        ("neural", Policy::Neural),
        ("root-neural", Policy::RootNeural),
    ];

    let mut reports = Vec::new();
    let mut splits_by_policy: Vec<Vec<(u64, Vec<SplitRecord>)>> = Vec::new();

    for (name, policy) in policies {
        let mut evidence = Vec::with_capacity(instances.len());
        let mut per_instance_splits = Vec::with_capacity(instances.len());
        for (instance, highs_opt) in instances.iter().zip(&reference) {
            let start = Instant::now();
            let model_ref =
                matches!(policy, Policy::Neural | Policy::RootNeural).then_some(&network);
            let (outcome, splits) = bnb::search_traced(instance, policy, model_ref, 2)?;
            let runtime_ms = start.elapsed().as_secs_f64() * 1e3;
            evidence.push(EvalInstance {
                id: instance.id,
                energy: outcome.energy,
                highs_opt: *highs_opt,
                error: outcome.energy - highs_opt,
                nodes: outcome.nodes,
                lp_solves: outcome.lp_solves,
                runtime_ms,
                lp_ms: outcome.lp_ms,
                inference_ms: outcome.inference_ms,
            });
            per_instance_splits.push((instance.id, splits));
        }
        reports.push(summarise(name, evidence));
        splits_by_policy.push(per_instance_splits);
    }

    // Instance where neural saves the most nodes over most-frac (ties: lowest id).
    let report = |name: &str| {
        &reports
            .iter()
            .find(|report| report.policy == name)
            .expect("all four policies are reported")
            .instances
    };
    let most = report("most-frac");
    let neural = report("neural");
    let mut best_index = 0usize;
    let mut best_saving = i64::MIN;
    for (index, (a, b)) in most.iter().zip(neural).enumerate() {
        let saving = a.nodes as i64 - b.nodes as i64;
        if saving > best_saving {
            best_saving = saving;
            best_index = index;
        }
    }
    let selected_id = most[best_index].id;
    let split_index = |name: &str| {
        reports
            .iter()
            .position(|report| report.policy == name)
            .expect("policy index")
    };
    let selected_splits = |splits: &Vec<(u64, Vec<SplitRecord>)>| {
        splits
            .iter()
            .find(|(id, _)| *id == selected_id)
            .map(|(_, s)| s.clone())
            .unwrap_or_default()
    };
    let neural_vs_most = NeuralVsMost {
        instance: selected_id,
        nodes_saved: best_saving,
        most_frac_splits: selected_splits(&splits_by_policy[split_index("most-frac")]),
        neural_splits: selected_splits(&splits_by_policy[split_index("neural")]),
    };

    // ------------------------------------------------------------ rows
    let mut rows = Vec::new();
    for (metric, value) in [
        ("parity.probes", parity.probes as f64),
        ("parity.max_abs_logit_error", parity.max_abs_logit_error),
        (
            "parity.max_abs_probability_error",
            parity.max_abs_probability_error,
        ),
        ("parity.passed", if parity.passed { 1.0 } else { 0.0 }),
    ] {
        rows.push(Row {
            mode: MODE_EVAL.into(),
            metric: metric.into(),
            value: format!("{value:.12}"),
            runtime_ms: 0.0,
        });
    }

    for report in &reports {
        for instance in &report.instances {
            let prefix = format!("{}.inst{:02}", report.policy, instance.id);
            for (metric, value) in [
                ("energy", instance.energy),
                ("highs_opt", instance.highs_opt),
                ("error", instance.error),
                ("nodes", instance.nodes as f64),
                ("lp_solves", instance.lp_solves as f64),
                ("runtime_ms", instance.runtime_ms),
                ("lp_ms", instance.lp_ms),
                ("inference_ms", instance.inference_ms),
            ] {
                rows.push(Row {
                    mode: MODE_EVAL.into(),
                    metric: format!("{prefix}.{metric}"),
                    value: format!("{value:.6}"),
                    runtime_ms: instance.runtime_ms,
                });
            }
        }
        let s = &report.summary;
        for (metric, value) in [
            ("mean_nodes", s.mean_nodes),
            ("max_nodes", s.max_nodes as f64),
            ("mean_lp_solves", s.mean_lp_solves),
            ("total_lp_solves", s.total_lp_solves as f64),
            ("mean_runtime_ms", s.mean_runtime_ms),
            ("total_runtime_ms", s.total_runtime_ms),
            ("mean_lp_ms", s.mean_lp_ms),
            ("total_lp_ms", s.total_lp_ms),
            ("mean_inference_ms", s.mean_inference_ms),
            ("total_inference_ms", s.total_inference_ms),
            ("max_abs_error", s.max_abs_error),
            ("optimal_count", s.optimal_count as f64),
        ] {
            rows.push(Row {
                mode: MODE_EVAL.into(),
                metric: format!("{}.{metric}", report.policy),
                value: format!("{value:.6}"),
                runtime_ms: 0.0,
            });
        }
    }

    rows.push(Row {
        mode: MODE_EVAL.into(),
        metric: "neural_vs_most.instance".into(),
        value: neural_vs_most.instance.to_string(),
        runtime_ms: 0.0,
    });
    rows.push(Row {
        mode: MODE_EVAL.into(),
        metric: "neural_vs_most.nodes_saved".into(),
        value: neural_vs_most.nodes_saved.to_string(),
        runtime_ms: 0.0,
    });
    for (label, splits) in [
        ("most_frac", &neural_vs_most.most_frac_splits),
        ("neural", &neural_vs_most.neural_splits),
    ] {
        for (index, split) in splits.iter().enumerate() {
            rows.push(Row {
                mode: MODE_EVAL.into(),
                metric: format!("neural_vs_most.{label}.split{index}"),
                value: format!(
                    "spin={} x={:.6} first={:.0} second={:.0}",
                    split.spin, split.lp_value, split.first_child, split.second_child
                ),
                runtime_ms: 0.0,
            });
        }
    }

    // ------------------------------------------------------------ run.json
    let run = EvalRunJson {
        schema: SCHEMA.into(),
        mode: MODE_EVAL.into(),
        seed,
        parameters: EvalParameters {
            spins: params.spins,
            edges: params.edges,
            count: params.count,
            model: model_label.clone(),
        },
        highs: HighsOptions {
            presolve: false,
            threads: 1,
        },
        model: ModelInfo {
            path: model_label,
            hidden: network.hidden(),
            features: FEATURE_NAMES.to_vec(),
            probes: network.probes().len(),
        },
        parity,
        policies: reports,
        neural_vs_most,
    };
    fs::create_dir_all(out)?;
    fs::write(
        out.join("run.json"),
        serde_json::to_string_pretty(&run)? + "\n",
    )?;

    Ok(rows)
}
