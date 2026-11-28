//! `--mode bnb`: depth-first Branch-and-Bound on the Spin Glass model with
//! two branching rules, plus the required workshop trace.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::Serialize;

use crate::instance::Instance;
use crate::model;
use crate::run::{HighsOptions, Row, SCHEMA};

/// Version-independent mode name written into `run.json`.
pub const MODE_BNB: &str = "bnb";

/// Branching rule selected by `--policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    MostFrac,
    Strong,
}

impl Policy {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "most-frac" => Ok(Self::MostFrac),
            "strong" => Ok(Self::Strong),
            "neural" | "root-neural" => {
                bail!("policy {value:?} is declared in the design but not implemented yet")
            }
            other => bail!("unknown --policy {other:?}; supported policies: most-frac, strong"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MostFrac => "most-frac",
            Self::Strong => "strong",
        }
    }
}

/// Parameters of one `--mode bnb` run.
#[derive(Debug, Clone, Copy)]
pub struct BnbParams {
    pub spins: usize,
    pub edges: usize,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkshopNode {
    pub node: usize,
    pub parent: Option<usize>,
    pub depth: usize,
    pub branch: String,
    pub status: String,
    pub lp_bound: f64,
    pub x: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkshopTrace {
    pub lp_optimum: f64,
    pub integer_optimum: f64,
    pub nodes: Vec<WorkshopNode>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BnbInstanceEvidence {
    pub id: u64,
    pub energy: f64,
    pub highs_opt: f64,
    pub error: f64,
    pub nodes: usize,
    pub lp_solves: usize,
    pub runtime_ms: f64,
    pub spins: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BnbSummary {
    pub instances: usize,
    pub optimal_count: usize,
    pub mean_energy: f64,
    pub mean_highs_opt: f64,
    pub mean_error: f64,
    pub max_abs_error: f64,
    pub mean_nodes: f64,
    pub max_nodes: usize,
    pub mean_lp_solves: f64,
    pub total_lp_solves: usize,
    pub mean_runtime_ms: f64,
    pub total_runtime_ms: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct BnbParameters {
    pub spins: usize,
    pub edges: usize,
    pub count: usize,
    pub policy: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct BnbRunJson {
    pub schema: String,
    pub mode: String,
    pub seed: u64,
    pub parameters: BnbParameters,
    pub highs: HighsOptions,
    pub workshop_trace: WorkshopTrace,
    pub summary: BnbSummary,
    pub instances: Vec<BnbInstanceEvidence>,
}

/// Outcome of one Branch-and-Bound search (public for tests).
pub struct SearchOutcome {
    pub energy: f64,
    pub spins: Vec<f64>,
    pub nodes: usize,
    pub lp_solves: usize,
}

/// Pick the free spin closest to 0.5; ties keep the lowest index.
fn most_frac(free: &[usize], x: &[f64]) -> usize {
    let mut best = free[0];
    let mut best_distance = (x[best] - 0.5).abs();
    for &i in &free[1..] {
        let distance = (x[i] - 0.5).abs();
        if distance < best_distance {
            best = i;
            best_distance = distance;
        }
    }
    best
}

/// Specified gain: child bound minus parent bound, or 1e6 when the child is
/// infeasible or would be pruned by the current incumbent.
fn strong_gain(
    child: Option<&model::SolveResult>,
    parent_bound: f64,
    incumbent: Option<f64>,
) -> f64 {
    match child {
        None => 1e6,
        Some(child) => {
            if let Some(incumbent) = incumbent {
                if child.energy >= incumbent - 1e-6 {
                    return 1e6;
                }
            }
            child.energy - parent_bound
        }
    }
}

/// Strong branching: probe both children of every free spin, maximise
/// max(d0, 1e-6) * max(d1, 1e-6); ties keep the lowest index.  Probes are
/// counted but never update the incumbent.
fn strong_branch(
    instance: &Instance,
    free: &[usize],
    bounds: &[(f64, f64)],
    parent_bound: f64,
    incumbent: Option<f64>,
    lp_solves: &mut usize,
) -> Result<usize> {
    let mut best_spin = free[0];
    let mut best_score = f64::NEG_INFINITY;

    for &i in free {
        let mut gains = [0.0_f64; 2];
        for (k, value) in [0.0_f64, 1.0].into_iter().enumerate() {
            *lp_solves += 1;
            let mut child = bounds.to_vec();
            child[i] = (value, value);
            let probe = model::solve_lp_bounded(instance, &child)?;
            gains[k] = strong_gain(probe.as_ref(), parent_bound, incumbent);
        }
        let score = gains[0].max(1e-6) * gains[1].max(1e-6);
        if score > best_score {
            best_spin = i;
            best_score = score;
        }
    }
    Ok(best_spin)
}

/// Depth-first Branch-and-Bound with no initial incumbent.
pub fn search(instance: &Instance, policy: Policy) -> Result<SearchOutcome> {
    let n = instance.n;
    let mut stack: Vec<Vec<(f64, f64)>> = vec![vec![(0.0, 1.0); n]];
    let mut incumbent: Option<f64> = None;
    let mut best_spins: Vec<f64> = Vec::new();
    let mut nodes = 0usize;
    let mut lp_solves = 0usize;

    while let Some(bounds) = stack.pop() {
        nodes += 1;
        lp_solves += 1;
        let lp = match model::solve_lp_bounded(instance, &bounds)? {
            Some(lp) => lp,
            None => continue, // infeasible
        };
        let bound = lp.energy;

        if let Some(incumbent) = incumbent {
            if bound >= incumbent - 1e-6 {
                continue; // cannot improve
            }
        }

        let free: Vec<usize> = (0..n)
            .filter(|&i| lp.x[i] > 1e-6 && lp.x[i] < 1.0 - 1e-6)
            .collect();

        if free.is_empty() {
            let spins = Instance::rounded_spins_from_x(&lp.x);
            let energy = instance.energy_spins(&spins);
            if incumbent.is_none_or(|incumbent| energy < incumbent) {
                incumbent = Some(energy);
                best_spins = spins;
            }
            continue;
        }

        let branch_spin = match policy {
            Policy::MostFrac => most_frac(&free, &lp.x),
            Policy::Strong => {
                strong_branch(instance, &free, &bounds, bound, incumbent, &mut lp_solves)?
            }
        };

        // Visit the child nearer the LP value first; at 0.5 visit x = 1 first.
        let value = lp.x[branch_spin];
        let one_first = (1.0 - value) <= value;
        let order = if one_first { [1.0, 0.0] } else { [0.0, 1.0] };
        for child_value in order.into_iter().rev() {
            let mut child = bounds.clone();
            child[branch_spin] = (child_value, child_value);
            stack.push(child);
        }
    }

    let energy = incumbent.expect("Branch-and-Bound must find an integral solution");
    Ok(SearchOutcome {
        energy,
        spins: best_spins,
        nodes,
        lp_solves,
    })
}

/// Trace: root LP, split on x2, visit x2 <= 2 first, then x2 >= 3.
pub fn workshop_trace() -> Result<WorkshopTrace> {
    let free = (0.0, f64::INFINITY);
    let mut nodes = Vec::new();
    let mut incumbent: Option<f64> = None;

    // (parent, depth, bounds, branch label)
    type QueuedNode = (Option<usize>, usize, [(f64, f64); 2], String);
    let mut stack: Vec<QueuedNode> = vec![(None, 0, [free, free], "root".to_string())];

    while let Some((parent, depth, bounds, branch)) = stack.pop() {
        let node_id = nodes.len();
        let lp = model::workshop_lp(&bounds)?;
        let Some((x, value)) = lp else {
            nodes.push(WorkshopNode {
                node: node_id,
                parent,
                depth,
                branch,
                status: "infeasible".to_string(),
                lp_bound: f64::NAN,
                x: Vec::new(),
            });
            continue;
        };

        if let Some(incumbent) = incumbent {
            if value <= incumbent + 1e-6 {
                nodes.push(WorkshopNode {
                    node: node_id,
                    parent,
                    depth,
                    branch,
                    status: "pruned_bound".to_string(),
                    lp_bound: value,
                    x,
                });
                continue;
            }
        }

        let fractional: Vec<usize> = (0..2)
            .filter(|&j| {
                let v = x[j];
                v > 1e-6 && (v - v.round()).abs() > 1e-6
            })
            .collect();

        if fractional.is_empty() {
            let spins = [x[0].round(), x[1].round()];
            let objective = 5.0 * spins[0] + 6.0 * spins[1];
            if incumbent.is_none_or(|incumbent| objective > incumbent) {
                incumbent = Some(objective);
            }
            nodes.push(WorkshopNode {
                node: node_id,
                parent,
                depth,
                branch,
                status: "integral".to_string(),
                lp_bound: value,
                x,
            });
            continue;
        }

        nodes.push(WorkshopNode {
            node: node_id,
            parent,
            depth,
            branch,
            status: "branched".to_string(),
            lp_bound: value,
            x: x.clone(),
        });

        // The root splits on x2; deeper nodes would use most-frac.
        let j = if node_id == 0 {
            1
        } else {
            *fractional
                .iter()
                .min_by(|&&a, &&b| {
                    let da = (x[a] - x[a].round()).abs();
                    let db = (x[b] - x[b].round()).abs();
                    da.partial_cmp(&db).unwrap()
                })
                .unwrap()
        };
        let lo = x[j].floor();
        let hi = x[j].ceil();

        let mut lo_bounds = bounds;
        lo_bounds[j].1 = lo_bounds[j].1.min(lo);
        let mut hi_bounds = bounds;
        hi_bounds[j].0 = hi_bounds[j].0.max(hi);

        // Root: x2 <= 2 first (specified).  Deeper nodes: nearer child first.
        let lo_first = if node_id == 0 {
            true
        } else {
            (x[j] - lo) <= (hi - x[j])
        };
        let lo_label = format!("x{} <= {}", j + 1, lo);
        let hi_label = format!("x{} >= {}", j + 1, hi);
        let (first_label, first_bounds, second_label, second_bounds) = if lo_first {
            (lo_label, lo_bounds, hi_label, hi_bounds)
        } else {
            (hi_label, hi_bounds, lo_label, lo_bounds)
        };
        stack.push((Some(node_id), depth + 1, second_bounds, second_label));
        stack.push((Some(node_id), depth + 1, first_bounds, first_label));
    }

    let lp_optimum = nodes.first().map(|node| node.lp_bound).unwrap_or(f64::NAN);

    Ok(WorkshopTrace {
        lp_optimum,
        integer_optimum: incumbent.unwrap_or(f64::NAN),
        nodes,
    })
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// Run `--mode bnb`, write `<out>/run.json`, and return the stdout rows.
pub fn run_bnb(params: BnbParams, seed: u64, policy: Policy, out: &Path) -> Result<Vec<Row>> {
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

    let mut rows = Vec::new();

    // --- workshop trace -------------------------------------------------
    let trace = workshop_trace()?;
    for node in &trace.nodes {
        let prefix = format!("workshop.node{}", node.node);
        for (metric, value) in [
            ("branch", node.branch.clone()),
            ("status", node.status.clone()),
            ("lp_bound", format!("{:.6}", node.lp_bound)),
            ("x", join(&node.x)),
        ] {
            rows.push(Row {
                mode: MODE_BNB.into(),
                metric: format!("{prefix}.{metric}"),
                value,
                runtime_ms: 0.0,
            });
        }
    }
    rows.push(Row {
        mode: MODE_BNB.into(),
        metric: "workshop.integer_optimum".into(),
        value: format!("{:.6}", trace.integer_optimum),
        runtime_ms: 0.0,
    });

    // --- random instances ------------------------------------------------
    let mut evidence = Vec::with_capacity(params.count);
    for id in 0..params.count {
        let instance = Instance::generate(seed, id as u64, params.spins, params.edges)?;
        let start = Instant::now();
        let outcome = search(&instance, policy)?;
        let runtime_ms = start.elapsed().as_secs_f64() * 1e3;

        // HiGHS MILP is the reference optimum for the error column.
        let highs = model::solve_spinglass(&instance, true)?;
        let error = outcome.energy - highs.energy;

        let prefix = format!("inst{id:02}");
        for (metric, value) in [
            ("energy", format!("{:.6}", outcome.energy)),
            ("highs_opt", format!("{:.6}", highs.energy)),
            ("error", format!("{:.6}", error)),
            ("nodes", outcome.nodes.to_string()),
            ("lp_solves", outcome.lp_solves.to_string()),
            ("runtime_ms", format!("{runtime_ms:.3}")),
        ] {
            rows.push(Row {
                mode: MODE_BNB.into(),
                metric: format!("{prefix}.{metric}"),
                value,
                runtime_ms,
            });
        }

        evidence.push(BnbInstanceEvidence {
            id: id as u64,
            energy: outcome.energy,
            highs_opt: highs.energy,
            error,
            nodes: outcome.nodes,
            lp_solves: outcome.lp_solves,
            runtime_ms,
            spins: outcome.spins,
        });
    }

    let nodes: Vec<f64> = evidence.iter().map(|e| e.nodes as f64).collect();
    let lp_solves: Vec<f64> = evidence.iter().map(|e| e.lp_solves as f64).collect();
    let runtime: Vec<f64> = evidence.iter().map(|e| e.runtime_ms).collect();
    let summary = BnbSummary {
        instances: evidence.len(),
        optimal_count: evidence.iter().filter(|e| e.error.abs() <= 1e-6).count(),
        mean_energy: evidence.iter().map(|e| e.energy).sum::<f64>() / evidence.len() as f64,
        mean_highs_opt: evidence.iter().map(|e| e.highs_opt).sum::<f64>() / evidence.len() as f64,
        mean_error: evidence.iter().map(|e| e.error).sum::<f64>() / evidence.len() as f64,
        max_abs_error: evidence
            .iter()
            .map(|e| e.error.abs())
            .fold(0.0_f64, f64::max),
        mean_nodes: mean(&nodes),
        max_nodes: evidence.iter().map(|e| e.nodes).max().unwrap_or(0),
        mean_lp_solves: mean(&lp_solves),
        total_lp_solves: evidence.iter().map(|e| e.lp_solves).sum(),
        mean_runtime_ms: mean(&runtime),
        total_runtime_ms: runtime.iter().sum(),
    };

    for (metric, value) in [
        ("instances", summary.instances as f64),
        ("optimal_count", summary.optimal_count as f64),
        ("mean_energy", summary.mean_energy),
        ("mean_highs_opt", summary.mean_highs_opt),
        ("mean_error", summary.mean_error),
        ("max_abs_error", summary.max_abs_error),
        ("mean_nodes", summary.mean_nodes),
        ("max_nodes", summary.max_nodes as f64),
        ("mean_lp_solves", summary.mean_lp_solves),
        ("total_lp_solves", summary.total_lp_solves as f64),
        ("mean_runtime_ms", summary.mean_runtime_ms),
        ("total_runtime_ms", summary.total_runtime_ms),
    ] {
        rows.push(Row {
            mode: MODE_BNB.into(),
            metric: metric.into(),
            value: format!("{value:.6}"),
            runtime_ms: 0.0,
        });
    }

    let run = BnbRunJson {
        schema: SCHEMA.into(),
        mode: MODE_BNB.into(),
        seed,
        parameters: BnbParameters {
            spins: params.spins,
            edges: params.edges,
            count: params.count,
            policy: policy.as_str(),
        },
        highs: HighsOptions {
            presolve: false,
            threads: 1,
        },
        workshop_trace: trace,
        summary,
        instances: evidence,
    };
    fs::create_dir_all(out)?;
    fs::write(
        out.join("run.json"),
        serde_json::to_string_pretty(&run)? + "\n",
    )?;

    Ok(rows)
}

fn join(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.6}"))
        .collect::<Vec<_>>()
        .join(" ")
}
