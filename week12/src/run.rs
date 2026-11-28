//! `--mode gap`: solve random Spin Glass LPs and MILPs, measure the integrality
//! gap, and write `<out>/run.json` plus the tab-separated stdout table.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::Serialize;

use crate::instance::Instance;
use crate::model::{self, SolveResult};

/// Version string written into `run.json`.
pub const SCHEMA: &str = "branchopt/run@1";
/// The only mode implemented so far.
pub const MODE_GAP: &str = "gap";

/// Parameters of one `--mode gap` run.
#[derive(Debug, Clone, Copy)]
pub struct GapParams {
    pub spins: usize,
    pub edges: usize,
    pub count: usize,
}

/// One row of the tab-separated stdout table.
#[derive(Debug, Clone, Serialize)]
pub struct Row {
    pub mode: String,
    pub metric: String,
    pub value: String,
    pub runtime_ms: f64,
}

/// Aggregates over all random instances.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub instances: usize,
    pub mean_lp_bound: f64,
    pub mean_integer_opt: f64,
    pub mean_gap: f64,
    pub max_gap: f64,
    pub mean_gap_rel: f64,
    pub max_gap_rel: f64,
    pub mean_fractional_count: f64,
    pub mean_rounded_energy: f64,
    pub mean_excess: f64,
    pub max_excess: f64,
    pub rounded_not_optimal: usize,
}

/// Raw evidence for one instance.
#[derive(Debug, Clone, Serialize)]
pub struct InstanceEvidence {
    pub id: u64,
    pub bonds: Vec<[i64; 3]>,
    pub fields: Vec<i32>,
    pub lp_bound: f64,
    pub lp_spins: Vec<f64>,
    pub integer_opt: f64,
    pub integer_spins: Vec<f64>,
    pub gap: f64,
    pub gap_rel: f64,
    pub fractional_count: usize,
    pub rounded_spins: Vec<f64>,
    pub rounded_energy: f64,
    pub excess: f64,
    pub runtime_ms: f64,
}

/// Contents of `<out>/run.json`.
#[derive(Debug, Clone, Serialize)]
pub struct RunJson {
    pub schema: String,
    pub mode: String,
    pub seed: u64,
    pub parameters: Parameters,
    pub highs: HighsOptions,
    pub benchmarks: Benchmarks,
    pub summary: Summary,
    pub instances: Vec<InstanceEvidence>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Parameters {
    pub spins: usize,
    pub edges: usize,
    pub count: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct HighsOptions {
    pub presolve: bool,
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Benchmarks {
    pub square: model::SquareReport,
    pub workshop: model::WorkshopReport,
}

/// Run `--mode gap` and write `<out>/run.json`; returns the stdout rows.
pub fn run_gap(params: GapParams, seed: u64, out: &Path) -> Result<Vec<Row>> {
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
    const LIST_PRECISION: usize = 6;

    // --- required small benchmarks -------------------------------------
    let start = Instant::now();
    let square = model::square()?;
    let square_ms = start.elapsed().as_secs_f64() * 1e3;
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "square.lp_energy".into(),
        value: format!("{:.6}", square.lp_energy),
        runtime_ms: square_ms,
    });
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "square.lp_spins".into(),
        value: join(&square.lp_spins, LIST_PRECISION),
        runtime_ms: square_ms,
    });
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "square.integer_energy".into(),
        value: format!("{:.6}", square.integer_energy),
        runtime_ms: square_ms,
    });
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "square.integer_spins".into(),
        value: join_signed(&square.integer_spins),
        runtime_ms: square_ms,
    });
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "square.rounded_energy".into(),
        value: format!("{:.6}", square.rounded_energy),
        runtime_ms: square_ms,
    });
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "square.rounded_spins".into(),
        value: join_signed(&square.rounded_spins),
        runtime_ms: square_ms,
    });

    let start = Instant::now();
    let workshop = model::workshop()?;
    let workshop_ms = start.elapsed().as_secs_f64() * 1e3;
    for (metric, value) in [
        ("workshop.lp_value", format!("{:.6}", workshop.lp_value)),
        ("workshop.lp_x", join(&workshop.lp_x, LIST_PRECISION)),
        ("workshop.rounded_x", join(&workshop.rounded_x, 0)),
        (
            "workshop.rounded_feasible",
            (if workshop.rounded_feasible { 1 } else { 0 }).to_string(),
        ),
        (
            "workshop.integer_value",
            format!("{:.6}", workshop.integer_value),
        ),
        ("workshop.integer_x", join(&workshop.integer_x, 0)),
    ] {
        rows.push(Row {
            mode: MODE_GAP.into(),
            metric: metric.into(),
            value,
            runtime_ms: workshop_ms,
        });
    }

    // --- random instances ----------------------------------------------
    let mut evidence: Vec<InstanceEvidence> = Vec::with_capacity(params.count);
    for id in 0..params.count {
        let instance = Instance::generate(seed, id as u64, params.spins, params.edges)?;
        let (lp, integer) = solve_pair(&instance)?;

        let lp_bound = lp.energy;
        let integer_opt = integer.energy;
        let gap = (integer_opt - lp_bound).max(0.0);
        let gap_rel = if integer_opt.abs() > 1e-12 {
            gap / integer_opt.abs()
        } else {
            0.0
        };
        let lp_spins = Instance::spins_from_x(&lp.x);
        let fractional_count =
            lp.x.iter()
                .filter(|v| **v > 1e-6 && **v < 1.0 - 1e-6)
                .count();
        let rounded_spins = Instance::rounded_spins_from_x(&lp.x);
        let rounded_energy = instance.energy_spins(&rounded_spins);
        let excess = (rounded_energy - integer_opt).max(0.0);
        let runtime_ms = lp.runtime_ms + integer.runtime_ms;

        let prefix = format!("inst{id:02}");
        for (metric, value) in [
            ("lp_bound", format!("{lp_bound:.6}")),
            ("integer_opt", format!("{integer_opt:.6}")),
            ("gap", format!("{gap:.6}")),
            ("gap_rel", format!("{gap_rel:.6}")),
            ("fractional", fractional_count.to_string()),
            ("rounded_energy", format!("{rounded_energy:.6}")),
            ("excess", format!("{excess:.6}")),
            ("runtime_ms", format!("{runtime_ms:.3}")),
        ] {
            rows.push(Row {
                mode: MODE_GAP.into(),
                metric: format!("{prefix}.{metric}"),
                value,
                runtime_ms,
            });
        }

        evidence.push(InstanceEvidence {
            id: id as u64,
            bonds: instance
                .bonds
                .iter()
                .map(|b| [b.u as i64, b.v as i64, b.j as i64])
                .collect(),
            fields: instance.fields.clone(),
            lp_bound,
            lp_spins,
            integer_opt,
            integer_spins: Instance::spins_from_x(&integer.x),
            gap,
            gap_rel,
            fractional_count,
            rounded_spins,
            rounded_energy,
            excess,
            runtime_ms,
        });
    }

    let summary = summarise(&evidence);
    for (metric, value) in [
        ("mean_lp_bound", summary.mean_lp_bound),
        ("mean_integer_opt", summary.mean_integer_opt),
        ("mean_gap", summary.mean_gap),
        ("max_gap", summary.max_gap),
        ("mean_gap_rel", summary.mean_gap_rel),
        ("max_gap_rel", summary.max_gap_rel),
        ("mean_fractional", summary.mean_fractional_count),
        ("mean_rounded_energy", summary.mean_rounded_energy),
        ("mean_excess", summary.mean_excess),
        ("max_excess", summary.max_excess),
    ] {
        rows.push(Row {
            mode: MODE_GAP.into(),
            metric: metric.into(),
            value: format!("{value:.6}"),
            runtime_ms: 0.0,
        });
    }
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "rounded_not_optimal".into(),
        value: summary.rounded_not_optimal.to_string(),
        runtime_ms: 0.0,
    });
    rows.push(Row {
        mode: MODE_GAP.into(),
        metric: "instances".into(),
        value: summary.instances.to_string(),
        runtime_ms: 0.0,
    });

    // --- raw evidence ---------------------------------------------------
    let run = RunJson {
        schema: SCHEMA.into(),
        mode: MODE_GAP.into(),
        seed,
        parameters: Parameters {
            spins: params.spins,
            edges: params.edges,
            count: params.count,
        },
        highs: HighsOptions {
            presolve: false,
            threads: 1,
        },
        benchmarks: Benchmarks { square, workshop },
        summary,
        instances: evidence,
    };
    fs::create_dir_all(out)?;
    let path = out.join("run.json");
    fs::write(&path, serde_json::to_string_pretty(&run)? + "\n")?;

    Ok(rows)
}

/// Render rows as the design's tab-separated table.
pub fn format_table(rows: &[Row]) -> String {
    let mut table = String::from("mode\tmetric\tvalue\truntime_ms\n");
    for row in rows {
        table.push_str(&format!(
            "{}\t{}\t{}\t{:.3}\n",
            row.mode, row.metric, row.value, row.runtime_ms
        ));
    }
    table
}

fn solve_pair(instance: &Instance) -> Result<(SolveResult, SolveResult)> {
    let lp = model::solve_spinglass(instance, false)?;
    let milp = model::solve_spinglass(instance, true)?;
    Ok((lp, milp))
}

fn join(values: &[f64], precision: usize) -> String {
    values
        .iter()
        .map(|v| format!("{v:.precision$}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn join_signed(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:+.0}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

fn summarise(evidence: &[InstanceEvidence]) -> Summary {
    let lp: Vec<f64> = evidence.iter().map(|e| e.lp_bound).collect();
    let integer: Vec<f64> = evidence.iter().map(|e| e.integer_opt).collect();
    let gaps: Vec<f64> = evidence.iter().map(|e| e.gap).collect();
    let gap_rel: Vec<f64> = evidence.iter().map(|e| e.gap_rel).collect();
    let fractional: Vec<f64> = evidence.iter().map(|e| e.fractional_count as f64).collect();
    let rounded: Vec<f64> = evidence.iter().map(|e| e.rounded_energy).collect();
    let excess: Vec<f64> = evidence.iter().map(|e| e.excess).collect();

    Summary {
        instances: evidence.len(),
        mean_lp_bound: mean(&lp),
        mean_integer_opt: mean(&integer),
        mean_gap: mean(&gaps),
        max_gap: gaps.iter().copied().fold(0.0_f64, f64::max),
        mean_gap_rel: mean(&gap_rel),
        max_gap_rel: gap_rel.iter().copied().fold(0.0_f64, f64::max),
        mean_fractional_count: mean(&fractional),
        mean_rounded_energy: mean(&rounded),
        mean_excess: mean(&excess),
        max_excess: excess.iter().copied().fold(0.0_f64, f64::max),
        rounded_not_optimal: evidence.iter().filter(|e| e.excess > 1e-9).count(),
    }
}
