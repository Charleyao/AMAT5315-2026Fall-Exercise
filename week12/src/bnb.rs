//! `--mode bnb`: depth-first Branch-and-Bound on the Spin Glass model with
//! two branching rules, plus the required workshop trace.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde::Serialize;

use crate::instance::Instance;
use crate::model;
use crate::neural::NeuralModel;
use crate::run::{HighsOptions, Row, SCHEMA};

/// Version-independent mode name written into `run.json`.
pub const MODE_BNB: &str = "bnb";

/// Branching rule selected by `--policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    MostFrac,
    Strong,
    Neural,
    RootNeural,
}

impl Policy {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "most-frac" => Ok(Self::MostFrac),
            "strong" => Ok(Self::Strong),
            "neural" | "root-neural" => {
                bail!("policy {value:?} is only available through --mode eval")
            }
            other => bail!("unknown --policy {other:?}; supported policies: most-frac, strong"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MostFrac => "most-frac",
            Self::Strong => "strong",
            Self::Neural => "neural",
            Self::RootNeural => "root-neural",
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

/// Label export is capped at this many nodes per instance.
pub const MAX_LABELS_PER_INSTANCE: usize = 80;
/// Instances below this id are training data; the rest are validation.
pub const TRAIN_INSTANCES: u64 = 36;

/// Split assignment required by the design.
pub fn split_for(instance_id: u64) -> &'static str {
    if instance_id < TRAIN_INSTANCES {
        "train"
    } else {
        "validate"
    }
}

/// Number of candidate features and hidden units of the shared MLP.
pub const N_FEATURES: usize = 12;
pub const HIDDEN: usize = 48;

/// Names of the 12 candidate features, in the design's order.
pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "x_val",
    "frac_dist",
    "field_h",
    "abs_field_h",
    "deg_norm",
    "bond_bias",
    "eff_field",
    "abs_eff_field",
    "mean_bond_dual",
    "mean_bond_gap",
    "mean_nbr_frac",
    "gap_ratio",
];

/// Per-spin graph context (static for an instance).
#[derive(Debug, Clone)]
pub struct FeatureContext {
    pub degrees: Vec<usize>,
    pub d_max: usize,
}

impl FeatureContext {
    pub fn new(instance: &Instance) -> Self {
        let mut degrees = vec![0usize; instance.n];
        for bond in &instance.bonds {
            degrees[bond.u] += 1;
            degrees[bond.v] += 1;
        }
        let d_max = degrees.iter().copied().max().unwrap_or(0);
        Self { degrees, d_max }
    }
}

/// The 12 spin-graph features of one candidate spin at one node.
#[derive(Debug, Clone, Serialize)]
pub struct CandidateFeatures {
    pub x_val: f64,
    pub frac_dist: f64,
    pub field_h: f64,
    pub abs_field_h: f64,
    pub deg_norm: f64,
    pub bond_bias: f64,
    pub eff_field: f64,
    pub abs_eff_field: f64,
    pub mean_bond_dual: f64,
    pub mean_bond_gap: f64,
    pub mean_nbr_frac: f64,
    pub gap_ratio: f64,
}

/// The features as an array, in the exact order of `FEATURE_NAMES`.
pub fn feature_array(features: &CandidateFeatures) -> [f64; N_FEATURES] {
    [
        features.x_val,
        features.frac_dist,
        features.field_h,
        features.abs_field_h,
        features.deg_norm,
        features.bond_bias,
        features.eff_field,
        features.abs_eff_field,
        features.mean_bond_dual,
        features.mean_bond_gap,
        features.mean_nbr_frac,
        features.gap_ratio,
    ]
}

/// One branching decision recorded for the eval report.
#[derive(Debug, Clone, Serialize)]
pub struct SplitRecord {
    pub node: usize,
    pub depth: usize,
    pub spin: usize,
    pub lp_value: f64,
    pub first_child: f64,
    pub second_child: f64,
}

/// Probe result of one candidate spin: both child gains and how many of the
/// two trial children were pruned/infeasible.
#[derive(Debug, Clone, Copy)]
pub struct CandidateProbe {
    pub spin: usize,
    pub gains: [f64; 2],
    pub pruned_children: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabelCandidate {
    pub spin: usize,
    pub gains: [f64; 2],
    pub score: f64,
    pub pruned_children: usize,
    pub features: CandidateFeatures,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabelNode {
    pub instance: u64,
    pub split: &'static str,
    pub node: usize,
    pub depth: usize,
    pub lp_bound: f64,
    pub incumbent: Option<f64>,
    pub chosen_spin: usize,
    pub candidates: Vec<LabelCandidate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LabelSummary {
    pub train_nodes: usize,
    pub validate_nodes: usize,
    pub train_candidates: usize,
    pub validate_candidates: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dataset {
    pub schema: String,
    pub mode: String,
    pub policy: &'static str,
    pub seed: u64,
    pub parameters: BnbParameters,
    pub features: Vec<&'static str>,
    pub max_nodes_per_instance: usize,
    pub summary: LabelSummary,
    pub nodes: Vec<LabelNode>,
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
    /// Time spent inside HiGHS LP solves (node LPs plus strong trial LPs).
    pub lp_ms: f64,
    /// Time spent extracting features and running MLP inference.
    pub inference_ms: f64,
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
/// infeasible or would be pruned by the current incumbent.  The flag reports
/// the pruned/infeasible case for the label export.
fn strong_gain(
    child: Option<&model::SolveResult>,
    parent_bound: f64,
    incumbent: Option<f64>,
) -> (f64, bool) {
    match child {
        None => (1e6, true),
        Some(child) => {
            if let Some(incumbent) = incumbent {
                if child.energy >= incumbent - 1e-6 {
                    return (1e6, true);
                }
            }
            (child.energy - parent_bound, false)
        }
    }
}

/// Strong branching: probe both children of every free spin, maximise
/// max(d0, 1e-6) * max(d1, 1e-6); ties keep the lowest index.  Probes are
/// counted but never update the incumbent.
///
/// The per-candidate probes are returned so the label export can reuse them
/// without any extra LP solves (search decisions are unaffected).
fn strong_branch(
    instance: &Instance,
    free: &[usize],
    bounds: &[(f64, f64)],
    parent_bound: f64,
    incumbent: Option<f64>,
    lp_solves: &mut usize,
    lp_time: &mut Duration,
) -> Result<(usize, Vec<CandidateProbe>)> {
    let mut best_spin = free[0];
    let mut best_score = f64::NEG_INFINITY;
    let mut probes = Vec::with_capacity(free.len());

    for &i in free {
        let mut gains = [0.0_f64; 2];
        let mut pruned_children = 0usize;
        for (k, value) in [0.0_f64, 1.0].into_iter().enumerate() {
            *lp_solves += 1;
            let mut child = bounds.to_vec();
            child[i] = (value, value);
            let started = Instant::now();
            let probe = model::solve_lp_bounded(instance, &child)?;
            *lp_time += started.elapsed();
            let (gain, pruned) = strong_gain(probe.as_ref(), parent_bound, incumbent);
            gains[k] = gain;
            if pruned {
                pruned_children += 1;
            }
        }
        let score = gains[0].max(1e-6) * gains[1].max(1e-6);
        if score > best_score {
            best_spin = i;
            best_score = score;
        }
        probes.push(CandidateProbe {
            spin: i,
            gains,
            pruned_children,
        });
    }
    Ok((best_spin, probes))
}

/// Neural branching: score every free spin with the shared MLP and split on
/// the highest score (ties keep the lowest index).  No trial LPs.
fn neural_branch(
    model: &NeuralModel,
    instance: &Instance,
    ctx: &FeatureContext,
    lp: &model::SolveResult,
    free: &[usize],
    incumbent: Option<f64>,
    node_bound: f64,
) -> usize {
    let mut best_spin = free[0];
    let mut best_score = f64::NEG_INFINITY;
    for &i in free {
        let features = candidate_features(instance, ctx, lp, i, incumbent, node_bound);
        let score = model.score(&features);
        if score > best_score {
            best_spin = i;
            best_score = score;
        }
    }
    best_spin
}

/// Z-score the root scores: subtract the mean, divide by max(std, 1e-6).
pub fn normalize_root_scores(scores: &[f64]) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let mean = scores.iter().sum::<f64>() / scores.len() as f64;
    let variance = scores
        .iter()
        .map(|score| (score - mean) * (score - mean))
        .sum::<f64>()
        / scores.len() as f64;
    let std = variance.sqrt().max(1e-6);
    scores.iter().map(|score| (score - mean) / std).collect()
}

/// Score every spin at the root LP with the shared MLP and z-score the result.
pub fn root_neural_scores(
    instance: &Instance,
    ctx: &FeatureContext,
    lp: &model::SolveResult,
    incumbent: Option<f64>,
    node_bound: f64,
    network: &NeuralModel,
) -> Vec<f64> {
    let raw: Vec<f64> = (0..instance.n)
        .map(|i| {
            let features = candidate_features(instance, ctx, lp, i, incumbent, node_bound);
            network.score(&features)
        })
        .collect();
    normalize_root_scores(&raw)
}

/// Root-neural branching: maximise root_score_i + 3 * 2 min(x_i, 1 - x_i).
pub fn root_neural_choice(root_scores: &[f64], x: &[f64], free: &[usize]) -> usize {
    let mut best_spin = free[0];
    let mut best_value = f64::NEG_INFINITY;
    for &i in free {
        let clamped = x[i].clamp(0.0, 1.0);
        let frac = 2.0 * clamped.min(1.0 - clamped);
        let value = root_scores[i] + 3.0 * frac;
        if value > best_value {
            best_spin = i;
            best_value = value;
        }
    }
    best_spin
}

/// Compute the design's 12 features for candidate `spin` at the current node.
pub fn candidate_features(
    instance: &Instance,
    ctx: &FeatureContext,
    lp: &model::SolveResult,
    spin: usize,
    incumbent: Option<f64>,
    node_bound: f64,
) -> CandidateFeatures {
    let clamped: Vec<f64> = lp.x.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    let spins: Vec<f64> = clamped.iter().map(|x| 1.0 - 2.0 * x).collect();
    let frac = |v: f64| 2.0 * v.min(1.0 - v);

    let x_i = clamped[spin];
    let deg = ctx.degrees[spin];
    let h = instance.fields[spin] as f64;
    let d_dual = lp
        .row_duals
        .iter()
        .fold(1e-9_f64, |acc, dual| acc.max(dual.abs()));

    let mut positive = 0usize;
    let mut negative = 0usize;
    let mut eff_sum = h;
    let mut dual_sum = 0.0_f64;
    let mut gap_sum = 0.0_f64;
    let mut nbr_frac_sum = 0.0_f64;

    for (e, bond) in instance.bonds.iter().enumerate() {
        let neighbor = if bond.u == spin {
            Some(bond.v)
        } else if bond.v == spin {
            Some(bond.u)
        } else {
            None
        };
        let Some(j) = neighbor else { continue };

        if bond.j > 0 {
            positive += 1;
        } else if bond.j < 0 {
            negative += 1;
        }
        eff_sum += bond.j as f64 * spins[j];

        let dual_abs: f64 = (0..4)
            .map(|r| lp.row_duals.get(4 * e + r).copied().unwrap_or(0.0).abs())
            .sum();
        dual_sum += dual_abs / d_dual;

        let z = lp.z.get(e).copied().unwrap_or(0.0);
        gap_sum += (z - 0.5 * (1.0 - spins[spin] * spins[j])).abs();

        nbr_frac_sum += frac(clamped[j]);
    }

    let per_deg = |value: f64| if deg == 0 { 0.0 } else { value / deg as f64 };
    let eff_field = eff_sum / (deg as f64 + 1.0);
    let gap_ratio = match incumbent {
        None => 1.0,
        Some(best) => ((best - node_bound) / best.abs().max(1.0)).clamp(0.0, 2.0),
    };

    CandidateFeatures {
        x_val: x_i,
        frac_dist: frac(x_i),
        field_h: h,
        abs_field_h: h.abs(),
        deg_norm: deg as f64 / ctx.d_max.max(1) as f64,
        bond_bias: (positive as f64 - negative as f64) / deg.max(1) as f64,
        eff_field,
        abs_eff_field: eff_field.abs(),
        mean_bond_dual: per_deg(dual_sum),
        mean_bond_gap: per_deg(gap_sum),
        mean_nbr_frac: per_deg(nbr_frac_sum),
        gap_ratio,
    }
}

/// Depth-first Branch-and-Bound with Strong-Branching label export.
pub fn search_with_labels(
    instance: &Instance,
    policy: Policy,
) -> Result<(SearchOutcome, Vec<LabelNode>)> {
    search_impl(instance, policy, true, None, 0).map(|(outcome, labels, _)| (outcome, labels))
}

/// Depth-first Branch-and-Bound (the validated path, no label recording).
pub fn search(instance: &Instance, policy: Policy) -> Result<SearchOutcome> {
    search_impl(instance, policy, false, None, 0).map(|(outcome, _, _)| outcome)
}

/// Search with a neural model and the first `splits` branching decisions.
pub fn search_traced(
    instance: &Instance,
    policy: Policy,
    model: Option<&NeuralModel>,
    splits: usize,
) -> Result<(SearchOutcome, Vec<SplitRecord>)> {
    let (outcome, _, splits) = search_impl(instance, policy, false, model, splits)?;
    Ok((outcome, splits))
}

fn search_impl(
    instance: &Instance,
    policy: Policy,
    export: bool,
    model: Option<&NeuralModel>,
    record_splits: usize,
) -> Result<(SearchOutcome, Vec<LabelNode>, Vec<SplitRecord>)> {
    let n = instance.n;
    let feature_ctx = (export || matches!(policy, Policy::Neural | Policy::RootNeural))
        .then(|| FeatureContext::new(instance));
    let mut labels: Vec<LabelNode> = Vec::new();
    let mut splits: Vec<SplitRecord> = Vec::new();
    let mut stack: Vec<(Vec<(f64, f64)>, usize)> = vec![(vec![(0.0, 1.0); n], 0)];
    let mut incumbent: Option<f64> = None;
    let mut best_spins: Vec<f64> = Vec::new();
    let mut nodes = 0usize;
    let mut lp_solves = 0usize;
    let mut lp_time = Duration::ZERO;
    let mut inference_time = Duration::ZERO;
    let mut root_scores: Option<Vec<f64>> = None;

    while let Some((bounds, depth)) = stack.pop() {
        nodes += 1;
        lp_solves += 1;
        let lp_started = Instant::now();
        let lp_result = model::solve_lp_bounded(instance, &bounds)?;
        lp_time += lp_started.elapsed();
        let lp = match lp_result {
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

        let (branch_spin, probes) = match policy {
            Policy::MostFrac => (most_frac(&free, &lp.x), Vec::new()),
            Policy::Strong => strong_branch(
                instance,
                &free,
                &bounds,
                bound,
                incumbent,
                &mut lp_solves,
                &mut lp_time,
            )?,
            Policy::Neural => {
                let model = model.expect("neural policy needs a loaded model");
                let ctx = feature_ctx
                    .as_ref()
                    .expect("feature context is built for neural branching");
                let started = Instant::now();
                let spin = neural_branch(model, instance, ctx, &lp, &free, incumbent, bound);
                inference_time += started.elapsed();
                (spin, Vec::new())
            }
            Policy::RootNeural => {
                let model = model.expect("root-neural policy needs a loaded model");
                let ctx = feature_ctx
                    .as_ref()
                    .expect("feature context is built for root-neural branching");
                let started = Instant::now();
                if root_scores.is_none() {
                    root_scores = Some(root_neural_scores(
                        instance, ctx, &lp, incumbent, bound, model,
                    ));
                }
                let spin = root_neural_choice(
                    root_scores.as_ref().expect("root scores are computed"),
                    &lp.x,
                    &free,
                );
                inference_time += started.elapsed();
                (spin, Vec::new())
            }
        };

        // Label export reuses the probes above: no extra LP solves and no
        // effect on the chosen spin, child order or pruning.
        if export
            && policy == Policy::Strong
            && free.len() >= 2
            && labels.len() < MAX_LABELS_PER_INSTANCE
        {
            let ctx = feature_ctx
                .as_ref()
                .expect("feature context is built when exporting");
            let candidates = probes
                .iter()
                .map(|probe| LabelCandidate {
                    spin: probe.spin,
                    gains: probe.gains,
                    score: probe.gains[0].max(1e-6) * probe.gains[1].max(1e-6),
                    pruned_children: probe.pruned_children,
                    features: candidate_features(instance, ctx, &lp, probe.spin, incumbent, bound),
                })
                .collect();
            labels.push(LabelNode {
                instance: instance.id,
                split: split_for(instance.id),
                node: nodes - 1,
                depth,
                lp_bound: bound,
                incumbent,
                chosen_spin: branch_spin,
                candidates,
            });
        }

        // Visit the child nearer the LP value first; at 0.5 visit x = 1 first.
        let value = lp.x[branch_spin];
        let one_first = (1.0 - value) <= value;
        let order = if one_first { [1.0, 0.0] } else { [0.0, 1.0] };
        if splits.len() < record_splits {
            splits.push(SplitRecord {
                node: nodes - 1,
                depth,
                spin: branch_spin,
                lp_value: value,
                first_child: order[0],
                second_child: order[1],
            });
        }
        for child_value in order.into_iter().rev() {
            let mut child = bounds.clone();
            child[branch_spin] = (child_value, child_value);
            stack.push((child, depth + 1));
        }
    }

    let energy = incumbent.expect("Branch-and-Bound must find an integral solution");
    Ok((
        SearchOutcome {
            energy,
            spins: best_spins,
            nodes,
            lp_solves,
            lp_ms: lp_time.as_secs_f64() * 1e3,
            inference_ms: inference_time.as_secs_f64() * 1e3,
        },
        labels,
        splits,
    ))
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
pub fn run_bnb(
    params: BnbParams,
    seed: u64,
    policy: Policy,
    out: &Path,
    export_labels: bool,
) -> Result<Vec<Row>> {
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
    if export_labels && policy != Policy::Strong {
        bail!("--export-labels requires --policy strong (only Strong Branching has child gains)");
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
    let mut label_nodes: Vec<LabelNode> = Vec::new();
    for id in 0..params.count {
        let instance = Instance::generate(seed, id as u64, params.spins, params.edges)?;
        let start = Instant::now();
        let (outcome, labels) = if export_labels {
            search_with_labels(&instance, policy)?
        } else {
            (search(&instance, policy)?, Vec::new())
        };
        let runtime_ms = start.elapsed().as_secs_f64() * 1e3;
        label_nodes.extend(labels);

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

    if export_labels {
        let label_summary = LabelSummary {
            train_nodes: label_nodes.iter().filter(|n| n.split == "train").count(),
            validate_nodes: label_nodes.iter().filter(|n| n.split == "validate").count(),
            train_candidates: label_nodes
                .iter()
                .filter(|n| n.split == "train")
                .map(|n| n.candidates.len())
                .sum(),
            validate_candidates: label_nodes
                .iter()
                .filter(|n| n.split == "validate")
                .map(|n| n.candidates.len())
                .sum(),
        };

        for (metric, value) in [
            ("labels.train_nodes", label_summary.train_nodes as f64),
            ("labels.validate_nodes", label_summary.validate_nodes as f64),
            (
                "labels.train_candidates",
                label_summary.train_candidates as f64,
            ),
            (
                "labels.validate_candidates",
                label_summary.validate_candidates as f64,
            ),
        ] {
            rows.push(Row {
                mode: MODE_BNB.into(),
                metric: metric.into(),
                value: format!("{value:.0}"),
                runtime_ms: 0.0,
            });
        }

        let dataset = Dataset {
            schema: "branchopt/labels@1".into(),
            mode: MODE_BNB.into(),
            policy: policy.as_str(),
            seed,
            parameters: BnbParameters {
                spins: params.spins,
                edges: params.edges,
                count: params.count,
                policy: policy.as_str(),
            },
            features: FEATURE_NAMES.to_vec(),
            max_nodes_per_instance: MAX_LABELS_PER_INSTANCE,
            summary: label_summary,
            nodes: label_nodes,
        };
        fs::write(
            out.join("dataset.json"),
            serde_json::to_string_pretty(&dataset)? + "\n",
        )?;
    }

    Ok(rows)
}

fn join(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.6}"))
        .collect::<Vec<_>>()
        .join(" ")
}
