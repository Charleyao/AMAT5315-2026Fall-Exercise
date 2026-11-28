//! Contraction planning, plan serialization and cost analysis.
//!
//! This module deliberately contains **no** tenferro imports.  Planning and
//! analysis operate only on labels, dimensions and saved trees.  Numerical
//! execution lives in [`crate::plan_exec`].

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use omeco::{
    EinCode, GreedyMethod, NestedEinsum, ScoreFunction, TreeSA, optimize_code, optimize_treesa,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::uai::{Model, factors_with_evidence, variable_name};

pub const PLAN_SCHEMA: &str = "infer-week9-part3-plan-v1";
pub const COMPLEXITY_SCHEMA: &str = "infer-week9-part3-complexity-v1";

/// Pairwise ordering strategy for the scalar evidence query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderMethod {
    Random,
    Greedy,
    TreeSa,
}

impl OrderMethod {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Greedy => "greedy",
            Self::TreeSa => "treesa",
        }
    }
}

/// One parsed observation, stored readably in the plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observation {
    pub variable: String,
    pub id: usize,
    pub state: usize,
}

/// An input tensor (original factor or evidence delta factor).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTensor {
    pub id: usize,
    pub source: String,
    /// Scope in the original UAI axis order.
    pub uai_scope: Vec<usize>,
    /// Tensor-axis labels in tenferro column-major order.
    pub labels: Vec<usize>,
    pub label_names: Vec<String>,
    pub size: u64,
}

/// One pairwise contraction in a saved plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    pub step: usize,
    pub left: usize,
    pub right: usize,
    pub result: usize,
    pub left_labels: Vec<usize>,
    pub right_labels: Vec<usize>,
    pub union_labels: Vec<usize>,
    pub retained_labels: Vec<usize>,
    pub contracted_labels: Vec<usize>,
    pub cost: u64,
    pub union_size: u64,
    pub output_size: u64,
}

/// Per-input summary in `complexity.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSummary {
    pub id: usize,
    pub labels: Vec<usize>,
    pub label_names: Vec<String>,
    pub size: u64,
}

/// Per-step summary in `complexity.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepSummary {
    pub step: usize,
    pub left: usize,
    pub right: usize,
    pub result: usize,
    pub union_labels: Vec<usize>,
    pub union_label_names: Vec<String>,
    pub retained_labels: Vec<usize>,
    pub retained_label_names: Vec<String>,
    pub contracted_labels: Vec<usize>,
    pub contracted_label_names: Vec<String>,
    pub cost: u64,
    pub union_size: u64,
    pub output_size: u64,
}

/// A highlighted tensor (input or intermediate).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LargestTensor {
    pub kind: String,
    pub id: usize,
    pub step: Option<usize>,
    pub labels: Vec<usize>,
    pub label_names: Vec<String>,
    pub size: u64,
}

impl Default for LargestTensor {
    fn default() -> Self {
        Self {
            kind: "none".to_string(),
            id: 0,
            step: None,
            labels: Vec::new(),
            label_names: Vec::new(),
            size: 0,
        }
    }
}

/// Independently recounted complexity of a plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Complexity {
    pub work: u64,
    pub largest_tensor_size: u64,
    pub largest_tensor: LargestTensor,
    pub largest_intermediate: LargestTensor,
    pub inputs: Vec<TensorSummary>,
    pub steps: Vec<StepSummary>,
}

/// Numerical checks attached to an order/replay run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PlanResult {
    #[serde(default)]
    pub planned_evidence_mass: Option<f64>,
    #[serde(default)]
    pub reference_evidence_mass: Option<f64>,
    #[serde(default)]
    pub enumeration_evidence_mass: Option<f64>,
    #[serde(default)]
    pub relative_error_vs_enumeration: Option<f64>,
    #[serde(default)]
    pub relative_error_vs_reference: Option<f64>,
    #[serde(default)]
    pub replay_evidence_mass: Option<f64>,
    #[serde(default)]
    pub replay_matches_plan: Option<bool>,
    #[serde(default)]
    pub replay_matches_reference: Option<bool>,
}

/// Metadata proving that analysis was performed from the saved tree only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnalysisMeta {
    pub performed_without_contraction: bool,
    pub recount_matches_saved: bool,
    pub stored_work: u64,
    pub recounted_work: u64,
    pub stored_largest_tensor_size: u64,
    pub recounted_largest_tensor_size: u64,
    pub retained_labels_match: bool,
    pub step_count_match: bool,
}

/// A saved scalar-query contraction plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub schema: String,
    pub method: String,
    pub seed: Option<u64>,
    pub model_path: String,
    pub evidence: String,
    pub observations: Vec<Observation>,
    pub variable_names: Vec<String>,
    pub output_labels: Vec<usize>,
    pub output_label_names: Vec<String>,
    pub inputs: Vec<InputTensor>,
    pub steps: Vec<Step>,
    pub root: usize,
    #[serde(default)]
    pub complexity: Complexity,
    #[serde(default)]
    pub result: Option<PlanResult>,
    #[serde(default)]
    pub analysis: Option<AnalysisMeta>,
    /// Optional optimizer/search metadata (TreeSA settings, seeds, etc.).
    #[serde(default)]
    pub search: Option<Value>,
}

/// Build a scalar-query plan for one evidence case.
///
/// `Random` requires a seed; `Greedy` uses omeco's actual
/// [`GreedyMethod::default`] optimizer.
///
/// # Errors
/// Returns an error for invalid seed/method combinations, malformed factors,
/// an omeco failure, or an internally inconsistent tree.
pub fn build_plan(
    model_path: impl Into<String>,
    model: &Model,
    case_label: impl Into<String>,
    observations: &[(usize, usize)],
    method: OrderMethod,
    seed: Option<u64>,
) -> Result<Plan, String> {
    build_plan_with_output(
        model_path,
        model,
        case_label,
        observations,
        method,
        seed,
        &[],
    )
}

/// Build a plan that leaves `output_vars` open (the scalar query uses an empty
/// output list).
///
/// # Errors
/// Returns an error for invalid seed/method combinations, invalid output
/// variables, malformed factors, an omeco failure, or an inconsistent tree.
#[allow(clippy::too_many_arguments)]
pub fn build_plan_with_output(
    model_path: impl Into<String>,
    model: &Model,
    case_label: impl Into<String>,
    observations: &[(usize, usize)],
    method: OrderMethod,
    seed: Option<u64>,
    output_vars: &[usize],
) -> Result<Plan, String> {
    match (method, seed) {
        (OrderMethod::Random, None) => {
            return Err("random ordering requires --seed".to_string());
        }
        (OrderMethod::TreeSa, None) => {
            return Err("TreeSA ordering requires --seed".to_string());
        }
        (OrderMethod::Greedy, Some(_)) => {
            return Err("--seed is only valid with --order random or treesa".to_string());
        }
        _ => {}
    }
    let mut seen_output = HashSet::new();
    for &variable in output_vars {
        model.check_variable(variable)?;
        if !seen_output.insert(variable) {
            return Err(format!("output variable {variable} appears more than once"));
        }
    }

    let factors = factors_with_evidence(model, observations)?;
    let inputs = build_inputs(model, observations, &factors)?;
    let output_labels = output_vars.to_vec();

    let (steps, root) = match method {
        OrderMethod::Random => random_steps(&inputs, &model.dims, &output_labels, seed)?,
        OrderMethod::Greedy => greedy_steps(&inputs, &model.dims, &output_labels)?,
        OrderMethod::TreeSa => treesa_steps(&inputs, &model.dims, &output_labels)?,
    };

    let complexity = recount(&inputs, &steps, root, &output_labels, &model.dims)?;
    let observation_models = observations
        .iter()
        .map(|&(variable, state)| Observation {
            variable: variable_name(variable),
            id: variable,
            state,
        })
        .collect();

    Ok(Plan {
        schema: PLAN_SCHEMA.to_string(),
        method: method.as_str().to_string(),
        seed,
        model_path: model_path.into(),
        evidence: case_label.into(),
        observations: observation_models,
        variable_names: (0..model.num_vars()).map(variable_name).collect(),
        output_labels: output_labels.clone(),
        output_label_names: label_names(&output_labels),
        inputs,
        steps,
        root,
        complexity,
        result: None,
        analysis: None,
        search: None,
    })
}

/// Attach numerical checks from an order run.
pub fn attach_result(plan: &mut Plan, planned: f64, reference: f64, enumerated: f64) {
    let mut result = plan.result.take().unwrap_or_default();
    result.planned_evidence_mass = Some(planned);
    result.reference_evidence_mass = Some(reference);
    result.enumeration_evidence_mass = Some(enumerated);
    result.relative_error_vs_enumeration = Some(relative_error(planned, enumerated));
    result.relative_error_vs_reference = Some(relative_error(planned, reference));
    plan.result = Some(result);
}

/// Attach replay checks to a loaded plan.
pub fn attach_replay(plan: &mut Plan, replayed: f64) {
    let mut result = plan.result.take().unwrap_or_default();
    let planned = result.planned_evidence_mass;
    let reference = result.reference_evidence_mass;
    result.replay_evidence_mass = Some(replayed);
    result.replay_matches_plan = planned.map(|value| relative_error(replayed, value) < 1e-15);
    result.replay_matches_reference =
        reference.map(|value| relative_error(replayed, value) < 1e-15);
    plan.result = Some(result);
}

/// Attach analysis metadata to a plan.
pub fn attach_analysis(plan: &mut Plan, meta: AnalysisMeta) {
    plan.analysis = Some(meta);
}

/// Recompute work and tensor sizes from the saved tree.
///
/// This function uses only labels and dimensions; it never touches a tensor.
///
/// # Errors
/// Returns an error if the tree is inconsistent with its stored labels or
/// if the final active tensor is not the saved root/output.
pub fn analyze_plan(plan: &Plan, dims: &[usize]) -> Result<Complexity, String> {
    recount(
        &plan.inputs,
        &plan.steps,
        plan.root,
        &plan.output_labels,
        dims,
    )
}

/// Construct the analysis metadata by comparing a recount with the saved plan.
#[must_use]
pub fn analysis_meta(
    plan: &Plan,
    recounted: &Complexity,
    performed_without_contraction: bool,
) -> AnalysisMeta {
    let stored_work: u64 = plan.steps.iter().map(|step| step.cost).sum();
    let retained_labels_match = plan
        .steps
        .iter()
        .zip(&recounted.steps)
        .all(|(saved, recounted)| same_set(&saved.retained_labels, &recounted.retained_labels));
    let step_count_match = plan.steps.len() == recounted.steps.len();
    AnalysisMeta {
        performed_without_contraction,
        recount_matches_saved: stored_work == recounted.work
            && plan.complexity.largest_tensor_size == recounted.largest_tensor_size
            && retained_labels_match
            && step_count_match,
        stored_work,
        recounted_work: recounted.work,
        stored_largest_tensor_size: plan.complexity.largest_tensor_size,
        recounted_largest_tensor_size: recounted.largest_tensor_size,
        retained_labels_match,
        step_count_match,
    }
}

/// Load a saved plan from `order.json`.
///
/// # Errors
/// Returns an error if the file cannot be read/parsed or has the wrong schema.
pub fn load_plan(path: impl AsRef<Path>) -> Result<Plan, String> {
    let path = path.as_ref();
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let plan: Plan = serde_json::from_str(&text)
        .map_err(|error| format!("could not parse {}: {error}", path.display()))?;
    if plan.schema != PLAN_SCHEMA {
        return Err(format!(
            "{} has schema {:?}, expected {PLAN_SCHEMA:?}",
            path.display(),
            plan.schema
        ));
    }
    Ok(plan)
}

/// Write `<out>/order.json`.
///
/// # Errors
/// Returns an error if the directory or file cannot be written.
pub fn write_order_json(path: impl AsRef<Path>, plan: &Plan) -> Result<PathBuf, String> {
    let path = path.as_ref();
    write_json(path, plan)
}

/// Write `<out>/complexity.json` with per-step costs and analysis metadata.
///
/// # Errors
/// Returns an error if serialization or file writing fails.
pub fn write_complexity_json(
    path: impl AsRef<Path>,
    plan: &Plan,
    analysis: Option<&AnalysisMeta>,
) -> Result<PathBuf, String> {
    let path = path.as_ref();
    let c = &plan.complexity;
    let value = json!({
        "schema": COMPLEXITY_SCHEMA,
        "method": plan.method,
        "seed": plan.seed,
        "model_path": plan.model_path,
        "evidence": plan.evidence,
        "output_labels": plan.output_labels,
        "output_label_names": plan.output_label_names,
        "work": c.work,
        "largest_tensor_size": c.largest_tensor_size,
        "largest_tensor": c.largest_tensor,
        "largest_intermediate": c.largest_intermediate,
        "inputs": c.inputs,
        "steps": c.steps,
        "analysis": analysis,
    });
    write_value(path, &value)
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<PathBuf, String> {
    let value = serde_json::to_value(value)
        .map_err(|error| format!("could not serialize {}: {error}", path.display()))?;
    write_value(path, &value)
}

fn write_value(path: &Path, value: &Value) -> Result<PathBuf, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("could not serialize {}: {error}", path.display()))?;
    fs::write(path, format!("{text}\n"))
        .map_err(|error| format!("could not write {}: {error}", path.display()))?;
    Ok(path.to_path_buf())
}

fn build_inputs(
    model: &Model,
    observations: &[(usize, usize)],
    factors: &[crate::uai::Factor],
) -> Result<Vec<InputTensor>, String> {
    let mut inputs = Vec::with_capacity(factors.len());
    for (index, factor) in factors.iter().enumerate() {
        let source = if index < model.factors.len() {
            format!("factor_{index}")
        } else {
            let observation_index = index - model.factors.len();
            let (variable, _) = observations
                .get(observation_index)
                .ok_or_else(|| format!("evidence factor {index} has no matching observation"))?;
            format!("evidence_{}", variable_name(*variable))
        };
        let labels: Vec<usize> = factor.vars.iter().rev().copied().collect();
        inputs.push(InputTensor {
            id: index,
            source,
            uai_scope: factor.vars.clone(),
            label_names: label_names(&labels),
            size: label_product(&labels, &model.dims),
            labels,
        });
    }
    Ok(inputs)
}

struct ActiveNode {
    id: usize,
    labels: Vec<usize>,
}

fn random_steps(
    inputs: &[InputTensor],
    dims: &[usize],
    output: &[usize],
    seed: Option<u64>,
) -> Result<(Vec<Step>, usize), String> {
    let seed = seed.ok_or_else(|| "random ordering requires --seed".to_string())?;
    let mut rng = SplitMix64::new(seed);
    let mut active: Vec<ActiveNode> = inputs
        .iter()
        .map(|input| ActiveNode {
            id: input.id,
            labels: input.labels.clone(),
        })
        .collect();
    if active.is_empty() {
        return Err("no input tensors to contract".to_string());
    }

    let mut steps = Vec::with_capacity(inputs.len().saturating_sub(1));
    let mut next_id = inputs.len();
    while active.len() > 1 {
        let left_index = rng.gen_range(active.len());
        let mut right_index = rng.gen_range(active.len() - 1);
        if right_index >= left_index {
            right_index += 1;
        }

        let left = active.remove(left_index);
        let adjusted_right = if right_index > left_index {
            right_index - 1
        } else {
            right_index
        };
        let right = active.remove(adjusted_right);

        let remaining: Vec<Vec<usize>> = active.iter().map(|node| node.labels.clone()).collect();
        let union = union_labels(&left.labels, &right.labels);
        let retained = retain_labels_for_analysis(&union, &remaining, output);
        let result = next_id;
        next_id += 1;
        steps.push(make_step(
            steps.len(),
            left.id,
            right.id,
            result,
            &left.labels,
            &right.labels,
            &retained,
            dims,
        ));
        active.push(ActiveNode {
            id: result,
            labels: retained,
        });
    }

    Ok((steps, active[0].id))
}

fn greedy_steps(
    inputs: &[InputTensor],
    dims: &[usize],
    output: &[usize],
) -> Result<(Vec<Step>, usize), String> {
    let code = EinCode::new(
        inputs.iter().map(|input| input.labels.clone()).collect(),
        output.to_vec(),
    );
    let sizes: HashMap<usize, usize> = dims.iter().copied().enumerate().collect();
    let nested = optimize_code(&code, &sizes, &GreedyMethod::default())
        .ok_or_else(|| "omeco GreedyMethod failed to produce a contraction tree".to_string())?;
    // omeco supplies the optimized binary tree.  Its nested-einsum output
    // labels are not necessarily minimal (it keeps labels that occur on only
    // one side), so we retain the tree structure and recompute every output
    // label with the assignment's "needed downstream or in the output" rule.
    let mut pairs = Vec::with_capacity(inputs.len().saturating_sub(1));
    let mut next_id = inputs.len();
    let root = collect_pairs(&nested, &mut pairs, &mut next_id)?;
    let steps = steps_from_pairs(inputs, &pairs, dims, output)?;
    Ok((steps, root))
}

fn treesa_steps(
    inputs: &[InputTensor],
    dims: &[usize],
    output: &[usize],
) -> Result<(Vec<Step>, usize), String> {
    let code = EinCode::new(
        inputs.iter().map(|input| input.labels.clone()).collect(),
        output.to_vec(),
    );
    let sizes: HashMap<usize, usize> = dims.iter().copied().enumerate().collect();
    let config = TreeSA {
        score: ScoreFunction::time_optimized(),
        ..TreeSA::default()
    };
    let nested = optimize_treesa(&code, &sizes, &config)
        .ok_or_else(|| "omeco TreeSA failed to produce a contraction tree".to_string())?;
    let mut pairs = Vec::with_capacity(inputs.len().saturating_sub(1));
    let mut next_id = inputs.len();
    let root = collect_pairs(&nested, &mut pairs, &mut next_id)?;
    let steps = steps_from_pairs(inputs, &pairs, dims, output)?;
    Ok((steps, root))
}

struct RawPair {
    left: usize,
    right: usize,
    result: usize,
}

fn collect_pairs(
    node: &NestedEinsum<usize>,
    pairs: &mut Vec<RawPair>,
    next_id: &mut usize,
) -> Result<usize, String> {
    match node {
        NestedEinsum::Leaf { tensor_index } => Ok(*tensor_index),
        NestedEinsum::Node { args, .. } => {
            if args.len() != 2 {
                return Err(format!(
                    "omeco returned a non-binary node with {} children",
                    args.len()
                ));
            }
            let left = collect_pairs(&args[0], pairs, next_id)?;
            let right = collect_pairs(&args[1], pairs, next_id)?;
            let result = *next_id;
            *next_id += 1;
            pairs.push(RawPair {
                left,
                right,
                result,
            });
            Ok(result)
        }
    }
}

fn steps_from_pairs(
    inputs: &[InputTensor],
    pairs: &[RawPair],
    dims: &[usize],
    output: &[usize],
) -> Result<Vec<Step>, String> {
    let mut labels_by_node: HashMap<usize, Vec<usize>> = inputs
        .iter()
        .map(|input| (input.id, input.labels.clone()))
        .collect();
    let mut active: Vec<usize> = inputs.iter().map(|input| input.id).collect();
    let mut steps = Vec::with_capacity(pairs.len());

    for pair in pairs {
        let left_labels = labels_by_node
            .get(&pair.left)
            .ok_or_else(|| format!("tree references unknown left node {}", pair.left))?
            .clone();
        let right_labels = labels_by_node
            .get(&pair.right)
            .ok_or_else(|| format!("tree references unknown right node {}", pair.right))?
            .clone();
        if !active.contains(&pair.left) || !active.contains(&pair.right) {
            return Err("tree references a node that is not active".to_string());
        }
        let remaining: Vec<Vec<usize>> = active
            .iter()
            .filter(|id| **id != pair.left && **id != pair.right)
            .filter_map(|id| labels_by_node.get(id).cloned())
            .collect();
        let union = union_labels(&left_labels, &right_labels);
        let retained = retain_labels_for_analysis(&union, &remaining, output);
        steps.push(make_step(
            steps.len(),
            pair.left,
            pair.right,
            pair.result,
            &left_labels,
            &right_labels,
            &retained,
            dims,
        ));
        labels_by_node.insert(pair.result, retained);
        active.retain(|id| *id != pair.left && *id != pair.right);
        active.push(pair.result);
    }

    Ok(steps)
}

#[allow(clippy::too_many_arguments)]
fn make_step(
    step: usize,
    left: usize,
    right: usize,
    result: usize,
    left_labels: &[usize],
    right_labels: &[usize],
    retained: &[usize],
    dims: &[usize],
) -> Step {
    let union = union_labels(left_labels, right_labels);
    let contracted = union
        .iter()
        .copied()
        .filter(|label| !retained.contains(label))
        .collect();
    let union_size = label_product(&union, dims);
    Step {
        step,
        left,
        right,
        result,
        left_labels: left_labels.to_vec(),
        right_labels: right_labels.to_vec(),
        union_size,
        union_labels: union,
        retained_labels: retained.to_vec(),
        contracted_labels: contracted,
        cost: union_size,
        output_size: label_product(retained, dims),
    }
}

#[allow(clippy::too_many_arguments)]
fn recount(
    inputs: &[InputTensor],
    steps: &[Step],
    root: usize,
    output: &[usize],
    dims: &[usize],
) -> Result<Complexity, String> {
    let mut labels_by_node: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut input_summaries = Vec::with_capacity(inputs.len());
    let mut largest_tensor = LargestTensor::default();
    let mut active = Vec::with_capacity(inputs.len());

    for input in inputs {
        labels_by_node.insert(input.id, input.labels.clone());
        active.push(input.id);
        let summary = TensorSummary {
            id: input.id,
            labels: input.labels.clone(),
            label_names: input.label_names.clone(),
            size: input.size,
        };
        if input.size > largest_tensor.size {
            largest_tensor = LargestTensor {
                kind: "input".to_string(),
                id: input.id,
                step: None,
                labels: input.labels.clone(),
                label_names: input.label_names.clone(),
                size: input.size,
            };
        }
        input_summaries.push(summary);
    }

    let mut summaries = Vec::with_capacity(steps.len());
    let mut work = 0u64;
    let mut largest_intermediate = LargestTensor::default();

    for (step_index, step) in steps.iter().enumerate() {
        let left_labels = labels_by_node
            .get(&step.left)
            .ok_or_else(|| {
                format!(
                    "step {step_index} references unknown left node {}",
                    step.left
                )
            })?
            .clone();
        let right_labels = labels_by_node
            .get(&step.right)
            .ok_or_else(|| {
                format!(
                    "step {step_index} references unknown right node {}",
                    step.right
                )
            })?
            .clone();

        if !same_set(&left_labels, &step.left_labels) {
            return Err(format!(
                "step {step_index} left labels {:?} do not match tree labels {:?}",
                step.left_labels, left_labels
            ));
        }
        if !same_set(&right_labels, &step.right_labels) {
            return Err(format!(
                "step {step_index} right labels {:?} do not match tree labels {:?}",
                step.right_labels, right_labels
            ));
        }
        if !active.contains(&step.left) || !active.contains(&step.right) {
            return Err(format!(
                "step {step_index} references a node that is not active"
            ));
        }

        let remaining: Vec<Vec<usize>> = active
            .iter()
            .filter(|id| **id != step.left && **id != step.right)
            .filter_map(|id| labels_by_node.get(id).cloned())
            .collect();
        let union = union_labels(&left_labels, &right_labels);
        let retained = retain_labels_for_analysis(&union, &remaining, output);
        if !same_set(&retained, &step.retained_labels) {
            return Err(format!(
                "step {step_index} retained labels {:?} do not match saved labels {:?}",
                retained, step.retained_labels
            ));
        }

        let contracted = union
            .iter()
            .copied()
            .filter(|label| !retained.contains(label))
            .collect::<Vec<_>>();
        let cost = label_product(&union, dims);
        let output_size = label_product(&retained, dims);
        work += cost;

        let summary = StepSummary {
            step: step_index,
            left: step.left,
            right: step.right,
            result: step.result,
            union_label_names: label_names(&union),
            union_labels: union,
            retained_label_names: label_names(&retained),
            retained_labels: retained.clone(),
            contracted_label_names: label_names(&contracted),
            contracted_labels: contracted,
            cost,
            union_size: cost,
            output_size,
        };
        if output_size > largest_intermediate.size {
            largest_intermediate = LargestTensor {
                kind: "intermediate".to_string(),
                id: step.result,
                step: Some(step_index),
                labels: retained.clone(),
                label_names: label_names(&retained),
                size: output_size,
            };
        }
        if output_size > largest_tensor.size {
            largest_tensor = LargestTensor {
                kind: "intermediate".to_string(),
                id: step.result,
                step: Some(step_index),
                labels: retained.clone(),
                label_names: label_names(&retained),
                size: output_size,
            };
        }

        summaries.push(summary);
        labels_by_node.insert(step.result, retained);
        active.retain(|id| *id != step.left && *id != step.right);
        active.push(step.result);
    }

    if active.len() != 1 || active[0] != root {
        return Err(format!(
            "plan ended with active nodes {active:?}, expected root {root}"
        ));
    }
    let final_labels = labels_by_node
        .get(&root)
        .ok_or_else(|| format!("root node {root} has no labels"))?;
    if !same_set(final_labels, output) {
        return Err(format!(
            "root labels {:?} do not match output labels {output:?}",
            final_labels
        ));
    }

    Ok(Complexity {
        work,
        largest_tensor_size: largest_tensor.size,
        largest_tensor,
        largest_intermediate,
        inputs: input_summaries,
        steps: summaries,
    })
}

/// Retention rule: keep a label from the union only when it is needed by a
/// remaining tensor or by the final output. The returned labels are sorted by
/// variable ID so analysis is canonical and independent of input order.
#[must_use]
pub fn retain_labels_for_analysis(
    union: &[usize],
    remaining: &[Vec<usize>],
    output: &[usize],
) -> Vec<usize> {
    let mut needed: HashSet<usize> = output.iter().copied().collect();
    for labels in remaining {
        needed.extend(labels.iter().copied());
    }
    let mut retained: Vec<usize> = union
        .iter()
        .copied()
        .filter(|label| needed.contains(label))
        .collect();
    retained.sort_unstable();
    retained.dedup();
    retained
}

fn union_labels(left: &[usize], right: &[usize]) -> Vec<usize> {
    let mut union = Vec::with_capacity(left.len() + right.len());
    for &label in left.iter().chain(right.iter()) {
        if !union.contains(&label) {
            union.push(label);
        }
    }
    union
}

fn label_product(labels: &[usize], dims: &[usize]) -> u64 {
    labels
        .iter()
        .map(|&label| u64::try_from(dims[label]).unwrap_or(1))
        .product()
}

fn label_names(labels: &[usize]) -> Vec<String> {
    labels.iter().map(|&label| variable_name(label)).collect()
}

fn same_set(left: &[usize], right: &[usize]) -> bool {
    let left: HashSet<_> = left.iter().copied().collect();
    let right: HashSet<_> = right.iter().copied().collect();
    left == right
}

fn relative_error(value: f64, reference: f64) -> f64 {
    let absolute = (value - reference).abs();
    if reference == 0.0 {
        absolute
    } else {
        absolute / reference.abs()
    }
}

/// Small deterministic PRNG used for seeded random pairwise orderings.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() % u64::try_from(upper).unwrap_or(1)) as usize
    }
}
