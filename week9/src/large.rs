//! Large-plan execution with per-step rescaling and logarithmic bookkeeping.
//!
//! Every intermediate tensor is divided by its maximum absolute entry and the
//! log10 scale is accumulated.  This prevents f64 underflow/overflow when a
//! long product of unnormalized MARKOV potentials is contracted.

use std::collections::HashMap;
use std::time::Instant;

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::network::factors_with_evidence;
use crate::plan::Plan;
use crate::uai::{Model, einsum_label};

/// Result of executing a large contraction plan with rescaling.
#[derive(Debug, Clone)]
pub struct ScaledExecution {
    pub tensor: Vec<f64>,
    pub shape: Vec<usize>,
    pub log10_scale: f64,
    pub log10_total: f64,
    pub runtime_seconds: f64,
    pub steps: usize,
    pub rescaled_steps: usize,
}

/// Memory estimate for a plan before execution.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct MemoryEstimate {
    pub largest_entries: u64,
    pub bytes_per_entry: u64,
    pub simultaneous_copies: u64,
    pub estimated_bytes: u64,
    pub estimated_mib: f64,
    pub limit_mib: f64,
    pub passes: bool,
}

/// Estimate the working memory of the largest intermediate.
#[must_use]
pub fn estimate_memory(plan: &Plan, limit_mib: f64) -> MemoryEstimate {
    let bytes_per_entry = 8u64;
    let simultaneous_copies = 4u64;
    let largest_entries = plan.complexity.largest_tensor_size;
    let estimated_bytes = largest_entries * bytes_per_entry * simultaneous_copies;
    let estimated_mib = estimated_bytes as f64 / (1024.0 * 1024.0);
    MemoryEstimate {
        largest_entries,
        bytes_per_entry,
        simultaneous_copies,
        estimated_bytes,
        estimated_mib,
        limit_mib,
        passes: estimated_mib <= limit_mib,
    }
}

/// Execute a saved plan, rescaling every intermediate tensor by its maximum
/// absolute entry and accumulating the log10 scale.
///
/// # Errors
/// Returns an error for mismatched inputs, zero/non-finite tensors, memory
/// exhaustion, or tenferro failures.
pub fn execute_plan_scaled(
    model: &Model,
    evidence: &[(usize, usize)],
    plan: &Plan,
    memory_limit_mib: f64,
) -> Result<ScaledExecution, String> {
    let estimate = estimate_memory(plan, memory_limit_mib);
    if !estimate.passes {
        return Err(format!(
            "estimated memory {:.1} MiB exceeds limit {:.1} MiB (largest tensor {} entries)",
            estimate.estimated_mib, memory_limit_mib, estimate.largest_entries
        ));
    }

    let factors = factors_with_evidence(model, evidence)?;
    if factors.len() != plan.inputs.len() {
        return Err(format!(
            "plan has {} inputs but model/evidence produce {} factors",
            plan.inputs.len(),
            factors.len()
        ));
    }

    let mut tensors: HashMap<usize, Tensor> = HashMap::new();
    let mut labels_by_node: HashMap<usize, Vec<usize>> = HashMap::new();
    for (factor, input) in factors.iter().zip(&plan.inputs) {
        let labels: Vec<usize> = factor.vars.iter().rev().copied().collect();
        if labels != input.labels {
            return Err(format!(
                "plan input {} labels {:?} do not match factor labels {:?}",
                input.id, input.labels, labels
            ));
        }
        tensors.insert(input.id, factor.to_tensor(&model.dims)?);
        labels_by_node.insert(input.id, labels);
    }

    let mut engine = CpuEngine::serial();
    let mut log10_scale = 0.0f64;
    let mut rescaled_steps = 0usize;
    let start = Instant::now();

    for step in &plan.steps {
        let left_labels = labels_by_node
            .get(&step.left)
            .ok_or_else(|| format!("step {} missing left labels", step.step))?
            .clone();
        let right_labels = labels_by_node
            .get(&step.right)
            .ok_or_else(|| format!("step {} missing right labels", step.step))?
            .clone();
        if left_labels != step.left_labels || right_labels != step.right_labels {
            return Err(format!("step {} label mismatch", step.step));
        }
        let left = tensors
            .remove(&step.left)
            .ok_or_else(|| format!("step {} missing left tensor", step.step))?;
        let right = tensors
            .remove(&step.right)
            .ok_or_else(|| format!("step {} missing right tensor", step.step))?;
        let equation = format!(
            "{},{}->{}",
            labels_to_string(&left_labels),
            labels_to_string(&right_labels),
            labels_to_string(&step.retained_labels)
        );
        let output = [&left, &right]
            .einsum(&equation, &mut engine)
            .map_err(|error| format!("step {} einsum {equation} failed: {error}", step.step))?;

        let shape = output.shape().to_vec();
        let data = output
            .as_slice::<f64>()
            .map_err(|error| format!("step {} output not f64: {error}", step.step))?;
        let max_abs = data.iter().fold(0.0f64, |max, value| max.max(value.abs()));
        if !max_abs.is_finite() || max_abs == 0.0 {
            return Err(format!(
                "step {} produced zero or non-finite maximum {max_abs}",
                step.step
            ));
        }
        log10_scale += max_abs.log10();
        rescaled_steps += 1;
        let scaled: Vec<f64> = data.iter().map(|value| value / max_abs).collect();
        let scaled_tensor = Tensor::from_vec_col_major(shape, scaled).map_err(|error| {
            format!(
                "step {} could not rebuild scaled tensor: {error}",
                step.step
            )
        })?;
        tensors.insert(step.result, scaled_tensor);
        labels_by_node.insert(step.result, step.retained_labels.clone());
    }

    let root = tensors
        .remove(&plan.root)
        .ok_or_else(|| format!("plan root {} has no tensor", plan.root))?;
    if !tensors.is_empty() {
        return Err(format!(
            "plan finished with {} unconsumed tensors",
            tensors.len()
        ));
    }
    let shape = root.shape().to_vec();
    let tensor = root
        .as_slice::<f64>()
        .map_err(|error| format!("root tensor not f64: {error}"))?
        .to_vec();
    let sum: f64 = tensor.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(format!("root tensor has zero/non-finite sum {sum}"));
    }
    let log10_total = log10_scale + sum.log10();

    Ok(ScaledExecution {
        tensor,
        shape,
        log10_scale,
        log10_total,
        runtime_seconds: start.elapsed().as_secs_f64(),
        steps: plan.steps.len(),
        rescaled_steps,
    })
}

fn labels_to_string(labels: &[usize]) -> String {
    labels.iter().map(|&label| einsum_label(label)).collect()
}
