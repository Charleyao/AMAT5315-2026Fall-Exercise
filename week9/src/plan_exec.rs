//! Numerical execution of saved contraction plans with tenferro CPU einsum.

use std::collections::HashMap;

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::network::factors_with_evidence;
use crate::plan::Plan;
use crate::uai::Model;

/// Execute a saved scalar-query plan on a serial CPU tenferro engine.
///
/// The plan must have been built for the same model and evidence.  Every step
/// is a real pairwise tenferro einsum contraction; the returned value is the
/// scalar root tensor.
///
/// # Errors
/// Returns an error for mismatched inputs, malformed trees, or tenferro
/// failures.
pub fn execute_plan(
    model: &Model,
    evidence: &[(usize, usize)],
    plan: &Plan,
) -> Result<f64, String> {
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
                "plan input {} has labels {:?}, model factor has labels {:?}",
                input.id, input.labels, labels
            ));
        }
        tensors.insert(input.id, factor.to_tensor(&model.dims)?);
        labels_by_node.insert(input.id, labels);
    }

    let mut engine = CpuEngine::serial();
    for step in &plan.steps {
        let left_labels = labels_by_node
            .get(&step.left)
            .ok_or_else(|| format!("step {} references unknown left node", step.step))?
            .clone();
        let right_labels = labels_by_node
            .get(&step.right)
            .ok_or_else(|| format!("step {} references unknown right node", step.step))?
            .clone();
        if left_labels != step.left_labels {
            return Err(format!(
                "step {} left labels {:?} do not match node labels {:?}",
                step.step, step.left_labels, left_labels
            ));
        }
        if right_labels != step.right_labels {
            return Err(format!(
                "step {} right labels {:?} do not match node labels {:?}",
                step.step, step.right_labels, right_labels
            ));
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
        let expected_shape: Vec<usize> = step
            .retained_labels
            .iter()
            .map(|&label| model.dims[label])
            .collect();
        if output.shape() != expected_shape.as_slice() {
            return Err(format!(
                "step {} output shape {:?}, expected {expected_shape:?}",
                step.step,
                output.shape()
            ));
        }
        tensors.insert(step.result, output);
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
    let root_labels = labels_by_node
        .get(&plan.root)
        .ok_or_else(|| format!("plan root {} has no labels", plan.root))?;
    if !root_labels.is_empty() {
        return Err(format!("scalar plan root retains labels {root_labels:?}"));
    }
    let data = root
        .as_slice::<f64>()
        .map_err(|error| format!("root tensor was not f64: {error}"))?;
    if data.len() != 1 {
        return Err(format!(
            "root tensor has {} entries, expected scalar",
            data.len()
        ));
    }
    Ok(data[0])
}

fn labels_to_string(labels: &[usize]) -> String {
    labels
        .iter()
        .map(|&label| (b'a' + u8::try_from(label).unwrap_or(0)) as char)
        .collect()
}
