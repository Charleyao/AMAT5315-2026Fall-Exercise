//! Convert UAI factors to tenferro tensors and contract them with einsum.

use tenferro_cpu::CpuEngine;
use tenferro_einsum::EinsumOps;
use tenferro_tensor::Tensor;

use crate::uai::{Factor, Model};

/// Variables used for the reported marginals, in the assignment's order.
pub const REPORTED_VARIABLES: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Result of contracting the evidence network.
#[derive(Debug, Clone)]
pub struct ContractionResult {
    pub evidence_mass: f64,
    /// `marginals[v][state]`, normalized by the evidence mass.
    pub marginals: Vec<Vec<f64>>,
    /// `joint_t_l[t][l]`, normalized by the evidence mass.
    pub joint_t_l: Vec<Vec<f64>>,
}

/// Return the original factors plus one delta factor per observation.
///
/// Evidence is applied as a factor rather than by mutating the original
/// potentials, so the parsed model values are never changed.
///
/// # Errors
/// Rejects out-of-range variables, duplicate observations and bad states.
pub fn factors_with_evidence(
    model: &Model,
    evidence: &[(usize, usize)],
) -> Result<Vec<Factor>, String> {
    let mut factors = model.factors.clone();
    let mut seen = vec![false; model.num_vars()];
    for &(variable, state) in evidence {
        model.check_variable(variable)?;
        if state >= model.dims[variable] {
            return Err(format!(
                "observation {variable}={state} is invalid for cardinality {}",
                model.dims[variable]
            ));
        }
        if seen[variable] {
            return Err(format!("variable {variable} is observed more than once"));
        }
        seen[variable] = true;

        let mut values = vec![0.0; model.dims[variable]];
        values[state] = 1.0;
        factors.push(Factor {
            vars: vec![variable],
            values,
        });
    }
    Ok(factors)
}

/// Build and contract the tensor network with `output_vars` left open.
///
/// # Errors
/// Returns an error for an invalid output variable or a tenferro failure.
pub fn contract(
    model: &Model,
    factors: &[Factor],
    output_vars: &[usize],
    engine: &mut CpuEngine,
) -> Result<Tensor, String> {
    let mut seen = vec![false; model.num_vars()];
    for &variable in output_vars {
        model.check_variable(variable)?;
        if seen[variable] {
            return Err(format!("output variable {variable} appears twice"));
        }
        seen[variable] = true;
    }

    let tensors = factors
        .iter()
        .map(|factor| factor.to_tensor(&model.dims))
        .collect::<Result<Vec<_>, _>>()?;

    let mut input_labels = Vec::with_capacity(factors.len());
    for factor in factors {
        input_labels.push(factor.tensor_labels().into_iter().collect::<String>());
    }
    let output_labels: String = output_vars
        .iter()
        .map(|&variable| label(variable))
        .collect();
    let equation = format!("{}->{output_labels}", input_labels.join(","));

    let refs: Vec<&Tensor> = tensors.iter().collect();
    refs.as_slice()
        .einsum(&equation, engine)
        .map_err(|error| format!("einsum {equation} failed: {error}"))
}

/// Contract evidence mass, all node marginals and the T,L joint.
///
/// # Errors
/// Propagates parser/contraction errors.
pub fn infer(model: &Model, evidence: &[(usize, usize)]) -> Result<ContractionResult, String> {
    let factors = factors_with_evidence(model, evidence)?;
    let mut engine = CpuEngine::serial();

    let mass_tensor = contract(model, &factors, &[], &mut engine)?;
    let mass_data = mass_tensor
        .as_slice::<f64>()
        .map_err(|error| format!("evidence tensor was not f64: {error}"))?;
    if mass_data.len() != 1 {
        return Err(format!(
            "expected a scalar evidence tensor, got shape {:?}",
            mass_tensor.shape()
        ));
    }
    let evidence_mass = mass_data[0];
    if !(evidence_mass.is_finite() && evidence_mass > 0.0) {
        return Err(format!(
            "evidence mass is not positive and finite: {evidence_mass}"
        ));
    }

    let mut marginals = Vec::with_capacity(REPORTED_VARIABLES.len());
    for &variable in &REPORTED_VARIABLES {
        let tensor = contract(model, &factors, &[variable], &mut engine)?;
        let shape = tensor.shape().to_vec();
        if shape != vec![model.dims[variable]] {
            return Err(format!(
                "marginal tensor for variable {variable} has shape {shape:?}"
            ));
        }
        let data = tensor
            .as_slice::<f64>()
            .map_err(|error| format!("marginal for variable {variable} was not f64: {error}"))?;
        marginals.push(data.iter().map(|value| value / evidence_mass).collect());
    }

    let joint_tensor = contract(model, &factors, &[1, 3], &mut engine)?;
    let joint_shape = joint_tensor.shape().to_vec();
    if joint_shape != vec![model.dims[1], model.dims[3]] {
        return Err(format!(
            "T,L joint tensor has shape {joint_shape:?}, expected [{}, {}]",
            model.dims[1], model.dims[3]
        ));
    }
    let joint_data = joint_tensor
        .as_slice::<f64>()
        .map_err(|error| format!("T,L joint tensor was not f64: {error}"))?;
    let mut joint_t_l = vec![vec![0.0; model.dims[3]]; model.dims[1]];
    for (t, row) in joint_t_l.iter_mut().enumerate() {
        for (l, cell) in row.iter_mut().enumerate() {
            // Result axes follow the output label order [T, L], and the
            // buffer is column-major: T changes fastest.
            *cell = joint_data[t + model.dims[1] * l] / evidence_mass;
        }
    }

    Ok(ContractionResult {
        evidence_mass,
        marginals,
        joint_t_l,
    })
}

fn label(variable: usize) -> char {
    (b'a' + u8::try_from(variable).unwrap_or(0)) as char
}
