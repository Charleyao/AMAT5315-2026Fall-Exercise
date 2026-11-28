//! Independent exhaustive enumeration used as the oracle for contraction.
//!
//! This module does not call tenferro and does not share code with the tensor
//! network path.  It evaluates the original UAI factors directly over every
//! assignment.

use crate::network::ContractionResult;
use crate::uai::{Factor, Model};

/// Exact enumeration result.
#[derive(Debug, Clone)]
pub struct EnumerationResult {
    pub evidence_mass: f64,
    /// `marginals[v][state]`, normalized by the evidence mass.
    pub marginals: Vec<Vec<f64>>,
    /// `joint_t_l[t][l]`, normalized by the evidence mass.
    pub joint_t_l: Vec<Vec<f64>>,
}

/// Enumerate all complete assignments and accumulate the unnormalized mass.
///
/// # Errors
/// Returns an error for invalid evidence or zero evidence mass.
pub fn enumerate(model: &Model, evidence: &[(usize, usize)]) -> Result<EnumerationResult, String> {
    let mut observed = vec![None; model.num_vars()];
    for &(variable, state) in evidence {
        model.check_variable(variable)?;
        if state >= model.dims[variable] {
            return Err(format!(
                "observation {variable}={state} is invalid for cardinality {}",
                model.dims[variable]
            ));
        }
        if observed[variable].replace(state).is_some() {
            return Err(format!("variable {variable} is observed more than once"));
        }
    }

    let mut mass = 0.0f64;
    let mut marginals: Vec<Vec<f64>> = model.dims.iter().map(|&dim| vec![0.0; dim]).collect();
    // The Part 2 T,L joint is only defined when variables 1 and 3 exist.
    let has_t_l_joint = model.num_vars() > 3;
    let mut joint_t_l = if has_t_l_joint {
        vec![vec![0.0; model.dims[3]]; model.dims[1]]
    } else {
        Vec::new()
    };
    let mut assignment = vec![0usize; model.num_vars()];

    for code in 0..model.num_assignments() {
        let mut remainder = code;
        for (variable, slot) in assignment.iter_mut().enumerate() {
            *slot = remainder % model.dims[variable];
            remainder /= model.dims[variable];
        }

        if observed
            .iter()
            .enumerate()
            .any(|(variable, state)| state.is_some_and(|state| assignment[variable] != state))
        {
            continue;
        }

        let weight = model
            .factors
            .iter()
            .map(|factor| factor.value(&model.dims, &assignment))
            .product::<f64>();
        mass += weight;
        for (variable, slot) in assignment.iter().enumerate() {
            marginals[variable][*slot] += weight;
        }
        if has_t_l_joint {
            joint_t_l[assignment[1]][assignment[3]] += weight;
        }
    }

    if !(mass.is_finite() && mass > 0.0) {
        return Err(format!(
            "enumeration produced a non-positive evidence mass: {mass}"
        ));
    }

    for row in &mut marginals {
        for value in row.iter_mut() {
            *value /= mass;
        }
    }
    for row in &mut joint_t_l {
        for value in row.iter_mut() {
            *value /= mass;
        }
    }

    Ok(EnumerationResult {
        evidence_mass: mass,
        marginals,
        joint_t_l,
    })
}

/// Differences between independent enumeration and tensor contraction.
#[derive(Debug, Clone)]
pub struct Comparison {
    pub max_abs_marginal_error: f64,
    pub max_abs_joint_error: f64,
    pub absolute_evidence_mass_error: f64,
    pub relative_evidence_mass_error: f64,
}

/// Compare the two complete results.
#[must_use]
pub fn compare(enumeration: &EnumerationResult, contraction: &ContractionResult) -> Comparison {
    let mut max_marginal = 0.0f64;
    for (enumerated, contracted) in enumeration.marginals.iter().zip(&contraction.marginals) {
        for (a, b) in enumerated.iter().zip(contracted) {
            max_marginal = max_marginal.max((a - b).abs());
        }
    }

    let mut max_joint = 0.0f64;
    for (a_row, b_row) in enumeration.joint_t_l.iter().zip(&contraction.joint_t_l) {
        for (a, b) in a_row.iter().zip(b_row) {
            max_joint = max_joint.max((a - b).abs());
        }
    }

    let absolute_mass = (enumeration.evidence_mass - contraction.evidence_mass).abs();
    let relative_mass = if enumeration.evidence_mass == 0.0 {
        absolute_mass
    } else {
        absolute_mass / enumeration.evidence_mass.abs()
    };

    Comparison {
        max_abs_marginal_error: max_marginal,
        max_abs_joint_error: max_joint,
        absolute_evidence_mass_error: absolute_mass,
        relative_evidence_mass_error: relative_mass,
    }
}

/// Maximum absolute error in `sum_state P(variable=state)` and in the T,L joint.
#[must_use]
pub fn normalization_errors(marginals: &[Vec<f64>], joint_t_l: &[Vec<f64>]) -> (f64, f64) {
    let marginal_error = marginals
        .iter()
        .map(|row| (row.iter().sum::<f64>() - 1.0).abs())
        .fold(0.0f64, f64::max);
    let joint_error = if joint_t_l.is_empty() {
        0.0
    } else {
        (joint_t_l.iter().flatten().sum::<f64>() - 1.0).abs()
    };
    (marginal_error, joint_error)
}

/// `joint(t,l) - P(t) P(l)`; a nonzero entry is labelled dependence.
#[must_use]
pub fn dependence(joint_t_l: &[Vec<f64>], marginals: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let t = &marginals[1];
    let l = &marginals[3];
    joint_t_l
        .iter()
        .enumerate()
        .map(|(ti, row)| {
            row.iter()
                .enumerate()
                .map(|(li, joint)| joint - t[ti] * l[li])
                .collect()
        })
        .collect()
}

/// Evaluate a factor over a complete assignment (public for tests).
#[must_use]
pub fn factor_value(factor: &Factor, dims: &[usize], assignment: &[usize]) -> f64 {
    factor.value(dims, assignment)
}
