//! Sum-product loopy belief propagation on the UAI factor graph.
//!
//! Messages are updated synchronously.  Every undamped proposal is normalized,
//! then damping is applied as
//! `m_new = (1 - damping) * m_old + damping * F(m_old)`.
//!
//! The residual and the recorded beliefs are both evaluated at the *same*
//! message state.  The residual is `max |F(m) - m|`, never the damped step.

// The message loops index several parallel message/state arrays by position;
// range loops keep that correspondence explicit.
#![allow(clippy::needless_range_loop)]

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::enumeration;
use crate::uai::{Factor, Model, factors_with_evidence};

/// BP settings passed from the CLI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BpSettings {
    pub damping: f64,
    pub tolerance: f64,
    pub max_sweeps: usize,
}

/// Message state of the factor graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BpMessages {
    /// `[variable][factor][state]`; empty when the edge does not exist.
    pub variable_to_factor: Vec<Vec<Vec<f64>>>,
    /// `[factor][position][state]`.
    pub factor_to_variable: Vec<Vec<Vec<f64>>>,
}

/// One recorded BP sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepRecord {
    pub sweep: usize,
    pub residual: f64,
    pub max_abs_marginal_error: Option<f64>,
    pub cumulative_update_work: u64,
    pub beliefs: Vec<Vec<f64>>,
}

/// Exact reference computed by independent enumeration for verification only.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactReference {
    pub evidence_mass: f64,
    pub marginals: Vec<Vec<f64>>,
}

/// Result of a BP run.
#[derive(Debug, Clone)]
pub struct BpResult {
    pub settings: BpSettings,
    pub marginals: Vec<Vec<f64>>,
    pub history: Vec<SweepRecord>,
    pub final_residual: f64,
    pub converged: bool,
    pub convergence_status: String,
    pub accuracy_status: String,
    pub message_updates: usize,
    pub cumulative_update_work: u64,
    pub runtime_seconds: f64,
    pub final_messages: BpMessages,
    pub exact_reference: Option<ExactReference>,
    pub max_abs_marginal_error: Option<f64>,
    pub per_node_max_abs_error: Vec<f64>,
}

/// Run synchronous sum-product loopy BP.
///
/// # Errors
/// Returns an error for invalid settings, malformed factors, zero message
/// normalization sums, or a non-positive exact reference mass.
pub fn run_bp(
    model: &Model,
    evidence: &[(usize, usize)],
    settings: BpSettings,
) -> Result<BpResult, String> {
    let exact = enumeration::enumerate(model, evidence)?;
    let exact_reference = ExactReference {
        evidence_mass: exact.evidence_mass,
        marginals: exact.marginals,
    };
    run_bp_with_optional_reference(model, evidence, settings, Some(exact_reference))
}

/// Run BP without exhaustive enumeration.  Use this for large benchmarks
/// where enumeration is impossible; accuracy can be checked later against a
/// separately computed exact reference.
///
/// # Errors
/// Same as [`run_bp`], except no exact-reference enumeration is attempted.
pub fn run_bp_without_reference(
    model: &Model,
    evidence: &[(usize, usize)],
    settings: BpSettings,
) -> Result<BpResult, String> {
    run_bp_with_optional_reference(model, evidence, settings, None)
}

fn run_bp_with_optional_reference(
    model: &Model,
    evidence: &[(usize, usize)],
    settings: BpSettings,
    exact_reference: Option<ExactReference>,
) -> Result<BpResult, String> {
    if !settings.damping.is_finite() || !(0.0..=1.0).contains(&settings.damping) {
        return Err(format!(
            "damping must be a finite fraction in [0, 1], got {}",
            settings.damping
        ));
    }
    if !settings.tolerance.is_finite() || settings.tolerance <= 0.0 {
        return Err(format!(
            "tolerance must be finite and positive, got {}",
            settings.tolerance
        ));
    }
    if settings.max_sweeps == 0 {
        return Err("max_sweeps must be at least 1".to_string());
    }

    let factors = factors_with_evidence(model, evidence)?;
    let factor_graph = FactorGraph::new(model, &factors)?;

    let mut messages = factor_graph.uniform_messages();
    let mut history = Vec::new();
    let mut cumulative_update_work = 0u64;
    let mut converged = false;
    let mut sweep = 0usize;

    let start = Instant::now();
    loop {
        let (proposals, proposal_work) = factor_graph.proposals(&messages)?;
        let residual = messages.max_abs_difference(&proposals);
        let (beliefs, belief_work) = factor_graph.beliefs(&messages)?;
        cumulative_update_work += proposal_work + belief_work;
        let max_abs_marginal_error = exact_reference
            .as_ref()
            .map(|reference| max_abs_error(&beliefs, &reference.marginals));

        history.push(SweepRecord {
            sweep,
            residual,
            max_abs_marginal_error,
            cumulative_update_work,
            beliefs: beliefs.clone(),
        });
        if residual <= settings.tolerance {
            converged = true;
            break;
        }
        if sweep >= settings.max_sweeps {
            break;
        }
        messages = messages.damped(&proposals, settings.damping);
        sweep += 1;
    }
    let runtime_seconds = start.elapsed().as_secs_f64();
    let last_record = history
        .last()
        .ok_or_else(|| "BP produced no sweep records".to_string())?;
    let final_residual = last_record.residual;
    let final_beliefs = last_record.beliefs.clone();

    let final_sweep = last_record.sweep;
    let message_updates = final_sweep;
    let per_node_max_abs_error: Vec<f64> = exact_reference
        .as_ref()
        .map(|reference| {
            final_beliefs
                .iter()
                .zip(&reference.marginals)
                .map(|(bp, exact)| max_abs_error_slice(bp, exact))
                .collect()
        })
        .unwrap_or_default();
    let max_abs_marginal_error = exact_reference.as_ref().map(|_| {
        per_node_max_abs_error
            .iter()
            .copied()
            .fold(0.0f64, f64::max)
    });
    let convergence_status = if converged {
        "converged"
    } else {
        "max_sweeps_reached"
    };
    let accuracy_status = match max_abs_marginal_error {
        Some(error) => match (converged, error <= settings.tolerance) {
            (true, true) => "converged_and_accurate",
            (true, false) => "converged_but_inaccurate",
            (false, true) => "not_converged_but_accurate",
            (false, false) => "not_converged_and_inaccurate",
        },
        None => "reference_not_available",
    };

    Ok(BpResult {
        settings,
        marginals: final_beliefs,
        history,
        final_residual,
        converged,
        convergence_status: convergence_status.to_string(),
        accuracy_status: accuracy_status.to_string(),
        message_updates,
        cumulative_update_work,
        runtime_seconds,
        final_messages: messages,
        exact_reference,
        max_abs_marginal_error,
        per_node_max_abs_error,
    })
}

/// Normalize a message proposal in place.
///
/// # Errors
/// Returns an error for a non-finite or non-positive sum, explicitly catching
/// zero-normalization messages instead of dividing by zero.
pub fn normalize_message(values: &mut [f64], context: &str) -> Result<(), String> {
    let sum: f64 = values.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(format!(
            "zero/non-finite message normalization sum ({sum}) for {context}"
        ));
    }
    for value in values {
        *value /= sum;
    }
    Ok(())
}

struct FactorGraph<'a> {
    model: &'a Model,
    factors: &'a [Factor],
    var_factors: Vec<Vec<usize>>,
}

impl<'a> FactorGraph<'a> {
    fn new(model: &'a Model, factors: &'a [Factor]) -> Result<Self, String> {
        let mut var_factors = vec![Vec::new(); model.num_vars()];
        for (factor_index, factor) in factors.iter().enumerate() {
            for &variable in &factor.vars {
                if variable >= model.num_vars() {
                    return Err(format!(
                        "factor {factor_index} references out-of-range variable {variable}"
                    ));
                }
                var_factors[variable].push(factor_index);
            }
        }
        Ok(Self {
            model,
            factors,
            var_factors,
        })
    }

    fn uniform_messages(&self) -> BpMessages {
        let num_vars = self.model.num_vars();
        let num_factors = self.factors.len();
        let mut variable_to_factor = vec![vec![Vec::new(); num_factors]; num_vars];
        for variable in 0..num_vars {
            let dim = self.model.dims[variable];
            for &factor in &self.var_factors[variable] {
                variable_to_factor[variable][factor] = vec![1.0 / dim as f64; dim];
            }
        }
        let factor_to_variable = self
            .factors
            .iter()
            .map(|factor| {
                factor
                    .vars
                    .iter()
                    .map(|&variable| {
                        let dim = self.model.dims[variable];
                        vec![1.0 / dim as f64; dim]
                    })
                    .collect()
            })
            .collect();
        BpMessages {
            variable_to_factor,
            factor_to_variable,
        }
    }

    fn proposals(&self, messages: &BpMessages) -> Result<(BpMessages, u64), String> {
        let num_vars = self.model.num_vars();
        let num_factors = self.factors.len();
        let mut work = 0u64;
        let mut variable_to_factor = vec![vec![Vec::new(); num_factors]; num_vars];

        // Variable -> factor: exclude the recipient factor's message.
        for variable in 0..num_vars {
            let dim = self.model.dims[variable];
            for &factor in &self.var_factors[variable] {
                let mut proposal = vec![1.0; dim];
                for &other in &self.var_factors[variable] {
                    if other == factor {
                        continue;
                    }
                    let position = self.factor_position(other, variable)?;
                    for state in 0..dim {
                        proposal[state] *= messages.factor_to_variable[other][position][state];
                        work += 1;
                    }
                }
                normalize_message(
                    &mut proposal,
                    &format!("variable {variable} -> factor {factor}"),
                )?;
                variable_to_factor[variable][factor] = proposal;
            }
        }

        // Factor -> variable: sum over all other variables in the factor.
        let mut factor_to_variable = Vec::with_capacity(num_factors);
        for (factor_index, factor) in self.factors.iter().enumerate() {
            let arity = factor.vars.len();
            let mut factor_messages = Vec::with_capacity(arity);
            for target_position in 0..arity {
                let target = factor.vars[target_position];
                let mut proposal = vec![0.0; self.model.dims[target]];
                for index in 0..factor.values.len() {
                    let states = decode_factor_index(factor, &self.model.dims, index);
                    let mut product = factor.values[index];
                    for position in 0..arity {
                        if position == target_position {
                            continue;
                        }
                        let variable = factor.vars[position];
                        product *=
                            messages.variable_to_factor[variable][factor_index][states[position]];
                        work += 1;
                    }
                    proposal[states[target_position]] += product;
                }
                normalize_message(
                    &mut proposal,
                    &format!(
                        "factor {factor_index} -> variable {target} (position {target_position})"
                    ),
                )?;
                factor_messages.push(proposal);
            }
            factor_to_variable.push(factor_messages);
        }

        Ok((
            BpMessages {
                variable_to_factor,
                factor_to_variable,
            },
            work,
        ))
    }

    fn beliefs(&self, messages: &BpMessages) -> Result<(Vec<Vec<f64>>, u64), String> {
        let mut work = 0u64;
        let mut beliefs = Vec::with_capacity(self.model.num_vars());
        for variable in 0..self.model.num_vars() {
            let dim = self.model.dims[variable];
            let mut belief = vec![1.0; dim];
            for &factor in &self.var_factors[variable] {
                let position = self.factor_position(factor, variable)?;
                for state in 0..dim {
                    belief[state] *= messages.factor_to_variable[factor][position][state];
                    work += 1;
                }
            }
            normalize_message(&mut belief, &format!("belief of variable {variable}"))?;
            beliefs.push(belief);
        }
        Ok((beliefs, work))
    }

    fn factor_position(&self, factor_index: usize, variable: usize) -> Result<usize, String> {
        self.factors[factor_index]
            .vars
            .iter()
            .position(|&candidate| candidate == variable)
            .ok_or_else(|| {
                format!(
                    "variable {variable} is not in factor {factor_index} scope {:?}",
                    self.factors[factor_index].vars
                )
            })
    }
}

impl BpMessages {
    fn max_abs_difference(&self, other: &Self) -> f64 {
        let mut maximum = 0.0f64;
        for variable in 0..self.variable_to_factor.len() {
            for factor in 0..self.variable_to_factor[variable].len() {
                maximum = maximum.max(max_abs_error_slice(
                    &self.variable_to_factor[variable][factor],
                    &other.variable_to_factor[variable][factor],
                ));
            }
        }
        for factor in 0..self.factor_to_variable.len() {
            for position in 0..self.factor_to_variable[factor].len() {
                maximum = maximum.max(max_abs_error_slice(
                    &self.factor_to_variable[factor][position],
                    &other.factor_to_variable[factor][position],
                ));
            }
        }
        maximum
    }

    fn damped(&self, proposals: &Self, damping: f64) -> Self {
        let blend = |old: &[f64], new: &[f64]| {
            old.iter()
                .zip(new)
                .map(|(old, new)| (1.0 - damping) * old + damping * new)
                .collect()
        };
        let variable_to_factor = self
            .variable_to_factor
            .iter()
            .zip(&proposals.variable_to_factor)
            .map(|(old_var, new_var)| {
                old_var
                    .iter()
                    .zip(new_var)
                    .map(|(old, new)| blend(old, new))
                    .collect()
            })
            .collect();
        let factor_to_variable = self
            .factor_to_variable
            .iter()
            .zip(&proposals.factor_to_variable)
            .map(|(old_factor, new_factor)| {
                old_factor
                    .iter()
                    .zip(new_factor)
                    .map(|(old, new)| blend(old, new))
                    .collect()
            })
            .collect();
        Self {
            variable_to_factor,
            factor_to_variable,
        }
    }
}

fn decode_factor_index(factor: &Factor, dims: &[usize], index: usize) -> Vec<usize> {
    let mut states = vec![0usize; factor.vars.len()];
    let mut remainder = index;
    for position in (0..factor.vars.len()).rev() {
        let dim = dims[factor.vars[position]];
        states[position] = remainder % dim;
        remainder /= dim;
    }
    states
}

fn max_abs_error(left: &[Vec<f64>], right: &[Vec<f64>]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| max_abs_error_slice(left, right))
        .fold(0.0f64, f64::max)
}

fn max_abs_error_slice(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f64, f64::max)
}
