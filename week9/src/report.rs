//! JSON artifact writer and console report.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::enumeration::{Comparison, EnumerationResult, dependence, normalization_errors};
use crate::network::ContractionResult;
use crate::uai::{Model, VARIABLE_NAMES};
use crate::validation::TensorValidation;

/// Everything needed for one `<out>/run.json`.
#[derive(Debug, Clone)]
pub struct RunReport {
    pub case_label: String,
    pub observations: Vec<(usize, usize)>,
    pub model_path: String,
    pub model: Model,
    pub contraction: ContractionResult,
    pub enumeration: EnumerationResult,
    pub comparison: Comparison,
    pub validation: TensorValidation,
}

impl RunReport {
    /// Build a report from the model, the two independent results and the
    /// global tensor checks.
    #[must_use]
    pub fn new(
        case_label: impl Into<String>,
        observations: Vec<(usize, usize)>,
        model_path: impl Into<String>,
        model: Model,
        contraction: ContractionResult,
        enumeration: EnumerationResult,
        validation: TensorValidation,
    ) -> Self {
        let comparison = crate::enumeration::compare(&enumeration, &contraction);
        Self {
            case_label: case_label.into(),
            observations,
            model_path: model_path.into(),
            model,
            contraction,
            enumeration,
            comparison,
            validation,
        }
    }

    /// Maximum marginal and joint normalization error.
    #[must_use]
    pub fn normalization_errors(&self) -> (f64, f64) {
        normalization_errors(&self.contraction.marginals, &self.contraction.joint_t_l)
    }

    /// T,L dependence matrix `joint - P(T)P(L)`.
    #[must_use]
    pub fn dependence(&self) -> Vec<Vec<f64>> {
        dependence(&self.contraction.joint_t_l, &self.contraction.marginals)
    }

    /// Serialize the artifact described in `infer.design.toml`.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let (marginal_norm_error, joint_norm_error) = self.normalization_errors();
        let dep = self.dependence();
        let dep_max = dep
            .iter()
            .flatten()
            .map(|value| value.abs())
            .fold(0.0f64, f64::max);

        let variable_table: Vec<Value> = self
            .model
            .dims
            .iter()
            .enumerate()
            .map(|(id, cardinality)| {
                json!({
                    "id": id,
                    "name": VARIABLE_NAMES.get(id).copied().unwrap_or("?"),
                    "cardinality": cardinality,
                    "state_meaning": {"0": "yes", "1": "no"},
                })
            })
            .collect();

        let factor_table: Vec<Value> = self
            .model
            .factors
            .iter()
            .enumerate()
            .map(|(index, factor)| {
                json!({
                    "index": index,
                    "vars": factor.vars,
                    "tensor_axes": factor.vars.iter().rev().copied().collect::<Vec<_>>(),
                    "values_uai_row_major": factor.values,
                    "shape_uai": factor.shape(&self.model.dims),
                })
            })
            .collect();

        let mut observations = Map::new();
        for &(variable, state) in &self.observations {
            observations.insert(
                VARIABLE_NAMES
                    .get(variable)
                    .copied()
                    .unwrap_or("?")
                    .to_string(),
                json!(state),
            );
        }
        let observation_list: Vec<Value> = self
            .observations
            .iter()
            .map(|&(variable, state)| {
                json!({
                    "variable": VARIABLE_NAMES.get(variable).copied().unwrap_or("?"),
                    "id": variable,
                    "state": state,
                })
            })
            .collect();

        let mut marginals = Map::new();
        for (variable, values) in self.contraction.marginals.iter().enumerate() {
            marginals.insert(
                VARIABLE_NAMES
                    .get(variable)
                    .copied()
                    .unwrap_or("?")
                    .to_string(),
                json!(values),
            );
        }

        let marginal_order: Vec<&str> = (0..self.contraction.marginals.len())
            .map(|variable| VARIABLE_NAMES.get(variable).copied().unwrap_or("?"))
            .collect();

        let enum_passed = self.comparison.max_abs_marginal_error <= 1e-10
            && self.comparison.relative_evidence_mass_error <= 1e-10;

        json!({
            "case": self.case_label,
            "model": {
                "path": self.model_path,
                "format": "MARKOV",
                "num_variables": self.model.num_vars(),
                "num_assignments": self.model.num_assignments(),
                "variable_order": VARIABLE_NAMES,
                "variables": variable_table,
                "factor_count": self.model.factors.len(),
                "factors": factor_table,
            },
            "observations": observations,
            "observation_list": observation_list,
            "evidence_mass": self.contraction.evidence_mass,
            "evidence_mass_enumeration": self.enumeration.evidence_mass,
            "marginals": marginals,
            "marginal_order": marginal_order,
            "joint_T_L": self.contraction.joint_t_l,
            "joint_T_L_order": ["T", "L"],
            "joint_T_L_enumeration": self.enumeration.joint_t_l,
            "dependence_T_L": dep,
            "dependence_label": "joint_T_L - P(T)*P(L)",
            "dependence_T_L_max_abs": dep_max,
            "verification": {
                "enumeration_vs_contraction": {
                    "max_abs_marginal_error": self.comparison.max_abs_marginal_error,
                    "max_abs_joint_error": self.comparison.max_abs_joint_error,
                    "absolute_evidence_mass_error": self.comparison.absolute_evidence_mass_error,
                    "relative_evidence_mass_error": self.comparison.relative_evidence_mass_error,
                    "threshold": 1e-10,
                    "passed": enum_passed,
                },
                "normalization": {
                    "max_marginal_normalization_error": marginal_norm_error,
                    "max_joint_normalization_error": joint_norm_error,
                    "threshold": 1e-12,
                    "all_marginals_normalized": marginal_norm_error <= 1e-12,
                    "joint_normalized": joint_norm_error <= 1e-12,
                    "passed": marginal_norm_error <= 1e-12 && joint_norm_error <= 1e-12,
                },
                "tensor_checks": tensor_validation_json(&self.validation),
            },
            "tensor_network": {
                "backend": "tenferro-cpu + tenferro-einsum 0.12.0 (serial CPU, f64, no GPU, no autodiff)",
                "reported_query_joint": ["T", "L"],
                "ad_tuberculosis_query_output": ["T"],
            },
        })
    }

    /// Write `<out>/run.json` and return its path.
    ///
    /// # Errors
    /// Returns an error if the directory or file cannot be written.
    pub fn write(&self, out_dir: impl AsRef<Path>) -> Result<PathBuf, String> {
        let out_dir = out_dir.as_ref();
        fs::create_dir_all(out_dir)
            .map_err(|error| format!("could not create {}: {error}", out_dir.display()))?;
        let path = out_dir.join("run.json");
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|error| format!("could not serialize run.json: {error}"))?;
        fs::write(&path, format!("{text}\n"))
            .map_err(|error| format!("could not write {}: {error}", path.display()))?;
        Ok(path)
    }

    /// Human-readable summary for stdout.
    #[must_use]
    pub fn console_summary(&self) -> String {
        let (marginal_norm_error, joint_norm_error) = self.normalization_errors();
        let dep = self.dependence();
        let dep_max = dep
            .iter()
            .flatten()
            .map(|value| value.abs())
            .fold(0.0f64, f64::max);
        let mut out = String::new();
        out.push_str(&format!("case: {}\n", self.case_label));
        if self.observations.is_empty() {
            out.push_str("observations: none\n");
        } else {
            let labels: Vec<String> = self
                .observations
                .iter()
                .map(|&(variable, state)| {
                    format!(
                        "{}={state}",
                        VARIABLE_NAMES.get(variable).copied().unwrap_or("?")
                    )
                })
                .collect();
            out.push_str(&format!("observations: {}\n", labels.join(", ")));
        }
        out.push_str(&format!(
            "evidence mass: {:.17}\n",
            self.contraction.evidence_mass
        ));
        out.push_str("node marginals [P(state=0 yes), P(state=1 no)]:\n");
        for (variable, values) in self.contraction.marginals.iter().enumerate() {
            out.push_str(&format!(
                "  {}: {:.17} {:.17}\n",
                VARIABLE_NAMES.get(variable).copied().unwrap_or("?"),
                values[0],
                values[1]
            ));
        }
        out.push_str("T,L joint marginal [rows T, columns L]:\n");
        for row in &self.contraction.joint_t_l {
            out.push_str(&format!("  {:.17} {:.17}\n", row[0], row[1]));
        }
        out.push_str(&format!(
            "T,L dependence max |joint - P(T)P(L)|: {dep_max:.3e}\n"
        ));
        out.push_str(&format!(
            "enumeration vs contraction: max marginal error {:.3e}, relative evidence-mass error {:.3e}\n",
            self.comparison.max_abs_marginal_error, self.comparison.relative_evidence_mass_error
        ));
        out.push_str(&format!(
            "normalization: max marginal error {marginal_norm_error:.3e}, joint error {joint_norm_error:.3e}\n"
        ));
        out.push_str(&format!(
            "checks: enumeration/contraction {}, normalization {}\n",
            if self.comparison.max_abs_marginal_error <= 1e-10
                && self.comparison.relative_evidence_mass_error <= 1e-10
            {
                "PASS"
            } else {
                "FAIL"
            },
            if marginal_norm_error <= 1e-12 && joint_norm_error <= 1e-12 {
                "PASS"
            } else {
                "FAIL"
            }
        ));
        out.push_str("tensor validation (NumPy cross-check: artifacts/validation_numpy.json):\n");
        out.push_str(&format!(
            "  AB = [[{:.17}, {:.17}], [{:.17}, {:.17}]], tr(AB) = {:.17}\n",
            self.validation.matrix.ab[0][0],
            self.validation.matrix.ab[0][1],
            self.validation.matrix.ab[1][0],
            self.validation.matrix.ab[1][1],
            self.validation.matrix.trace_ab
        ));
        out.push_str(&format!(
            "  Ising ring: Z = {:.17}, F = {:.17}, <s0 s1> = {:.17}, <s0> = {:.17}\n",
            self.validation.ising.partition_function,
            self.validation.ising.free_energy,
            self.validation.ising.nearest_neighbor_correlation,
            self.validation.ising.magnetization
        ));
        out
    }
}

fn tensor_validation_json(validation: &TensorValidation) -> Value {
    json!({
        "matrix": {
            "a_row_major": validation.matrix.a,
            "b_row_major": validation.matrix.b,
            "ab_row_major": validation.matrix.ab,
            "tr_ab": validation.matrix.trace_ab,
        },
        "ising_ring": {
            "beta": validation.ising.beta,
            "j": validation.ising.j,
            "spins": validation.ising.spins,
            "partition_function": validation.ising.partition_function,
            "free_energy": validation.ising.free_energy,
            "nearest_neighbor_correlation": validation.ising.nearest_neighbor_correlation,
            "magnetization": validation.ising.magnetization,
        },
        "numpy_cross_check": "artifacts/validation_numpy.json",
        "absolute_error_threshold": 1e-12,
    })
}

/// Write the global `artifacts/validation.json` file.
///
/// # Errors
/// Returns an error if the destination cannot be written.
pub fn write_validation_artifact(
    validation: &TensorValidation,
    path: impl AsRef<Path>,
) -> Result<PathBuf, String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let value = json!({
        "backend": "tenferro-cpu + tenferro-einsum 0.12.0 (serial CPU, f64, no GPU, no autodiff)",
        "matrix": {
            "a_row_major": validation.matrix.a,
            "b_row_major": validation.matrix.b,
            "ab_row_major": validation.matrix.ab,
            "tr_ab": validation.matrix.trace_ab,
        },
        "ising_ring": {
            "beta": validation.ising.beta,
            "j": validation.ising.j,
            "spins": validation.ising.spins,
            "partition_function": validation.ising.partition_function,
            "free_energy": validation.ising.free_energy,
            "nearest_neighbor_correlation": validation.ising.nearest_neighbor_correlation,
            "magnetization": validation.ising.magnetization,
        },
    });
    let text = serde_json::to_string_pretty(&value)
        .map_err(|error| format!("could not serialize validation.json: {error}"))?;
    fs::write(path, format!("{text}\n"))
        .map_err(|error| format!("could not write {}: {error}", path.display()))?;
    Ok(path.to_path_buf())
}
