//! JSON and console reporting for Part 4 BP runs.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::bp::BpResult;
use crate::uai::{Model, VARIABLE_NAMES};

/// BP artifact writer.
#[derive(Debug, Clone)]
pub struct BpRunReport {
    pub case_label: String,
    pub observations: Vec<(usize, usize)>,
    pub model_path: String,
    pub model: Model,
    pub result: BpResult,
}

impl BpRunReport {
    /// Create a report.
    #[must_use]
    pub fn new(
        case_label: impl Into<String>,
        observations: Vec<(usize, usize)>,
        model_path: impl Into<String>,
        model: Model,
        result: BpResult,
    ) -> Self {
        Self {
            case_label: case_label.into(),
            observations,
            model_path: model_path.into(),
            model,
            result,
        }
    }

    /// Serialize `<out>/run.json`.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let result = &self.result;
        let mut observations = Map::new();
        let mut observation_list = Vec::new();
        for &(variable, state) in &self.observations {
            let name = VARIABLE_NAMES.get(variable).copied().unwrap_or("?");
            observations.insert(name.to_string(), json!(state));
            observation_list.push(json!({
                "variable": name,
                "id": variable,
                "state": state,
            }));
        }

        let marginal_order: Vec<&str> = (0..result.marginals.len())
            .map(|variable| VARIABLE_NAMES.get(variable).copied().unwrap_or("?"))
            .collect();
        let marginals = beliefs_object(&result.marginals, marginal_order.len());
        let exact_marginals =
            beliefs_object(&result.exact_reference.marginals, marginal_order.len());

        let per_node_error: Map<String, Value> = result
            .per_node_max_abs_error
            .iter()
            .enumerate()
            .map(|(variable, error)| {
                (
                    VARIABLE_NAMES
                        .get(variable)
                        .copied()
                        .unwrap_or("?")
                        .to_string(),
                    json!(error),
                )
            })
            .collect();

        let history: Vec<Value> = result
            .history
            .iter()
            .map(|record| {
                json!({
                    "sweep": record.sweep,
                    "residual": record.residual,
                    "max_abs_marginal_error": record.max_abs_marginal_error,
                    "cumulative_update_work": record.cumulative_update_work,
                    "beliefs": beliefs_object(&record.beliefs, marginal_order.len()),
                })
            })
            .collect();

        json!({
            "schema": "infer-week9-part4-bp-v1",
            "case": self.case_label,
            "method": "bp",
            "model": {
                "path": self.model_path,
                "format": "MARKOV",
                "num_variables": self.model.num_vars(),
                "variable_order": VARIABLE_NAMES,
                "num_factors_with_evidence": self.result.final_messages.factor_to_variable.len(),
            },
            "observations": observations,
            "observation_list": observation_list,
            "settings": {
                "damping": result.settings.damping,
                "tolerance": result.settings.tolerance,
                "max_sweeps": result.settings.max_sweeps,
                "synchronous": true,
                "message_initialization": "uniform",
                "proposal_normalization": "every undamped message proposal",
                "damping_rule": "m_new = (1-damping)*m_old + damping*F(m_old)",
                "residual_definition": "max abs(F(m)-m) over all messages and states",
                "beliefs_state": "same message state as the recorded residual",
                "accuracy_threshold": result.settings.tolerance,
            },
            "converged": result.converged,
            "convergence_status": result.convergence_status,
            "accuracy_status": result.accuracy_status,
            "final_residual": result.final_residual,
            "message_updates": result.message_updates,
            "recorded_sweeps": result.history.len(),
            "cumulative_update_work": result.cumulative_update_work,
            "runtime_seconds": result.runtime_seconds,
            "marginal_order": marginal_order,
            "marginals": marginals,
            "reference": {
                "source": "independent exhaustive enumeration",
                "evidence_mass": result.exact_reference.evidence_mass,
                "marginals": exact_marginals,
            },
            "verification": {
                "max_abs_marginal_error": result.max_abs_marginal_error,
                "per_node_max_abs_error": per_node_error,
                "tolerance": result.settings.tolerance,
                "converged": result.converged,
                "convergence_status": result.convergence_status,
                "accuracy_status": result.accuracy_status,
                "accuracy_threshold": result.settings.tolerance,
            },
            "history": history,
            "final_messages": result.final_messages,
        })
    }

    /// Write `<out>/run.json`.
    ///
    /// # Errors
    /// Returns an error if the directory or file cannot be written.
    pub fn write(&self, out_dir: impl AsRef<Path>) -> Result<PathBuf, String> {
        let out_dir = out_dir.as_ref();
        fs::create_dir_all(out_dir)
            .map_err(|error| format!("could not create {}: {error}", out_dir.display()))?;
        let path = out_dir.join("run.json");
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|error| format!("could not serialize BP run.json: {error}"))?;
        fs::write(&path, format!("{text}\n"))
            .map_err(|error| format!("could not write {}: {error}", path.display()))?;
        Ok(path)
    }

    /// Console report, including one line per recorded BP sweep.
    #[must_use]
    pub fn console_summary(&self) -> String {
        let result = &self.result;
        let mut out = String::new();
        out.push_str(&format!("case: {}\n", self.case_label));
        out.push_str(&format!(
            "method: bp (synchronous, damping={}, tolerance={:.3e}, max_sweeps={})\n",
            result.settings.damping, result.settings.tolerance, result.settings.max_sweeps
        ));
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
        out.push_str("sweep history (undamped residual and cumulative update work):\n");
        for record in &result.history {
            out.push_str(&format!(
                "  sweep {}: residual {:.6e}, cumulative_work {}, max_marginal_error {:.6e}\n",
                record.sweep,
                record.residual,
                record.cumulative_update_work,
                record.max_abs_marginal_error
            ));
        }
        out.push_str(&format!(
            "final: converged={}, convergence_status={}, accuracy_status={}\n",
            result.converged, result.convergence_status, result.accuracy_status
        ));
        out.push_str(&format!(
            "final residual: {:.17}, message updates: {}, runtime: {:.6} s, cumulative work: {}\n",
            result.final_residual,
            result.message_updates,
            result.runtime_seconds,
            result.cumulative_update_work
        ));
        out.push_str("final marginals [P(state=0 yes), P(state=1 no)]:\n");
        for (variable, values) in result.marginals.iter().enumerate() {
            out.push_str(&format!(
                "  {}: {:.17} {:.17}\n",
                VARIABLE_NAMES.get(variable).copied().unwrap_or("?"),
                values[0],
                values[1]
            ));
        }
        out.push_str(&format!(
            "max abs marginal error vs exact: {:.6e}\n",
            result.max_abs_marginal_error
        ));
        out.push_str(&format!(
            "exact evidence mass: {:.17}\n",
            result.exact_reference.evidence_mass
        ));
        out
    }
}

fn beliefs_object(beliefs: &[Vec<f64>], order_len: usize) -> Value {
    let mut object = Map::new();
    for (variable, values) in beliefs.iter().enumerate().take(order_len) {
        object.insert(
            VARIABLE_NAMES
                .get(variable)
                .copied()
                .unwrap_or("?")
                .to_string(),
            json!(values),
        );
    }
    Value::Object(object)
}
