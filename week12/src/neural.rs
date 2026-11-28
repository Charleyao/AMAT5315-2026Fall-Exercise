//! Trained 12-48-1 tanh branch-score network, loaded from `model.json`
//! written by `train_branch.py`.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::bnb::{CandidateFeatures, FEATURE_NAMES, HIDDEN, N_FEATURES};

const PARITY_TOLERANCE: f64 = 1e-8;

#[derive(Debug, Deserialize)]
struct ModelFile {
    schema: String,
    features: Vec<String>,
    weights: Weights,
    standardization: Standardization,
    #[serde(default)]
    probes: Vec<Probe>,
}

#[derive(Debug, Deserialize)]
struct Weights {
    w1: Vec<Vec<f64>>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: f64,
}

#[derive(Debug, Deserialize)]
struct Standardization {
    mean: Vec<f64>,
    std: Vec<f64>,
}

/// One saved JAX parity probe.
#[derive(Debug, Clone, Deserialize)]
pub struct Probe {
    pub instance: u64,
    pub node: usize,
    pub spins: Vec<i64>,
    pub features: Vec<Vec<f64>>,
    pub logits: Vec<f64>,
    pub probabilities: Vec<f64>,
}

/// Rust reimplementation of the trained shared MLP.
#[derive(Debug, Clone, Serialize)]
pub struct NeuralModel {
    #[serde(skip)]
    w1: Vec<f64>,
    #[serde(skip)]
    b1: Vec<f64>,
    #[serde(skip)]
    w2: Vec<f64>,
    #[serde(skip)]
    b2: f64,
    #[serde(skip)]
    mean: [f64; N_FEATURES],
    #[serde(skip)]
    std: [f64; N_FEATURES],
    #[serde(skip)]
    probes: Vec<Probe>,
}

impl NeuralModel {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading model {}", path.display()))?;
        let file: ModelFile =
            serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;

        if file.schema != "branchopt/model@1" {
            bail!("unexpected model schema {:?}", file.schema);
        }
        if file.features != FEATURE_NAMES {
            bail!("model feature order does not match the Rust extractor");
        }
        if file.weights.w1.len() != N_FEATURES
            || file.weights.w1.iter().any(|row| row.len() != HIDDEN)
        {
            bail!("model w1 must be {N_FEATURES} x {HIDDEN}");
        }
        if file.weights.b1.len() != HIDDEN {
            bail!("model b1 must have {HIDDEN} entries");
        }
        if file.weights.w2.len() != HIDDEN {
            bail!("model w2 must have {HIDDEN} entries");
        }
        if file.standardization.mean.len() != N_FEATURES
            || file.standardization.std.len() != N_FEATURES
        {
            bail!("model standardization must have {N_FEATURES} entries");
        }
        if file.standardization.std.iter().any(|s| *s <= 0.0) {
            bail!("model standard deviations must be positive");
        }

        let mean: [f64; N_FEATURES] = file
            .standardization
            .mean
            .as_slice()
            .try_into()
            .expect("length checked");
        let std: [f64; N_FEATURES] = file
            .standardization
            .std
            .as_slice()
            .try_into()
            .expect("length checked");
        let w1 = file
            .weights
            .w1
            .into_iter()
            .flat_map(|row| row.into_iter())
            .collect();

        if !file.probes.is_empty() && file.probes.len() != 6 {
            bail!(
                "model must carry exactly six JAX parity probes, found {}",
                file.probes.len()
            );
        }

        Ok(Self {
            w1,
            b1: file.weights.b1,
            w2: file.weights.w2,
            b2: file.weights.b2,
            mean,
            std,
            probes: file.probes,
        })
    }

    pub fn hidden(&self) -> usize {
        HIDDEN
    }

    pub fn probes(&self) -> &[Probe] {
        &self.probes
    }

    fn standardize(&self, raw: &[f64; N_FEATURES]) -> [f64; N_FEATURES] {
        let mut standardized = [0.0_f64; N_FEATURES];
        for j in 0..N_FEATURES {
            standardized[j] = (raw[j] - self.mean[j]) / self.std[j];
        }
        standardized
    }

    /// One shared MLP score; raw features are standardized with the saved
    /// training statistics before the forward pass.
    pub fn score_raw(&self, raw: &[f64; N_FEATURES]) -> f64 {
        let x = self.standardize(raw);
        let mut hidden = [0.0_f64; HIDDEN];
        for (h, value) in hidden.iter_mut().enumerate() {
            let mut acc = self.b1[h];
            for (j, value) in x.iter().enumerate() {
                acc += value * self.w1[j * HIDDEN + h];
            }
            *value = acc.tanh();
        }
        self.b2 + (0..HIDDEN).map(|h| self.w2[h] * hidden[h]).sum::<f64>()
    }

    pub fn score(&self, features: &CandidateFeatures) -> f64 {
        self.score_raw(&crate::bnb::feature_array(features))
    }

    /// Masked softmax over a node's candidate scores.
    pub fn probabilities(&self, candidates: &[CandidateFeatures]) -> Vec<f64> {
        let scores: Vec<f64> = candidates.iter().map(|c| self.score(c)).collect();
        softmax(&scores)
    }

    /// Compare the Rust forward pass with every saved JAX probe.
    pub fn verify_probes(&self) -> Result<ParityReport> {
        if self.probes.len() != 6 {
            bail!(
                "expected six JAX parity probes, found {}",
                self.probes.len()
            );
        }
        let mut details = Vec::with_capacity(self.probes.len());
        let mut max_logit: f64 = 0.0;
        let mut max_probability: f64 = 0.0;

        for probe in &self.probes {
            let width = probe.features.len();
            if probe.logits.len() != width || probe.probabilities.len() != width {
                bail!(
                    "probe {}/{} has inconsistent candidate lengths",
                    probe.instance,
                    probe.node
                );
            }
            let mut scores = Vec::with_capacity(width);
            for row in &probe.features {
                let raw: [f64; N_FEATURES] = row.as_slice().try_into().map_err(|_| {
                    anyhow::anyhow!("probe feature row must have {N_FEATURES} values")
                })?;
                scores.push(self.score_raw(&raw));
            }
            let probabilities = softmax(&scores);

            let mut logit_error: f64 = 0.0;
            let mut probability_error: f64 = 0.0;
            for k in 0..width {
                logit_error = logit_error.max((scores[k] - probe.logits[k]).abs());
                probability_error =
                    probability_error.max((probabilities[k] - probe.probabilities[k]).abs());
            }
            max_logit = max_logit.max(logit_error);
            max_probability = max_probability.max(probability_error);
            details.push(ParityProbe {
                instance: probe.instance,
                node: probe.node,
                candidates: width,
                max_abs_logit_error: logit_error,
                max_abs_probability_error: probability_error,
            });
        }

        Ok(ParityReport {
            probes: self.probes.len(),
            max_abs_logit_error: max_logit,
            max_abs_probability_error: max_probability,
            tolerance: PARITY_TOLERANCE,
            passed: max_logit <= PARITY_TOLERANCE && max_probability <= PARITY_TOLERANCE,
            details,
        })
    }
}

fn softmax(values: &[f64]) -> Vec<f64> {
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = values.iter().map(|v| (v - maximum).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|w| w / total).collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityProbe {
    pub instance: u64,
    pub node: usize,
    pub candidates: usize,
    pub max_abs_logit_error: f64,
    pub max_abs_probability_error: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityReport {
    pub probes: usize,
    pub max_abs_logit_error: f64,
    pub max_abs_probability_error: f64,
    pub tolerance: f64,
    pub passed: bool,
    pub details: Vec<ParityProbe>,
}
