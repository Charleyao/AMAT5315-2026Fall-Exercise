//! Tests for the neural model and `--mode eval`.

use std::path::Path;

use branchopt::bnb;
use branchopt::eval::{run_eval, EvalParams};
use branchopt::neural::NeuralModel;
use serde_json::json;

const MEAN: [f64; 12] = [
    0.1, -0.2, 0.3, 0.05, 0.2, -0.1, 0.4, 0.25, 0.15, -0.05, 0.0, 0.35,
];
const STD: [f64; 12] = [1.0, 1.5, 0.5, 1.2, 0.8, 1.1, 2.0, 0.9, 1.3, 0.7, 1.4, 1.0];

fn w1() -> Vec<Vec<f64>> {
    (0..12)
        .map(|j| {
            (0..48)
                .map(|h| 0.02 * (((j + 1) * (h + 2)) % 11) as f64 - 0.08)
                .collect()
        })
        .collect()
}

fn b1() -> Vec<f64> {
    (0..48).map(|h| 0.01 * (h as f64) - 0.2).collect()
}

fn w2() -> Vec<f64> {
    (0..48).map(|h| 0.05 * ((h % 7) as f64) - 0.12).collect()
}

const B2: f64 = 0.07;

fn reference_logit(raw: &[f64]) -> f64 {
    let weights = w1();
    let hidden_bias = b1();
    let output = w2();
    let mut total = B2;
    for h in 0..48 {
        let mut acc = hidden_bias[h];
        for j in 0..12 {
            acc += ((raw[j] - MEAN[j]) / STD[j]) * weights[j][h];
        }
        total += output[h] * acc.tanh();
    }
    total
}

fn reference_softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.into_iter().map(|v| v / sum).collect()
}

fn probe_features(probe: usize, candidate: usize) -> Vec<f64> {
    (0..12)
        .map(|j| 0.05 * ((probe * 3 + candidate * 5 + j * 7) % 13) as f64 - 0.3)
        .collect()
}

fn model_json(probes: usize) -> serde_json::Value {
    let probe_values: Vec<serde_json::Value> = (0..probes)
        .map(|p| {
            let features: Vec<Vec<f64>> = (0..3).map(|c| probe_features(p, c)).collect();
            let logits: Vec<f64> = features.iter().map(|f| reference_logit(f)).collect();
            let probabilities = reference_softmax(&logits);
            json!({
                "instance": 36 + p,
                "node": p,
                "spins": [0, 1, 2],
                "features": features,
                "logits": logits,
                "probabilities": probabilities,
            })
        })
        .collect();

    json!({
        "schema": "branchopt/model@1",
        "features": bnb::FEATURE_NAMES,
        "weights": {"w1": w1(), "b1": b1(), "w2": w2(), "b2": B2},
        "standardization": {"mean": MEAN, "std": STD},
        "probes": probe_values,
    })
}

fn write_model(path: &Path, probes: usize) -> std::path::PathBuf {
    std::fs::write(path, serde_json::to_string(&model_json(probes)).unwrap()).unwrap();
    path.to_path_buf()
}

#[test]
fn rust_forward_matches_reference_loop() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(&dir.path().join("model.json"), 6);
    let model = NeuralModel::load(&path).unwrap();

    for p in 0..4 {
        for c in 0..3 {
            let raw = probe_features(p, c);
            let expected = reference_logit(&raw);
            let raw_array: [f64; 12] = raw.as_slice().try_into().unwrap();
            assert!((model.score_raw(&raw_array) - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn six_probes_verify_and_detect_mismatch() {
    let dir = tempfile::tempdir().unwrap();

    let path = write_model(&dir.path().join("good.json"), 6);
    let model = NeuralModel::load(&path).unwrap();
    let report = model.verify_probes().unwrap();
    assert_eq!(report.probes, 6);
    assert!(report.passed);
    assert!(report.max_abs_logit_error < 1e-12);
    assert!(report.max_abs_probability_error < 1e-12);
    assert_eq!(report.details.len(), 6);

    let mut bad = model_json(6);
    let perturbed = bad["probes"][2]["probabilities"][0].as_f64().unwrap() + 1e-3;
    bad["probes"][2]["probabilities"][0] = json!(perturbed);
    let bad_path = dir.path().join("bad.json");
    std::fs::write(&bad_path, serde_json::to_string(&bad).unwrap()).unwrap();
    let bad_model = NeuralModel::load(&bad_path).unwrap();
    assert!(!bad_model.verify_probes().unwrap().passed);
}

#[test]
fn model_loader_rejects_wrong_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let mut document = model_json(6);
    document["weights"]["w1"] = json!(vec![vec![0.0; 48]; 11]);
    let path = dir.path().join("bad-shape.json");
    std::fs::write(&path, serde_json::to_string(&document).unwrap()).unwrap();
    assert!(NeuralModel::load(&path).is_err());

    let mut document = model_json(6);
    document["features"] = json!(bnb::FEATURE_NAMES[..11].to_vec());
    let path = dir.path().join("bad-features.json");
    std::fs::write(&path, serde_json::to_string(&document).unwrap()).unwrap();
    assert!(NeuralModel::load(&path).is_err());
}

#[test]
fn eval_runs_four_policies_and_neural_has_no_trial_lps() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = write_model(&dir.path().join("model.json"), 6);
    let out = dir.path().join("eval");
    let rows = run_eval(
        EvalParams {
            spins: 22,
            edges: 52,
            count: 2,
        },
        2026,
        &model_path,
        &out,
    )
    .unwrap();

    assert!(rows
        .iter()
        .any(|r| r.metric == "parity.passed" && r.value.starts_with('1')));

    let run: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["mode"], "eval");
    assert_eq!(run["parity"]["probes"], 6);
    assert_eq!(run["parity"]["passed"], true);

    let policies = run["policies"].as_array().unwrap();
    assert_eq!(policies.len(), 4);
    let names: Vec<&str> = policies
        .iter()
        .map(|p| p["policy"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["most-frac", "strong", "neural", "root-neural"]);

    for policy in policies {
        for instance in policy["instances"].as_array().unwrap() {
            assert_eq!(instance["error"], 0.0, "{policy:?}");
        }
        if policy["policy"] == "neural" || policy["policy"] == "root-neural" {
            for instance in policy["instances"].as_array().unwrap() {
                assert_eq!(
                    instance["lp_solves"], instance["nodes"],
                    "{} must not run strong-branching trial LPs",
                    policy["policy"]
                );
            }
        }
        let mut inference_total = 0.0_f64;
        for instance in policy["instances"].as_array().unwrap() {
            let lp = instance["lp_ms"].as_f64().unwrap();
            let inference = instance["inference_ms"].as_f64().unwrap();
            let total = instance["runtime_ms"].as_f64().unwrap();
            assert!(lp >= 0.0 && inference >= 0.0);
            assert!(
                lp + inference <= total + 1e-6,
                "{}: {lp}+{inference} > {total}",
                policy["policy"]
            );
            inference_total += inference;
        }
        let nodes: usize = policy["instances"]
            .as_array()
            .unwrap()
            .iter()
            .map(|instance| instance["nodes"].as_u64().unwrap() as usize)
            .sum();
        let branched = nodes > policy["instances"].as_array().unwrap().len();
        match policy["policy"].as_str().unwrap() {
            "most-frac" | "strong" => assert_eq!(inference_total, 0.0),
            _ => {
                if branched {
                    assert!(inference_total > 0.0, "{} inference time", policy["policy"]);
                }
            }
        }
    }

    let comparison = &run["neural_vs_most"];
    assert!(comparison["instance"].as_u64().unwrap() < 2);
    // The selected instance records up to the first two existing splits.
    assert!(comparison["most_frac_splits"].as_array().unwrap().len() <= 2);
    assert!(comparison["neural_splits"].as_array().unwrap().len() <= 2);
}

#[test]
fn neural_split_records_have_valid_children() {
    let dir = tempfile::tempdir().unwrap();
    let model_path = write_model(&dir.path().join("model.json"), 6);
    let instance = branchopt::instance::Instance::generate(2026, 0, 22, 52).unwrap();
    let model = NeuralModel::load(&model_path).unwrap();
    let (outcome, splits) =
        bnb::search_traced(&instance, bnb::Policy::Neural, Some(&model), 2).unwrap();
    assert!(outcome.nodes >= 1);
    assert_eq!(outcome.lp_solves, outcome.nodes);
    assert_eq!(splits.len(), 2);
    for split in splits {
        assert!(split.spin < instance.n);
        assert!((0.0..=1.0).contains(&split.lp_value));
        assert!((split.first_child - 1.0).abs() < 1e-12 || split.first_child == 0.0);
        assert!((split.second_child - 1.0).abs() < 1e-12 || split.second_child == 0.0);
        assert_ne!(split.first_child, split.second_child);
    }
}

#[test]
fn root_scores_are_z_scored_with_floor() {
    let normalized = bnb::normalize_root_scores(&[1.0, 2.0, 3.0]);
    let std = (2.0_f64 / 3.0).sqrt();
    assert!((normalized[0] - (-1.0 / std)).abs() < 1e-12);
    assert!(normalized[1].abs() < 1e-12);
    assert!((normalized[2] - (1.0 / std)).abs() < 1e-12);

    // Constant scores have std 0, so the 1e-6 floor keeps the result finite.
    assert_eq!(
        bnb::normalize_root_scores(&[5.0, 5.0, 5.0]),
        vec![0.0, 0.0, 0.0]
    );
}

#[test]
fn root_neural_choice_uses_root_score_plus_three_fracs() {
    // root + 3 * 2 min(x, 1-x): all at 0.5 adds 3, so spin 2 wins.
    assert_eq!(
        bnb::root_neural_choice(&[0.0, 1.0, 2.0], &[0.5, 0.5, 0.5], &[0, 1, 2]),
        2
    );

    // x = 0 and 1 contribute nothing; spin 1 and 2 tie at 2 and the lower index wins.
    assert_eq!(
        bnb::root_neural_choice(&[0.0, 1.0, 2.0], &[0.0, 0.5, 1.0], &[0, 1, 2]),
        1
    );
}
