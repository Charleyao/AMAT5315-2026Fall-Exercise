//! Tests for `--export-labels`: the 12 spin-graph features, the recorded
//! labels, and the guarantee that recording does not change the search.

use branchopt::bnb::{
    candidate_features, run_bnb, search, search_with_labels, split_for, BnbParams, FeatureContext,
    Policy, FEATURE_NAMES, MAX_LABELS_PER_INSTANCE,
};
use branchopt::instance::{Bond, Instance};
use branchopt::model::SolveResult;

fn synthetic() -> (Instance, SolveResult) {
    let instance = Instance {
        id: 0,
        n: 3,
        bonds: vec![
            Bond { u: 0, v: 1, j: 1 },
            Bond { u: 1, v: 2, j: -1 },
            Bond { u: 0, v: 2, j: 1 },
        ],
        fields: vec![1, 0, -1],
    };
    let lp = SolveResult {
        x: vec![0.25, 0.5, 1.0],
        z: vec![0.25, 0.5, 0.75],
        row_duals: (1..=12).map(|v| v as f64).collect(),
        energy: -30.0,
        runtime_ms: 0.0,
    };
    (instance, lp)
}

#[test]
fn feature_formulas_match_hand_calculation() {
    let (instance, lp) = synthetic();
    let ctx = FeatureContext::new(&instance);
    let f = candidate_features(&instance, &ctx, &lp, 0, Some(-20.0), -30.0);

    // deg(0) = 2 = d_max, s = [0.5, 0, -1]; bond duals are 1..=12.
    assert!((f.x_val - 0.25).abs() < 1e-12);
    assert!((f.frac_dist - 0.5).abs() < 1e-12);
    assert!((f.field_h - 1.0).abs() < 1e-12);
    assert!((f.abs_field_h - 1.0).abs() < 1e-12);
    assert!((f.deg_norm - 1.0).abs() < 1e-12);
    assert!((f.bond_bias - 1.0).abs() < 1e-12);
    assert!(f.eff_field.abs() < 1e-12, "{}", f.eff_field);
    assert!(f.abs_eff_field.abs() < 1e-12);
    assert!(
        (f.mean_bond_dual - 52.0 / 24.0).abs() < 1e-12,
        "{}",
        f.mean_bond_dual
    );
    assert!(
        (f.mean_bond_gap - 0.125).abs() < 1e-12,
        "{}",
        f.mean_bond_gap
    );
    assert!((f.mean_nbr_frac - 0.5).abs() < 1e-12, "{}", f.mean_nbr_frac);
    assert!((f.gap_ratio - 0.5).abs() < 1e-12, "{}", f.gap_ratio);
    assert_eq!(FEATURE_NAMES.len(), 12);
}

#[test]
fn features_clamp_x_and_default_gap_ratio() {
    let (instance, mut lp) = synthetic();
    lp.x = vec![-0.2, 0.5, 1.0];
    let ctx = FeatureContext::new(&instance);
    let f = candidate_features(&instance, &ctx, &lp, 0, None, -30.0);
    assert_eq!(f.x_val, 0.0);
    assert_eq!(f.frac_dist, 0.0);
    assert!((f.mean_nbr_frac - 0.5).abs() < 1e-12);
    assert_eq!(f.gap_ratio, 1.0, "no incumbent means gap_ratio 1");
}

#[test]
fn train_validate_split() {
    assert_eq!(split_for(0), "train");
    assert_eq!(split_for(35), "train");
    assert_eq!(split_for(36), "validate");
    assert_eq!(split_for(47), "validate");
}

#[test]
fn label_export_does_not_change_search() {
    for id in 0..3 {
        let instance = Instance::generate(5, id, 12, 20).unwrap();
        let plain = search(&instance, Policy::Strong).unwrap();
        let (labelled, nodes) = search_with_labels(&instance, Policy::Strong).unwrap();

        assert_eq!(plain.energy, labelled.energy);
        assert_eq!(plain.nodes, labelled.nodes);
        assert_eq!(plain.lp_solves, labelled.lp_solves);
        assert_eq!(plain.spins, labelled.spins);

        assert!(!nodes.is_empty(), "strong branching should record nodes");
        assert!(nodes.len() <= MAX_LABELS_PER_INSTANCE);
        for node in &nodes {
            assert_eq!(node.instance, instance.id);
            assert_eq!(node.split, "train");
            assert!(node.candidates.len() >= 2);

            let mut best = f64::NEG_INFINITY;
            let mut expected = node.candidates[0].spin;
            for candidate in &node.candidates {
                assert_eq!(
                    candidate.pruned_children,
                    candidate.gains.iter().filter(|g| **g == 1e6).count()
                );
                let score = candidate.gains[0].max(1e-6) * candidate.gains[1].max(1e-6);
                assert!((candidate.score - score).abs() < 1e-12);
                if score > best {
                    best = score;
                    expected = candidate.spin;
                }
                let f = &candidate.features;
                assert!((0.0..=1.0).contains(&f.x_val));
                assert!((0.0..=1.0).contains(&f.frac_dist));
                assert!((0.0..=1.0).contains(&f.deg_norm));
                assert!((-1.0..=1.0).contains(&f.bond_bias));
                assert!((0.0..=2.0).contains(&f.gap_ratio));
            }
            assert_eq!(
                node.chosen_spin, expected,
                "strong branching choice must match"
            );
        }
    }
}

#[test]
fn run_bnb_export_writes_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let params = BnbParams {
        spins: 12,
        edges: 20,
        count: 2,
    };
    let rows = run_bnb(params, 2026, Policy::Strong, dir.path(), true).unwrap();
    assert!(rows.iter().any(|r| r.metric == "labels.train_nodes"));
    assert!(rows.iter().any(|r| r.metric == "labels.validate_nodes"));

    let dataset: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("dataset.json")).unwrap())
            .unwrap();
    assert_eq!(dataset["schema"], "branchopt/labels@1");
    assert_eq!(dataset["policy"], "strong");
    assert_eq!(dataset["features"].as_array().unwrap().len(), 12);
    assert_eq!(dataset["max_nodes_per_instance"], MAX_LABELS_PER_INSTANCE);
    let nodes = dataset["nodes"].as_array().unwrap();
    assert!(!nodes.is_empty());
    for node in nodes {
        assert_eq!(node["split"], "train");
        assert!(node["candidates"].as_array().unwrap().len() >= 2);
        assert_eq!(
            node["candidates"].as_array().unwrap()[0]["features"]
                .as_object()
                .unwrap()
                .len(),
            12
        );
    }
    assert_eq!(
        dataset["summary"]["train_nodes"].as_u64().unwrap() as usize,
        nodes.len()
    );
    assert_eq!(dataset["summary"]["validate_nodes"], 0);
}

#[test]
fn export_labels_requires_strong_policy() {
    let dir = tempfile::tempdir().unwrap();
    let params = BnbParams {
        spins: 6,
        edges: 8,
        count: 1,
    };
    assert!(run_bnb(params, 1, Policy::MostFrac, dir.path(), true).is_err());
}

#[test]
fn validate_split_is_recorded_for_instances_36_and_up() {
    let dir = tempfile::tempdir().unwrap();
    let params = BnbParams {
        spins: 6,
        edges: 8,
        count: 37,
    };
    let _ = run_bnb(params, 3, Policy::Strong, dir.path(), true).unwrap();
    let dataset: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.path().join("dataset.json")).unwrap())
            .unwrap();
    let nodes = dataset["nodes"].as_array().unwrap();
    assert!(nodes.iter().any(|n| n["split"] == "train"));
    assert!(nodes.iter().any(|n| n["split"] == "validate"));
    for node in nodes {
        let expected = if node["instance"].as_u64().unwrap() < 36 {
            "train"
        } else {
            "validate"
        };
        assert_eq!(node["split"], expected);
    }
}
