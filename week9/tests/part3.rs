use std::fs;

use infer::case::Case;
use infer::enumeration;
use infer::network;
use infer::plan::{
    OrderMethod, analyze_plan, build_plan, load_plan, retain_labels_for_analysis,
    write_complexity_json, write_order_json,
};
use infer::plan_exec::execute_plan;
use infer::uai::Model;

fn model() -> Model {
    Model::parse(include_str!("../asia.uai")).expect("asia.uai")
}

#[test]
fn random_plan_is_reproducible_for_the_same_seed() {
    let model = model();
    let case = Case::parse("AD").expect("AD");
    let first = build_plan(
        "asia.uai",
        &model,
        "AD",
        &case.observations,
        OrderMethod::Random,
        Some(42),
    )
    .expect("first random plan");
    let second = build_plan(
        "asia.uai",
        &model,
        "AD",
        &case.observations,
        OrderMethod::Random,
        Some(42),
    )
    .expect("second random plan");
    assert_eq!(first.steps, second.steps);
    assert_eq!(first.root, second.root);
    assert_eq!(first.seed, Some(42));

    let different = build_plan(
        "asia.uai",
        &model,
        "AD",
        &case.observations,
        OrderMethod::Random,
        Some(43),
    )
    .expect("different random plan");
    assert_ne!(first.steps, different.steps);
}

#[test]
fn greedy_plan_is_binary_and_covers_every_input() {
    let model = model();
    let case = Case::parse("AD").expect("AD");
    let plan = build_plan(
        "asia.uai",
        &model,
        "AD",
        &case.observations,
        OrderMethod::Greedy,
        None,
    )
    .expect("greedy plan");
    assert_eq!(plan.method, "greedy");
    assert_eq!(plan.seed, None);
    assert_eq!(plan.inputs.len(), 10); // 8 factors + A and D evidence
    assert_eq!(plan.steps.len(), plan.inputs.len() - 1);
    let mut leaves = std::collections::HashSet::new();
    let mut produced = std::collections::HashSet::new();
    for step in &plan.steps {
        assert!(step.left < step.result);
        assert!(step.right < step.result);
        if step.left < plan.inputs.len() {
            leaves.insert(step.left);
        }
        if step.right < plan.inputs.len() {
            leaves.insert(step.right);
        }
        produced.insert(step.result);
    }
    assert_eq!(leaves.len(), plan.inputs.len());
    assert_eq!(produced.len(), plan.steps.len());
    assert_eq!(plan.root, plan.inputs.len() + plan.steps.len() - 1);
    assert!(plan.output_labels.is_empty());
}

#[test]
fn retention_keeps_only_labels_needed_downstream_or_in_the_output() {
    let remaining = vec![vec![1usize, 2], vec![2, 4]];
    let union = vec![0usize, 1, 2, 3];
    let retained = retain_labels_for_analysis(&union, &remaining, &[3]);
    assert_eq!(retained, vec![1, 2, 3]);

    let no_remaining = retain_labels_for_analysis(&[0, 1, 2], &[], &[]);
    assert!(no_remaining.is_empty());
}

#[test]
fn plan_execution_matches_enumeration_and_one_shot_contraction() {
    let model = model();
    for method in [OrderMethod::Random, OrderMethod::Greedy] {
        let seed = if method == OrderMethod::Random {
            Some(42)
        } else {
            None
        };
        let case = Case::parse("AD").expect("AD");
        let plan =
            build_plan("asia.uai", &model, "AD", &case.observations, method, seed).expect("plan");
        let planned = execute_plan(&model, &case.observations, &plan).expect("execute plan");
        let enumerated = enumeration::enumerate(&model, &case.observations)
            .expect("enumeration")
            .evidence_mass;
        let one_shot = network::scalar_evidence(&model, &case.observations).expect("one shot");

        assert!(
            (planned - enumerated).abs() / enumerated < 1e-10,
            "plan vs enumeration: {planned} vs {enumerated}"
        );
        assert!(
            (planned - one_shot).abs() / one_shot < 1e-10,
            "plan vs one-shot: {planned} vs {one_shot}"
        );
    }
}

#[test]
fn analysis_recounts_work_and_largest_tensor_without_using_stored_costs() {
    let model = model();
    let case = Case::parse("AD").expect("AD");
    for method in [OrderMethod::Random, OrderMethod::Greedy] {
        let seed = if method == OrderMethod::Random {
            Some(42)
        } else {
            None
        };
        let plan =
            build_plan("asia.uai", &model, "AD", &case.observations, method, seed).expect("plan");
        let recounted = analyze_plan(&plan, &model.dims).expect("analysis");

        let sum_costs: u64 = plan.steps.iter().map(|step| step.cost).sum();
        assert_eq!(recounted.work, sum_costs);
        let expected_largest = plan
            .inputs
            .iter()
            .map(|input| input.size)
            .chain(plan.steps.iter().map(|step| step.output_size))
            .max()
            .unwrap();
        assert_eq!(recounted.largest_tensor_size, expected_largest);
        assert_eq!(recounted.steps.len(), plan.steps.len());
        for (step, summary) in plan.steps.iter().zip(&recounted.steps) {
            assert_eq!(summary.cost, step.cost);
            assert_eq!(summary.retained_labels, step.retained_labels);
        }
    }
}

#[test]
fn order_file_round_trips_and_replays_the_same_evidence_mass() {
    let model = model();
    let case = Case::parse("AD").expect("AD");
    let plan = build_plan(
        "asia.uai",
        &model,
        "AD",
        &case.observations,
        OrderMethod::Greedy,
        None,
    )
    .expect("plan");
    let expected = execute_plan(&model, &case.observations, &plan).expect("original execution");

    let dir = std::env::temp_dir().join(format!("infer-part3-roundtrip-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("temp dir");
    let order_path = dir.join("order.json");
    let complexity_path = dir.join("complexity.json");
    write_order_json(&order_path, &plan).expect("write order");
    write_complexity_json(&complexity_path, &plan, None).expect("write complexity");

    let loaded = load_plan(&order_path).expect("load plan");
    let replayed = execute_plan(&model, &case.observations, &loaded).expect("replay");
    assert_eq!(loaded.steps, plan.steps);
    assert!(
        (replayed - expected).abs() / expected < 1e-15,
        "replay: {replayed} vs {expected}"
    );
    let complexity_text = fs::read_to_string(&complexity_path).expect("complexity text");
    assert!(complexity_text.contains("\"work\""));
    assert!(complexity_text.contains("\"retained_labels\""));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ordering_modes_are_mutually_exclusive_and_seed_rules_are_enforced() {
    let binary = env!("CARGO_BIN_EXE_infer");
    let base = [
        "--model",
        "asia.uai",
        "--evidence",
        "AD",
        "--out",
        "runs/part3-arg-test",
    ];
    let invalid_cases: &[&[&str]] = &[
        &[
            "--order",
            "random",
            "--seed",
            "42",
            "--plan",
            "runs/greedy/order.json",
        ],
        &["--order", "greedy", "--seed", "42"],
        &["--order", "random"],
        &["--seed", "42"],
        &["--order", "greedy", "--analyze", "runs/random/order.json"],
    ];
    for extra in invalid_cases {
        let output = std::process::Command::new(binary)
            .args(base)
            .args(*extra)
            .output()
            .expect("run infer binary");
        assert!(
            !output.status.success(),
            "expected failure for args {extra:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("mutually exclusive")
                || stderr.contains("--seed")
                || stderr.contains("requires --seed"),
            "unexpected stderr for {extra:?}: {stderr}"
        );
    }
}
