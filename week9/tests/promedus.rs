use std::fs;

use infer::enumeration;
use infer::large::execute_plan_scaled;
use infer::plan::{OrderMethod, build_plan_with_output};
use infer::promedus::PromedusData;
use infer::uai::{Factor, Model};

#[test]
fn promedus_data_validates_dimensions_observations_and_published_files() {
    let data = PromedusData::load(
        "promedus/Promedus_14.uai",
        "promedus/Promedus_14.uai.evid",
        "promedus/Promedus_14.uai.PR",
        "promedus/Promedus_14.uai.MAR",
    )
    .expect("Promedus data");
    assert_eq!(data.model.num_vars(), 414);
    assert_eq!(data.model.factors.len(), 414);
    assert!(data.model.dims.iter().all(|&dim| dim == 2));
    assert_eq!(data.observations.len(), 9);
    assert_eq!(
        data.observations,
        vec![
            (41, 1),
            (47, 1),
            (26, 1),
            (29, 1),
            (28, 1),
            (14, 1),
            (123, 1),
            (4, 1),
            (147, 1)
        ]
    );
    assert!((data.published_log10_pr - -7.80675).abs() < 1e-15);
    assert_eq!(data.published_marginals.len(), 414);
    let query = data.query_published_marginals();
    assert_eq!(query.len(), 3);
    assert!((query[0][0] - 0.802412).abs() < 1e-6);
    assert!((query[1][0] - 0.850247).abs() < 1e-6);
    assert!((query[2][0] - 0.382478).abs() < 1e-6);
}

#[test]
fn scaled_execution_matches_enumeration_on_a_small_chain() {
    let model = Model {
        dims: vec![2, 2, 2],
        factors: vec![
            Factor {
                vars: vec![0],
                values: vec![0.3, 0.7],
            },
            Factor {
                vars: vec![0, 1],
                values: vec![0.9, 0.2, 0.1, 0.8],
            },
            Factor {
                vars: vec![1, 2],
                values: vec![0.4, 0.6, 0.7, 0.3],
            },
            Factor {
                vars: vec![2],
                values: vec![0.6, 0.4],
            },
        ],
    };
    let exact = enumeration::enumerate(&model, &[]).expect("enumeration");
    let plan = build_plan_with_output(
        "small-chain",
        &model,
        "small-chain",
        &[],
        OrderMethod::Greedy,
        None,
        &[],
    )
    .expect("plan");
    let execution = execute_plan_scaled(&model, &[], &plan, 64.0).expect("scaled execution");
    let expected_log10 = exact.evidence_mass.log10();
    assert!(
        (execution.log10_total - expected_log10).abs() < 1e-12,
        "scaled {} vs exact {}",
        execution.log10_total,
        expected_log10
    );
    assert!(execution.rescaled_steps > 0);
}

#[test]
fn saved_promedus_exact_and_bp_artifacts_are_present_and_consistent() {
    let exact_text = fs::read_to_string("artifacts/promedus-exact-comparison.json")
        .expect("saved exact comparison");
    let exact: serde_json::Value = serde_json::from_str(&exact_text).expect("exact json");
    assert_eq!(exact["validation"]["passed"], true);
    assert!(
        exact["validation"]["greedy_vs_treesa_log10_abs_error"]
            .as_f64()
            .unwrap()
            <= 1e-10
    );
    assert!(
        exact["validation"]["max_published_mar_abs_error"]
            .as_f64()
            .unwrap()
            <= 1e-5
    );

    let bp_text = fs::read_to_string("artifacts/promedus-bp/run.json").expect("saved BP run");
    let bp: serde_json::Value = serde_json::from_str(&bp_text).expect("BP json");
    assert_eq!(bp["converged"], false);
    assert_eq!(bp["convergence_status"], "max_sweeps_reached");
    assert!(
        bp["selected_query"]["max_abs_error"].as_f64().unwrap() > 1e-2,
        "the deliberately preserved loopy-BP query error should remain visible"
    );
}
