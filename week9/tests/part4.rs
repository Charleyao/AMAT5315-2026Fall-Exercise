use infer::bp::{BpSettings, normalize_message, run_bp};
use infer::case::Case;
use infer::enumeration;
use infer::uai::{Factor, Model};

fn settings() -> BpSettings {
    BpSettings {
        damping: 0.5,
        tolerance: 1e-12,
        max_sweeps: 10_000,
    }
}

fn nonuniform_tree() -> Model {
    Model {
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
    }
}

#[test]
fn bp_on_nonuniform_tree_matches_independent_enumeration() {
    let model = nonuniform_tree();
    let exact = enumeration::enumerate(&model, &[]).expect("enumeration");
    let result = run_bp(&model, &[], settings()).expect("BP");
    assert!(
        result.converged,
        "tree BP should converge: residual {}, status {}",
        result.final_residual, result.convergence_status
    );
    assert!(result.final_residual <= settings().tolerance);
    for (variable, (bp, exact)) in result.marginals.iter().zip(&exact.marginals).enumerate() {
        for (state, (bp, exact)) in bp.iter().zip(exact).enumerate() {
            assert!(
                (bp - exact).abs() < 1e-10,
                "variable {variable} state {state}: BP {bp} vs exact {exact}"
            );
        }
    }
    assert!(result.max_abs_marginal_error.unwrap() < 1e-10);
}

#[test]
fn observations_are_applied_to_the_factor_graph() {
    let model = Model::parse(include_str!("../asia.uai")).expect("asia.uai");
    let case = Case::parse("AD").expect("AD");
    let settings = BpSettings {
        damping: 0.5,
        tolerance: 1e-10,
        max_sweeps: 1000,
    };
    let result = run_bp(&model, &case.observations, settings).expect("BP");
    for &(variable, state) in &case.observations {
        let belief = &result.marginals[variable];
        assert!(
            (belief[state] - 1.0).abs() < 1e-12,
            "observed variable {variable} state {state} belief {belief:?}"
        );
        for (other_state, value) in belief.iter().enumerate() {
            if other_state != state {
                assert!(
                    value.abs() < 1e-12,
                    "observed variable {variable} has mass on {other_state}: {value}"
                );
            }
        }
    }
}

#[test]
fn final_residual_and_beliefs_are_recorded_at_the_same_state() {
    let model = nonuniform_tree();
    let result = run_bp(&model, &[], settings()).expect("BP");
    let last = result.history.last().expect("history");
    assert_eq!(last.sweep, result.message_updates);
    assert_eq!(last.residual, result.final_residual);
    assert_eq!(last.beliefs, result.marginals);
    assert_eq!(last.cumulative_update_work, result.cumulative_update_work);
    assert_eq!(
        result.converged,
        result.final_residual <= result.settings.tolerance
    );
    assert!(!result.history.is_empty());
    assert!(result.history.iter().all(|r| r.cumulative_update_work > 0));
}

#[test]
fn zero_normalization_is_detected_explicitly() {
    let mut zeros = [0.0, 0.0];
    let error = normalize_message(&mut zeros, "test zero message").unwrap_err();
    assert!(
        error.contains("zero/non-finite"),
        "unexpected error: {error}"
    );

    let mut nonfinite = [f64::NAN, 1.0];
    let error = normalize_message(&mut nonfinite, "test non-finite message").unwrap_err();
    assert!(
        error.contains("zero/non-finite"),
        "unexpected error: {error}"
    );
}

#[test]
fn invalid_bp_settings_are_rejected() {
    let model = nonuniform_tree();
    for bad in [
        BpSettings {
            damping: f64::NAN,
            tolerance: 1e-10,
            max_sweeps: 10,
        },
        BpSettings {
            damping: 1.5,
            tolerance: 1e-10,
            max_sweeps: 10,
        },
        BpSettings {
            damping: 0.5,
            tolerance: 0.0,
            max_sweeps: 10,
        },
        BpSettings {
            damping: 0.5,
            tolerance: 1e-10,
            max_sweeps: 0,
        },
    ] {
        assert!(
            run_bp(&model, &[], bad).is_err(),
            "settings should fail: {bad:?}"
        );
    }
}
