use infer::case::Case;
use infer::enumeration;
use infer::network;
use infer::uai::Model;
use infer::validation;

fn model() -> Model {
    Model::parse(include_str!("../asia.uai")).expect("asia.uai should parse")
}

#[test]
fn uai_parser_preserves_scopes_and_values() {
    let model = model();
    assert_eq!(model.dims, vec![2; 8]);
    assert_eq!(model.factors.len(), 8);
    assert_eq!(
        model
            .factors
            .iter()
            .map(|f| f.vars.clone())
            .collect::<Vec<_>>(),
        vec![
            vec![0],
            vec![1, 0],
            vec![2],
            vec![3, 2],
            vec![4, 2],
            vec![5, 3, 1],
            vec![6, 5],
            vec![7, 5, 4],
        ]
    );
    assert_eq!(model.factors[0].values, vec![0.01, 0.99]);
    assert_eq!(model.factors[1].values, vec![0.05, 0.01, 0.95, 0.99]);
    assert_eq!(
        model.factors[5].values,
        vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        model.factors[7].values,
        vec![0.9, 0.7, 0.8, 0.1, 0.1, 0.3, 0.2, 0.9]
    );
}

#[test]
fn uai_indexing_has_last_scope_variable_fastest() {
    let model = model();
    let mut assignment = vec![0usize; 8];

    // Factor 1 is P(T|A) with scope [T, A]; A changes fastest.
    assignment[0] = 0; // A = yes
    assignment[1] = 0; // T = yes
    assert_eq!(model.factors[1].value(&model.dims, &assignment), 0.05);
    assignment[0] = 1; // A = no
    assignment[1] = 0; // T = yes
    assert_eq!(model.factors[1].value(&model.dims, &assignment), 0.01);
    assignment[0] = 0; // A = yes
    assignment[1] = 1; // T = no
    assert_eq!(model.factors[1].value(&model.dims, &assignment), 0.95);
    assignment[0] = 1; // A = no
    assignment[1] = 1; // T = no
    assert_eq!(model.factors[1].value(&model.dims, &assignment), 0.99);

    // Factor 5 is P(E|L,T) with scope [E, L, T]; T changes fastest.
    let factor = &model.factors[5];
    for e in 0..2 {
        for l in 0..2 {
            for t in 0..2 {
                assignment[5] = e;
                assignment[3] = l;
                assignment[1] = t;
                let both_no = usize::from(l == 1 && t == 1);
                let expected = if e == both_no { 1.0 } else { 0.0 };
                assert_eq!(factor.value(&model.dims, &assignment), expected);
            }
        }
    }
}

#[test]
fn tensor_conversion_keeps_uai_value_order_with_reversed_axes() {
    let factor = infer::uai::Factor {
        vars: vec![1, 0],
        values: vec![10.0, 20.0, 30.0, 40.0],
    };
    let tensor = factor.to_tensor(&[2, 2]).expect("tensor");
    // Reversed axes are [A=0, T=1], so the column-major buffer is indexed by
    // a + 2*t and must equal the original UAI row-major buffer.
    assert_eq!(tensor.shape(), &[2, 2]);
    assert_eq!(tensor.as_slice::<f64>().unwrap(), &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(factor.tensor_labels(), vec!['a', 'b']);
}

#[test]
fn contraction_matches_independent_enumeration_for_all_cases() {
    let model = model();
    for name in ["prior", "AD", "ADX"] {
        let case = Case::parse(name).expect("case");
        let contracted = network::infer(&model, &case.observations).expect("contraction");
        let enumerated = enumeration::enumerate(&model, &case.observations).expect("enumeration");
        let comparison = enumeration::compare(&enumerated, &contracted);
        assert!(
            comparison.max_abs_marginal_error < 1e-10,
            "{name}: marginal error {}",
            comparison.max_abs_marginal_error
        );
        assert!(
            comparison.relative_evidence_mass_error < 1e-10,
            "{name}: evidence error {}",
            comparison.relative_evidence_mass_error
        );
        assert!(
            comparison.max_abs_joint_error < 1e-10,
            "{name}: joint error {}",
            comparison.max_abs_joint_error
        );

        let (marginal_error, joint_error) =
            enumeration::normalization_errors(&contracted.marginals, &contracted.joint_t_l);
        assert!(
            marginal_error < 1e-12,
            "{name}: marginal normalization {marginal_error}"
        );
        assert!(
            joint_error < 1e-12,
            "{name}: joint normalization {joint_error}"
        );
    }
}

#[test]
fn prior_has_unit_evidence_mass_and_expected_disease_marginals() {
    let model = model();
    let result = network::infer(&model, &[]).expect("prior");
    assert!((result.evidence_mass - 1.0).abs() < 1e-15);

    let expected = [
        (0, 0.01),       // A
        (1, 0.0104),     // T
        (2, 0.5),        // S
        (3, 0.055),      // L
        (4, 0.45),       // B
        (5, 0.064828),   // E
        (6, 0.11029004), // X
        (7, 0.4359706),  // D
    ];
    for (variable, probability) in expected {
        assert!(
            (result.marginals[variable][0] - probability).abs() < 1e-14,
            "variable {variable}: {} != {probability}",
            result.marginals[variable][0]
        );
    }
}

#[test]
fn tensor_validation_matches_analytic_values() {
    let validation = validation::validate().expect("validation");
    assert_eq!(validation.matrix.ab, [[4.0, 4.0], [10.0, 8.0]]);
    assert!((validation.matrix.trace_ab - 12.0).abs() < 1e-12);

    let _beta = 0.5f64;
    let expected_z = 2.0 * (1.5f64).exp() + 6.0 * (-0.5f64).exp();
    assert!(
        (validation.ising.partition_function - expected_z).abs() < 1e-12,
        "Z: {} != {expected_z}",
        validation.ising.partition_function
    );
    // <s0 s1> = [2 e^{1.5} + 2 e^{-0.5} - 4 e^{-0.5}] / Z
    let expected_c = (2.0 * (1.5f64).exp() - 2.0 * (-0.5f64).exp()) / expected_z;
    assert!(
        (validation.ising.nearest_neighbor_correlation - expected_c).abs() < 1e-12,
        "C: {} != {expected_c}",
        validation.ising.nearest_neighbor_correlation
    );
    assert!(validation.ising.magnetization.abs() < 1e-12);
}
