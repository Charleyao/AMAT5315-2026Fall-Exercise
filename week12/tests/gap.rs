//! Tests for the generator, the LP/MILP models, and the `gap` run evidence.

use branchopt::instance::Instance;
use branchopt::model;
use branchopt::splitmix::SplitMix64;
use branchopt::{format_table, run_gap, GapParams, SCHEMA};

#[test]
fn splitmix_matches_reference_vectors() {
    let mut rng = SplitMix64::new(0);
    let got: Vec<u64> = (0..5).map(|_| rng.next_u64()).collect();
    assert_eq!(
        got,
        vec![
            0xE220_A839_7B1D_CDAF,
            0x6E78_9E6A_A1B9_65F4,
            0x06C4_5D18_8009_454F,
            0xF88B_B8A8_724C_81EC,
            0x1B39_896A_51A8_749B,
        ]
    );
}

#[test]
fn instance_state_is_first_return_value() {
    // The design says: state = first next() of the generator seeded with
    // seed XOR (id * constant).  The returned value becomes the new state.
    let seed: u64 = 2026;
    for id in 0..4u64 {
        let mut seeder = SplitMix64::new(seed ^ id.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let state = seeder.next_u64();
        let mut expected = SplitMix64::new(state);
        let mut got = SplitMix64::for_instance(seed, id);
        for _ in 0..8 {
            assert_eq!(expected.next_u64(), got.next_u64(), "id {id}");
        }
    }
}

#[test]
fn generator_is_deterministic_and_structural() {
    let n = 22;
    let m = 52;
    let min_degree = 2.min(n - 1);
    for id in 0..4 {
        let a = Instance::generate(2026, id, n, m).unwrap();
        let b = Instance::generate(2026, id, n, m).unwrap();
        assert_eq!(a, b, "same seed and id must reproduce the instance");

        assert_eq!(a.n, n);
        assert_eq!(a.bonds.len(), m);
        assert_eq!(a.fields.len(), n);
        assert!(a.fields.iter().all(|h| (-1..=1).contains(h)));
        assert!(a.bonds.iter().all(|b| b.u < b.v && (b.j == 1 || b.j == -1)));

        let mut pairs: Vec<(usize, usize)> = a.bonds.iter().map(|b| (b.u, b.v)).collect();
        let sorted = {
            let mut s = pairs.clone();
            s.sort();
            s
        };
        assert_eq!(pairs, sorted, "bonds must be sorted lexicographically");
        pairs.dedup();
        assert_eq!(pairs.len(), m, "bonds must be unique");

        let mut degree = vec![0usize; n];
        for b in &a.bonds {
            degree[b.u] += 1;
            degree[b.v] += 1;
        }
        assert!(
            degree.iter().all(|d| *d >= min_degree),
            "degrees: {degree:?}"
        );
    }

    let other_seed = Instance::generate(2027, 0, n, m).unwrap();
    assert_ne!(Instance::generate(2026, 0, n, m).unwrap(), other_seed);
    let other_id = Instance::generate(2026, 1, n, m).unwrap();
    assert_ne!(Instance::generate(2026, 0, n, m).unwrap(), other_id);
}

#[test]
fn square_benchmark_matches_design() {
    let report = model::square().unwrap();
    // The relaxation is weak here: x_i = 1/2 and z_e = 1 for the three
    // positive bonds attain the trivial bound -4, while the integer optimum
    // is -2.  Nearest rounding gives x = 1 (spin -1) everywhere, energy +2.
    assert!((report.lp_energy + 4.0).abs() < 1e-6, "{report:?}");
    // x_i = 1/2 means the relaxed spins 1 - 2x_i are all zero.
    assert!(report.lp_spins.iter().all(|s| s.abs() < 1e-9), "{report:?}");
    assert!((report.integer_energy + 2.0).abs() < 1e-6, "{report:?}");
    assert!((report.rounded_energy - 2.0).abs() < 1e-6, "{report:?}");
    for s in &report.integer_spins {
        assert!((*s - 1.0).abs() < 1e-9 || (*s + 1.0).abs() < 1e-9);
    }
    assert!(report.rounded_spins.iter().all(|s| (*s + 1.0).abs() < 1e-9));
}

#[test]
fn workshop_benchmark_matches_hand_calculation() {
    let report = model::workshop().unwrap();
    assert!((report.lp_value - 83.0 / 3.0).abs() < 1e-6, "{report:?}");
    assert!((report.lp_x[0] - 7.0 / 3.0).abs() < 1e-6, "{report:?}");
    assert!((report.lp_x[1] - 8.0 / 3.0).abs() < 1e-6, "{report:?}");
    assert_eq!(report.rounded_x, vec![2.0, 3.0]);
    assert!(!report.rounded_feasible, "4*2 + 7*3 = 29 > 28");
    assert_eq!(report.integer_x, vec![3.0, 2.0]);
    assert!((report.integer_value - 27.0).abs() < 1e-6, "{report:?}");
}

#[test]
fn lp_bounds_and_rounding_sanity() {
    for id in 0..3 {
        let inst = Instance::generate(11, id, 12, 18).unwrap();
        let lp = model::solve_spinglass(&inst, false).unwrap();
        let milp = model::solve_spinglass(&inst, true).unwrap();

        assert!(
            lp.energy <= milp.energy + 1e-6,
            "LP bound {} must not exceed integer optimum {}",
            lp.energy,
            milp.energy
        );
        // The reported MILP energy must agree with the Ising energy of its spins.
        let spins = Instance::spins_from_x(&milp.x);
        let recomputed = inst.energy_spins(&spins);
        assert!(
            (recomputed - milp.energy).abs() < 1e-6,
            "{recomputed} vs {}",
            milp.energy
        );
        // Nearest rounding is always feasible for an Ising model.
        let rounded = Instance::rounded_spins_from_x(&lp.x);
        let rounded_energy = inst.energy_spins(&rounded);
        assert!(rounded_energy >= milp.energy - 1e-6);
    }
}

#[test]
fn run_gap_writes_table_and_run_json() {
    let dir = tempfile::tempdir().unwrap();
    let params = GapParams {
        spins: 8,
        edges: 10,
        count: 3,
    };
    let rows = run_gap(params, 3, dir.path()).unwrap();

    let table = format_table(&rows);
    assert_eq!(
        table.lines().next().unwrap(),
        "mode\tmetric\tvalue\truntime_ms"
    );
    for line in table.lines().skip(1) {
        assert_eq!(line.split('\t').count(), 4, "row: {line}");
    }
    for metric in [
        "square.lp_energy",
        "square.integer_energy",
        "workshop.lp_value",
        "workshop.integer_value",
        "mean_gap",
        "max_gap",
        "mean_excess",
    ] {
        assert!(rows.iter().any(|r| r.metric == metric), "missing {metric}");
    }
    assert!(rows.iter().all(|r| r.mode == "gap"));

    let raw = std::fs::read_to_string(dir.path().join("run.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(json["schema"], SCHEMA);
    assert_eq!(json["mode"], "gap");
    assert_eq!(json["seed"], 3);
    assert_eq!(json["parameters"]["spins"], 8);
    assert_eq!(json["parameters"]["edges"], 10);
    assert_eq!(json["parameters"]["count"], 3);
    assert_eq!(json["highs"]["presolve"], false);
    assert_eq!(json["highs"]["threads"], 1);
    let instances = json["instances"].as_array().unwrap();
    assert_eq!(instances.len(), 3);
    for (id, inst) in instances.iter().enumerate() {
        assert_eq!(inst["id"], id);
        // Phase 1 of the generator guarantees degree >= 2, so |E| can exceed
        // the requested m on small instances; the target is a lower bound.
        assert!(inst["bonds"].as_array().unwrap().len() >= 10);
        assert!(inst["gap"].as_f64().unwrap() >= -1e-9);
        assert!(inst["excess"].as_f64().unwrap() >= -1e-9);
    }
}
