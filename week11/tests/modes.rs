//! End-to-end tests for the magnet modes (`plan`, `count`, `sample`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

fn temp_out(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("tnsample-{tag}-{}-{nanos}", std::process::id()))
}

fn run_cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_tnsample"))
        .args(args)
        .output()
        .expect("running tnsample")
}

fn read_report(out: &Path) -> Value {
    let text = std::fs::read_to_string(out.join("run.json")).expect("run.json");
    serde_json::from_str(&text).expect("valid run.json")
}

fn parse_table(stdout: &str) -> Vec<(String, String, String)> {
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines[0], "mode\tmetric\tvalue\truntime_ms");
    lines[1..]
        .iter()
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 4, "bad row: {line}");
            (
                fields[0].to_string(),
                fields[1].to_string(),
                fields[2].to_string(),
            )
        })
        .collect()
}

fn metric<'a>(rows: &'a [(String, String, String)], name: &str) -> &'a str {
    rows.iter()
        .find(|(_, metric, _)| metric == name)
        .map(|(_, _, value)| value.as_str())
        .unwrap_or_else(|| panic!("missing metric {name}"))
}

fn json_count(value: &Value) -> u128 {
    if let Some(number) = value.as_u64() {
        number as u128
    } else if let Some(text) = value.as_str() {
        text.parse().expect("integer count string")
    } else {
        panic!("bad count value: {value}")
    }
}

/// Brute-force `(log Z, ground energy, ground-state count)` from saved evidence.
fn brute_force(report: &Value, beta: f64) -> (f64, i64, u128) {
    let n = report["model"]["num_vars"].as_u64().unwrap() as usize;
    let bonds: Vec<(usize, usize, i64)> = report["model"]["bonds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|bond| {
            (
                bond["u"].as_u64().unwrap() as usize,
                bond["v"].as_u64().unwrap() as usize,
                bond["coupling"].as_i64().unwrap(),
            )
        })
        .collect();
    let fields: Vec<i64> = report["model"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_i64().unwrap())
        .collect();

    let mut z = 0.0f64;
    let mut best = i64::MAX;
    let mut count = 0u128;
    for mask in 0..(1usize << n) {
        let spins: Vec<i8> = (0..n)
            .map(|i| if (mask >> i) & 1 == 1 { 1 } else { -1 })
            .collect();
        let mut energy = 0i64;
        for &(u, v, coupling) in &bonds {
            energy += coupling * (spins[u] as i64) * (spins[v] as i64);
        }
        for (index, &field) in fields.iter().enumerate() {
            energy += field * (spins[index] as i64);
        }
        z += (-beta * (energy as f64)).exp();
        if energy < best {
            best = energy;
            count = 1;
        } else if energy == best {
            count += 1;
        }
    }
    (z.ln(), best, count)
}

#[test]
fn plan_writes_complexity_and_tree_evidence() {
    let out = temp_out("plan");
    let output = run_cli(&[
        "--mode",
        "plan",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
        "--l",
        "3",
        "--p-af",
        "0.3",
        "--order",
        "greedy",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows = parse_table(&stdout);
    assert_eq!(rows.len(), 3);
    assert_eq!(metric(&rows, "num_vars"), "9");
    let tc: f64 = metric(&rows, "tc").parse().unwrap();
    let sc: f64 = metric(&rows, "sc").parse().unwrap();
    assert!(tc.is_finite() && sc.is_finite());

    let report = read_report(&out);
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["mode"], "plan");
    assert_eq!(report["seed"], 2026);
    assert_eq!(report["parameters"]["order"], "greedy");
    assert_eq!(report["model"]["kind"], "lattice");
    assert_eq!(report["network"]["num_vars"], 9);
    assert_eq!(report["plan"]["num_vars"], 9);
    // The leaf count is derived, not stored; count the serialized nodes.
    let nodes = report["plan"]["nodes"].as_array().unwrap();
    let leaves = nodes.iter().filter(|node| node["kind"] == "leaf").count();
    assert_eq!(leaves, 21); // 12 bonds + 9 fields
    let root = report["plan"]["root"].as_u64().unwrap() as usize;
    assert!(nodes[root]["output"].as_array().unwrap().is_empty());
    assert!((report["summary"]["tc"].as_f64().unwrap() - tc).abs() < 1e-12);
    assert!((report["summary"]["sc"].as_f64().unwrap() - sc).abs() < 1e-12);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn count_lattice_matches_independent_brute_force() {
    let out = temp_out("count-lattice");
    let beta = 0.5;
    let output = run_cli(&[
        "--mode",
        "count",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
        "--l",
        "3",
        "--p-af",
        "0.3",
        "--beta",
        "0.5",
        "--order",
        "greedy",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows = parse_table(&stdout);
    let log_z: f64 = metric(&rows, "log_z").parse().unwrap();
    let min_energy: i64 = metric(&rows, "min_energy").parse().unwrap();
    let min_count: u128 = metric(&rows, "min_energy_count").parse().unwrap();

    let report = read_report(&out);
    let (exact_log_z, exact_min, exact_count) = brute_force(&report, beta);
    assert!(
        (log_z - exact_log_z).abs() < 1e-10,
        "{log_z} vs {exact_log_z}"
    );
    assert_eq!(min_energy, exact_min);
    assert_eq!(min_count, exact_count);
    assert!((report["log_z"].as_f64().unwrap() - exact_log_z).abs() < 1e-10);
    assert_eq!(report["min_energy"].as_i64().unwrap(), exact_min);
    assert_eq!(json_count(&report["min_energy_count"]), exact_count);
    // log_scale_sum is the accumulated rescaling, so it must equal log Z here.
    assert!((report["log_scale_sum"].as_f64().unwrap() - exact_log_z).abs() < 1e-10);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn count_bundle_matches_independent_brute_force() {
    let out = temp_out("count-bundle");
    let beta = 0.7;
    let output = run_cli(&[
        "--mode",
        "count",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
        "--input",
        "tests/data/tiny.bundle.json",
        "--beta",
        "0.7",
        "--order",
        "greedy",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = read_report(&out);
    assert_eq!(report["mode"], "count");
    assert_eq!(report["model"]["kind"], "bundle");
    assert_eq!(report["model"]["num_vars"], 3);
    assert_eq!(report["model"]["num_bonds"], 2);
    let (exact_log_z, exact_min, exact_count) = brute_force(&report, beta);
    assert!(
        (report["log_z"].as_f64().unwrap() - exact_log_z).abs() < 1e-12,
        "{} vs {exact_log_z}",
        report["log_z"]
    );
    assert_eq!(report["min_energy"].as_i64().unwrap(), exact_min);
    assert_eq!(json_count(&report["min_energy_count"]), exact_count);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn sample_records_every_draw_and_recomputable_energies() {
    let out = temp_out("sample");
    let n_samples = 40usize;
    let output = run_cli(&[
        "--mode",
        "sample",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
        "--l",
        "2",
        "--p-af",
        "0.5",
        "--beta",
        "0.6",
        "--order",
        "greedy",
        "--samples",
        "40",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows = parse_table(&stdout);
    assert_eq!(metric(&rows, "num_samples"), "40");

    let report = read_report(&out);
    let samples = report["samples"].as_array().unwrap();
    assert_eq!(samples.len(), n_samples);

    // Recompute each energy from the saved model evidence.
    let bonds: Vec<(usize, usize, i64)> = report["model"]["bonds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|bond| {
            (
                bond["u"].as_u64().unwrap() as usize,
                bond["v"].as_u64().unwrap() as usize,
                bond["coupling"].as_i64().unwrap(),
            )
        })
        .collect();
    let fields: Vec<i64> = report["model"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_i64().unwrap())
        .collect();
    let mut energies = Vec::new();
    for sample in samples {
        let spins: Vec<i8> = sample["spins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_i64().unwrap() as i8)
            .collect();
        assert_eq!(spins.len(), 4);
        assert!(spins.iter().all(|&spin| spin == 1 || spin == -1));
        let mut energy = 0i64;
        for &(u, v, coupling) in &bonds {
            energy += coupling * (spins[u] as i64) * (spins[v] as i64);
        }
        for (index, &field) in fields.iter().enumerate() {
            energy += field * (spins[index] as i64);
        }
        assert_eq!(sample["energy"].as_i64().unwrap(), energy);
        energies.push(energy);
    }
    let mean = energies.iter().sum::<i64>() as f64 / energies.len() as f64;
    let min = *energies.iter().min().unwrap();
    let max = *energies.iter().max().unwrap();
    assert!((report["summary"]["mean_energy"].as_f64().unwrap() - mean).abs() < 1e-12);
    assert_eq!(report["summary"]["min_energy"].as_i64().unwrap(), min);
    assert_eq!(report["summary"]["max_energy"].as_i64().unwrap(), max);
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn count_is_invariant_across_planner_runs() {
    // omeco may choose a different tree between runs, but log Z and the ground
    // state are properties of the model, not of the tree.
    let run = |tag: &str| {
        let out = temp_out(tag);
        let output = run_cli(&[
            "--mode",
            "count",
            "--seed",
            "2026",
            "--out",
            out.to_str().unwrap(),
            "--l",
            "3",
            "--p-af",
            "0.3",
            "--beta",
            "0.5",
            "--order",
            "treesa",
        ]);
        assert!(
            output.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = read_report(&out);
        std::fs::remove_dir_all(&out).ok();
        report
    };
    let a = run("count-invariant-a");
    let b = run("count-invariant-b");
    assert!(
        (a["log_z"].as_f64().unwrap() - b["log_z"].as_f64().unwrap()).abs() < 1e-9,
        "{} vs {}",
        a["log_z"],
        b["log_z"]
    );
    assert_eq!(a["min_energy"], b["min_energy"]);
    assert_eq!(a["min_energy_count"], b["min_energy_count"]);
}

#[test]
fn rejects_bad_or_missing_mode_arguments() {
    let out = temp_out("bad-args");
    let out = out.to_str().unwrap();

    // Both network specifications.
    assert!(!run_cli(&[
        "--mode",
        "plan",
        "--seed",
        "1",
        "--out",
        out,
        "--l",
        "2",
        "--p-af",
        "0.1",
        "--input",
        "tests/data/tiny.bundle.json",
    ])
    .status
    .success());

    // Missing --p-af with --l.
    assert!(
        !run_cli(&["--mode", "plan", "--seed", "1", "--out", out, "--l", "2",])
            .status
            .success()
    );

    // count without --beta.
    assert!(!run_cli(&[
        "--mode", "count", "--seed", "1", "--out", out, "--l", "2", "--p-af", "0.1",
    ])
    .status
    .success());

    // sample without --samples.
    assert!(!run_cli(&[
        "--mode", "sample", "--seed", "1", "--out", out, "--l", "2", "--p-af", "0.1", "--beta",
        "0.5",
    ])
    .status
    .success());

    // Unknown order.
    assert!(!run_cli(&[
        "--mode", "plan", "--seed", "1", "--out", out, "--l", "2", "--p-af", "0.1", "--order",
        "random",
    ])
    .status
    .success());

    // Gadgets rejects magnet arguments.
    assert!(
        !run_cli(&["--mode", "gadgets", "--seed", "1", "--out", out, "--beta", "0.5",])
            .status
            .success()
    );
}

#[test]
fn gadgets_mode_is_preserved() {
    let out = temp_out("gadgets");
    let output = run_cli(&[
        "--mode",
        "gadgets",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let rows = parse_table(&stdout);
    assert_eq!(rows.len(), 52);
    let report = read_report(&out);
    assert_eq!(report["mode"], "gadgets");
    assert_eq!(report["summary"]["gate_state_count"], 36);
    assert_eq!(report["summary"]["circuit_state_count"], 16);
    std::fs::remove_dir_all(&out).ok();
}
