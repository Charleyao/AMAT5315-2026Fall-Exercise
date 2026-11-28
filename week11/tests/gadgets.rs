//! End-to-end tests for the `tnsample --mode gadgets` CLI.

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

fn run_gadgets(out: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_tnsample"))
        .args([
            "--mode",
            "gadgets",
            "--seed",
            "2026",
            "--out",
            out.to_str().unwrap(),
        ])
        .output()
        .expect("running tnsample")
}

#[test]
fn cli_writes_the_table_and_full_precision_evidence() {
    let out = temp_out("e2e");
    let output = run_gadgets(&out);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines[0], "mode\tmetric\tvalue\truntime_ms");
    assert_eq!(lines.len(), 53, "header + 52 enumerated rows");

    // Every row has the four designed columns.
    let mut seen = std::collections::BTreeMap::new();
    for line in &lines[1..] {
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 4, "bad row: {line}");
        assert_eq!(fields[0], "gadgets");
        let value: f64 = fields[2].parse().unwrap();
        let _runtime: f64 = fields[3].parse().unwrap();
        seen.insert(fields[1].to_string(), value);
    }
    assert_eq!(seen.get("AND(0,0,0)"), Some(&-3.0));
    assert_eq!(seen.get("AND(0,0,1)"), Some(&9.0));
    assert_eq!(seen.get("OR(1,1,0)"), Some(&9.0));
    assert_eq!(seen.get("NOT(0,1)"), Some(&-1.0));
    assert_eq!(seen.get("XOR(1,1,0)"), Some(&-4.0));
    assert_eq!(seen.get("XOR(0,0,1)"), Some(&-2.0));
    assert_eq!(seen.get("CIRCUIT(0,0,0,1)"), Some(&-5.0));

    // run.json is full-precision evidence, not just the stdout table.
    let evidence_path = out.join("run.json");
    let text = std::fs::read_to_string(&evidence_path).unwrap();
    let report: Value = serde_json::from_str(&text).unwrap();

    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["mode"], "gadgets");
    assert_eq!(report["seed"], 2026);
    assert_eq!(report["parameters"]["seed"], 2026);
    assert_eq!(report["parameters"]["mode"], "gadgets");
    assert_eq!(report["parameters"]["out"], out.to_str().unwrap());

    assert_eq!(report["gates"].as_array().unwrap().len(), 7);
    assert_eq!(report["summary"]["gate_state_count"], 36);
    assert_eq!(report["summary"]["circuit_state_count"], 16);
    assert_eq!(report["summary"]["table_row_count"], 52);
    assert_eq!(report["summary"]["circuit_ground_state_energy"], -5.0);
    assert_eq!(report["summary"]["circuit_ground_state_count"], 3);

    // XOR stores which helper spin achieves each reported minimum.
    let xor = report["gates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["name"] == "XOR")
        .unwrap();
    assert_eq!(xor["states"].as_array().unwrap().len(), 8);
    for state in xor["states"].as_array().unwrap() {
        assert!(state["argmin_helper"].as_u64().is_some());
    }

    // The circuit evidence has all 16 states.
    let circuit_states = report["circuit"]["states"].as_array().unwrap();
    assert_eq!(circuit_states.len(), 16);
    let ground: Vec<&Value> = circuit_states
        .iter()
        .filter(|s| s["energy"] == -5.0)
        .collect();
    assert_eq!(ground.len(), 3);

    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn cli_requires_mode_seed_and_out() {
    for missing in ["--mode", "--seed", "--out"] {
        let mut args: Vec<&str> = vec!["--mode", "gadgets", "--seed", "1", "--out", "/tmp/x"];
        // Drop the flag and, if it takes a value, that value.
        if let Some(pos) = args.iter().position(|a| *a == missing) {
            args.remove(pos);
            args.remove(pos);
        }
        let output = Command::new(env!("CARGO_BIN_EXE_tnsample"))
            .args(&args)
            .output()
            .expect("running tnsample");
        assert!(
            !output.status.success(),
            "missing {missing} should fail, got success"
        );
    }
}

#[test]
fn cli_rejects_unknown_mode() {
    let out = temp_out("unknown");
    let output = Command::new(env!("CARGO_BIN_EXE_tnsample"))
        .args([
            "--mode",
            "not-a-mode",
            "--seed",
            "1",
            "--out",
            out.to_str().unwrap(),
        ])
        .output()
        .expect("running tnsample");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown --mode"), "stderr: {stderr}");
    assert!(!out.exists(), "failed run must not create output");
}
