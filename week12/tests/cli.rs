//! End-to-end tests of the `branchopt` binary contract from the design file.

use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_branchopt"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn cli_gap_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("gap");
    let output = run(&[
        "--mode",
        "gap",
        "--spins",
        "6",
        "--edges",
        "8",
        "--count",
        "2",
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
    assert_eq!(
        stdout.lines().next().unwrap(),
        "mode\tmetric\tvalue\truntime_ms"
    );
    for line in stdout.lines().skip(1) {
        assert_eq!(line.split('\t').count(), 4, "row: {line}");
        assert!(line.starts_with("gap\t"), "row: {line}");
    }
    assert!(out.join("run.json").is_file());
}

#[test]
fn cli_bnb_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bnb");
    let output = run(&[
        "--mode",
        "bnb",
        "--policy",
        "strong",
        "--spins",
        "12",
        "--edges",
        "20",
        "--count",
        "2",
        "--seed",
        "5",
        "--out",
        out.to_str().unwrap(),
    ]);

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        stdout.lines().next().unwrap(),
        "mode\tmetric\tvalue\truntime_ms"
    );
    for line in stdout.lines().skip(1) {
        assert_eq!(line.split('\t').count(), 4, "row: {line}");
        assert!(line.starts_with("bnb\t"), "row: {line}");
    }

    let raw = std::fs::read_to_string(out.join("run.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(json["mode"], "bnb");
    assert_eq!(json["parameters"]["policy"], "strong");
    assert_eq!(json["workshop_trace"]["nodes"].as_array().unwrap().len(), 3);
    assert_eq!(json["instances"].as_array().unwrap().len(), 2);
}

#[test]
fn cli_bnb_requires_policy() {
    let dir = tempfile::tempdir().unwrap();
    let output = run(&[
        "--mode",
        "bnb",
        "--spins",
        "12",
        "--edges",
        "20",
        "--count",
        "1",
        "--seed",
        "1",
        "--out",
        dir.path().to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("requires --policy"), "stderr: {stderr}");
}

#[test]
fn cli_bnb_rejects_neural_policy() {
    let dir = tempfile::tempdir().unwrap();
    let output = run(&[
        "--mode",
        "bnb",
        "--policy",
        "neural",
        "--spins",
        "12",
        "--edges",
        "20",
        "--count",
        "1",
        "--seed",
        "1",
        "--out",
        dir.path().to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(
        stderr.contains("only available through --mode eval"),
        "stderr: {stderr}"
    );
}

#[test]
fn cli_rejects_unknown_mode() {
    let dir = tempfile::tempdir().unwrap();
    let output = run(&[
        "--mode",
        "bogus",
        "--spins",
        "6",
        "--edges",
        "8",
        "--count",
        "1",
        "--seed",
        "1",
        "--out",
        dir.path().to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("unknown --mode"), "stderr: {stderr}");
}

#[test]
fn cli_bnb_export_labels_writes_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("bnb");
    let output = run(&[
        "--mode",
        "bnb",
        "--policy",
        "strong",
        "--spins",
        "12",
        "--edges",
        "20",
        "--count",
        "2",
        "--seed",
        "2026",
        "--export-labels",
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dataset: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("dataset.json")).unwrap()).unwrap();
    assert_eq!(dataset["schema"], "branchopt/labels@1");
    assert_eq!(dataset["features"].as_array().unwrap().len(), 12);
    assert!(!dataset["nodes"].as_array().unwrap().is_empty());
}

#[test]
fn cli_export_labels_requires_bnb_strong() {
    let dir = tempfile::tempdir().unwrap();
    let base = [
        "--spins",
        "12",
        "--edges",
        "20",
        "--count",
        "1",
        "--seed",
        "1",
        "--export-labels",
    ];

    // gap mode rejects the flag
    let mut args = vec!["--mode", "gap"];
    args.extend(base);
    args.extend(["--out", dir.path().to_str().unwrap()]);
    let output = run(&args);
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("only valid with --mode bnb"),);

    // bnb with most-frac has no child gains
    let mut args = vec!["--mode", "bnb", "--policy", "most-frac"];
    args.extend(base);
    args.extend(["--out", dir.path().to_str().unwrap()]);
    let output = run(&args);
    assert!(!output.status.success());
    assert!(String::from_utf8(output.stderr)
        .unwrap()
        .contains("requires --policy strong"),);
}

#[test]
fn cli_eval_requires_model() {
    let dir = tempfile::tempdir().unwrap();
    let output = run(&[
        "--mode",
        "eval",
        "--spins",
        "6",
        "--edges",
        "8",
        "--count",
        "1",
        "--seed",
        "1",
        "--out",
        dir.path().to_str().unwrap(),
    ]);
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("requires --model"), "stderr: {stderr}");
}

#[test]
fn cli_eval_end_to_end_when_model_exists() {
    // The trained model lives in the ignored artifacts/ directory; skip when
    // this checkout has not produced it yet.
    let dataset_model = std::path::Path::new("artifacts/model.json");
    if !dataset_model.exists() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("eval");
    let output = run(&[
        "--mode",
        "eval",
        "--model",
        dataset_model.to_str().unwrap(),
        "--spins",
        "12",
        "--edges",
        "20",
        "--count",
        "2",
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
    assert_eq!(
        stdout.lines().next().unwrap(),
        "mode\tmetric\tvalue\truntime_ms"
    );
    for line in stdout.lines().skip(1) {
        assert_eq!(line.split('\t').count(), 4, "row: {line}");
        assert!(line.starts_with("eval\t"), "row: {line}");
    }
    let run: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["mode"], "eval");
    assert_eq!(run["parity"]["passed"], true);
    assert_eq!(run["policies"].as_array().unwrap().len(), 3);
}
