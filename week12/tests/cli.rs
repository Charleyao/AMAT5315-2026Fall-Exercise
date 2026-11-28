//! End-to-end test of the `branchopt` binary contract from the design file.

use std::process::Command;

#[test]
fn cli_gap_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("gap");
    let output = Command::new(env!("CARGO_BIN_EXE_branchopt"))
        .args([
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
        ])
        .output()
        .unwrap();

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
fn cli_rejects_unknown_mode() {
    let dir = tempfile::tempdir().unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_branchopt"))
        .args([
            "--mode",
            "bnb",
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
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("not implemented"), "stderr: {stderr}");
}
