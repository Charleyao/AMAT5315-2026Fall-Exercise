//! End-to-end tests for the N-queens carry network.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

fn temp_out(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("tnsample-nq-{tag}-{}-{nanos}", std::process::id()))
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

fn board_is_valid(bits: &[i64], n: usize) -> bool {
    let at = |r: usize, c: usize| bits[r * n + c];
    for r in 0..n {
        if (0..n).map(|c| at(r, c)).sum::<i64>() != 1 {
            return false;
        }
    }
    for c in 0..n {
        if (0..n).map(|r| at(r, c)).sum::<i64>() != 1 {
            return false;
        }
    }
    for diagonal in 0..(2 * n - 1) {
        let mut first = 0;
        let mut second = 0;
        for r in 0..n {
            for c in 0..n {
                if at(r, c) == 1 {
                    if c + n - 1 - r == diagonal {
                        first += 1;
                    }
                    if r + c == diagonal {
                        second += 1;
                    }
                }
            }
        }
        if first > 1 || second > 1 {
            return false;
        }
    }
    true
}

#[test]
fn plan_cli_reports_the_nqueens_tree() {
    let out = temp_out("plan");
    let output = run_cli(&[
        "--mode",
        "plan",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
        "--n",
        "4",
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
    assert_eq!(metric(&rows, "n"), "4");
    assert_eq!(metric(&rows, "num_vars"), "102");
    let tc: f64 = metric(&rows, "tc").parse().unwrap();
    let sc: f64 = metric(&rows, "sc").parse().unwrap();
    assert!(tc.is_finite() && sc.is_finite());

    let report = read_report(&out);
    assert_eq!(report["mode"], "plan");
    assert_eq!(report["network"]["kind"], "nqueens");
    assert_eq!(report["network"]["n"], 4);
    assert_eq!(report["network"]["num_vars"], 102);
    let nodes = report["plan"]["nodes"].as_array().unwrap();
    let leaves = nodes.iter().filter(|node| node["kind"] == "leaf").count();
    assert_eq!(leaves, 94);
    let root = report["plan"]["root"].as_u64().unwrap() as usize;
    assert!(nodes[root]["output"].as_array().unwrap().is_empty());
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn count_cli_matches_known_nqueens_counts() {
    for (n, want) in [(1u64, 1u64), (2, 0), (3, 0), (4, 2), (5, 10), (6, 4)] {
        let out = temp_out(&format!("count-{n}"));
        let n_text = n.to_string();
        let output = run_cli(&[
            "--mode",
            "count",
            "--seed",
            "2026",
            "--out",
            out.to_str().unwrap(),
            "--n",
            &n_text,
            "--order",
            "greedy",
        ]);
        assert!(
            output.status.success(),
            "N={n}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let rows = parse_table(&stdout);
        assert_eq!(metric(&rows, "n"), n_text);
        assert_eq!(metric(&rows, "board_count"), want.to_string(), "N={n}");
        let report = read_report(&out);
        assert_eq!(report["network"]["kind"], "nqueens");
        assert_eq!(report["network"]["n"], n);
        assert_eq!(report["board_count"].as_u64().unwrap(), want, "N={n}");
        std::fs::remove_dir_all(&out).ok();
    }
}

#[test]
fn sample_cli_draws_valid_boards() {
    let out = temp_out("sample");
    let output = run_cli(&[
        "--mode",
        "sample",
        "--seed",
        "2026",
        "--out",
        out.to_str().unwrap(),
        "--n",
        "5",
        "--samples",
        "300",
        "--order",
        "greedy",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = read_report(&out);
    assert_eq!(report["network"]["kind"], "nqueens");
    assert_eq!(report["board_count"].as_u64().unwrap(), 10);
    let samples = report["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 300);
    for sample in samples {
        let bits: Vec<i64> = sample["bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_i64().unwrap())
            .collect();
        let rows: Vec<usize> = sample["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(bits.len(), 25);
        assert!(board_is_valid(&bits, 5));
        for (r, &c) in rows.iter().enumerate() {
            assert_eq!(bits[r * 5 + c], 1);
        }
    }
    std::fs::remove_dir_all(&out).ok();
}

#[test]
fn nqueens_rejects_conflicting_arguments_and_empty_boards() {
    let out = temp_out("bad");
    let out_text = out.to_str().unwrap();

    // --n with an open lattice.
    assert!(!run_cli(&[
        "--mode", "count", "--seed", "1", "--out", out_text, "--n", "4", "--l", "2", "--p-af",
        "0.1",
    ])
    .status
    .success());

    // --n with a bundle.
    assert!(!run_cli(&[
        "--mode",
        "plan",
        "--seed",
        "1",
        "--out",
        out_text,
        "--n",
        "4",
        "--input",
        "tests/data/tiny.bundle.json",
    ])
    .status
    .success());

    // --n with a temperature.
    assert!(!run_cli(&[
        "--mode", "count", "--seed", "1", "--out", out_text, "--n", "4", "--beta", "0.5",
    ])
    .status
    .success());

    // Sample without --samples.
    assert!(
        !run_cli(&["--mode", "sample", "--seed", "1", "--out", out_text, "--n", "4",])
            .status
            .success()
    );

    // N=2 has no valid boards, so sampling must fail (count still returns 0).
    assert!(!run_cli(&[
        "--mode",
        "sample",
        "--seed",
        "1",
        "--out",
        out_text,
        "--n",
        "2",
        "--samples",
        "10",
    ])
    .status
    .success());
    assert!(!out.exists(), "a failed sample run must not create output");
}
