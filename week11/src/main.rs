//! `tnsample` command-line entry point.
//!
//! Contract: `tnsample --mode gadgets --seed 2026 --out runs/gadgets`
//! (see `tnsample.design.toml`).  `--mode`, `--seed` and `--out` have no
//! defaults: every run states them explicitly.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::Parser;

use tnsample::{format_table, run_gadgets, MODE_GADGETS};

/// Hard problems as magnets and tensor networks.
#[derive(Debug, Parser)]
#[command(name = "tnsample", version, about)]
struct Cli {
    /// Mode to run; only `gadgets` is implemented so far.
    #[arg(long, value_name = "MODE")]
    mode: String,

    /// Random seed, recorded with the run.
    #[arg(long, value_name = "SEED")]
    seed: u64,

    /// Directory for this run's raw evidence.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.mode != MODE_GADGETS {
        bail!(
            "unknown --mode {:?}; supported modes: {}",
            cli.mode,
            MODE_GADGETS
        );
    }

    let out_text = cli.out.to_string_lossy().into_owned();
    let (report, table) = run_gadgets(cli.seed, &out_text);

    fs::create_dir_all(&cli.out)
        .with_context(|| format!("creating output directory {}", cli.out.display()))?;
    let evidence_path = cli.out.join("run.json");
    let mut json = serde_json::to_string_pretty(&report).context("serializing run.json")?;
    json.push('\n');
    fs::write(&evidence_path, json)
        .with_context(|| format!("writing {}", evidence_path.display()))?;

    print!("{}", format_table(&table));
    eprintln!(
        "tnsample: wrote {} ({} rows, {:.3} ms)",
        evidence_path.display(),
        table.len(),
        report.summary.total_runtime_ms
    );

    Ok(())
}
