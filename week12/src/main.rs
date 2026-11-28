//! `branchopt` command-line entry point.
//!
//! Contract: `branchopt --mode gap --spins 22 --edges 52 --count 16 \
//!            --seed 2026 --out artifacts/gap`
//! (see `branchopt.design.toml`).

use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::Parser;

use branchopt::{format_table, run_gap, GapParams, MODE_GAP};

/// Spin-glass integer programs and branching rules.
#[derive(Debug, Parser)]
#[command(name = "branchopt", version, about)]
struct Cli {
    /// Study mode: gap | bnb | eval.
    #[arg(long, value_name = "MODE")]
    mode: String,

    /// Number of spins n of each random instance.
    #[arg(long, value_name = "N")]
    spins: usize,

    /// Number of undirected bonds m of each random instance.
    #[arg(long, value_name = "M")]
    edges: usize,

    /// Number of random instances, numbered 0 to count - 1.
    #[arg(long, value_name = "COUNT")]
    count: usize,

    /// Random seed, recorded with the run.
    #[arg(long, value_name = "SEED")]
    seed: u64,

    /// Directory for this run's raw evidence.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.mode != MODE_GAP {
        bail!(
            "unknown --mode {:?}; supported modes: {} (bnb and eval are not implemented yet)",
            cli.mode,
            MODE_GAP
        );
    }

    let params = GapParams {
        spins: cli.spins,
        edges: cli.edges,
        count: cli.count,
    };
    let rows = run_gap(params, cli.seed, &cli.out)?;
    print!("{}", format_table(&rows));
    Ok(())
}
