//! `branchopt` command-line entry point.
//!
//! Contract (see `branchopt.design.toml`):
//!   branchopt --mode gap --spins 22 --edges 52 --count 16 --seed 2026 \
//!             --out artifacts/gap
//!   branchopt --mode bnb --policy most-frac --spins 22 --edges 52 \
//!             --count 16 --seed 2026 --out artifacts/bnb-most-frac

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use clap::Parser;

use branchopt::{
    format_table, run_bnb, run_eval, run_gap, BnbParams, EvalParams, GapParams, Policy, MODE_BNB,
    MODE_EVAL, MODE_GAP,
};

/// Spin-glass integer programs and branching rules.
#[derive(Debug, Parser)]
#[command(name = "branchopt", version, about)]
struct Cli {
    /// Study mode: gap | bnb | eval.
    #[arg(long, value_name = "MODE")]
    mode: String,

    /// Branching rule for --mode bnb: most-frac | strong.
    #[arg(long, value_name = "POLICY")]
    policy: Option<String>,

    /// Record Strong Branching training data in <out>/dataset.json (bnb only).
    #[arg(long)]
    export_labels: bool,

    /// Network weights from train_branch.py (eval only).
    #[arg(long, value_name = "FILE")]
    model: Option<PathBuf>,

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

    let rows = match cli.mode.as_str() {
        MODE_GAP => {
            if cli.policy.is_some() {
                bail!("--policy is only valid with --mode bnb");
            }
            if cli.export_labels {
                bail!("--export-labels is only valid with --mode bnb --policy strong");
            }
            if cli.model.is_some() {
                bail!("--model is only valid with --mode eval");
            }
            let params = GapParams {
                spins: cli.spins,
                edges: cli.edges,
                count: cli.count,
            };
            run_gap(params, cli.seed, &cli.out)?
        }
        MODE_BNB => {
            if cli.model.is_some() {
                bail!("--model is only valid with --mode eval");
            }
            let raw = cli
                .policy
                .as_deref()
                .ok_or_else(|| anyhow!("--mode bnb requires --policy <most-frac|strong>"))?;
            let policy = Policy::parse(raw)?;
            let params = BnbParams {
                spins: cli.spins,
                edges: cli.edges,
                count: cli.count,
            };
            run_bnb(params, cli.seed, policy, &cli.out, cli.export_labels)?
        }
        MODE_EVAL => {
            if cli.policy.is_some() {
                bail!("--policy is not valid with --mode eval (all three policies are run)");
            }
            if cli.export_labels {
                bail!("--export-labels is not valid with --mode eval");
            }
            let model = cli
                .model
                .as_deref()
                .ok_or_else(|| anyhow!("--mode eval requires --model <model.json>"))?;
            let params = EvalParams {
                spins: cli.spins,
                edges: cli.edges,
                count: cli.count,
            };
            run_eval(params, cli.seed, model, &cli.out)?
        }
        other => {
            bail!("unknown --mode {other:?}; supported modes: {MODE_GAP}, {MODE_BNB}, {MODE_EVAL}")
        }
    };

    print!("{}", format_table(&rows));
    Ok(())
}
