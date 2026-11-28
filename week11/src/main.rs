//! `tnsample` command-line entry point.
//!
//! Modes (see `tnsample.design.toml`): `gadgets`, `plan`, `count`, `sample`.
//! Every run requires `--mode`, `--seed` and `--out`.  `plan`, `count` and
//! `sample` take one network: a lattice (`--l --p-af`), a `pred` SpinGlass
//! bundle (`--input`), or the N-queens carry network (`--n`).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::Parser;
use serde_json::Value;

use tnsample::model::SpinModel;
use tnsample::modes::{run_count, run_plan, run_sample};
use tnsample::nqueens::{run_nqueens_count, run_nqueens_plan, run_nqueens_sample};
use tnsample::planner::Order;
use tnsample::{format_table, run_gadgets, TableRow, MODE_GADGETS};

/// Hard problems as magnets and tensor networks.
#[derive(Debug, Parser)]
#[command(name = "tnsample", version, about)]
struct Cli {
    /// Mode: gadgets, plan, count or sample.
    #[arg(long, value_name = "MODE")]
    mode: String,

    /// Random seed, recorded with the run.
    #[arg(long, value_name = "SEED")]
    seed: u64,

    /// Directory for this run's raw evidence.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,

    /// Side length of the open square lattice (magnet modes).
    #[arg(long, value_name = "L")]
    l: Option<usize>,

    /// Probability that a lattice bond is antiferromagnetic, J = -1.
    #[arg(long = "p-af", value_name = "P")]
    p_af: Option<f64>,

    /// Inverse temperature beta = 1/T (magnet count and sample).
    #[arg(long, value_name = "BETA")]
    beta: Option<f64>,

    /// SpinGlass bundle written by `pred reduce`.
    #[arg(long, value_name = "FILE")]
    input: Option<PathBuf>,

    /// Board size N of the N-queens carry network.
    #[arg(long, value_name = "N")]
    n: Option<usize>,

    /// omeco planner: greedy or treesa (default treesa).
    #[arg(long, value_name = "ORDER")]
    order: Option<String>,

    /// Number of independent draws (sample only).
    #[arg(long, value_name = "SAMPLES")]
    samples: Option<usize>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.mode.as_str() {
        MODE_GADGETS => gadgets_mode(&cli),
        "plan" => plan_mode(&cli),
        "count" => count_mode(&cli),
        "sample" => sample_mode(&cli),
        other => bail!(
            "unknown --mode {:?}; supported modes: gadgets, plan, count, sample",
            other
        ),
    }
}

fn gadgets_mode(cli: &Cli) -> Result<()> {
    if cli.l.is_some()
        || cli.p_af.is_some()
        || cli.beta.is_some()
        || cli.input.is_some()
        || cli.n.is_some()
        || cli.order.is_some()
        || cli.samples.is_some()
    {
        bail!("gadgets mode does not take --l/--p-af/--beta/--input/--n/--order/--samples");
    }
    let out = cli.out.to_string_lossy().into_owned();
    let (report, table) = run_gadgets(cli.seed, &out);
    let value = serde_json::to_value(&report).context("serializing gadgets evidence")?;
    finalize(&cli.out, &value, &table, report.summary.total_runtime_ms)
}

fn plan_mode(cli: &Cli) -> Result<()> {
    if cli.samples.is_some() {
        bail!("--samples is only valid with --mode sample");
    }
    let order = parse_order(cli)?;
    let out = cli.out.to_string_lossy().into_owned();
    let (report, table) = if let Some(n) = cli.n {
        ensure_nqueens_args(cli)?;
        run_nqueens_plan(n, order, cli.seed, &out)?
    } else {
        let model = build_model(cli)?;
        run_plan(&model, order, cli.seed, &out)?
    };
    let total_ms = report["summary"]["runtime_ms"].as_f64().unwrap_or(0.0);
    finalize(&cli.out, &report, &table, total_ms)
}

fn count_mode(cli: &Cli) -> Result<()> {
    if cli.samples.is_some() {
        bail!("--samples is only valid with --mode sample");
    }
    let order = parse_order(cli)?;
    let out = cli.out.to_string_lossy().into_owned();
    let (report, table) = if let Some(n) = cli.n {
        ensure_nqueens_args(cli)?;
        run_nqueens_count(n, order, cli.seed, &out)?
    } else {
        let model = build_model(cli)?;
        let beta = cli.beta.context("--beta is required for count mode")?;
        run_count(&model, beta, order, cli.seed, &out)?
    };
    let total_ms = report["summary"]["runtime_ms"].as_f64().unwrap_or(0.0);
    finalize(&cli.out, &report, &table, total_ms)
}

fn sample_mode(cli: &Cli) -> Result<()> {
    let order = parse_order(cli)?;
    let out = cli.out.to_string_lossy().into_owned();
    let (report, table) = if let Some(n) = cli.n {
        ensure_nqueens_args(cli)?;
        let samples = cli
            .samples
            .context("--samples is required for sample mode")?;
        run_nqueens_sample(n, order, cli.seed, samples, &out)?
    } else {
        let model = build_model(cli)?;
        let beta = cli.beta.context("--beta is required for sample mode")?;
        let samples = cli
            .samples
            .context("--samples is required for sample mode")?;
        run_sample(&model, beta, order, cli.seed, samples, &out)?
    };
    let total_ms = report["summary"]["runtime_ms"].as_f64().unwrap_or(0.0);
    finalize(&cli.out, &report, &table, total_ms)
}

fn build_model(cli: &Cli) -> Result<SpinModel> {
    match (&cli.input, cli.l) {
        (Some(path), None) => {
            if cli.p_af.is_some() {
                bail!("--p-af is only valid with --l, not with --input");
            }
            let text = path.to_string_lossy().into_owned();
            SpinModel::from_bundle(&text)
        }
        (None, Some(l)) => {
            let p_af = cli.p_af.context("--p-af is required with --l")?;
            SpinModel::from_lattice(l, p_af, cli.seed)
        }
        (Some(_), Some(_)) => bail!("use either --input or --l, not both"),
        (None, None) => bail!(
            "one of --input or --l is required for plan/count/sample (or use --n for N-queens)"
        ),
    }
}

fn ensure_nqueens_args(cli: &Cli) -> Result<()> {
    if cli.l.is_some() || cli.p_af.is_some() || cli.input.is_some() {
        bail!("--n cannot be combined with --l, --p-af or --input");
    }
    if cli.beta.is_some() {
        bail!("--beta is not used by the N-queens carry network");
    }
    Ok(())
}

fn parse_order(cli: &Cli) -> Result<Order> {
    let text = cli.order.as_deref().unwrap_or("treesa");
    Order::parse(text).with_context(|| format!("invalid --order {text:?}; use greedy or treesa"))
}

fn finalize(out: &Path, report: &Value, table: &[TableRow], total_ms: f64) -> Result<()> {
    fs::create_dir_all(out)
        .with_context(|| format!("creating output directory {}", out.display()))?;
    let evidence_path = out.join("run.json");
    let mut json = serde_json::to_string_pretty(report).context("serializing run.json")?;
    json.push('\n');
    fs::write(&evidence_path, json)
        .with_context(|| format!("writing {}", evidence_path.display()))?;

    print!("{}", format_table(table));
    eprintln!(
        "tnsample: wrote {} ({} rows, {:.3} ms)",
        evidence_path.display(),
        table.len(),
        total_ms
    );
    Ok(())
}
