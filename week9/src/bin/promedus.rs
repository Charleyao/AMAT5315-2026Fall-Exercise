//! Promedus_14 benchmark driver.

use std::collections::HashMap;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use infer::bp::BpSettings;
use infer::promedus::{PromedusData, QUERY_VARS, run_bp_benchmark, run_exact_benchmark};
use serde_json::Value;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("promedus: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let command = args.next().ok_or_else(help_text)?;
    if command == "-h" || command == "--help" {
        println!("{}", help_text());
        return Ok(());
    }
    let flags = parse_flags(args)?;
    match command.as_str() {
        "exact" => run_exact(&flags),
        "bp" => run_bp(&flags),
        other => Err(format!("unknown command {other:?}\n{}", help_text())),
    }
}

fn run_exact(flags: &HashMap<String, String>) -> Result<(), String> {
    let data = load_data(flags)?;
    let out_root = PathBuf::from(flags.get("out").map_or("artifacts", String::as_str));
    let greedy_runs = parse_usize(flags, "greedy-runs", 12)?;
    let tree_seed = parse_u64(flags, "tree-seed", 42)?;
    let memory_limit_mib = parse_f64(flags, "memory-limit-mib", 2048.0)?;
    let comparison =
        run_exact_benchmark(&data, &out_root, greedy_runs, tree_seed, memory_limit_mib)?;
    for result in [&comparison.greedy, &comparison.treesa] {
        println!(
            "{}: log10Z = {:.15}, scalar work = {}, query work = {}, scalar largest = {}, query largest = {}, planning = {:.4} s, execution = {:.4} s",
            result.method,
            result.scalar_execution.log10_total,
            result.scalar_plan.complexity.work,
            result.query_plan.complexity.work,
            result.scalar_plan.complexity.largest_tensor_size,
            result.query_plan.complexity.largest_tensor_size,
            result.planning_runtime_seconds,
            result.scalar_execution.runtime_seconds + result.query_execution.runtime_seconds,
        );
        for (index, &variable) in QUERY_VARS.iter().enumerate() {
            println!("  query {}: {:?}", variable, result.query_marginals[index]);
        }
    }
    println!(
        "validation: {}",
        serde_json::to_string_pretty(&comparison.validation).map_err(|error| error.to_string())?
    );
    let passed = comparison
        .validation
        .get("passed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if passed {
        Ok(())
    } else {
        Err("exact benchmark validation failed".to_string())
    }
}

fn run_bp(flags: &HashMap<String, String>) -> Result<(), String> {
    let data = load_data(flags)?;
    let exact = PathBuf::from(
        flags
            .get("exact")
            .map_or("artifacts/promedus-greedy/run.json", String::as_str),
    );
    let out = PathBuf::from(
        flags
            .get("out")
            .map_or("artifacts/promedus-bp", String::as_str),
    );
    let settings = BpSettings {
        damping: parse_f64(flags, "damping", 0.5)?,
        tolerance: parse_f64(flags, "tolerance", 1e-10)?,
        max_sweeps: parse_usize(flags, "max-sweeps", 1000)?,
    };
    let result = run_bp_benchmark(&data, &exact, &out, settings)?;
    let value: Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("run.json"))
            .map_err(|error| format!("could not read BP output: {error}"))?,
    )
    .map_err(|error| format!("could not parse BP output: {error}"))?;
    println!(
        "bp: converged={}, status={}, accuracy={}, updates={}, residual={:.6e}, work={}, runtime={:.4} s",
        result.converged,
        result.convergence_status,
        value
            .get("accuracy_status")
            .and_then(Value::as_str)
            .unwrap_or("?"),
        result.message_updates,
        result.final_residual,
        result.cumulative_update_work,
        result.runtime_seconds,
    );
    if let Some(selected) = value.get("selected_query") {
        println!(
            "selected query errors: {}",
            serde_json::to_string_pretty(selected).map_err(|error| error.to_string())?
        );
    }
    Ok(())
}

fn load_data(flags: &HashMap<String, String>) -> Result<PromedusData, String> {
    PromedusData::load(
        required(flags, "model")?,
        required(flags, "evidence")?,
        required(flags, "pr")?,
        required(flags, "mar")?,
    )
}

fn parse_flags(args: impl Iterator<Item = String>) -> Result<HashMap<String, String>, String> {
    let mut flags = HashMap::new();
    let mut args = args.peekable();
    while let Some(argument) = args.next() {
        if !argument.starts_with("--") {
            return Err(format!("unexpected argument {argument:?}"));
        }
        let key = argument.trim_start_matches("--").to_string();
        let value = args
            .next()
            .ok_or_else(|| format!("missing value after {argument}"))?;
        flags.insert(key, value);
    }
    Ok(flags)
}

fn required<'a>(flags: &'a HashMap<String, String>, key: &str) -> Result<&'a str, String> {
    flags
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("missing --{key}"))
}

fn parse_usize(
    flags: &HashMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match flags.get(key) {
        Some(value) => value
            .parse::<usize>()
            .map_err(|error| format!("invalid --{key}: {error}")),
        None => Ok(default),
    }
}

fn parse_u64(flags: &HashMap<String, String>, key: &str, default: u64) -> Result<u64, String> {
    match flags.get(key) {
        Some(value) => value
            .parse::<u64>()
            .map_err(|error| format!("invalid --{key}: {error}")),
        None => Ok(default),
    }
}

fn parse_f64(flags: &HashMap<String, String>, key: &str, default: f64) -> Result<f64, String> {
    match flags.get(key) {
        Some(value) => value
            .parse::<f64>()
            .map_err(|error| format!("invalid --{key}: {error}")),
        None => Ok(default),
    }
}

fn help_text() -> String {
    "promedus exact --model promedus/Promedus_14.uai --evidence promedus/Promedus_14.uai.evid \\\n\
     --pr promedus/Promedus_14.uai.PR --mar promedus/Promedus_14.uai.MAR \\\n\
     [--out artifacts] [--greedy-runs 12] [--tree-seed 42] [--memory-limit-mib 2048]\n\
     \n\
     promedus bp --model promedus/Promedus_14.uai --evidence promedus/Promedus_14.uai.evid \\\n\
     --pr promedus/Promedus_14.uai.PR --mar promedus/Promedus_14.uai.MAR \\\n\
     [--exact artifacts/promedus-greedy/run.json] [--out artifacts/promedus-bp] \\\n\
     [--damping 0.5] [--tolerance 1e-10] [--max-sweeps 1000]"
        .to_string()
}
