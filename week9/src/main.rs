//! Command-line entry point for Week 9 Part 2 exact inference.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use infer::case::Case;
use infer::enumeration;
use infer::network;
use infer::report::{self, RunReport};
use infer::uai::Model;
use infer::validation;

const THRESHOLD_ENUM: f64 = 1e-10;
const THRESHOLD_TENSOR: f64 = 1e-12;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("infer: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse(env::args().skip(1))?;
    if args.help {
        print_help();
        return Ok(());
    }

    let model = Model::from_path(&args.model)?;
    let case = Case::parse(&args.evidence).ok_or_else(|| {
        format!(
            "unknown evidence case {:?}; use prior, AD or ADX",
            args.evidence
        )
    })?;

    let contraction = network::infer(&model, &case.observations)?;
    let enumeration = enumeration::enumerate(&model, &case.observations)?;

    let tensor_validation = validation::validate()?;
    report::write_validation_artifact(&tensor_validation, "artifacts/validation.json")?;

    // Part 7 requires NumPy cross-checks; the Rust binary records the values
    // and the threshold, and scripts/validate_numpy.py performs the independent
    // check after the run.
    let _ = THRESHOLD_TENSOR;

    let report = RunReport::new(
        case.label,
        case.observations.clone(),
        args.model.display().to_string(),
        model,
        contraction,
        enumeration,
        tensor_validation,
    );
    let path = report.write(&args.out)?;

    print!("{}", report.console_summary());
    println!("wrote {}", path.display());

    let (marginal_norm_error, joint_norm_error) = report.normalization_errors();
    let enum_ok = report.comparison.max_abs_marginal_error <= THRESHOLD_ENUM
        && report.comparison.relative_evidence_mass_error <= THRESHOLD_ENUM;
    let norm_ok = marginal_norm_error <= THRESHOLD_TENSOR && joint_norm_error <= THRESHOLD_TENSOR;
    if enum_ok && norm_ok {
        Ok(())
    } else {
        Err("one or more verification thresholds failed".to_string())
    }
}

struct Args {
    model: PathBuf,
    evidence: String,
    out: PathBuf,
    help: bool,
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut model = None;
        let mut evidence = None;
        let mut out = None;
        let mut help = false;
        let mut args = args.peekable();

        while let Some(argument) = args.next() {
            match argument.as_str() {
                "--model" => {
                    model = Some(PathBuf::from(next_value(&mut args, "--model")?));
                }
                "--evidence" => {
                    evidence = Some(next_value(&mut args, "--evidence")?);
                }
                "--out" => {
                    out = Some(PathBuf::from(next_value(&mut args, "--out")?));
                }
                "-h" | "--help" => help = true,
                other => return Err(format!("unexpected argument {other:?}")),
            }
        }

        if help {
            return Ok(Self {
                model: PathBuf::from("asia.uai"),
                evidence: "prior".to_string(),
                out: PathBuf::from("artifacts/prior"),
                help,
            });
        }

        Ok(Self {
            model: model.ok_or_else(|| "missing --model".to_string())?,
            evidence: evidence.ok_or_else(|| "missing --evidence".to_string())?,
            out: out.ok_or_else(|| "missing --out".to_string())?,
            help,
        })
    }
}

fn next_value(args: &mut impl Iterator<Item = String>, option: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value after {option}"))
}

fn print_help() {
    println!(
        "infer --model asia.uai --evidence <prior|AD|ADX> --out <directory>\n\
         \n\
         Writes <out>/run.json with observations, evidence mass, all eight node\n\
         marginals, the T,L joint marginal, dependence and verification errors."
    );
}
