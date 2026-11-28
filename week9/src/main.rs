//! Command-line entry point for Week 9 exact inference.
//!
//! Default (no ordering flags): the Part 2 full inference path.
//! `--order`, `--plan`, `--analyze`: scalar-query contraction planning.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use infer::bp::{BpSettings, run_bp};
use infer::bp_report::BpRunReport;
use infer::case::Case;
use infer::enumeration;
use infer::network;
use infer::plan::{
    OrderMethod, Plan, analysis_meta, analyze_plan, attach_analysis, attach_replay, attach_result,
    build_plan, load_plan, write_complexity_json, write_order_json,
};
use infer::plan_exec::execute_plan;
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

    if args.method == Method::Bp {
        return run_bp_inference(&args, &model, &case);
    }

    match args.ordering {
        None => run_full_inference(&args, &model, &case),
        Some(OrderingMode::Order { method, seed }) => run_order(&args, &model, &case, method, seed),
        Some(OrderingMode::Plan(ref path)) => run_replay(&args, &model, &case, path),
        Some(OrderingMode::Analyze(ref path)) => run_analyze(&args, &model, &case, path),
    }
}

fn run_bp_inference(args: &Args, model: &Model, case: &Case) -> Result<(), String> {
    let settings = args
        .bp
        .ok_or_else(|| "BP settings were not initialized".to_string())?;
    let result = run_bp(model, &case.observations, settings)?;
    let report = BpRunReport::new(
        case.label,
        case.observations.clone(),
        args.model.display().to_string(),
        model.clone(),
        result,
    );
    let path = report.write(&args.out)?;
    print!("{}", report.console_summary());
    println!("wrote {}", path.display());
    Ok(())
}

fn run_full_inference(args: &Args, model: &Model, case: &Case) -> Result<(), String> {
    let contraction = network::infer(model, &case.observations)?;
    let enumeration = enumeration::enumerate(model, &case.observations)?;

    let tensor_validation = validation::validate()?;
    report::write_validation_artifact(&tensor_validation, "artifacts/validation.json")?;

    let report = RunReport::new(
        case.label,
        case.observations.clone(),
        args.model.display().to_string(),
        model.clone(),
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

fn run_order(
    args: &Args,
    model: &Model,
    case: &Case,
    method: OrderMethod,
    seed: Option<u64>,
) -> Result<(), String> {
    let mut plan = build_plan(
        args.model.display().to_string(),
        model,
        case.label,
        &case.observations,
        method,
        seed,
    )?;
    let planned = execute_plan(model, &case.observations, &plan)?;
    let reference = network::scalar_evidence(model, &case.observations)?;
    let enumerated = enumeration::enumerate(model, &case.observations)?.evidence_mass;
    attach_result(&mut plan, planned, reference, enumerated);

    let recounted = analyze_plan(&plan, &model.dims)?;
    plan.complexity = recounted.clone();
    let meta = analysis_meta(&plan, &recounted, false);
    attach_analysis(&mut plan, meta);

    let order_path = args.out.join("order.json");
    let complexity_path = args.out.join("complexity.json");
    write_order_json(&order_path, &plan)?;
    write_complexity_json(&complexity_path, &plan, plan.analysis.as_ref())?;

    print_order_summary(&plan, &order_path, &complexity_path);
    let result = plan
        .result
        .as_ref()
        .ok_or_else(|| "missing plan result".to_string())?;
    let relative_enum = result
        .relative_error_vs_enumeration
        .ok_or_else(|| "missing enumeration comparison".to_string())?;
    if relative_enum <= THRESHOLD_ENUM {
        Ok(())
    } else {
        Err(format!(
            "planned contraction relative evidence-mass error {relative_enum:.3e} exceeds {THRESHOLD_ENUM:.0e}"
        ))
    }
}

fn run_replay(args: &Args, model: &Model, case: &Case, plan_path: &Path) -> Result<(), String> {
    let mut plan = load_plan(plan_path)?;
    check_plan_matches_request(&plan, args, case)?;

    let replayed = execute_plan(model, &case.observations, &plan)?;
    let recounted = analyze_plan(&plan, &model.dims)?;
    plan.complexity = recounted.clone();
    let meta = analysis_meta(&plan, &recounted, false);
    attach_analysis(&mut plan, meta);
    attach_replay(&mut plan, replayed);

    let order_path = args.out.join("order.json");
    let complexity_path = args.out.join("complexity.json");
    write_order_json(&order_path, &plan)?;
    write_complexity_json(&complexity_path, &plan, plan.analysis.as_ref())?;

    print_replay_summary(&plan, &order_path, &complexity_path);
    let result = plan
        .result
        .as_ref()
        .ok_or_else(|| "missing plan result".to_string())?;
    let matches_plan = result.replay_matches_plan.unwrap_or(false);
    let matches_reference = result.replay_matches_reference.unwrap_or(false);
    if matches_plan && matches_reference {
        Ok(())
    } else {
        Err("replayed evidence mass did not reproduce the saved result".to_string())
    }
}

fn run_analyze(args: &Args, model: &Model, case: &Case, plan_path: &Path) -> Result<(), String> {
    let mut plan: Plan = load_plan(plan_path)?;
    check_plan_matches_request(&plan, args, case)?;

    // No tensors are constructed and no contraction is executed here.
    let recounted = analyze_plan(&plan, &model.dims)?;
    plan.complexity = recounted.clone();
    let meta = analysis_meta(&plan, &recounted, true);
    let matches = meta.recount_matches_saved;
    attach_analysis(&mut plan, meta);

    let order_path = args.out.join("order.json");
    let complexity_path = args.out.join("complexity.json");
    write_order_json(&order_path, &plan)?;
    write_complexity_json(&complexity_path, &plan, plan.analysis.as_ref())?;

    print_analysis_summary(&plan, &order_path, &complexity_path);
    if matches {
        Ok(())
    } else {
        Err("independent recount does not match the saved plan".to_string())
    }
}

fn check_plan_matches_request(plan: &Plan, args: &Args, case: &Case) -> Result<(), String> {
    if plan.evidence != case.label {
        return Err(format!(
            "plan evidence {:?} does not match requested evidence {:?}",
            plan.evidence, case.label
        ));
    }
    let requested_model = args.model.display().to_string();
    if plan.model_path != requested_model {
        return Err(format!(
            "plan model {:?} does not match requested model {:?}",
            plan.model_path, requested_model
        ));
    }
    Ok(())
}

fn print_order_summary(plan: &Plan, order_path: &Path, complexity_path: &Path) {
    let result = plan.result.as_ref();
    println!("ordering method: {}", plan.method);
    println!(
        "random seed: {}",
        plan.seed
            .map_or_else(|| "none".to_string(), |seed| seed.to_string())
    );
    print_plan_complexity(plan);
    if let Some(result) = result {
        if let Some(value) = result.planned_evidence_mass {
            println!("planned scalar evidence mass: {value:.17}");
        }
        if let Some(value) = result.reference_evidence_mass {
            println!("Part 2 one-shot reference mass: {value:.17}");
        }
        if let Some(value) = result.enumeration_evidence_mass {
            println!("independent enumeration mass:    {value:.17}");
        }
        if let Some(value) = result.relative_error_vs_enumeration {
            println!("relative error vs enumeration: {value:.3e}");
        }
        if let Some(value) = result.relative_error_vs_reference {
            println!("relative error vs reference:   {value:.3e}");
        }
    }
    println!("wrote {}", order_path.display());
    println!("wrote {}", complexity_path.display());
}

fn print_replay_summary(plan: &Plan, order_path: &Path, complexity_path: &Path) {
    println!("replayed plan method: {}", plan.method);
    print_plan_complexity(plan);
    if let Some(result) = plan.result.as_ref() {
        if let Some(value) = result.replay_evidence_mass {
            println!("replayed scalar evidence mass: {value:.17}");
        }
        if let Some(value) = result.planned_evidence_mass {
            println!("saved planned evidence mass:   {value:.17}");
        }
        if let Some(value) = result.reference_evidence_mass {
            println!("saved reference evidence mass: {value:.17}");
        }
        println!(
            "replay matches plan: {}; replay matches reference: {}",
            result.replay_matches_plan.unwrap_or(false),
            result.replay_matches_reference.unwrap_or(false)
        );
    }
    println!("wrote {}", order_path.display());
    println!("wrote {}", complexity_path.display());
}

fn print_analysis_summary(plan: &Plan, order_path: &Path, complexity_path: &Path) {
    println!("analysis mode: saved plan only (no tensor contraction)");
    println!("saved plan method: {}", plan.method);
    print_plan_complexity(plan);
    if let Some(meta) = plan.analysis.as_ref() {
        println!(
            "recount matches saved plan: {} (work {} vs {}, largest {} vs {})",
            meta.recount_matches_saved,
            meta.recounted_work,
            meta.stored_work,
            meta.recounted_largest_tensor_size,
            meta.stored_largest_tensor_size
        );
    }
    println!("wrote {}", order_path.display());
    println!("wrote {}", complexity_path.display());
}

fn print_plan_complexity(plan: &Plan) {
    let complexity = &plan.complexity;
    println!("work (sum of pair costs): {}", complexity.work);
    println!(
        "largest tensor: {} entries ({}, id {}) labels {:?}",
        complexity.largest_tensor_size,
        complexity.largest_tensor.kind,
        complexity.largest_tensor.id,
        complexity.largest_tensor.label_names
    );
    println!(
        "largest intermediate: {} entries (step {:?}, id {}) labels {:?}",
        complexity.largest_intermediate.size,
        complexity.largest_intermediate.step,
        complexity.largest_intermediate.id,
        complexity.largest_intermediate.label_names
    );
}

struct Args {
    model: PathBuf,
    evidence: String,
    out: PathBuf,
    method: Method,
    bp: Option<BpSettings>,
    ordering: Option<OrderingMode>,
    help: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Method {
    Exact,
    Bp,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OrderingMode {
    Order {
        method: OrderMethod,
        seed: Option<u64>,
    },
    Plan(PathBuf),
    Analyze(PathBuf),
}

impl Args {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut model = None;
        let mut evidence = None;
        let mut out = None;
        let mut order: Option<OrderMethod> = None;
        let mut seed: Option<u64> = None;
        let mut plan: Option<PathBuf> = None;
        let mut analyze: Option<PathBuf> = None;
        let mut method = Method::Exact;
        let mut damping: Option<f64> = None;
        let mut tolerance: Option<f64> = None;
        let mut max_sweeps: Option<usize> = None;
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
                "--order" => {
                    if order.is_some() {
                        return Err("--order was provided more than once".to_string());
                    }
                    let method = match args.peek().map(String::as_str) {
                        Some("random") => {
                            args.next();
                            OrderMethod::Random
                        }
                        Some("greedy") => {
                            args.next();
                            OrderMethod::Greedy
                        }
                        Some(next) if !next.starts_with('-') => {
                            return Err(format!(
                                "invalid --order value {next:?}; use random or greedy"
                            ));
                        }
                        _ => OrderMethod::Greedy,
                    };
                    order = Some(method);
                }
                "--seed" => {
                    let value = next_value(&mut args, "--seed")?;
                    seed = Some(
                        value
                            .parse::<u64>()
                            .map_err(|error| format!("invalid --seed value {value:?}: {error}"))?,
                    );
                }
                "--method" => {
                    let value = next_value(&mut args, "--method")?;
                    method = match value.as_str() {
                        "exact" => Method::Exact,
                        "bp" => Method::Bp,
                        other => {
                            return Err(format!(
                                "invalid --method value {other:?}; use exact or bp"
                            ));
                        }
                    };
                }
                "--damping" => {
                    let value = next_value(&mut args, "--damping")?;
                    damping =
                        Some(value.parse::<f64>().map_err(|error| {
                            format!("invalid --damping value {value:?}: {error}")
                        })?);
                }
                "--tolerance" => {
                    let value = next_value(&mut args, "--tolerance")?;
                    tolerance = Some(value.parse::<f64>().map_err(|error| {
                        format!("invalid --tolerance value {value:?}: {error}")
                    })?);
                }
                "--max-sweeps" => {
                    let value = next_value(&mut args, "--max-sweeps")?;
                    max_sweeps = Some(value.parse::<usize>().map_err(|error| {
                        format!("invalid --max-sweeps value {value:?}: {error}")
                    })?);
                }
                "--plan" => {
                    if plan.is_some() {
                        return Err("--plan was provided more than once".to_string());
                    }
                    plan = Some(PathBuf::from(next_value(&mut args, "--plan")?));
                }
                "--analyze" => {
                    if analyze.is_some() {
                        return Err("--analyze was provided more than once".to_string());
                    }
                    analyze = Some(PathBuf::from(next_value(&mut args, "--analyze")?));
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
                method: Method::Exact,
                bp: None,
                ordering: None,
                help,
            });
        }

        let mode_count = usize::from(order.is_some())
            + usize::from(plan.is_some())
            + usize::from(analyze.is_some());
        if mode_count > 1 {
            return Err("--order, --plan and --analyze are mutually exclusive".to_string());
        }
        if seed.is_some() && order != Some(OrderMethod::Random) {
            return Err("--seed is only valid with --order random".to_string());
        }
        if order == Some(OrderMethod::Random) && seed.is_none() {
            return Err("--order random requires --seed".to_string());
        }

        if method == Method::Bp && mode_count > 0 {
            return Err(
                "--method bp cannot be combined with --order, --plan or --analyze".to_string(),
            );
        }
        let bp = if method == Method::Bp {
            Some(BpSettings {
                damping: damping
                    .ok_or_else(|| "--damping is required with --method bp".to_string())?,
                tolerance: tolerance
                    .ok_or_else(|| "--tolerance is required with --method bp".to_string())?,
                max_sweeps: max_sweeps
                    .ok_or_else(|| "--max-sweeps is required with --method bp".to_string())?,
            })
        } else {
            if damping.is_some() || tolerance.is_some() || max_sweeps.is_some() {
                return Err(
                    "--damping, --tolerance and --max-sweeps require --method bp".to_string(),
                );
            }
            None
        };

        let ordering = if let Some(method) = order {
            Some(OrderingMode::Order { method, seed })
        } else if let Some(path) = plan {
            Some(OrderingMode::Plan(path))
        } else {
            analyze.map(OrderingMode::Analyze)
        };

        Ok(Self {
            model: model.ok_or_else(|| "missing --model".to_string())?,
            evidence: evidence.ok_or_else(|| "missing --evidence".to_string())?,
            out: out.ok_or_else(|| "missing --out".to_string())?,
            method,
            bp,
            ordering,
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
         Default: writes <out>/run.json with all node marginals and the T,L joint.\n\
         \n\
         Scalar-query ordering modes (mutually exclusive):\n\
           --order [random|greedy] [--seed N]  plan and execute a scalar query\n\
           --plan <order.json>                replay a saved plan\n\
           --analyze <order.json>             recount costs without contraction\n\
         Ordering writes <out>/order.json and <out>/complexity.json.\n\
         \n\
         Belief propagation:\n\
           --method bp --damping D --tolerance T --max-sweeps N\n\
         Writes <out>/run.json with BP settings, history and final marginals."
    );
}
