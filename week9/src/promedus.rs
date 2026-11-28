//! Promedus_14 benchmark support: data loading, scaled exact inference,
//! plan artifacts, BP benchmark traces and verification summaries.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::bp::{BpMessages, BpResult, BpSettings, run_bp_without_reference};
use crate::large::{MemoryEstimate, ScaledExecution, estimate_memory, execute_plan_scaled};
use crate::plan::{
    OrderMethod, Plan, build_plan_with_output, write_complexity_json, write_order_json,
};
use crate::uai::{Model, factors_with_evidence, variable_name};

pub const QUERY_VARS: [usize; 3] = [59, 102, 139];

/// Loaded and validated Promedus_14 benchmark data.
#[derive(Debug, Clone)]
pub struct PromedusData {
    pub model_path: PathBuf,
    pub evidence_path: PathBuf,
    pub pr_path: PathBuf,
    pub mar_path: PathBuf,
    pub model: Model,
    pub observations: Vec<(usize, usize)>,
    pub published_log10_pr: f64,
    pub published_marginals: Vec<Vec<f64>>,
}

impl PromedusData {
    pub fn load(
        model_path: impl AsRef<Path>,
        evidence_path: impl AsRef<Path>,
        pr_path: impl AsRef<Path>,
        mar_path: impl AsRef<Path>,
    ) -> Result<Self, String> {
        let model_path = model_path.as_ref().to_path_buf();
        let evidence_path = evidence_path.as_ref().to_path_buf();
        let pr_path = pr_path.as_ref().to_path_buf();
        let mar_path = mar_path.as_ref().to_path_buf();
        let model = Model::from_path(&model_path)?;
        if model.num_vars() != 414 {
            return Err(format!(
                "expected 414 variables, found {}",
                model.num_vars()
            ));
        }
        if model.dims.iter().any(|&dim| dim != 2) {
            return Err("Promedus_14 must be binary".to_string());
        }
        if model.factors.len() != 414 {
            return Err(format!(
                "expected 414 factors, found {}",
                model.factors.len()
            ));
        }
        let observations = parse_evidence(&evidence_path)?;
        if observations.len() != 9 {
            return Err(format!(
                "expected 9 observations, found {}",
                observations.len()
            ));
        }
        for &(variable, state) in &observations {
            if variable >= model.num_vars() || state >= model.dims[variable] {
                return Err(format!("invalid observation {variable}={state}"));
            }
        }
        let published_log10_pr = parse_pr(&pr_path)?;
        let published_marginals = parse_mar(&mar_path)?;
        if published_marginals.len() != model.num_vars() {
            return Err(format!(
                "MAR has {} marginals, expected {}",
                published_marginals.len(),
                model.num_vars()
            ));
        }
        for (variable, marginal) in published_marginals.iter().enumerate() {
            if marginal.len() != model.dims[variable] {
                return Err(format!(
                    "MAR variable {variable} has {} states, expected {}",
                    marginal.len(),
                    model.dims[variable]
                ));
            }
        }
        Ok(Self {
            model_path,
            evidence_path,
            pr_path,
            mar_path,
            model,
            observations,
            published_log10_pr,
            published_marginals,
        })
    }

    #[must_use]
    pub fn query_published_marginals(&self) -> Vec<[f64; 2]> {
        QUERY_VARS
            .iter()
            .map(|&variable| {
                [
                    self.published_marginals[variable][0],
                    self.published_marginals[variable][1],
                ]
            })
            .collect()
    }
}

/// One exact contraction method result.
#[derive(Debug, Clone)]
pub struct ExactMethodResult {
    pub method: String,
    pub scalar_plan: Plan,
    pub query_plan: Plan,
    pub scalar_execution: ScaledExecution,
    pub query_execution: ScaledExecution,
    pub query_marginals: Vec<[f64; 2]>,
    pub query_joint: Vec<f64>,
    pub scalar_memory: MemoryEstimate,
    pub query_memory: MemoryEstimate,
    pub planning_runtime_seconds: f64,
}

/// Greedy and TreeSA exact benchmark comparison.
#[derive(Debug, Clone)]
pub struct ExactComparison {
    pub greedy: ExactMethodResult,
    pub treesa: ExactMethodResult,
    pub validation: Value,
}

/// Run Greedy (multi-start over actual omeco GreedyMethod calls) and
/// time-optimized TreeSA exact inference, write per-method plans/results and a
/// combined comparison.
pub fn run_exact_benchmark(
    data: &PromedusData,
    out_root: impl AsRef<Path>,
    greedy_runs: usize,
    tree_seed: u64,
    memory_limit_mib: f64,
) -> Result<ExactComparison, String> {
    if greedy_runs == 0 {
        return Err("greedy_runs must be at least 1".to_string());
    }
    let out_root = out_root.as_ref();
    let greedy = run_exact_method(
        data,
        OrderMethod::Greedy,
        greedy_runs,
        None,
        memory_limit_mib,
    )?;
    let treesa = run_exact_method(
        data,
        OrderMethod::TreeSa,
        1,
        Some(tree_seed),
        memory_limit_mib,
    )?;
    let validation = exact_validation(data, &greedy, &treesa);
    write_exact_method(data, &greedy, out_root.join("promedus-greedy"))?;
    write_exact_method(data, &treesa, out_root.join("promedus-treesa"))?;
    let comparison = json!({
        "schema": "infer-week9-promedus-exact-comparison-v1",
        "benchmark": "Promedus_14",
        "query_vars": QUERY_VARS,
        "published_log10_pr": data.published_log10_pr,
        "greedy": method_summary(&greedy),
        "treesa": method_summary(&treesa),
        "validation": validation,
    });
    write_value(
        &out_root.join("promedus-exact-comparison.json"),
        &comparison,
    )?;
    Ok(ExactComparison {
        greedy,
        treesa,
        validation,
    })
}

fn run_exact_method(
    data: &PromedusData,
    method: OrderMethod,
    greedy_runs: usize,
    tree_seed: Option<u64>,
    memory_limit_mib: f64,
) -> Result<ExactMethodResult, String> {
    let planning_start = Instant::now();
    let (scalar_plan, query_plan) = match method {
        OrderMethod::Greedy => {
            let (scalar, scalar_search) =
                best_greedy_plan(data, &[], greedy_runs, memory_limit_mib)?;
            let (mut query, query_search) =
                best_greedy_plan(data, &QUERY_VARS, greedy_runs, memory_limit_mib)?;
            let mut scalar = scalar;
            scalar.search = Some(scalar_search);
            query.search = Some(query_search);
            (scalar, query)
        }
        OrderMethod::TreeSa => {
            let seed = tree_seed.ok_or_else(|| "TreeSA requires a seed".to_string())?;
            let search = treesa_search_settings(seed);
            let mut scalar = build_plan_with_output(
                data.model_path.display().to_string(),
                &data.model,
                "Promedus_14",
                &data.observations,
                method,
                Some(seed),
                &[],
            )?;
            scalar.search = Some(search.clone());
            let mut query = build_plan_with_output(
                data.model_path.display().to_string(),
                &data.model,
                "Promedus_14",
                &data.observations,
                method,
                Some(seed),
                &QUERY_VARS,
            )?;
            query.search = Some(search);
            (scalar, query)
        }
        OrderMethod::Random => return Err("random order is not used for Promedus".to_string()),
    };
    let planning_runtime_seconds = planning_start.elapsed().as_secs_f64();

    let scalar_memory = estimate_memory(&scalar_plan, memory_limit_mib);
    let query_memory = estimate_memory(&query_plan, memory_limit_mib);
    if !scalar_memory.passes {
        return Err(format!(
            "{} scalar plan exceeds memory limit: {:.1} MiB",
            method.as_str(),
            scalar_memory.estimated_mib
        ));
    }
    if !query_memory.passes {
        return Err(format!(
            "{} query plan exceeds memory limit: {:.1} MiB",
            method.as_str(),
            query_memory.estimated_mib
        ));
    }

    let scalar_execution = execute_plan_scaled(
        &data.model,
        &data.observations,
        &scalar_plan,
        memory_limit_mib,
    )?;
    let query_execution = execute_plan_scaled(
        &data.model,
        &data.observations,
        &query_plan,
        memory_limit_mib,
    )?;
    if query_execution.shape != vec![2, 2, 2] {
        return Err(format!(
            "query tensor shape {:?}, expected [2,2,2]",
            query_execution.shape
        ));
    }
    let sum: f64 = query_execution.tensor.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(format!("query tensor sum is invalid: {sum}"));
    }
    let query_joint: Vec<f64> = query_execution
        .tensor
        .iter()
        .map(|value| value / sum)
        .collect();
    let query_marginals = joint_marginals(&query_joint);

    Ok(ExactMethodResult {
        method: method.as_str().to_string(),
        scalar_plan,
        query_plan,
        scalar_execution,
        query_execution,
        query_marginals,
        query_joint,
        scalar_memory,
        query_memory,
        planning_runtime_seconds,
    })
}

fn best_greedy_plan(
    data: &PromedusData,
    output: &[usize],
    runs: usize,
    memory_limit_mib: f64,
) -> Result<(Plan, Value), String> {
    let mut best: Option<Plan> = None;
    let mut selected_run = None;
    let mut run_costs = Vec::new();
    for run in 0..runs {
        let plan = build_plan_with_output(
            data.model_path.display().to_string(),
            &data.model,
            "Promedus_14",
            &data.observations,
            OrderMethod::Greedy,
            None,
            output,
        )?;
        let memory = estimate_memory(&plan, memory_limit_mib);
        run_costs.push(json!({
            "run": run,
            "work": plan.complexity.work,
            "largest_tensor_size": plan.complexity.largest_tensor_size,
            "estimated_mib": memory.estimated_mib,
            "memory_passes": memory.passes,
        }));
        if memory.passes
            && best
                .as_ref()
                .is_none_or(|current| plan.complexity.work < current.complexity.work)
        {
            best = Some(plan);
            selected_run = Some(run);
        }
    }
    let mut best = best.ok_or_else(|| {
        format!(
            "no Greedy plan for output {output:?} fits the {memory_limit_mib:.0} MiB memory limit"
        )
    })?;
    let search = json!({
        "strategy": "multi_start_greedy",
        "omeco_version": "0.2.6",
        "runs": runs,
        "selected_run": selected_run,
        "run_costs": run_costs,
        "selection": "minimum independently recounted work among plans passing the memory limit",
    });
    best.search = Some(search.clone());
    Ok((best, search))
}

fn treesa_search_settings(seed: u64) -> Value {
    json!({
        "strategy": "omeco_treesa",
        "omeco_version": "0.2.6",
        "seed": seed,
        "score": "time_optimized",
        "tc_weight": 1.0,
        "sc_weight": 0.0,
        "rw_weight": 0.0,
        "ntrials": 10,
        "niters": 50,
        "betas": 300,
        "initializer": "greedy",
        "decomposition": "tree",
        "omeco_trial_seed_base": 42,
        "seed_note": "omeco 0.2.6 seeds trial t with 42+t; stored seed identifies this search configuration",
    })
}

fn joint_marginals(joint: &[f64]) -> Vec<[f64; 2]> {
    let mut marginals = vec![[0.0f64; 2]; 3];
    for (index, value) in joint.iter().copied().enumerate() {
        for (axis, marginal) in marginals.iter_mut().enumerate() {
            let state = (index >> axis) & 1;
            marginal[state] += value;
        }
    }
    marginals
}

fn write_exact_method(
    data: &PromedusData,
    result: &ExactMethodResult,
    out_dir: PathBuf,
) -> Result<(), String> {
    fs::create_dir_all(&out_dir)
        .map_err(|error| format!("could not create {}: {error}", out_dir.display()))?;
    write_order_json(out_dir.join("order-scalar.json"), &result.scalar_plan)?;
    write_order_json(out_dir.join("order-query.json"), &result.query_plan)?;
    write_complexity_json(
        out_dir.join("complexity-scalar.json"),
        &result.scalar_plan,
        None,
    )?;
    write_complexity_json(
        out_dir.join("complexity-query.json"),
        &result.query_plan,
        None,
    )?;
    let value = exact_method_json(data, result);
    write_value(&out_dir.join("run.json"), &value)?;
    Ok(())
}

fn exact_method_json(data: &PromedusData, result: &ExactMethodResult) -> Value {
    let published = data.query_published_marginals();
    let marginal_errors: Vec<Value> = result
        .query_marginals
        .iter()
        .zip(&published)
        .enumerate()
        .map(|(query_index, (actual, published))| {
            json!({
                "variable": QUERY_VARS[query_index],
                "abs_error": [
                    (actual[0] - published[0]).abs(),
                    (actual[1] - published[1]).abs(),
                ],
            })
        })
        .collect();
    json!({
        "schema": "infer-week9-promedus-exact-v1",
        "benchmark": "Promedus_14",
        "method": result.method,
        "model": data.model_path,
        "evidence_file": data.evidence_path,
        "observations": observations_json(data),
        "query_vars": QUERY_VARS,
        "log10_evidence": result.scalar_execution.log10_total,
        "log10_evidence_from_query": result.query_execution.log10_total,
        "log10_evidence_match_abs": (result.scalar_execution.log10_total - result.query_execution.log10_total).abs(),
        "query_marginals": query_marginals_json(result),
        "query_joint": result.query_joint,
        "scalar": plan_execution_json(&result.scalar_plan, &result.scalar_execution, &result.scalar_memory),
        "query": plan_execution_json(&result.query_plan, &result.query_execution, &result.query_memory),
        "planning_runtime_seconds": result.planning_runtime_seconds,
        "total_runtime_seconds": result.planning_runtime_seconds
            + result.scalar_execution.runtime_seconds
            + result.query_execution.runtime_seconds,
        "published": {
            "log10_pr": data.published_log10_pr,
            "log10_pr_abs_error": (result.scalar_execution.log10_total - data.published_log10_pr).abs(),
            "query_marginals": published,
            "query_marginal_abs_errors": marginal_errors,
        },
    })
}

fn method_summary(result: &ExactMethodResult) -> Value {
    json!({
        "method": result.method,
        "log10_evidence": result.scalar_execution.log10_total,
        "log10_evidence_from_query": result.query_execution.log10_total,
        "query_marginals": query_marginals_json(result),
        "scalar_work": result.scalar_plan.complexity.work,
        "query_work": result.query_plan.complexity.work,
        "scalar_largest_tensor_size": result.scalar_plan.complexity.largest_tensor_size,
        "query_largest_tensor_size": result.query_plan.complexity.largest_tensor_size,
        "planning_runtime_seconds": result.planning_runtime_seconds,
        "scalar_execution_runtime_seconds": result.scalar_execution.runtime_seconds,
        "query_execution_runtime_seconds": result.query_execution.runtime_seconds,
        "total_runtime_seconds": result.planning_runtime_seconds
            + result.scalar_execution.runtime_seconds
            + result.query_execution.runtime_seconds,
        "scalar_search": result.scalar_plan.search,
        "query_search": result.query_plan.search,
    })
}

fn plan_execution_json(plan: &Plan, execution: &ScaledExecution, memory: &MemoryEstimate) -> Value {
    json!({
        "work": plan.complexity.work,
        "largest_tensor_size": plan.complexity.largest_tensor_size,
        "largest_intermediate": plan.complexity.largest_intermediate,
        "steps": plan.steps.len(),
        "log10_scale": execution.log10_scale,
        "log10_total": execution.log10_total,
        "runtime_seconds": execution.runtime_seconds,
        "rescaled_steps": execution.rescaled_steps,
        "memory_estimate": memory,
        "search": plan.search,
        "order_file": if plan.output_labels.is_empty() { "order-scalar.json" } else { "order-query.json" },
        "complexity_file": if plan.output_labels.is_empty() { "complexity-scalar.json" } else { "complexity-query.json" },
    })
}

fn query_marginals_json(result: &ExactMethodResult) -> Value {
    let mut object = Map::new();
    for (index, &variable) in QUERY_VARS.iter().enumerate() {
        object.insert(variable.to_string(), json!(result.query_marginals[index]));
    }
    Value::Object(object)
}

fn observations_json(data: &PromedusData) -> Value {
    let mut object = Map::new();
    for &(variable, state) in &data.observations {
        object.insert(variable_name(variable), json!(state));
    }
    Value::Object(object)
}

fn exact_validation(
    data: &PromedusData,
    greedy: &ExactMethodResult,
    treesa: &ExactMethodResult,
) -> Value {
    let log10_cross =
        (greedy.scalar_execution.log10_total - treesa.scalar_execution.log10_total).abs();
    let mut marginal_cross_max = 0.0f64;
    let mut marginal_published_max = 0.0f64;
    let mut per_query = Vec::new();
    for (query_index, &query_variable) in QUERY_VARS.iter().enumerate() {
        let cross = (greedy.query_marginals[query_index][0]
            - treesa.query_marginals[query_index][0])
            .abs()
            .max(
                (greedy.query_marginals[query_index][1] - treesa.query_marginals[query_index][1])
                    .abs(),
            );
        let published = data.query_published_marginals()[query_index];
        let greedy_pub = (greedy.query_marginals[query_index][0] - published[0])
            .abs()
            .max((greedy.query_marginals[query_index][1] - published[1]).abs());
        let treesa_pub = (treesa.query_marginals[query_index][0] - published[0])
            .abs()
            .max((treesa.query_marginals[query_index][1] - published[1]).abs());
        marginal_cross_max = marginal_cross_max.max(cross);
        marginal_published_max = marginal_published_max.max(greedy_pub).max(treesa_pub);
        per_query.push(json!({
            "variable": query_variable,
            "greedy_vs_treesa_max_abs": cross,
            "greedy_vs_published_max_abs": greedy_pub,
            "treesa_vs_published_max_abs": treesa_pub,
        }));
    }
    let greedy_published_pr = (greedy.scalar_execution.log10_total - data.published_log10_pr).abs();
    let treesa_published_pr = (treesa.scalar_execution.log10_total - data.published_log10_pr).abs();
    let log10_tolerance = 1e-10;
    let marginal_tolerance = 1e-10;
    let published_pr_tolerance = 1e-4;
    let published_mar_tolerance = 1e-5;
    json!({
        "greedy_vs_treesa_log10_abs_error": log10_cross,
        "greedy_vs_treesa_max_marginal_abs_error": marginal_cross_max,
        "log10_tolerance": log10_tolerance,
        "marginal_tolerance": marginal_tolerance,
        "greedy_published_pr_abs_error": greedy_published_pr,
        "treesa_published_pr_abs_error": treesa_published_pr,
        "published_pr_tolerance": published_pr_tolerance,
        "max_published_mar_abs_error": marginal_published_max,
        "published_mar_tolerance": published_mar_tolerance,
        "per_query": per_query,
        "passed": log10_cross <= log10_tolerance
            && marginal_cross_max <= marginal_tolerance
            && greedy_published_pr <= published_pr_tolerance
            && treesa_published_pr <= published_pr_tolerance
            && marginal_published_max <= published_mar_tolerance,
    })
}

/// Run Promedus BP without exhaustive enumeration and save a compact trace.
pub fn run_bp_benchmark(
    data: &PromedusData,
    exact_greedy_path: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    settings: BpSettings,
) -> Result<BpResult, String> {
    let exact = read_json(exact_greedy_path.as_ref())?;
    let exact_query = exact
        .get("query_marginals")
        .ok_or_else(|| "exact run is missing query_marginals".to_string())?;
    let exact_marginals: Vec<[f64; 2]> = QUERY_VARS
        .iter()
        .map(|&variable| {
            let values = exact_query
                .get(variable.to_string())
                .and_then(Value::as_array)
                .ok_or_else(|| format!("exact run missing marginal {variable}"))?;
            Ok([
                values[0].as_f64().unwrap_or(f64::NAN),
                values[1].as_f64().unwrap_or(f64::NAN),
            ])
        })
        .collect::<Result<_, String>>()?;

    let result = run_bp_without_reference(&data.model, &data.observations, settings)?;
    let query_errors: Vec<Value> = QUERY_VARS
        .iter()
        .enumerate()
        .map(|(index, &variable)| {
            let bp = result.marginals[variable].clone();
            let exact = exact_marginals[index];
            json!({
                "variable": variable,
                "bp_marginal": bp,
                "exact_marginal": exact,
                "abs_error": [
                    (bp[0] - exact[0]).abs(),
                    (bp[1] - exact[1]).abs(),
                ],
            })
        })
        .collect();
    let query_max_error = QUERY_VARS
        .iter()
        .enumerate()
        .map(|(index, &variable)| {
            (result.marginals[variable][0] - exact_marginals[index][0])
                .abs()
                .max((result.marginals[variable][1] - exact_marginals[index][1]).abs())
        })
        .fold(0.0f64, f64::max);
    let accuracy_status = match (result.converged, query_max_error <= settings.tolerance) {
        (true, true) => "converged_and_query_accurate",
        (true, false) => "converged_but_query_inaccurate",
        (false, true) => "not_converged_but_query_accurate",
        (false, false) => "not_converged_and_query_inaccurate",
    };
    let history: Vec<Value> = result
        .history
        .iter()
        .map(|record| {
            let mut query_beliefs = Map::new();
            for &variable in &QUERY_VARS {
                query_beliefs.insert(variable.to_string(), json!(record.beliefs[variable]));
            }
            json!({
                "sweep": record.sweep,
                "residual": record.residual,
                "cumulative_update_work": record.cumulative_update_work,
                "query_beliefs": query_beliefs,
            })
        })
        .collect();
    let final_messages = compact_messages(data, &result.final_messages)?;
    let value = json!({
        "schema": "infer-week9-promedus-bp-v1",
        "benchmark": "Promedus_14",
        "method": "bp",
        "model": data.model_path,
        "evidence_file": data.evidence_path,
        "observations": observations_json(data),
        "query_vars": QUERY_VARS,
        "settings": {
            "damping": settings.damping,
            "tolerance": settings.tolerance,
            "max_sweeps": settings.max_sweeps,
            "synchronous": true,
            "message_initialization": "uniform",
            "proposal_normalization": "every message proposal",
            "damping_rule": "m_new = (1-damping)*m_old + damping*F(m_old)",
            "residual_definition": "max abs(F(m)-m) over all messages and states",
            "beliefs_state": "same message state as the recorded residual",
        },
        "converged": result.converged,
        "convergence_status": result.convergence_status,
        "accuracy_status": accuracy_status,
        "final_residual": result.final_residual,
        "message_updates": result.message_updates,
        "recorded_sweeps": result.history.len(),
        "cumulative_update_work": result.cumulative_update_work,
        "runtime_seconds": result.runtime_seconds,
        "selected_query": {
            "variables": QUERY_VARS,
            "exact_marginals": exact_marginals,
            "bp_marginals": QUERY_VARS.iter().map(|&v| result.marginals[v].clone()).collect::<Vec<_>>(),
            "errors": query_errors,
            "max_abs_error": query_max_error,
            "tolerance": settings.tolerance,
        },
        "marginals": result.marginals,
        "history": history,
        "final_messages": final_messages,
        "note": "Promedus BP computes all 414 node beliefs internally; the trace stores residual/work and selected-query beliefs per sweep, plus all final marginals, to keep the artifact manageable.",
    });
    write_value(&out_dir.as_ref().join("run.json"), &value)?;
    Ok(result)
}

fn compact_messages(data: &PromedusData, messages: &BpMessages) -> Result<Value, String> {
    let factors = factors_with_evidence(&data.model, &data.observations)?;
    let mut v2f = Vec::new();
    for variable in 0..data.model.num_vars() {
        for factor in 0..factors.len() {
            if !messages.variable_to_factor[variable][factor].is_empty() {
                v2f.push(json!({
                    "variable": variable,
                    "factor": factor,
                    "values": messages.variable_to_factor[variable][factor],
                }));
            }
        }
    }
    let mut f2v = Vec::new();
    for (factor_index, factor) in factors.iter().enumerate() {
        for (position, &variable) in factor.vars.iter().enumerate() {
            f2v.push(json!({
                "factor": factor_index,
                "position": position,
                "variable": variable,
                "values": messages.factor_to_variable[factor_index][position],
            }));
        }
    }
    Ok(json!({
        "variable_to_factor": v2f,
        "factor_to_variable": f2v,
    }))
}

fn parse_evidence(path: &Path) -> Result<Vec<(usize, usize)>, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let count = tokens
        .first()
        .ok_or_else(|| "empty evidence file".to_string())?
        .parse::<usize>()
        .map_err(|error| format!("invalid evidence count: {error}"))?;
    if tokens.len() != 1 + 2 * count {
        return Err(format!(
            "evidence file has {} tokens, expected {}",
            tokens.len(),
            1 + 2 * count
        ));
    }
    let mut observations = Vec::with_capacity(count);
    for index in 0..count {
        let variable = tokens[1 + 2 * index]
            .parse::<usize>()
            .map_err(|error| format!("invalid evidence variable: {error}"))?;
        let state = tokens[2 + 2 * index]
            .parse::<usize>()
            .map_err(|error| format!("invalid evidence state: {error}"))?;
        observations.push((variable, state));
    }
    Ok(observations)
}

fn parse_pr(path: &Path) -> Result<f64, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.first() != Some(&"PR") {
        return Err(format!("{} is not a PR file", path.display()));
    }
    tokens
        .get(1)
        .ok_or_else(|| "PR file has no value".to_string())?
        .parse::<f64>()
        .map_err(|error| format!("invalid PR value: {error}"))
}

fn parse_mar(path: &Path) -> Result<Vec<Vec<f64>>, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.first() != Some(&"MAR") {
        return Err(format!("{} is not a MAR file", path.display()));
    }
    let count = tokens
        .get(1)
        .ok_or_else(|| "MAR file has no variable count".to_string())?
        .parse::<usize>()
        .map_err(|error| format!("invalid MAR variable count: {error}"))?;
    let mut cursor = 2usize;
    let mut marginals = Vec::with_capacity(count);
    for _ in 0..count {
        let states = tokens
            .get(cursor)
            .ok_or_else(|| "unexpected end of MAR file".to_string())?
            .parse::<usize>()
            .map_err(|error| format!("invalid MAR state count: {error}"))?;
        cursor += 1;
        let mut values = Vec::with_capacity(states);
        for _ in 0..states {
            let value = tokens
                .get(cursor)
                .ok_or_else(|| "unexpected end of MAR file".to_string())?
                .parse::<f64>()
                .map_err(|error| format!("invalid MAR value: {error}"))?;
            cursor += 1;
            values.push(value);
        }
        marginals.push(values);
    }
    if cursor != tokens.len() {
        return Err(format!(
            "MAR file has {} trailing tokens",
            tokens.len() - cursor
        ));
    }
    Ok(marginals)
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("could not read {}: {error}", path.display()))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("could not parse {}: {error}", path.display()))
}

fn write_value(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(value)
        .map_err(|error| format!("could not serialize {}: {error}", path.display()))?;
    fs::write(path, format!("{text}\n"))
        .map_err(|error| format!("could not write {}: {error}", path.display()))
}
