//! The `plan`, `count` and `sample` magnet modes.
//!
//! * `plan` builds the tensor network, lets `omeco` choose a binary tree and
//!   reports `num_vars`, `tc` and `sc` without contracting anything.
//! * `count` contracts the network exactly with rescaled `f64` tensors
//!   (`log Z`), and again with the `MinCount` min-plus semiring (ground-state
//!   energy and degeneracy).
//! * `sample` stores every intermediate tensor of one contraction and then
//!   draws conditional samples top-down from the root.  A node's summed
//!   indices are drawn from the product of its two children at the values
//!   already fixed by its ancestors.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{bail, Result};
use serde_json::{json, Value};

use crate::model::SpinModel;
use crate::planner::{build_plan, Order, Plan, PlanKind};
use crate::rng::SplitMix64;
use crate::tensor::{contract_min_count, contract_scaled, rescale, Tensor};
use crate::{MetricValue, TableRow};

fn metric_row(mode: &str, metric: &str, value: MetricValue, runtime_ms: f64) -> TableRow {
    TableRow {
        mode: mode.to_string(),
        metric: metric.to_string(),
        value,
        runtime_ms,
    }
}

/// Serialize a `u128` count without losing precision.
fn count_json(count: u128) -> Value {
    if count <= u64::MAX as u128 {
        json!(count as u64)
    } else {
        json!(count.to_string())
    }
}

fn network_json(model: &SpinModel, labels: &[Vec<usize>]) -> Value {
    json!({
        "num_tensors": labels.len(),
        "num_vars": model.num_vars,
        "input_labels": labels,
        "output_labels": [],
    })
}

// ---------------------------------------------------------------- plan mode

pub fn run_plan(
    model: &SpinModel,
    order: Order,
    seed: u64,
    out: &str,
) -> Result<(Value, Vec<TableRow>)> {
    let labels = model.tensor_labels();
    let started = Instant::now();
    let plan = build_plan(&labels, model.num_vars, order)?;
    let plan_ms = started.elapsed().as_secs_f64() * 1000.0;

    let rows = vec![
        metric_row(
            "plan",
            "num_vars",
            MetricValue::Int(plan.num_vars as i128),
            0.0,
        ),
        metric_row("plan", "tc", MetricValue::Float(plan.tc), plan_ms),
        metric_row("plan", "sc", MetricValue::Float(plan.sc), plan_ms),
    ];

    let report = json!({
        "schema_version": 1,
        "mode": "plan",
        "seed": seed,
        "parameters": {
            "mode": "plan",
            "seed": seed,
            "out": out,
            "order": order.as_str(),
        },
        "model": model.evidence(),
        "network": network_json(model, &labels),
        "plan": &plan,
        "summary": {
            "num_vars": plan.num_vars,
            "num_tensors": labels.len(),
            "tc": plan.tc,
            "sc": plan.sc,
            "rwc": plan.rwc,
            "runtime_ms": plan_ms,
        },
    });
    Ok((report, rows))
}

// --------------------------------------------------------------- count mode

pub fn run_count(
    model: &SpinModel,
    beta: f64,
    order: Order,
    seed: u64,
    out: &str,
) -> Result<(Value, Vec<TableRow>)> {
    validate_beta(beta)?;
    let labels = model.tensor_labels();
    let started_plan = Instant::now();
    let plan = build_plan(&labels, model.num_vars, order)?;
    let plan_ms = started_plan.elapsed().as_secs_f64() * 1000.0;

    let weights = model.weight_tensors(beta);
    let started_logz = Instant::now();
    let (stored, log_scale_sum) = contract_scaled(&plan, &weights);
    let logz_ms = started_logz.elapsed().as_secs_f64() * 1000.0;
    let root = &stored[plan.root];
    if root.data.len() != 1 {
        bail!("contraction root is not a scalar");
    }
    let root_normalized = root.data[0];
    let log_z = log_scale_sum + root_normalized.abs().ln();

    let min_inputs = model.min_count_tensors();
    let started_min = Instant::now();
    let min_stored = contract_min_count(&plan, &min_inputs);
    let min_ms = started_min.elapsed().as_secs_f64() * 1000.0;
    let min_value = min_stored[plan.root].data[0];
    if min_value.count == 0 {
        bail!("min-plus contraction found no spin configuration");
    }
    let total_ms = logz_ms + min_ms;

    let rows = vec![
        metric_row("count", "sc", MetricValue::Float(plan.sc), plan_ms),
        metric_row("count", "tc", MetricValue::Float(plan.tc), plan_ms),
        metric_row("count", "log_z", MetricValue::Float(log_z), logz_ms),
        metric_row(
            "count",
            "min_energy",
            MetricValue::Int(min_value.energy as i128),
            min_ms,
        ),
        metric_row(
            "count",
            "min_energy_count",
            MetricValue::Text(min_value.count.to_string()),
            min_ms,
        ),
    ];

    let report = json!({
        "schema_version": 1,
        "mode": "count",
        "seed": seed,
        "parameters": {
            "mode": "count",
            "seed": seed,
            "out": out,
            "order": order.as_str(),
            "beta": beta,
        },
        "model": model.evidence(),
        "network": network_json(model, &labels),
        "plan": &plan,
        "log_z": log_z,
        "log_scale_sum": log_scale_sum,
        "root_normalized": root_normalized,
        "min_energy": min_value.energy,
        "min_energy_count": count_json(min_value.count),
        "summary": {
            "num_vars": plan.num_vars,
            "num_tensors": labels.len(),
            "tc": plan.tc,
            "sc": plan.sc,
            "log_z": log_z,
            "min_energy": min_value.energy,
            "min_energy_count": count_json(min_value.count),
            "logz_runtime_ms": logz_ms,
            "min_runtime_ms": min_ms,
            "runtime_ms": total_ms,
        },
    });
    Ok((report, rows))
}

// -------------------------------------------------------------- sample mode

pub fn run_sample(
    model: &SpinModel,
    beta: f64,
    order: Order,
    seed: u64,
    samples: usize,
    out: &str,
) -> Result<(Value, Vec<TableRow>)> {
    validate_beta(beta)?;
    if samples == 0 {
        bail!("--samples must be at least 1");
    }
    let labels = model.tensor_labels();
    let started_plan = Instant::now();
    let plan = build_plan(&labels, model.num_vars, order)?;
    let plan_ms = started_plan.elapsed().as_secs_f64() * 1000.0;

    let weights = model.weight_tensors(beta);
    let started_contract = Instant::now();
    let (stored, log_scale_sum) = contract_scaled(&plan, &weights);
    let contract_ms = started_contract.elapsed().as_secs_f64() * 1000.0;
    let root = &stored[plan.root];
    let log_z = log_scale_sum + root.data[0].abs().ln();

    let started_sampling = Instant::now();
    let mut rng = SplitMix64::new(seed);
    let mut records = Vec::with_capacity(samples);
    let mut energies = Vec::with_capacity(samples);
    for _ in 0..samples {
        let assignment = draw_sample(&plan, &stored, &weights, &mut rng, model.num_vars);
        let spins: Vec<i8> = assignment
            .iter()
            .map(|&index| crate::model::spin_from_index(index))
            .collect();
        let energy = model.energy(&spins);
        energies.push(energy);
        records.push(json!({
            "spins": spins,
            "energy": energy,
        }));
    }
    let sampling_ms = started_sampling.elapsed().as_secs_f64() * 1000.0;
    let total_ms = contract_ms + sampling_ms;

    let sum_energy: f64 = energies.iter().map(|&energy| energy as f64).sum();
    let mean_energy = sum_energy / energies.len() as f64;
    let min_energy = *energies.iter().min().unwrap();
    let max_energy = *energies.iter().max().unwrap();

    let rows = vec![
        metric_row("sample", "sc", MetricValue::Float(plan.sc), plan_ms),
        metric_row("sample", "tc", MetricValue::Float(plan.tc), plan_ms),
        metric_row(
            "sample",
            "num_samples",
            MetricValue::Int(samples as i128),
            sampling_ms,
        ),
        metric_row(
            "sample",
            "mean_energy",
            MetricValue::Float(mean_energy),
            sampling_ms,
        ),
        metric_row(
            "sample",
            "min_energy",
            MetricValue::Int(min_energy as i128),
            sampling_ms,
        ),
        metric_row(
            "sample",
            "max_energy",
            MetricValue::Int(max_energy as i128),
            sampling_ms,
        ),
    ];

    let report = json!({
        "schema_version": 1,
        "mode": "sample",
        "seed": seed,
        "parameters": {
            "mode": "sample",
            "seed": seed,
            "out": out,
            "order": order.as_str(),
            "beta": beta,
            "samples": samples,
        },
        "model": model.evidence(),
        "network": network_json(model, &labels),
        "plan": &plan,
        "log_z": log_z,
        "log_scale_sum": log_scale_sum,
        "samples": records,
        "summary": {
            "num_vars": plan.num_vars,
            "num_tensors": labels.len(),
            "tc": plan.tc,
            "sc": plan.sc,
            "num_samples": samples,
            "mean_energy": mean_energy,
            "min_energy": min_energy,
            "max_energy": max_energy,
            "contract_runtime_ms": contract_ms,
            "sampling_runtime_ms": sampling_ms,
            "runtime_ms": total_ms,
        },
    });
    Ok((report, rows))
}

fn validate_beta(beta: f64) -> Result<()> {
    if !beta.is_finite() || beta < 0.0 {
        bail!("--beta must be a finite non-negative inverse temperature, got {beta}");
    }
    Ok(())
}

/// Draw one full assignment of `num_vars` binary indices.
fn draw_sample(
    plan: &Plan,
    stored: &[Tensor<f64>],
    inputs: &[Tensor<f64>],
    rng: &mut SplitMix64,
    num_vars: usize,
) -> Vec<u8> {
    let mut values = vec![u8::MAX; num_vars];
    let root = &plan.nodes[plan.root];
    if let PlanKind::Leaf { tensor } = root.kind {
        // Single-tensor network: the stored root is already a scalar, so draw
        // directly from the unreduced input tensor.
        let mut tensor = inputs[tensor].clone();
        rescale(&mut tensor);
        let choice = rng.categorical(&tensor.data);
        assign_flat(&mut values, &tensor.labels, &tensor.shape, choice);
        return values;
    }
    walk(plan.root, plan, stored, rng, &mut values);
    for (index, &value) in values.iter().enumerate() {
        assert!(value < 2, "variable {index} was never sampled");
    }
    values
}

fn walk(id: usize, plan: &Plan, stored: &[Tensor<f64>], rng: &mut SplitMix64, values: &mut [u8]) {
    let node = &plan.nodes[id];
    let PlanKind::Internal { left, right } = node.kind else {
        return;
    };
    let a = &stored[left];
    let b = &stored[right];
    let bit_of: HashMap<usize, usize> = node
        .summed
        .iter()
        .enumerate()
        .map(|(bit, &label)| (label, bit))
        .collect();
    let item_count = 1usize << node.summed.len();
    let mut weights = vec![0.0f64; item_count];
    for (mask, weight) in weights.iter_mut().enumerate() {
        let ia = index_with(a, &bit_of, mask, values);
        let ib = index_with(b, &bit_of, mask, values);
        *weight = a.data[ia] * b.data[ib];
    }
    let choice = rng.categorical(&weights);
    for (bit, &label) in node.summed.iter().enumerate() {
        values[label] = ((choice >> bit) & 1) as u8;
    }
    walk(left, plan, stored, rng, values);
    walk(right, plan, stored, rng, values);
}

fn index_with(
    tensor: &Tensor<f64>,
    bit_of: &HashMap<usize, usize>,
    mask: usize,
    values: &[u8],
) -> usize {
    let mut index = 0usize;
    let mut stride = 1usize;
    for dim in (0..tensor.labels.len()).rev() {
        let label = tensor.labels[dim];
        let coordinate = match bit_of.get(&label) {
            Some(&bit) => (mask >> bit) & 1,
            None => {
                let value = values[label];
                assert!(value < 2, "label {label} is not assigned before sampling");
                value as usize
            }
        };
        index += coordinate * stride;
        stride *= tensor.shape[dim];
    }
    index
}

fn assign_flat(values: &mut [u8], labels: &[usize], shape: &[usize], flat: usize) {
    let mut remainder = flat;
    let mut stride = shape.iter().product::<usize>();
    for dim in 0..labels.len() {
        stride /= shape[dim];
        let coordinate = remainder.checked_div(stride).unwrap_or(0);
        remainder = remainder.checked_rem(stride).unwrap_or(0);
        values[labels[dim]] = coordinate as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::Order;

    fn brute_force(model: &SpinModel) -> Vec<(i64, u128)> {
        let n = model.num_vars;
        let mut energies: HashMap<i64, u128> = HashMap::new();
        for mask in 0..(1usize << n) {
            let spins: Vec<i8> = (0..n)
                .map(|i| if (mask >> i) & 1 == 1 { 1 } else { -1 })
                .collect();
            *energies.entry(model.energy(&spins)).or_insert(0) += 1;
        }
        let mut rows: Vec<(i64, u128)> = energies.into_iter().collect();
        rows.sort_unstable();
        rows
    }

    #[test]
    fn count_matches_brute_force_log_z_and_ground_state() {
        let model = SpinModel::from_lattice(3, 0.3, 2026).unwrap();
        let beta = 0.5;
        let (report, _) = run_count(&model, beta, Order::Greedy, 2026, "test").unwrap();
        let log_z = report["log_z"].as_f64().unwrap();

        let rows = brute_force(&model);
        let exact_z: f64 = rows
            .iter()
            .map(|(energy, count)| (*count as f64) * (-beta * (*energy as f64)).exp())
            .sum();
        assert!(
            (log_z - exact_z.ln()).abs() < 1e-10,
            "{log_z} vs {}",
            exact_z.ln()
        );

        let (min_energy, min_count) = rows[0];
        assert_eq!(report["min_energy"].as_i64().unwrap(), min_energy);
        let reported_count: u128 = report["min_energy_count"]
            .as_str()
            .map(|text| text.parse().unwrap())
            .unwrap_or_else(|| report["min_energy_count"].as_u64().unwrap() as u128);
        assert_eq!(reported_count, min_count);
    }

    #[test]
    fn ferromagnetic_lattice_ground_state_is_twofold() {
        let model = SpinModel::from_lattice(3, 0.0, 1).unwrap();
        let (report, _) = run_count(&model, 0.4, Order::Greedy, 1, "test").unwrap();
        assert_eq!(
            report["min_energy"].as_i64().unwrap(),
            -(model.num_bonds() as i64)
        );
        assert_eq!(report["min_energy_count"].as_u64().unwrap(), 2);
    }

    #[test]
    fn sample_energies_are_never_below_the_ground_state() {
        let model = SpinModel::from_lattice(3, 0.3, 2026).unwrap();
        let (report, _) = run_sample(&model, 0.5, Order::Greedy, 11, 200, "test").unwrap();
        let ground = report["summary"]["min_energy"].as_i64().unwrap();
        for sample in report["samples"].as_array().unwrap() {
            assert!(sample["energy"].as_i64().unwrap() >= ground);
        }
    }

    #[test]
    fn zero_beta_gives_the_uniform_partition_function() {
        let model = SpinModel::from_lattice(2, 0.5, 3).unwrap();
        let (report, _) = run_count(&model, 0.0, Order::Greedy, 3, "test").unwrap();
        let expected = (model.num_vars as f64) * 2.0_f64.ln();
        assert!((report["log_z"].as_f64().unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn single_tensor_network_counts_and_samples() {
        // One spin with field h = 1: E = s, so Z = 2 cosh(beta).
        let model = SpinModel {
            kind: crate::model::ModelKind::Bundle(crate::model::BundleParams {
                input: "inline".to_string(),
            }),
            num_vars: 1,
            bonds: Vec::new(),
            fields: vec![1],
        };
        let beta = 0.7;
        let (report, _) = run_count(&model, beta, Order::Greedy, 1, "test").unwrap();
        let exact = (2.0 * beta.cosh()).ln();
        assert!((report["log_z"].as_f64().unwrap() - exact).abs() < 1e-12);
        assert_eq!(report["min_energy"].as_i64().unwrap(), -1);
        assert_eq!(report["min_energy_count"].as_u64().unwrap(), 1);

        // The energy is E = s, so spin -1 is the ground state.  Spin +1 has
        // probability e^{-beta} / (2 cosh beta).
        let (sample_report, _) = run_sample(&model, beta, Order::Greedy, 7, 4000, "test").unwrap();
        let samples = sample_report["samples"].as_array().unwrap();
        let up = samples
            .iter()
            .filter(|sample| sample["spins"][0].as_i64() == Some(1))
            .count();
        let empirical = up as f64 / samples.len() as f64;
        let exact_probability = (-beta).exp() / (2.0 * beta.cosh());
        assert!(
            (empirical - exact_probability).abs() < 0.04,
            "{empirical} vs {exact_probability}"
        );
    }

    #[test]
    fn draws_from_one_stored_tree_are_seeded() {
        // omeco 0.2.6 may choose a different tree between processes (it
        // iterates randomized hash sets), so reproducibility is guaranteed
        // for the random draws given one stored plan and seed.
        let model = SpinModel::from_lattice(3, 0.3, 2026).unwrap();
        let plan = build_plan(&model.tensor_labels(), model.num_vars, Order::Greedy).unwrap();
        let weights = model.weight_tensors(0.5);
        let (stored, _) = contract_scaled(&plan, &weights);
        let draw = |seed: u64| {
            let mut rng = SplitMix64::new(seed);
            (0..20)
                .map(|_| draw_sample(&plan, &stored, &weights, &mut rng, model.num_vars))
                .collect::<Vec<_>>()
        };
        let a = draw(99);
        let b = draw(99);
        let c = draw(100);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn empirical_samples_match_boltzmann_probabilities() {
        // Three independent-ish spins on an open 2x2 lattice: exact enumeration.
        let model = SpinModel::from_lattice(2, 0.5, 5).unwrap();
        let beta = 0.7;
        let samples = 8000usize;
        let (report, _) = run_sample(&model, beta, Order::Greedy, 123, samples, "test").unwrap();

        let rows = brute_force(&model);
        let z: f64 = rows
            .iter()
            .map(|(energy, count)| (*count as f64) * (-beta * (*energy as f64)).exp())
            .sum();
        let mut expected: HashMap<Vec<i8>, f64> = HashMap::new();
        for mask in 0..(1usize << model.num_vars) {
            let spins: Vec<i8> = (0..model.num_vars)
                .map(|i| if (mask >> i) & 1 == 1 { 1 } else { -1 })
                .collect();
            let p = (-beta * (model.energy(&spins) as f64)).exp() / z;
            expected.insert(spins, p);
        }

        let mut observed: HashMap<Vec<i8>, usize> = HashMap::new();
        for sample in report["samples"].as_array().unwrap() {
            let spins: Vec<i8> = sample["spins"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i8)
                .collect();
            *observed.entry(spins).or_insert(0) += 1;
        }
        for (spins, probability) in expected {
            let empirical = *observed.get(&spins).unwrap_or(&0) as f64 / samples as f64;
            assert!(
                (empirical - probability).abs() < 0.03,
                "{spins:?}: empirical {empirical} vs exact {probability}"
            );
        }
    }
}
