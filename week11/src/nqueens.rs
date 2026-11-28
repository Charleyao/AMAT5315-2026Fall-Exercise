//! N-queens as a sparse carry-tensor network.
//!
//! Every square `(r,c)` has one bit `x[r][c]`.  Four carry tensors
//! `T(c_in, x, c_out)` belong to the square's row, column and two diagonals.
//! `T` is 1 exactly at `(c_in,x,c_out) = (0,0,0), (0,1,1), (1,0,1)`, i.e. the
//! carry counts queens and saturates at one.  Rows and columns start at carry
//! 0 and end at carry 1 (exactly one queen); diagonal carries start at 0 and
//! are free at the end (at most one queen).  Contracting the 0/1 network
//! therefore counts valid boards exactly.
//!
//! The network is contracted with *sparse* integer tensors: only nonzero
//! entries are stored and joined.  The same stored tree is used for uniform
//! sampling: all valid boards have weight 1, so the stored-tree conditional
//! sampler draws them uniformly.

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use anyhow::{bail, Result};
use serde_json::{json, Value};

use crate::planner::{build_plan, Order, Plan, PlanKind};
use crate::rng::SplitMix64;
use crate::{MetricValue, TableRow};

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        result[i] = result[i + 1] * shape[i + 1];
    }
    result
}

fn flat_index(index: &[usize], strides: &[usize]) -> usize {
    index
        .iter()
        .zip(strides.iter())
        .map(|(value, stride)| value * stride)
        .sum()
}

fn decode(flat: usize, shape: &[usize], strides: &[usize]) -> Vec<usize> {
    let mut index = vec![0usize; shape.len()];
    let mut remainder = flat;
    for dim in 0..shape.len() {
        index[dim] = remainder / strides[dim];
        remainder %= strides[dim];
    }
    index
}

/// A dense-shaped tensor storing only its nonzero entries, sorted by flat index.
#[derive(Debug, Clone)]
pub struct SparseTensor {
    pub labels: Vec<usize>,
    pub shape: Vec<usize>,
    /// `(flat row-major index, value)`, strictly increasing flat index.
    pub entries: Vec<(usize, u128)>,
}

impl SparseTensor {
    /// Build from full index tuples given in the supplied label order.
    /// Labels are sorted internally and the indices are permuted to match.
    pub fn from_indexed(
        labels: Vec<usize>,
        shape: Vec<usize>,
        entries: Vec<(Vec<usize>, u128)>,
    ) -> Self {
        assert_eq!(labels.len(), shape.len());
        let mut order: Vec<usize> = (0..labels.len()).collect();
        order.sort_by_key(|&i| labels[i]);
        let sorted_labels: Vec<usize> = order.iter().map(|&i| labels[i]).collect();
        let sorted_shape: Vec<usize> = order.iter().map(|&i| shape[i]).collect();
        let sorted_strides = strides(&sorted_shape);
        let mut map: BTreeMap<usize, u128> = BTreeMap::new();
        for (index, value) in entries {
            assert_eq!(index.len(), labels.len());
            let sorted_index: Vec<usize> = order.iter().map(|&i| index[i]).collect();
            let flat = flat_index(&sorted_index, &sorted_strides);
            *map.entry(flat).or_insert(0) += value;
        }
        Self {
            labels: sorted_labels,
            shape: sorted_shape,
            entries: map.into_iter().collect(),
        }
    }

    /// `T(c_in,x,c_out)` = 1 at (0,0,0), (0,1,1), (1,0,1).
    pub fn carry(c_in: usize, x: usize, c_out: usize) -> Self {
        Self::from_indexed(
            vec![c_in, x, c_out],
            vec![2, 2, 2],
            vec![(vec![0, 0, 0], 1), (vec![0, 1, 1], 1), (vec![1, 0, 1], 1)],
        )
    }

    /// Boundary vector selecting carry 0.
    pub fn start0(label: usize) -> Self {
        Self::from_indexed(vec![label], vec![2], vec![(vec![0], 1)])
    }

    /// Boundary vector selecting carry 1.
    pub fn end1(label: usize) -> Self {
        Self::from_indexed(vec![label], vec![2], vec![(vec![1], 1)])
    }

    fn get_flat(&self, flat: usize) -> u128 {
        match self
            .entries
            .binary_search_by_key(&flat, |&(index, _)| index)
        {
            Ok(position) => self.entries[position].1,
            Err(_) => 0,
        }
    }

    /// Sum over the given labels.
    fn reduce(&self, summed: &[usize]) -> Self {
        if summed.is_empty() {
            return self.clone();
        }
        let out_labels: Vec<usize> = self
            .labels
            .iter()
            .copied()
            .filter(|label| !summed.contains(label))
            .collect();
        let out_shape: Vec<usize> = out_labels
            .iter()
            .map(|label| self.shape[self.labels.binary_search(label).unwrap()])
            .collect();
        let in_strides = strides(&self.shape);
        let out_strides = strides(&out_shape);
        let mut map: BTreeMap<usize, u128> = BTreeMap::new();
        for &(flat, value) in &self.entries {
            let index = decode(flat, &self.shape, &in_strides);
            let out_index: Vec<usize> = out_labels
                .iter()
                .map(|label| index[self.labels.binary_search(label).unwrap()])
                .collect();
            let out_flat = flat_index(&out_index, &out_strides);
            *map.entry(out_flat).or_insert(0) += value;
        }
        Self {
            labels: out_labels,
            shape: out_shape,
            entries: map.into_iter().collect(),
        }
    }

    /// Sparse pairwise contraction, keeping only `out_labels`.
    fn contract(&self, other: &Self, out_labels: &[usize]) -> Self {
        let mut out_labels = out_labels.to_vec();
        out_labels.sort_unstable();
        out_labels.dedup();

        let sum_only_a: Vec<usize> = self
            .labels
            .iter()
            .copied()
            .filter(|label| {
                other.labels.binary_search(label).is_err() && !out_labels.contains(label)
            })
            .collect();
        let sum_only_b: Vec<usize> = other
            .labels
            .iter()
            .copied()
            .filter(|label| {
                self.labels.binary_search(label).is_err() && !out_labels.contains(label)
            })
            .collect();
        let a = if sum_only_a.is_empty() {
            self.clone()
        } else {
            self.reduce(&sum_only_a)
        };
        let b = if sum_only_b.is_empty() {
            other.clone()
        } else {
            other.reduce(&sum_only_b)
        };

        let out_shape: Vec<usize> = out_labels
            .iter()
            .map(|label| {
                if let Ok(position) = a.labels.binary_search(label) {
                    a.shape[position]
                } else {
                    let position = b
                        .labels
                        .binary_search(label)
                        .expect("output label missing from both inputs");
                    b.shape[position]
                }
            })
            .collect();
        let out_strides = strides(&out_shape);

        let shared: Vec<usize> = a
            .labels
            .iter()
            .copied()
            .filter(|label| b.labels.binary_search(label).is_ok())
            .collect();
        let a_out_position: Vec<Option<usize>> = out_labels
            .iter()
            .map(|label| a.labels.binary_search(label).ok())
            .collect();
        let b_out_position: Vec<Option<usize>> = out_labels
            .iter()
            .map(|label| b.labels.binary_search(label).ok())
            .collect();
        let a_strides = strides(&a.shape);
        let b_strides = strides(&b.shape);

        // Index the right tensor by the shared-label assignment.
        let mut b_map: HashMap<Vec<u8>, Vec<(usize, u128)>> = HashMap::new();
        for &(flat, value) in &b.entries {
            let index = decode(flat, &b.shape, &b_strides);
            let key: Vec<u8> = shared
                .iter()
                .map(|label| index[b.labels.binary_search(label).unwrap()] as u8)
                .collect();
            let partial_b: usize = out_labels
                .iter()
                .enumerate()
                .filter_map(|(dim, _)| {
                    if a_out_position[dim].is_none() {
                        b_out_position[dim].map(|position| index[position] * out_strides[dim])
                    } else {
                        None
                    }
                })
                .sum();
            b_map.entry(key).or_default().push((partial_b, value));
        }

        let mut map: BTreeMap<usize, u128> = BTreeMap::new();
        for &(flat, a_value) in &a.entries {
            let index = decode(flat, &a.shape, &a_strides);
            let key: Vec<u8> = shared
                .iter()
                .map(|label| index[a.labels.binary_search(label).unwrap()] as u8)
                .collect();
            let partial_a: usize = out_labels
                .iter()
                .enumerate()
                .filter_map(|(dim, _)| {
                    a_out_position[dim].map(|position| index[position] * out_strides[dim])
                })
                .sum();
            if let Some(b_entries) = b_map.get(&key) {
                for &(partial_b, b_value) in b_entries {
                    *map.entry(partial_a + partial_b).or_insert(0) +=
                        a_value.saturating_mul(b_value);
                }
            }
        }

        Self {
            labels: out_labels,
            shape: out_shape,
            entries: map.into_iter().collect(),
        }
    }

    /// Restrict to entries matching the already-assigned `output` labels and
    /// return a map from the assignment of `summed` labels to its value.
    fn filtered_weights(
        &self,
        summed: &[usize],
        output: &[usize],
        values: &[u8],
    ) -> HashMap<Vec<u8>, u128> {
        let tensor_strides = strides(&self.shape);
        let mut map: HashMap<Vec<u8>, u128> = HashMap::new();
        for &(flat, value) in &self.entries {
            let index = decode(flat, &self.shape, &tensor_strides);
            let mut matches = true;
            for &label in output {
                if let Ok(position) = self.labels.binary_search(&label) {
                    if index[position] as u8 != values[label] {
                        matches = false;
                        break;
                    }
                }
            }
            if !matches {
                continue;
            }
            let key: Vec<u8> = summed
                .iter()
                .map(|&label| index[self.labels.binary_search(&label).unwrap()] as u8)
                .collect();
            *map.entry(key).or_insert(0) += value;
        }
        map
    }
}

/// The N-queens carry network.
pub struct NQueensNetwork {
    pub n: usize,
    pub num_vars: usize,
    pub tensors: Vec<SparseTensor>,
    /// `x_labels[r*n+c]` is the bit for square `(r,c)`.
    pub x_labels: Vec<usize>,
}

struct LabelAllocator {
    next: usize,
}

impl LabelAllocator {
    fn alloc(&mut self) -> usize {
        let value = self.next;
        self.next += 1;
        value
    }
}

impl NQueensNetwork {
    pub fn input_labels(&self) -> Vec<Vec<usize>> {
        self.tensors
            .iter()
            .map(|tensor| tensor.labels.clone())
            .collect()
    }
}

/// Build the N-queens carry network.
pub fn build_network(n: usize) -> Result<NQueensNetwork> {
    if n < 1 {
        bail!("--n must be at least 1");
    }
    let mut allocator = LabelAllocator { next: 0 };

    let mut x_labels = vec![0usize; n * n];
    for slot in &mut x_labels {
        *slot = allocator.alloc();
    }
    let mut row = vec![vec![0usize; n + 1]; n];
    for chain in &mut row {
        for value in chain {
            *value = allocator.alloc();
        }
    }
    let mut col = vec![vec![0usize; n + 1]; n];
    for chain in &mut col {
        for value in chain {
            *value = allocator.alloc();
        }
    }

    let mut d1_squares: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 2 * n - 1];
    let mut d2_squares: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 2 * n - 1];
    for r in 0..n {
        for c in 0..n {
            d1_squares[c + n - 1 - r].push((r, c));
            d2_squares[r + c].push((r, c));
        }
    }
    for squares in &mut d1_squares {
        squares.sort_unstable();
    }
    for squares in &mut d2_squares {
        squares.sort_unstable();
    }

    let mut d1_labels: Vec<Vec<usize>> = Vec::with_capacity(2 * n - 1);
    let mut d1_position = vec![0usize; n * n];
    for squares in &d1_squares {
        let mut chain = Vec::with_capacity(squares.len() + 1);
        for _ in 0..=squares.len() {
            chain.push(allocator.alloc());
        }
        for (position, &(r, c)) in squares.iter().enumerate() {
            d1_position[r * n + c] = position;
        }
        d1_labels.push(chain);
    }
    let mut d2_labels: Vec<Vec<usize>> = Vec::with_capacity(2 * n - 1);
    let mut d2_position = vec![0usize; n * n];
    for squares in &d2_squares {
        let mut chain = Vec::with_capacity(squares.len() + 1);
        for _ in 0..=squares.len() {
            chain.push(allocator.alloc());
        }
        for (position, &(r, c)) in squares.iter().enumerate() {
            d2_position[r * n + c] = position;
        }
        d2_labels.push(chain);
    }

    let mut tensors = Vec::with_capacity(4 * n * n + 4 * n + 2 * (2 * n - 1));
    for r in 0..n {
        for c in 0..n {
            let x = x_labels[r * n + c];
            tensors.push(SparseTensor::carry(row[r][c], x, row[r][c + 1]));
            tensors.push(SparseTensor::carry(col[c][r], x, col[c][r + 1]));
            let d = c + n - 1 - r;
            let p = d1_position[r * n + c];
            tensors.push(SparseTensor::carry(d1_labels[d][p], x, d1_labels[d][p + 1]));
            let s = r + c;
            let p = d2_position[r * n + c];
            tensors.push(SparseTensor::carry(d2_labels[s][p], x, d2_labels[s][p + 1]));
        }
    }
    for chain in &row {
        tensors.push(SparseTensor::start0(chain[0]));
        tensors.push(SparseTensor::end1(chain[n]));
    }
    for chain in &col {
        tensors.push(SparseTensor::start0(chain[0]));
        tensors.push(SparseTensor::end1(chain[n]));
    }
    for chain in &d1_labels {
        tensors.push(SparseTensor::start0(chain[0]));
    }
    for chain in &d2_labels {
        tensors.push(SparseTensor::start0(chain[0]));
    }

    Ok(NQueensNetwork {
        n,
        num_vars: allocator.next,
        tensors,
        x_labels,
    })
}

/// Contract a plan, storing every sparse intermediate tensor.
fn eval_plan(plan: &Plan, inputs: &[SparseTensor]) -> Vec<SparseTensor> {
    let mut stored: Vec<SparseTensor> = Vec::with_capacity(plan.nodes.len());
    for node in &plan.nodes {
        let tensor = match &node.kind {
            PlanKind::Leaf { tensor } => {
                let input = &inputs[*tensor];
                let to_sum: Vec<usize> = input
                    .labels
                    .iter()
                    .copied()
                    .filter(|label| !node.output.contains(label))
                    .collect();
                if to_sum.is_empty() {
                    input.clone()
                } else {
                    input.reduce(&to_sum)
                }
            }
            PlanKind::Internal { left, right } => {
                stored[*left].contract(&stored[*right], &node.output)
            }
        };
        stored.push(tensor);
    }
    stored
}

fn root_count(root: &SparseTensor) -> u128 {
    assert!(root.labels.is_empty(), "root must be a scalar");
    root.get_flat(0)
}

fn metric_row(mode: &str, metric: &str, value: MetricValue, runtime_ms: f64) -> TableRow {
    TableRow {
        mode: mode.to_string(),
        metric: metric.to_string(),
        value,
        runtime_ms,
    }
}

fn count_json(count: u128) -> Value {
    if count <= u64::MAX as u128 {
        json!(count as u64)
    } else {
        json!(count.to_string())
    }
}

fn network_json(network: &NQueensNetwork) -> Value {
    json!({
        "kind": "nqueens",
        "n": network.n,
        "num_vars": network.num_vars,
        "num_tensors": network.tensors.len(),
        "x_labels": network.x_labels,
        "input_labels": network.input_labels(),
        "output_labels": [],
    })
}

// ---------------------------------------------------------------- plan mode

pub fn run_nqueens_plan(
    n: usize,
    order: Order,
    seed: u64,
    out: &str,
) -> Result<(Value, Vec<TableRow>)> {
    let network = build_network(n)?;
    let labels = network.input_labels();
    let started = Instant::now();
    let plan = build_plan(&labels, network.num_vars, order)?;
    let plan_ms = started.elapsed().as_secs_f64() * 1000.0;

    let rows = vec![
        metric_row("plan", "n", MetricValue::Int(n as i128), 0.0),
        metric_row(
            "plan",
            "num_vars",
            MetricValue::Int(network.num_vars as i128),
            0.0,
        ),
        metric_row(
            "plan",
            "num_tensors",
            MetricValue::Int(network.tensors.len() as i128),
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
            "n": n,
            "order": order.as_str(),
        },
        "network": network_json(&network),
        "plan": &plan,
        "summary": {
            "n": n,
            "num_vars": network.num_vars,
            "num_tensors": network.tensors.len(),
            "tc": plan.tc,
            "sc": plan.sc,
            "rwc": plan.rwc,
            "runtime_ms": plan_ms,
        },
    });
    Ok((report, rows))
}

// --------------------------------------------------------------- count mode

pub fn run_nqueens_count(
    n: usize,
    order: Order,
    seed: u64,
    out: &str,
) -> Result<(Value, Vec<TableRow>)> {
    let network = build_network(n)?;
    let labels = network.input_labels();
    let started_plan = Instant::now();
    let plan = build_plan(&labels, network.num_vars, order)?;
    let plan_ms = started_plan.elapsed().as_secs_f64() * 1000.0;

    let started_count = Instant::now();
    let stored = eval_plan(&plan, &network.tensors);
    let board_count = root_count(&stored[plan.root]);
    let count_ms = started_count.elapsed().as_secs_f64() * 1000.0;

    let rows = vec![
        metric_row("count", "n", MetricValue::Int(n as i128), 0.0),
        metric_row(
            "count",
            "num_vars",
            MetricValue::Int(network.num_vars as i128),
            0.0,
        ),
        metric_row("count", "sc", MetricValue::Float(plan.sc), plan_ms),
        metric_row("count", "tc", MetricValue::Float(plan.tc), plan_ms),
        metric_row(
            "count",
            "board_count",
            MetricValue::Text(board_count.to_string()),
            count_ms,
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
            "n": n,
            "order": order.as_str(),
        },
        "network": network_json(&network),
        "plan": &plan,
        "board_count": count_json(board_count),
        "summary": {
            "n": n,
            "num_vars": network.num_vars,
            "num_tensors": network.tensors.len(),
            "tc": plan.tc,
            "sc": plan.sc,
            "board_count": count_json(board_count),
            "plan_runtime_ms": plan_ms,
            "count_runtime_ms": count_ms,
            "runtime_ms": plan_ms + count_ms,
        },
    });
    Ok((report, rows))
}

// -------------------------------------------------------------- sample mode

fn board_is_valid(bits: &[u8], n: usize) -> bool {
    let at = |r: usize, c: usize| bits[r * n + c] as usize;
    for r in 0..n {
        if (0..n).map(|c| at(r, c)).sum::<usize>() != 1 {
            return false;
        }
    }
    for c in 0..n {
        if (0..n).map(|r| at(r, c)).sum::<usize>() != 1 {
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

fn walk(
    id: usize,
    plan: &Plan,
    stored: &[SparseTensor],
    rng: &mut SplitMix64,
    values: &mut [u8],
) -> Result<()> {
    let node = &plan.nodes[id];
    let PlanKind::Internal { left, right } = node.kind else {
        return Ok(());
    };
    let a = &stored[left];
    let b = &stored[right];
    let summed = &node.summed;
    let output = &node.output;

    let a_summed: Vec<usize> = summed
        .iter()
        .copied()
        .filter(|label| a.labels.binary_search(label).is_ok())
        .collect();
    let b_summed: Vec<usize> = summed
        .iter()
        .copied()
        .filter(|label| b.labels.binary_search(label).is_ok())
        .collect();
    let a_map = a.filtered_weights(&a_summed, output, values);
    let b_map = b.filtered_weights(&b_summed, output, values);

    let shared: Vec<usize> = a_summed
        .iter()
        .copied()
        .filter(|label| b_summed.contains(label))
        .collect();
    let mut b_by_shared: HashMap<Vec<u8>, Vec<(Vec<u8>, u128)>> = HashMap::new();
    for (b_key, &b_value) in &b_map {
        let key: Vec<u8> = shared
            .iter()
            .map(|label| b_key[b_summed.iter().position(|x| x == label).unwrap()])
            .collect();
        b_by_shared
            .entry(key)
            .or_default()
            .push((b_key.clone(), b_value));
    }

    let mut weight_by_key: BTreeMap<Vec<u8>, u128> = BTreeMap::new();
    for (a_key, &a_value) in &a_map {
        let key: Vec<u8> = shared
            .iter()
            .map(|label| a_key[a_summed.iter().position(|x| x == label).unwrap()])
            .collect();
        if let Some(b_entries) = b_by_shared.get(&key) {
            for (b_key, b_value) in b_entries {
                let full_key: Vec<u8> = summed
                    .iter()
                    .map(|label| {
                        if let Some(position) = a_summed.iter().position(|x| x == label) {
                            a_key[position]
                        } else {
                            let position = b_summed.iter().position(|x| x == label).unwrap();
                            b_key[position]
                        }
                    })
                    .collect();
                *weight_by_key.entry(full_key).or_insert(0) += a_value.saturating_mul(*b_value);
            }
        }
    }
    if weight_by_key.is_empty() {
        bail!("no nonzero completion while sampling node {id}");
    }
    let keys: Vec<Vec<u8>> = weight_by_key.keys().cloned().collect();
    let weights: Vec<f64> = weight_by_key.values().map(|&value| value as f64).collect();
    let choice = rng.categorical(&weights);
    let chosen = &keys[choice];
    for (dim, &label) in summed.iter().enumerate() {
        values[label] = chosen[dim];
    }
    walk(left, plan, stored, rng, values)?;
    walk(right, plan, stored, rng, values)?;
    Ok(())
}

fn draw_board(
    network: &NQueensNetwork,
    plan: &Plan,
    stored: &[SparseTensor],
    rng: &mut SplitMix64,
) -> Result<(Vec<u8>, Vec<usize>)> {
    let mut values = vec![u8::MAX; network.num_vars];
    if matches!(plan.nodes[plan.root].kind, PlanKind::Leaf { .. }) {
        bail!("a single-tensor N-queens network is not supported for sampling");
    }
    walk(plan.root, plan, stored, rng, &mut values)?;

    let n = network.n;
    let mut bits = vec![0u8; n * n];
    let mut rows = vec![usize::MAX; n];
    for r in 0..n {
        for c in 0..n {
            let value = values[network.x_labels[r * n + c]];
            if value > 1 {
                bail!("square ({r},{c}) was not sampled");
            }
            bits[r * n + c] = value;
            if value == 1 {
                rows[r] = c;
            }
        }
    }
    if rows.contains(&usize::MAX) {
        bail!("sampled board is missing a queen in some row");
    }
    if !board_is_valid(&bits, n) {
        bail!("sampled board is not a valid N-queens board");
    }
    Ok((bits, rows))
}

pub fn run_nqueens_sample(
    n: usize,
    order: Order,
    seed: u64,
    samples: usize,
    out: &str,
) -> Result<(Value, Vec<TableRow>)> {
    if samples == 0 {
        bail!("--samples must be at least 1");
    }
    let network = build_network(n)?;
    let labels = network.input_labels();
    let started_plan = Instant::now();
    let plan = build_plan(&labels, network.num_vars, order)?;
    let plan_ms = started_plan.elapsed().as_secs_f64() * 1000.0;

    let started_contract = Instant::now();
    let stored = eval_plan(&plan, &network.tensors);
    let board_count = root_count(&stored[plan.root]);
    let contract_ms = started_contract.elapsed().as_secs_f64() * 1000.0;
    if board_count == 0 {
        bail!("N={n} has no valid N-queens boards; nothing to sample");
    }

    let started_sampling = Instant::now();
    let mut rng = SplitMix64::new(seed);
    let mut records = Vec::with_capacity(samples);
    for _ in 0..samples {
        let (bits, rows) = draw_board(&network, &plan, &stored, &mut rng)?;
        records.push(json!({
            "rows": rows,
            "bits": bits,
        }));
    }
    let sampling_ms = started_sampling.elapsed().as_secs_f64() * 1000.0;

    let table_rows = vec![
        metric_row("sample", "n", MetricValue::Int(n as i128), 0.0),
        metric_row(
            "sample",
            "num_samples",
            MetricValue::Int(samples as i128),
            sampling_ms,
        ),
        metric_row("sample", "sc", MetricValue::Float(plan.sc), plan_ms),
        metric_row("sample", "tc", MetricValue::Float(plan.tc), plan_ms),
        metric_row(
            "sample",
            "board_count",
            MetricValue::Text(board_count.to_string()),
            contract_ms,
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
            "n": n,
            "order": order.as_str(),
            "samples": samples,
        },
        "network": network_json(&network),
        "plan": &plan,
        "board_count": count_json(board_count),
        "samples": records,
        "summary": {
            "n": n,
            "num_vars": network.num_vars,
            "num_tensors": network.tensors.len(),
            "tc": plan.tc,
            "sc": plan.sc,
            "board_count": count_json(board_count),
            "num_samples": samples,
            "plan_runtime_ms": plan_ms,
            "contract_runtime_ms": contract_ms,
            "sampling_runtime_ms": sampling_ms,
            "runtime_ms": plan_ms + contract_ms + sampling_ms,
        },
    });
    Ok((report, table_rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_for(n: usize) -> u128 {
        let network = build_network(n).unwrap();
        let plan = build_plan(&network.input_labels(), network.num_vars, Order::Greedy).unwrap();
        let stored = eval_plan(&plan, &network.tensors);
        root_count(&stored[plan.root])
    }

    #[test]
    fn known_counts() {
        // A000170: number of N-queens solutions.
        let expected = [1u128, 0, 0, 2, 10, 4, 40, 92];
        for (index, &want) in expected.iter().enumerate() {
            let n = index + 1;
            assert_eq!(count_for(n), want, "N={n}");
        }
    }

    #[test]
    fn plan_draws_each_label_once() {
        let network = build_network(4).unwrap();
        let plan = build_plan(&network.input_labels(), network.num_vars, Order::Greedy).unwrap();
        assert_eq!(plan.leaf_count(), network.tensors.len());
        assert!(plan.nodes[plan.root].output.is_empty());
        let mut drawn = Vec::new();
        for node in &plan.nodes {
            drawn.extend(node.summed.iter().copied());
        }
        drawn.sort_unstable();
        assert_eq!(drawn, (0..network.num_vars).collect::<Vec<_>>());
    }

    #[test]
    fn n_equals_one_has_one_board() {
        let network = build_network(1).unwrap();
        let plan = build_plan(&network.input_labels(), network.num_vars, Order::Greedy).unwrap();
        let stored = eval_plan(&plan, &network.tensors);
        assert_eq!(root_count(&stored[plan.root]), 1);
        let mut rng = SplitMix64::new(1);
        let (bits, rows) = draw_board(&network, &plan, &stored, &mut rng).unwrap();
        assert_eq!(bits, vec![1]);
        assert_eq!(rows, vec![0]);
    }

    #[test]
    fn sampled_boards_are_valid_and_uniform() {
        let n = 5;
        let network = build_network(n).unwrap();
        let plan = build_plan(&network.input_labels(), network.num_vars, Order::Greedy).unwrap();
        let stored = eval_plan(&plan, &network.tensors);
        let total = root_count(&stored[plan.root]);
        assert_eq!(total, 10);

        let draws = 2000usize;
        let mut rng = SplitMix64::new(2026);
        let mut counts: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        for _ in 0..draws {
            let (bits, rows) = draw_board(&network, &plan, &stored, &mut rng).unwrap();
            assert!(board_is_valid(&bits, n));
            *counts.entry(rows).or_insert(0) += 1;
        }
        assert_eq!(counts.len(), total as usize);
        let expected = draws as f64 / total as f64;
        for (rows, &count) in &counts {
            assert!(
                (count as f64 - expected).abs() < 0.25 * expected,
                "{rows:?}: {count} vs {expected}"
            );
        }
    }

    #[test]
    fn n_equals_two_has_no_solutions() {
        assert_eq!(count_for(2), 0);
        let network = build_network(2).unwrap();
        let plan = build_plan(&network.input_labels(), network.num_vars, Order::Greedy).unwrap();
        let stored = eval_plan(&plan, &network.tensors);
        let mut rng = SplitMix64::new(1);
        assert!(draw_board(&network, &plan, &stored, &mut rng).is_err());
    }
}
