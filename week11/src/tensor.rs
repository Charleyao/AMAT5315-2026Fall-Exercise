//! Dense labelled tensors and a generic pairwise contraction.
//!
//! The same contraction routine is used with two semirings:
//! * `f64` with ordinary addition/multiplication, for the partition function;
//! * [`MinCount`] with min-plus addition (ties add counts), for the exact
//!   ground-state energy and its degeneracy.

use crate::planner::Plan;

/// A commutative semiring, enough for tensor contraction.
pub trait Semiring: Copy {
    fn zero() -> Self;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
}

impl Semiring for f64 {
    fn zero() -> Self {
        0.0
    }
    fn add(self, other: Self) -> Self {
        self + other
    }
    fn mul(self, other: Self) -> Self {
        self * other
    }
}

/// Min-plus element carrying a tie count.
///
/// `add` keeps the smaller energy and adds counts on ties; `mul` adds energies
/// and multiplies counts.  `zero` is the identity for `add`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinCount {
    pub energy: i64,
    pub count: u128,
}

impl MinCount {
    pub fn new(energy: i64, count: u128) -> Self {
        Self { energy, count }
    }
}

impl Semiring for MinCount {
    fn zero() -> Self {
        Self {
            energy: i64::MAX,
            count: 0,
        }
    }
    fn add(self, other: Self) -> Self {
        match self.energy.cmp(&other.energy) {
            std::cmp::Ordering::Less => self,
            std::cmp::Ordering::Greater => other,
            std::cmp::Ordering::Equal => Self {
                energy: self.energy,
                count: self.count.saturating_add(other.count),
            },
        }
    }
    fn mul(self, other: Self) -> Self {
        Self {
            energy: self.energy.saturating_add(other.energy),
            count: self.count.saturating_mul(other.count),
        }
    }
}

/// A dense tensor over sorted `labels` with row-major `data`.
#[derive(Debug, Clone)]
pub struct Tensor<T> {
    pub labels: Vec<usize>,
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

impl<T: Copy> Tensor<T> {
    pub fn new(labels: Vec<usize>, shape: Vec<usize>, data: Vec<T>) -> Self {
        assert_eq!(labels.len(), shape.len(), "labels/shape length mismatch");
        let expected: usize = shape.iter().product();
        assert_eq!(data.len(), expected, "tensor data length mismatch");
        Self {
            labels,
            shape,
            data,
        }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    fn strides(&self) -> Vec<usize> {
        strides(&self.shape)
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut result = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        result[i] = result[i + 1] * shape[i + 1];
    }
    result
}

fn position(labels: &[usize], label: usize) -> Option<usize> {
    labels.iter().position(|&l| l == label)
}

/// Sum `tensor` over every label in `summed`, keeping the other labels.
pub fn reduce<T: Semiring>(tensor: &Tensor<T>, summed: &[usize]) -> Tensor<T> {
    if summed.is_empty() {
        return tensor.clone();
    }
    let out_labels: Vec<usize> = tensor
        .labels
        .iter()
        .copied()
        .filter(|label| !summed.contains(label))
        .collect();
    let out_shape: Vec<usize> = out_labels
        .iter()
        .map(|label| tensor.shape[position(&tensor.labels, *label).unwrap()])
        .collect();
    let out_strides = strides(&out_shape);
    let in_strides = tensor.strides();
    let out_len: usize = out_shape.iter().product();
    let mut data = vec![T::zero(); out_len];

    for (flat, &value) in tensor.data.iter().enumerate() {
        let mut remainder = flat;
        let mut out_index = 0usize;
        for (dim, &label) in tensor.labels.iter().enumerate() {
            let coordinate = remainder / in_strides[dim];
            remainder %= in_strides[dim];
            if let Some(out_dim) = position(&out_labels, label) {
                out_index += coordinate * out_strides[out_dim];
            }
        }
        data[out_index] = data[out_index].add(value);
    }

    Tensor::new(out_labels, out_shape, data)
}

/// Contract `a` and `b` over every label not in `out_labels`.
///
/// Labels summed out before the pairwise step (those appearing in only one
/// input) are reduced first, matching the usual pairwise-contraction cost.
pub fn contract<T: Semiring>(a: &Tensor<T>, b: &Tensor<T>, out_labels: &[usize]) -> Tensor<T> {
    let mut out_labels = out_labels.to_vec();
    out_labels.sort_unstable();
    out_labels.dedup();

    let sum_only_a: Vec<usize> = a
        .labels
        .iter()
        .copied()
        .filter(|label| !b.labels.contains(label) && !out_labels.contains(label))
        .collect();
    let sum_only_b: Vec<usize> = b
        .labels
        .iter()
        .copied()
        .filter(|label| !a.labels.contains(label) && !out_labels.contains(label))
        .collect();
    let a = if sum_only_a.is_empty() {
        a.clone()
    } else {
        reduce(a, &sum_only_a)
    };
    let b = if sum_only_b.is_empty() {
        b.clone()
    } else {
        reduce(b, &sum_only_b)
    };

    let mut union: Vec<usize> = a.labels.iter().chain(b.labels.iter()).copied().collect();
    union.sort_unstable();
    union.dedup();

    for label in &out_labels {
        assert!(
            union.contains(label),
            "output label {label} missing from the contraction"
        );
    }

    let dim_of = |label: usize| {
        if let Some(position) = position(&a.labels, label) {
            a.shape[position]
        } else {
            let position = position(&b.labels, label)
                .unwrap_or_else(|| panic!("label {label} is absent from both inputs"));
            b.shape[position]
        }
    };
    let union_shape: Vec<usize> = union.iter().map(|label| dim_of(*label)).collect();
    let out_shape: Vec<usize> = out_labels.iter().map(|label| dim_of(*label)).collect();
    let union_strides = strides(&union_shape);
    let out_strides = strides(&out_shape);
    let a_strides = a.strides();
    let b_strides = b.strides();
    let out_len: usize = out_shape.iter().product();
    let mut data = vec![T::zero(); out_len];

    for flat in 0..union_shape.iter().product::<usize>() {
        let mut remainder = flat;
        let mut a_index = 0usize;
        let mut b_index = 0usize;
        let mut out_index = 0usize;
        for (dim, &label) in union.iter().enumerate() {
            let coordinate = remainder / union_strides[dim];
            remainder %= union_strides[dim];
            if let Some(a_dim) = position(&a.labels, label) {
                a_index += coordinate * a_strides[a_dim];
            }
            if let Some(b_dim) = position(&b.labels, label) {
                b_index += coordinate * b_strides[b_dim];
            }
            if let Some(out_dim) = position(&out_labels, label) {
                out_index += coordinate * out_strides[out_dim];
            }
        }
        data[out_index] = data[out_index].add(a.data[a_index].mul(b.data[b_index]));
    }

    Tensor::new(out_labels, out_shape, data)
}

/// Divide an `f64` tensor by its largest absolute entry and return `log(max)`.
pub fn rescale(tensor: &mut Tensor<f64>) -> f64 {
    let max_abs = tensor
        .data
        .iter()
        .fold(0.0_f64, |largest, &value| largest.max(value.abs()));
    if max_abs > 0.0 && max_abs.is_finite() {
        for value in &mut tensor.data {
            *value /= max_abs;
        }
        max_abs.ln()
    } else {
        0.0
    }
}

/// Contract a planned tree, rescaling every intermediate tensor.
///
/// Returns the normalized tensors (indexed by node id) and the sum of all
/// accumulated `log(scale)` factors.  For a scalar root this sum is `log Z`.
pub fn contract_scaled(plan: &Plan, inputs: &[Tensor<f64>]) -> (Vec<Tensor<f64>>, f64) {
    let mut stored: Vec<Tensor<f64>> = Vec::with_capacity(plan.nodes.len());
    let mut log_scale_sum = 0.0;
    for node in &plan.nodes {
        let mut tensor = evaluate_node(node, inputs, &stored);
        log_scale_sum += rescale(&mut tensor);
        stored.push(tensor);
    }
    (stored, log_scale_sum)
}

/// Contract a planned tree with the [`MinCount`] semiring (no rescaling).
pub fn contract_min_count(plan: &Plan, inputs: &[Tensor<MinCount>]) -> Vec<Tensor<MinCount>> {
    let mut stored: Vec<Tensor<MinCount>> = Vec::with_capacity(plan.nodes.len());
    for node in &plan.nodes {
        let tensor = evaluate_node(node, inputs, &stored);
        stored.push(tensor);
    }
    stored
}

/// Evaluate one plan node from already-stored children (or from a leaf input).
pub fn evaluate_node<T: Semiring>(
    node: &crate::planner::PlanNode,
    inputs: &[Tensor<T>],
    stored: &[Tensor<T>],
) -> Tensor<T> {
    use crate::planner::PlanKind;
    match &node.kind {
        PlanKind::Leaf { tensor } => {
            let input = inputs[*tensor].clone();
            let to_sum: Vec<usize> = input
                .labels
                .iter()
                .copied()
                .filter(|label| !node.output.contains(label))
                .collect();
            if to_sum.is_empty() {
                input
            } else {
                reduce(&input, &to_sum)
            }
        }
        PlanKind::Internal { left, right } => {
            contract(&stored[*left], &stored[*right], &node.output)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_product_matches_manual_einsum() {
        // A[i,j] * B[j,k] -> C[i,k]
        let a = Tensor::new(vec![0, 1], vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let b = Tensor::new(vec![1, 2], vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
        let c = contract(&a, &b, &[0, 2]);
        assert_eq!(c.labels, vec![0, 2]);
        assert_eq!(c.data, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn trace_reduces_a_matrix_to_a_scalar() {
        let a = Tensor::new(vec![0, 1], vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let b = Tensor::new(vec![0, 1], vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
        // Both indices are summed.
        let c = contract(&a, &b, &[]);
        assert!(c.labels.is_empty());
        // sum_{i,j} A_ij B_ij = 1*5 + 2*6 + 3*7 + 4*8
        assert_eq!(c.data, vec![5.0 + 12.0 + 21.0 + 32.0]);
    }

    #[test]
    fn reduce_sums_the_selected_label() {
        let a = Tensor::new(vec![0, 1], vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let r = reduce(&a, &[1]);
        assert_eq!(r.labels, vec![0]);
        assert_eq!(r.data, vec![3.0, 7.0]);
    }

    #[test]
    fn min_count_add_adds_counts_on_ties() {
        let a = MinCount::new(3, 2);
        let b = MinCount::new(3, 5);
        let c = MinCount::new(4, 9);
        assert_eq!(a.add(b), MinCount::new(3, 7));
        assert_eq!(a.add(c), MinCount::new(3, 2));
        assert_eq!(c.add(a), MinCount::new(3, 2));
    }

    #[test]
    fn min_count_mul_adds_energies_and_multiplies_counts() {
        assert_eq!(
            MinCount::new(2, 3).mul(MinCount::new(-1, 4)),
            MinCount::new(1, 12)
        );
    }

    #[test]
    fn rescale_normalizes_and_reports_the_log_scale() {
        let mut a = Tensor::new(vec![0], vec![2], vec![2.0, 4.0]);
        let log_scale = rescale(&mut a);
        assert!((log_scale - 4.0_f64.ln()).abs() < 1e-15);
        assert_eq!(a.data, vec![0.5, 1.0]);
    }
}
