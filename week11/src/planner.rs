//! Contraction-tree planning with `omeco`, plus a label bookkeeping layer.
//!
//! `omeco` gives a binary contraction tree.  For sampling we also need to know
//! which indices each node *sums*.  The rule used here is:
//!
//! * a leaf keeps all of its labels (so an index that occurs in only one tensor
//!   survives at least until its parent);
//! * an internal node keeps exactly the labels that also occur outside its
//!   subtree (or in the network output, which is empty for `Z`);
//! * the labels removed at a node are that node's `summed` labels.
//!
//! Every model variable is therefore drawn exactly once: at the node where it
//! disappears on the way to the scalar root.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use omeco::{
    contraction_complexity, optimize_code, optimize_treesa, EinCode, GreedyMethod, NestedEinsum,
    TreeSA,
};
use serde::Serialize;

/// Which `omeco` planner to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Greedy,
    Treesa,
}

impl Order {
    pub fn parse(text: &str) -> Option<Self> {
        match text.to_ascii_lowercase().as_str() {
            "greedy" => Some(Self::Greedy),
            "treesa" => Some(Self::Treesa),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::Treesa => "treesa",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanKind {
    Leaf { tensor: usize },
    Internal { left: usize, right: usize },
}

#[derive(Debug, Clone, Serialize)]
pub struct PlanNode {
    pub id: usize,
    pub output: Vec<usize>,
    pub summed: Vec<usize>,
    #[serde(flatten)]
    pub kind: PlanKind,
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub nodes: Vec<PlanNode>,
    pub root: usize,
    /// `omeco` time complexity, `log2` FLOPs.
    pub tc: f64,
    /// `omeco` space complexity, `log2` largest intermediate entries.
    pub sc: f64,
    /// `omeco` read-write complexity, `log2` I/O.
    pub rwc: f64,
    pub num_vars: usize,
    pub input_labels: Vec<Vec<usize>>,
}

impl Plan {
    pub fn leaf_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|node| matches!(node.kind, PlanKind::Leaf { .. }))
            .count()
    }

    /// Labels drawn at each node, in node order.  Useful for tests.
    pub fn summed_labels(&self) -> Vec<Vec<usize>> {
        self.nodes.iter().map(|node| node.summed.clone()).collect()
    }
}

/// Build a contraction plan for `input_labels` over `num_vars` binary indices.
pub fn build_plan(input_labels: &[Vec<usize>], num_vars: usize, order: Order) -> Result<Plan> {
    if input_labels.is_empty() {
        bail!("a tensor network needs at least one tensor");
    }
    for labels in input_labels {
        for &label in labels {
            if label >= num_vars {
                bail!("label {label} exceeds num_vars {num_vars}");
            }
        }
    }
    let normalized: Vec<Vec<usize>> = input_labels
        .iter()
        .map(|labels| {
            let mut labels = labels.clone();
            labels.sort_unstable();
            labels.dedup();
            labels
        })
        .collect();

    // A single tensor is a trace: reduce it to the (empty) network output.
    if normalized.len() == 1 {
        let labels = normalized[0].clone();
        let tc = labels.len() as f64;
        return Ok(Plan {
            root: 0,
            nodes: vec![PlanNode {
                id: 0,
                output: Vec::new(),
                summed: labels,
                kind: PlanKind::Leaf { tensor: 0 },
            }],
            tc,
            sc: 0.0,
            rwc: 0.0,
            num_vars,
            input_labels: normalized,
        });
    }

    let sizes: HashMap<usize, usize> = (0..num_vars).map(|index| (index, 2)).collect();
    let code = EinCode::new(normalized.clone(), Vec::new());
    let nested = match order {
        Order::Greedy => optimize_code(&code, &sizes, &GreedyMethod::default()),
        Order::Treesa => optimize_treesa(&code, &sizes, &TreeSA::default()),
    }
    .ok_or_else(|| anyhow!("omeco could not produce a contraction tree"))?;
    if !nested.is_binary() {
        bail!("omeco returned a non-binary contraction tree");
    }
    let complexity = contraction_complexity(&nested, &sizes, &code.ixs);

    let mut nodes: Vec<PlanNode> = Vec::new();
    let mut subtree_counts: Vec<HashMap<usize, usize>> = Vec::new();
    let root = collect_topology(&nested, &normalized, &mut nodes, &mut subtree_counts)?;
    let total_counts = subtree_counts[root].clone();

    // Children always have smaller ids (post-order), so one forward pass works.
    for id in 0..nodes.len() {
        match nodes[id].kind {
            PlanKind::Leaf { tensor } => {
                nodes[id].output = normalized[tensor].clone();
                nodes[id].summed = Vec::new();
            }
            PlanKind::Internal { left, right } => {
                let mut output: Vec<usize> = subtree_counts[id]
                    .iter()
                    .filter(|(label, count)| {
                        total_counts.get(label).copied().unwrap_or(0) > **count
                    })
                    .map(|(label, _)| *label)
                    .collect();
                output.sort_unstable();
                let mut union: Vec<usize> = nodes[left]
                    .output
                    .iter()
                    .chain(nodes[right].output.iter())
                    .copied()
                    .collect();
                union.sort_unstable();
                union.dedup();
                let summed: Vec<usize> = union
                    .into_iter()
                    .filter(|label| !output.contains(label))
                    .collect();
                nodes[id].output = output;
                nodes[id].summed = summed;
            }
        }
    }

    if !nodes[root].output.is_empty() {
        bail!("the contraction root must be a scalar (empty output)");
    }

    Ok(Plan {
        nodes,
        root,
        tc: complexity.tc,
        sc: complexity.sc,
        rwc: complexity.rwc,
        num_vars,
        input_labels: normalized,
    })
}

fn collect_topology(
    node: &NestedEinsum<usize>,
    input_labels: &[Vec<usize>],
    nodes: &mut Vec<PlanNode>,
    subtree_counts: &mut Vec<HashMap<usize, usize>>,
) -> Result<usize> {
    match node {
        NestedEinsum::Leaf { tensor_index } => {
            if *tensor_index >= input_labels.len() {
                bail!("omeco referenced tensor {tensor_index} out of range");
            }
            let mut counts = HashMap::new();
            for &label in &input_labels[*tensor_index] {
                *counts.entry(label).or_insert(0usize) += 1;
            }
            let id = nodes.len();
            nodes.push(PlanNode {
                id,
                output: Vec::new(),
                summed: Vec::new(),
                kind: PlanKind::Leaf {
                    tensor: *tensor_index,
                },
            });
            subtree_counts.push(counts);
            Ok(id)
        }
        NestedEinsum::Node { args, .. } => {
            if args.len() != 2 {
                bail!(
                    "omeco returned a node with {} children; a binary tree is required",
                    args.len()
                );
            }
            let left = collect_topology(&args[0], input_labels, nodes, subtree_counts)?;
            let right = collect_topology(&args[1], input_labels, nodes, subtree_counts)?;
            let mut counts = subtree_counts[left].clone();
            for (label, count) in &subtree_counts[right] {
                *counts.entry(*label).or_insert(0usize) += *count;
            }
            let id = nodes.len();
            nodes.push(PlanNode {
                id,
                output: Vec::new(),
                summed: Vec::new(),
                kind: PlanKind::Internal { left, right },
            });
            subtree_counts.push(counts);
            Ok(id)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_parsing() {
        assert_eq!(Order::parse("greedy"), Some(Order::Greedy));
        assert_eq!(Order::parse("TreeSA"), Some(Order::Treesa));
        assert_eq!(Order::parse("random"), None);
    }

    #[test]
    fn binary_tree_tracks_every_label_once() {
        // Three two-leg bonds on four spins.
        let labels = vec![vec![0, 1], vec![1, 2], vec![2, 3]];
        let plan = build_plan(&labels, 4, Order::Greedy).unwrap();
        assert_eq!(plan.num_vars, 4);
        assert_eq!(plan.leaf_count(), 3);
        assert!(plan.nodes[plan.root].output.is_empty());
        // Every label is drawn exactly once across the summed sets.
        let mut drawn = Vec::new();
        for node in &plan.nodes {
            drawn.extend(node.summed.iter().copied());
        }
        drawn.sort_unstable();
        assert_eq!(drawn, vec![0, 1, 2, 3]);
        assert!(plan.tc.is_finite());
        assert!(plan.sc.is_finite());
    }

    #[test]
    fn treesa_builds_a_binary_tree() {
        let labels = vec![vec![0, 1], vec![1, 2], vec![2, 3], vec![3, 4]];
        let plan = build_plan(&labels, 5, Order::Treesa).unwrap();
        assert_eq!(plan.leaf_count(), 4);
        assert!(plan.nodes[plan.root].output.is_empty());
    }

    #[test]
    fn single_tensor_is_a_trace() {
        let plan = build_plan(&[vec![0, 1]], 2, Order::Greedy).unwrap();
        assert_eq!(plan.nodes.len(), 1);
        assert_eq!(plan.nodes[0].summed, vec![0, 1]);
        assert_eq!(plan.tc, 2.0);
    }

    #[test]
    fn rejects_empty_network() {
        assert!(build_plan(&[], 0, Order::Greedy).is_err());
    }
}
