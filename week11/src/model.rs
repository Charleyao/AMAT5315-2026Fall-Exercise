//! Magnet models: an open square Ising lattice or a `pred` SpinGlass bundle.
//!
//! # Energy convention
//!
//! Every model exposes one integer energy `E` whose Boltzmann weight is
//! `exp(-beta * E)`.
//!
//! * Lattice: `E = H = -sum_bonds J_ij s_i s_j` with `J_ij` in `{+1, -1}`.
//!   The stored `Bond::coupling` is therefore `-J_ij`.
//! * Bundle: `E = +sum_edges J_ij s_i s_j + sum_i h_i s_i`, the convention
//!   written by `pred`.  The stored `Bond::coupling` is `J_ij` as read.
//!
//! Spins are `s in {+1, -1}`.  Tensor index `0` is `s = -1` and index `1` is
//! `s = +1` (the same bit-to-spin map as the gadgets mode).

use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::Value;

use crate::rng::SplitMix64;
use crate::tensor::{MinCount, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Bond {
    pub u: usize,
    pub v: usize,
    /// Coefficient of `s_u * s_v` in the model energy `E` (see module docs).
    pub coupling: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LatticeParams {
    pub l: usize,
    pub p_af: f64,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BundleParams {
    pub input: String,
}

#[derive(Debug, Clone)]
pub enum ModelKind {
    Lattice(LatticeParams),
    Bundle(BundleParams),
}

#[derive(Debug, Clone)]
pub struct SpinModel {
    pub kind: ModelKind,
    pub num_vars: usize,
    pub bonds: Vec<Bond>,
    pub fields: Vec<i64>,
}

#[inline]
fn spin_of_index(index: u8) -> i64 {
    if index == 1 {
        1
    } else {
        -1
    }
}

impl SpinModel {
    /// Build an `l x l` open square lattice.
    ///
    /// Bonds are visited row-major: first all horizontal bonds `(r,c)-(r,c+1)`
    /// for `r` then `c`, then all vertical bonds `(r,c)-(r+1,c)`.  For each bond
    /// a SplitMix64 uniform draw `u` sets `J = -1` when `u < p_af`, otherwise
    /// `J = +1`; the model coupling is `-J`.
    pub fn from_lattice(l: usize, p_af: f64, seed: u64) -> Result<Self> {
        if l < 2 {
            bail!("--l must be at least 2 (an open square lattice)");
        }
        if !(0.0..=1.0).contains(&p_af) {
            bail!("--p-af must be in [0, 1], got {p_af}");
        }
        let index = |r: usize, c: usize| r * l + c;
        let num_vars = l * l;
        let mut bonds = Vec::with_capacity(2 * l * (l - 1));
        let mut rng = SplitMix64::new(seed);
        let mut push_bond = |u: usize, v: usize, rng: &mut SplitMix64| {
            let j = if rng.next_f64() < p_af { -1 } else { 1 };
            bonds.push(Bond { u, v, coupling: -j });
        };
        for r in 0..l {
            for c in 0..l - 1 {
                push_bond(index(r, c), index(r, c + 1), &mut rng);
            }
        }
        for r in 0..l - 1 {
            for c in 0..l {
                push_bond(index(r, c), index(r + 1, c), &mut rng);
            }
        }
        Ok(Self {
            kind: ModelKind::Lattice(LatticeParams { l, p_af, seed }),
            num_vars,
            bonds,
            fields: vec![0; num_vars],
        })
    }

    /// Read a `pred` SpinGlass bundle.
    ///
    /// Only `target.data` is used: `graph.num_vertices`, `graph.edges`,
    /// `couplings` and `fields`.  Edges are normalized to `u < v`; the
    /// coupling of an edge is the coefficient of `s_u * s_v` in `E`.
    pub fn from_bundle(path: &str) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading SpinGlass bundle {path}"))?;
        let root: Value =
            serde_json::from_str(&text).with_context(|| format!("parsing {path} as JSON"))?;
        let data = root
            .get("target")
            .and_then(|target| target.get("data"))
            .context("bundle is missing target.data")?;
        let graph = data
            .get("graph")
            .context("bundle is missing target.data.graph")?;
        let num_vars = graph
            .get("num_vertices")
            .and_then(Value::as_u64)
            .context("bundle is missing graph.num_vertices")? as usize;
        if num_vars == 0 {
            bail!("bundle graph.num_vertices must be at least 1");
        }
        let edges = graph
            .get("edges")
            .and_then(Value::as_array)
            .context("bundle is missing graph.edges")?;
        let couplings = data
            .get("couplings")
            .and_then(Value::as_array)
            .context("bundle is missing couplings")?;
        let fields = data
            .get("fields")
            .and_then(Value::as_array)
            .context("bundle is missing fields")?;
        if edges.len() != couplings.len() {
            bail!(
                "bundle has {} edges but {} couplings",
                edges.len(),
                couplings.len()
            );
        }
        if fields.len() != num_vars {
            bail!(
                "bundle has {} fields for {} vertices",
                fields.len(),
                num_vars
            );
        }

        let as_integer = |value: &Value, what: &str| -> Result<i64> {
            if let Some(v) = value.as_i64() {
                return Ok(v);
            }
            if let Some(v) = value.as_f64() {
                if v.fract() == 0.0 && v.is_finite() {
                    return Ok(v as i64);
                }
            }
            bail!("{what} is not an integer: {value}")
        };

        let mut bonds = Vec::with_capacity(edges.len());
        for (edge, coupling) in edges.iter().zip(couplings.iter()) {
            let pair = edge.as_array().context("graph.edges entry is not a pair")?;
            if pair.len() != 2 {
                bail!("graph.edges entry does not have two endpoints: {edge}");
            }
            let a = pair[0]
                .as_u64()
                .context("edge endpoint is not a non-negative integer")?
                as usize;
            let b = pair[1]
                .as_u64()
                .context("edge endpoint is not a non-negative integer")?
                as usize;
            if a == b {
                bail!("self-loop on vertex {a}");
            }
            if a >= num_vars || b >= num_vars {
                bail!("edge ({a},{b}) exceeds num_vertices {num_vars}");
            }
            let (u, v) = if a < b { (a, b) } else { (b, a) };
            bonds.push(Bond {
                u,
                v,
                coupling: as_integer(coupling, "coupling")?,
            });
        }
        let fields = fields
            .iter()
            .map(|value| as_integer(value, "field"))
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            kind: ModelKind::Bundle(BundleParams {
                input: path.to_string(),
            }),
            num_vars,
            bonds,
            fields,
        })
    }

    /// `E = sum_bonds coupling*s_u*s_v + sum_i field_i*s_i`.
    pub fn energy(&self, spins: &[i8]) -> i64 {
        assert_eq!(spins.len(), self.num_vars, "wrong number of spins");
        let mut energy = 0i64;
        for bond in &self.bonds {
            energy += bond.coupling * (spins[bond.u] as i64) * (spins[bond.v] as i64);
        }
        for (index, &field) in self.fields.iter().enumerate() {
            energy += field * (spins[index] as i64);
        }
        energy
    }

    pub fn num_bonds(&self) -> usize {
        self.bonds.len()
    }

    /// Index lists of the tensor network, in a fixed order:
    /// one two-leg tensor per bond, then one one-leg tensor per field.
    pub fn tensor_labels(&self) -> Vec<Vec<usize>> {
        let mut labels = Vec::with_capacity(self.num_bonds() + self.fields.len());
        for bond in &self.bonds {
            labels.push(vec![bond.u, bond.v]);
        }
        for index in 0..self.num_vars {
            labels.push(vec![index]);
        }
        labels
    }

    /// Boltzmann factors `exp(-beta E)` as dense tensors.
    pub fn weight_tensors(&self, beta: f64) -> Vec<Tensor<f64>> {
        let mut tensors = Vec::with_capacity(self.num_bonds() + self.fields.len());
        for bond in &self.bonds {
            let c = bond.coupling as f64;
            let mut data = vec![0.0f64; 4];
            for a in 0..2u8 {
                for b in 0..2u8 {
                    let su = spin_of_index(a) as f64;
                    let sv = spin_of_index(b) as f64;
                    data[(a as usize) * 2 + (b as usize)] = (-beta * c * su * sv).exp();
                }
            }
            tensors.push(Tensor::new(vec![bond.u, bond.v], vec![2, 2], data));
        }
        for (index, &field) in self.fields.iter().enumerate() {
            let h = field as f64;
            let data = vec![(beta * h).exp(), (-beta * h).exp()];
            tensors.push(Tensor::new(vec![index], vec![2], data));
        }
        tensors
    }

    /// Min-plus tensor network on `(energy, count)` pairs.
    pub fn min_count_tensors(&self) -> Vec<Tensor<MinCount>> {
        let mut tensors = Vec::with_capacity(self.num_bonds() + self.fields.len());
        for bond in &self.bonds {
            let mut data = vec![MinCount::new(0, 0); 4];
            for a in 0..2u8 {
                for b in 0..2u8 {
                    let su = spin_of_index(a);
                    let sv = spin_of_index(b);
                    data[(a as usize) * 2 + (b as usize)] =
                        MinCount::new(bond.coupling * su * sv, 1);
                }
            }
            tensors.push(Tensor::new(vec![bond.u, bond.v], vec![2, 2], data));
        }
        for (index, &field) in self.fields.iter().enumerate() {
            let data = vec![MinCount::new(-field, 1), MinCount::new(field, 1)];
            tensors.push(Tensor::new(vec![index], vec![2], data));
        }
        tensors
    }

    /// JSON-ready model description with the full bond list.
    pub fn evidence(&self) -> Value {
        let mut value = serde_json::json!({
            "num_vars": self.num_vars,
            "num_bonds": self.num_bonds(),
            "num_fields": self.fields.len(),
            "bonds": self.bonds,
            "fields": self.fields,
        });
        match &self.kind {
            ModelKind::Lattice(params) => {
                value["kind"] = serde_json::json!("lattice");
                value["lattice"] = serde_json::json!(params);
            }
            ModelKind::Bundle(params) => {
                value["kind"] = serde_json::json!("bundle");
                value["bundle"] = serde_json::json!(params);
            }
        }
        value
    }
}

/// The spin represented by a tensor index (`0 -> -1`, `1 -> +1`).
pub fn spin_from_index(index: u8) -> i8 {
    if index == 1 {
        1
    } else {
        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lattice_has_open_boundary_bond_count() {
        let model = SpinModel::from_lattice(3, 0.0, 1).unwrap();
        assert_eq!(model.num_vars, 9);
        assert_eq!(model.num_bonds(), 2 * 3 * 2);
        assert_eq!(model.fields.len(), 9);
    }

    #[test]
    fn p_af_zero_is_ferromagnetic_and_all_up_is_the_ground_state() {
        let model = SpinModel::from_lattice(3, 0.0, 7).unwrap();
        let all_up = vec![1i8; model.num_vars];
        assert_eq!(model.energy(&all_up), -(model.num_bonds() as i64));
        for bond in &model.bonds {
            assert_eq!(bond.coupling, -1);
        }
    }

    #[test]
    fn p_af_one_is_fully_antiferromagnetic() {
        let model = SpinModel::from_lattice(3, 1.0, 7).unwrap();
        for bond in &model.bonds {
            assert_eq!(bond.coupling, 1);
        }
        let all_up = vec![1i8; model.num_vars];
        assert_eq!(model.energy(&all_up), model.num_bonds() as i64);
    }

    #[test]
    fn lattice_bonds_are_reproducible_from_the_seed() {
        let a = SpinModel::from_lattice(4, 0.35, 2026).unwrap();
        let b = SpinModel::from_lattice(4, 0.35, 2026).unwrap();
        assert_eq!(a.bonds, b.bonds);
        let c = SpinModel::from_lattice(4, 0.35, 2027).unwrap();
        assert_ne!(a.bonds, c.bonds);
    }

    #[test]
    fn energy_matches_the_bond_sum() {
        let model = SpinModel {
            kind: ModelKind::Bundle(BundleParams {
                input: "inline".to_string(),
            }),
            num_vars: 3,
            bonds: vec![
                Bond {
                    u: 0,
                    v: 1,
                    coupling: 1,
                },
                Bond {
                    u: 1,
                    v: 2,
                    coupling: -2,
                },
            ],
            fields: vec![0, 1, -1],
        };
        let spins = [1i8, -1, 1];
        // 1*1*(-1) + (-2)*(-1)*1 + 0*1 + 1*(-1) + (-1)*1
        assert_eq!(model.energy(&spins), -1);
    }
}
