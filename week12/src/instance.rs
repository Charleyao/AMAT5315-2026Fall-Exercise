//! Random Spin Glass instances generated exactly as specified in
//! `branchopt.design.toml` under `[benchmark.gap].generator`.

use std::collections::BTreeSet;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::splitmix::SplitMix64;

/// One undirected bond `u < v` with Ising coupling `j`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bond {
    pub u: usize,
    pub v: usize,
    pub j: i32,
}

/// A Spin Glass instance in the `s = 1 - 2x` convention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instance {
    pub id: u64,
    pub n: usize,
    pub bonds: Vec<Bond>,
    pub fields: Vec<i32>,
}

impl Instance {
    /// Number of bonds `m`.
    pub fn m(&self) -> usize {
        self.bonds.len()
    }

    /// Build instance `id` from `seed` following the design generator.
    pub fn generate(seed: u64, id: u64, n: usize, m: usize) -> Result<Self> {
        if n < 2 {
            bail!("spins must be at least 2, got {n}");
        }
        if m > n * (n - 1) / 2 {
            bail!(
                "edges m={m} exceeds the {} possible bonds of n={n}",
                n * (n - 1) / 2
            );
        }

        let mut rng = SplitMix64::for_instance(seed, id);
        let mut edges = BTreeSet::new();
        let mut degree = vec![0usize; n];
        let min_degree = 2.min(n - 1);

        // Phase 1: guarantee every spin has at least min(2, n-1) neighbours.
        for i in 0..n {
            while degree[i] < min_degree {
                let j = rng.below(n as u64) as usize;
                if j == i {
                    continue;
                }
                let (u, v) = (i.min(j), i.max(j));
                if edges.insert((u, v)) {
                    degree[u] += 1;
                    degree[v] += 1;
                }
            }
        }

        // Phase 2: add random bonds until the target size is reached.
        while edges.len() < m {
            let i = rng.below(n as u64) as usize;
            let j = rng.below(n as u64) as usize;
            if i == j {
                continue;
            }
            edges.insert((i.min(j), i.max(j)));
        }

        // The design requires the sorted edge set, then one J per sorted bond.
        let bonds = edges
            .into_iter()
            .map(|(u, v)| Bond {
                u,
                v,
                j: if rng.next_u64() & 1 == 0 { 1 } else { -1 },
            })
            .collect();
        let fields = (0..n).map(|_| rng.below(3) as i32 - 1).collect();

        Ok(Self {
            id,
            n,
            bonds,
            fields,
        })
    }

    /// Ising energy `sum_e J_e s_u s_v + sum_i h_i s_i` for spins `s`.
    pub fn energy_spins(&self, spins: &[f64]) -> f64 {
        let bond_energy: f64 = self
            .bonds
            .iter()
            .map(|b| b.j as f64 * spins[b.u] * spins[b.v])
            .sum();
        let field_energy: f64 = self
            .fields
            .iter()
            .zip(spins)
            .map(|(h, s)| *h as f64 * s)
            .sum();
        bond_energy + field_energy
    }

    /// Relaxed objective `sum_e J_e (1 - 2 z_e) + sum_i h_i (1 - 2 x_i)`.
    pub fn energy_from_xz(&self, x: &[f64], z: &[f64]) -> f64 {
        let bond_energy: f64 = self
            .bonds
            .iter()
            .zip(z)
            .map(|(b, z)| b.j as f64 * (1.0 - 2.0 * z))
            .sum();
        let field_energy: f64 = self
            .fields
            .iter()
            .zip(x)
            .map(|(h, x)| *h as f64 * (1.0 - 2.0 * x))
            .sum();
        bond_energy + field_energy
    }

    /// Spins `s_i = 1 - 2 x_i`.
    pub fn spins_from_x(x: &[f64]) -> Vec<f64> {
        x.iter().map(|v| 1.0 - 2.0 * v).collect()
    }

    /// Nearest rounding of spins: `x_i >= 0.5` gives `x_i = 1`, i.e. `s_i = -1`.
    pub fn rounded_spins_from_x(x: &[f64]) -> Vec<f64> {
        x.iter()
            .map(|v| if *v >= 0.5 { -1.0 } else { 1.0 })
            .collect()
    }
}
