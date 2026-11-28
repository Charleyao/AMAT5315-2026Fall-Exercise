//! HiGHS models for the Spin Glass integer program and the two benchmarks
//! required by `branchopt.design.toml`.

use std::num::NonZeroU32;
use std::time::Instant;

use anyhow::{bail, Result};
use highs::{ColProblem, HighsModelStatus, Sense, SolvedModel};
use serde::Serialize;

use crate::instance::{Bond, Instance};

/// HiGHS options fixed by `[benchmark.gap].highs` in the design file.
fn configure(model: &mut highs::Model) {
    model.make_quiet();
    // HiGHS 2.4 only accepts the string form for the string-typed presolve option.
    model.set_option("presolve", "off");
    model.set_threads(NonZeroU32::new(1).expect("1 is non-zero"));
}

fn solve(model: highs::Model, what: &str) -> Result<SolvedModel> {
    let solved = model.solve();
    if solved.status() != HighsModelStatus::Optimal {
        bail!("{what}: HiGHS returned {:?}", solved.status());
    }
    Ok(solved)
}

/// Solution of one relaxation (`integer = false`) or MILP (`integer = true`).
#[derive(Debug, Clone, Serialize)]
pub struct SolveResult {
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    /// Objective value recomputed from `x` and `z`, not taken from HiGHS.
    pub energy: f64,
    pub runtime_ms: f64,
}

/// `square` benchmark: cycle 0-1-2-3-0 with J = (+1, +1, +1, -1), h = 0.
#[derive(Debug, Clone, Serialize)]
pub struct SquareReport {
    pub lp_spins: Vec<f64>,
    pub lp_energy: f64,
    pub integer_spins: Vec<f64>,
    pub integer_energy: f64,
    pub rounded_spins: Vec<f64>,
    pub rounded_energy: f64,
}

/// `workshop` benchmark: max 5x1 + 6x2 on the design's small 2-D polytope.
#[derive(Debug, Clone, Serialize)]
pub struct WorkshopReport {
    pub lp_value: f64,
    pub lp_x: Vec<f64>,
    pub rounded_x: Vec<f64>,
    pub rounded_feasible: bool,
    pub integer_value: f64,
    pub integer_x: Vec<f64>,
}

/// Solve the design's model, with binary `x` when `integer` is true and
/// continuous `x` (the LP relaxation) otherwise.
pub fn solve_spinglass(instance: &Instance, integer: bool) -> Result<SolveResult> {
    let n = instance.n;
    let nb = instance.m();

    // Four linear constraints per bond encode z_e = |x_u - x_v| on binary x:
    //   z <= x_u + x_v, z <= 2 - x_u - x_v, z >= x_u - x_v, z >= x_v - x_u.
    let mut problem = ColProblem::default();
    let mut rows = Vec::with_capacity(nb);
    for _ in 0..nb {
        rows.push([
            problem.add_row(..=0.0),
            problem.add_row(..=2.0),
            problem.add_row(..=0.0),
            problem.add_row(..=0.0),
        ]);
    }

    // x_i: objective coefficient -2 h_i.
    for i in 0..n {
        let mut factors = Vec::new();
        for (e, bond) in instance.bonds.iter().enumerate() {
            let row = rows[e];
            if bond.u == i {
                factors.extend([(row[0], -1.0), (row[1], 1.0), (row[2], 1.0), (row[3], -1.0)]);
            }
            if bond.v == i {
                factors.extend([(row[0], -1.0), (row[1], 1.0), (row[2], -1.0), (row[3], 1.0)]);
            }
        }
        let cost = -2.0 * instance.fields[i] as f64;
        if integer {
            problem.add_integer_column(cost, 0.0..=1.0, &factors);
        } else {
            problem.add_column(cost, 0.0..=1.0, &factors);
        }
    }

    // z_e: objective coefficient -2 J_e, always continuous in [0, 1].
    for (e, bond) in instance.bonds.iter().enumerate() {
        let row = rows[e];
        problem.add_column(
            -2.0 * bond.j as f64,
            0.0..=1.0,
            [(row[0], 1.0), (row[1], 1.0), (row[2], -1.0), (row[3], -1.0)],
        );
    }

    let mut model = problem.optimise(Sense::Minimise);
    configure(&mut model);
    let start = Instant::now();
    let solved = solve(model, "spin glass")?;
    let runtime_ms = start.elapsed().as_secs_f64() * 1e3;

    let solution = solved.get_solution();
    let columns = solution.columns();
    let mut x: Vec<f64> = columns[..n].to_vec();
    let z: Vec<f64> = columns[n..n + nb].to_vec();

    // LP/MILP output can be a hair outside [0, 1]; snap integer solutions to 0/1
    // so that spins are exactly +-1 and the Ising energy is exact.
    for value in &mut x {
        *value = value.clamp(0.0, 1.0);
        if integer {
            *value = value.round();
        }
    }
    let energy = if integer {
        instance.energy_spins(&Instance::spins_from_x(&x))
    } else {
        instance.energy_from_xz(&x, &z)
    };

    Ok(SolveResult {
        x,
        z,
        energy,
        runtime_ms,
    })
}

/// Solve the `square` benchmark.
pub fn square() -> Result<SquareReport> {
    let instance = Instance {
        id: 0,
        n: 4,
        bonds: vec![
            Bond { u: 0, v: 1, j: 1 },
            Bond { u: 1, v: 2, j: 1 },
            Bond { u: 2, v: 3, j: 1 },
            Bond { u: 3, v: 0, j: -1 },
        ],
        fields: vec![0; 4],
    };
    let lp = solve_spinglass(&instance, false)?;
    let integer = solve_spinglass(&instance, true)?;
    let lp_spins = Instance::spins_from_x(&lp.x);
    let rounded_spins = Instance::rounded_spins_from_x(&lp.x);
    Ok(SquareReport {
        lp_energy: lp.energy,
        lp_spins,
        integer_spins: Instance::spins_from_x(&integer.x),
        integer_energy: integer.energy,
        rounded_energy: instance.energy_spins(&rounded_spins),
        rounded_spins,
    })
}

/// Solve the `workshop` benchmark.
pub fn workshop() -> Result<WorkshopReport> {
    // max 5 x1 + 6 x2, x1 + x2 <= 5, 4 x1 + 7 x2 <= 28, x1, x2 >= 0.
    let build = |integer: bool| -> Result<(Vec<f64>, f64)> {
        let mut problem = ColProblem::default();
        let capacity = problem.add_row(..=5.0);
        let material = problem.add_row(..=28.0);
        let mut add = |cost: f64, row_factors: &[(highs::Row, f64)]| {
            if integer {
                problem.add_integer_column(cost, 0.0.., row_factors)
            } else {
                problem.add_column(cost, 0.0.., row_factors)
            }
        };
        add(5.0, &[(capacity, 1.0), (material, 4.0)]);
        add(6.0, &[(capacity, 1.0), (material, 7.0)]);

        let mut model = problem.optimise(Sense::Maximise);
        configure(&mut model);
        let solved = solve(model, "workshop")?;
        let solution = solved.get_solution();
        let columns = solution.columns();
        let x = vec![columns[0], columns[1]];
        let value = 5.0 * x[0] + 6.0 * x[1];
        Ok((x, value))
    };

    let (lp_x, lp_value) = build(false)?;
    let rounded_x: Vec<f64> = lp_x.iter().map(|v| v.round()).collect();
    let rounded_feasible = rounded_x[0] + rounded_x[1] <= 5.0 + 1e-9
        && 4.0 * rounded_x[0] + 7.0 * rounded_x[1] <= 28.0 + 1e-9
        && rounded_x.iter().all(|v| *v >= -1e-9);
    let (integer_x, integer_value) = build(true)?;

    Ok(WorkshopReport {
        lp_value,
        lp_x,
        rounded_x,
        rounded_feasible,
        integer_value,
        integer_x,
    })
}
