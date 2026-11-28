//! HiGHS models for the Spin Glass integer program and the two benchmarks
//! required by `branchopt.design.toml`.

use std::num::NonZeroU32;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use highs::{ColProblem, HighsModelStatus, Sense};
use serde::Serialize;

use crate::instance::{Bond, Instance};

/// HiGHS options fixed by `[benchmark.gap].highs` in the design file.
fn configure(model: &mut highs::Model) {
    model.make_quiet();
    // HiGHS 2.4 only accepts the string form for the string-typed presolve option.
    model.set_option("presolve", "off");
    model.set_threads(NonZeroU32::new(1).expect("1 is non-zero"));
}

fn infeasible(status: HighsModelStatus) -> bool {
    matches!(
        status,
        HighsModelStatus::Infeasible
            | HighsModelStatus::Unbounded
            | HighsModelStatus::UnboundedOrInfeasible
    )
}

/// Solution of one relaxation (`integer = false`) or MILP (`integer = true`).
#[derive(Debug, Clone, Serialize)]
pub struct SolveResult {
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    /// Row duals in model order (four consecutive rows per bond).
    pub row_duals: Vec<f64>,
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
    let bounds = vec![(0.0, 1.0); instance.n];
    solve_spinglass_bounded(instance, integer, &bounds)
}

/// Solve with explicit `[lower, upper]` bounds on every `x_i`; used by
/// Branch-and-Bound to fix spins in a node.
pub fn solve_spinglass_bounded(
    instance: &Instance,
    integer: bool,
    x_bounds: &[(f64, f64)],
) -> Result<SolveResult> {
    solve_raw(instance, integer, x_bounds)?.ok_or_else(|| anyhow!("spin glass model is infeasible"))
}

/// LP relaxation with explicit `x_i` bounds; `None` when the node is
/// infeasible or unbounded.
pub fn solve_lp_bounded(
    instance: &Instance,
    x_bounds: &[(f64, f64)],
) -> Result<Option<SolveResult>> {
    solve_raw(instance, false, x_bounds)
}

fn solve_raw(
    instance: &Instance,
    integer: bool,
    x_bounds: &[(f64, f64)],
) -> Result<Option<SolveResult>> {
    let n = instance.n;
    let nb = instance.m();
    assert_eq!(x_bounds.len(), n, "one bound pair per spin");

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
    for (i, &(lower, upper)) in x_bounds.iter().enumerate() {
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
            problem.add_integer_column(cost, lower..=upper, &factors);
        } else {
            problem.add_column(cost, lower..=upper, &factors);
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
    let solved = model.solve();
    let runtime_ms = start.elapsed().as_secs_f64() * 1e3;

    match solved.status() {
        HighsModelStatus::Optimal => {}
        status if infeasible(status) => return Ok(None),
        status => bail!("spin glass: HiGHS returned {status:?}"),
    }

    let solution = solved.get_solution();
    let columns = solution.columns();
    let row_duals = solution.dual_rows().to_vec();
    let mut x: Vec<f64> = columns[..n].to_vec();
    let z: Vec<f64> = columns[n..n + nb].to_vec();

    // LP/MILP output can be a hair outside the node bounds; snap integer
    // solutions to 0/1 so that spins are exactly +-1 and the energy is exact.
    for (value, (lower, upper)) in x.iter_mut().zip(x_bounds) {
        *value = value.clamp(*lower, *upper);
        if integer {
            *value = value.round().clamp(*lower, *upper);
        }
    }
    let energy = if integer {
        instance.energy_spins(&Instance::spins_from_x(&x))
    } else {
        instance.energy_from_xz(&x, &z)
    };

    Ok(Some(SolveResult {
        x,
        z,
        row_duals,
        energy,
        runtime_ms,
    }))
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

/// Continuous workshop LP with explicit bounds on `(x1, x2)`; `None` when the
/// node is infeasible.
pub fn workshop_lp(x_bounds: &[(f64, f64)]) -> Result<Option<(Vec<f64>, f64)>> {
    let (x, value) = match build_workshop(false, x_bounds)? {
        Some(point) => point,
        None => return Ok(None),
    };
    Ok(Some((x, value)))
}

fn build_workshop(integer: bool, x_bounds: &[(f64, f64)]) -> Result<Option<(Vec<f64>, f64)>> {
    // max 5 x1 + 6 x2, x1 + x2 <= 5, 4 x1 + 7 x2 <= 28, x1, x2 >= 0.
    let mut problem = ColProblem::default();
    let capacity = problem.add_row(..=5.0);
    let material = problem.add_row(..=28.0);
    let mut add = |cost: f64, row_factors: &[(highs::Row, f64)], (lower, upper): (f64, f64)| {
        if integer {
            problem.add_integer_column(cost, lower..=upper, row_factors);
        } else {
            problem.add_column(cost, lower..=upper, row_factors);
        }
    };
    add(5.0, &[(capacity, 1.0), (material, 4.0)], x_bounds[0]);
    add(6.0, &[(capacity, 1.0), (material, 7.0)], x_bounds[1]);

    let mut model = problem.optimise(Sense::Maximise);
    configure(&mut model);
    let solved = model.solve();
    match solved.status() {
        HighsModelStatus::Optimal => {}
        status if infeasible(status) => return Ok(None),
        status => bail!("workshop: HiGHS returned {status:?}"),
    }
    let solution = solved.get_solution();
    let columns = solution.columns();
    let x = vec![
        columns[0].clamp(x_bounds[0].0, x_bounds[0].1),
        columns[1].clamp(x_bounds[1].0, x_bounds[1].1),
    ];
    let value = 5.0 * x[0] + 6.0 * x[1];
    Ok(Some((x, value)))
}

/// Solve the `workshop` benchmark.
pub fn workshop() -> Result<WorkshopReport> {
    let free = [(0.0, f64::INFINITY); 2];
    let (lp_x, lp_value) =
        workshop_lp(&free)?.ok_or_else(|| anyhow!("workshop LP is infeasible"))?;
    let (integer_x, integer_value) =
        build_workshop(true, &free)?.ok_or_else(|| anyhow!("workshop MILP is infeasible"))?;

    let rounded_x: Vec<f64> = lp_x.iter().map(|v| v.round()).collect();
    let rounded_feasible = rounded_x[0] + rounded_x[1] <= 5.0 + 1e-9
        && 4.0 * rounded_x[0] + 7.0 * rounded_x[1] <= 28.0 + 1e-9
        && rounded_x.iter().all(|v| *v >= -1e-9);

    Ok(WorkshopReport {
        lp_value,
        lp_x,
        rounded_x,
        rounded_feasible,
        integer_value,
        integer_x,
    })
}
