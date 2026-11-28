# Week 12: `branchopt`

Solve random Spin Glass integer programs with HiGHS and study the integrality
gap between the LP relaxation and the integer optimum. The contract is
`branchopt.design.toml`; `--mode gap` is implemented, `--mode bnb` and
`--mode eval` are reserved for later steps.

## Usage

```sh
cargo build --offline
./target/debug/branchopt --mode gap --spins 22 --edges 52 --count 16 \
    --seed 2026 --out artifacts/gap
```

The command writes a tab-separated table to stdout (`mode, metric, value,
runtime_ms`) and all raw evidence to `<out>/run.json`.

## Model (as specified)

With `s_i = 1 - 2 x_i` and `z_e = |x_u - x_v|` at integer points:

```
min  sum_e J_e (1 - 2 z_e) + sum_i h_i (1 - 2 x_i),  x_i binary, z_e in [0,1]
     z_e <= x_u + x_v,  z_e <= 2 - x_u - x_v,
     z_e >= x_u - x_v,  z_e >= x_v - x_u
```

- LP: `x` continuous in `[0, 1]`; MILP: `x` binary.
- HiGHS options from the design: `presolve = false`, `threads = 1`.
  (HiGHS 2.4 accepts only the string form `"presolve" -> "off"`; the boolean
  setter reports `TrySetOptionError`.)
- Instances come from the design's SplitMix64 generator.  For instance `id`
  the state is the **first `next()` return value** of a generator seeded with
  `seed XOR (id * 0xD1B54A32D192ED03)` -- that value becomes the new state
  (it is not merely a discarded draw).  The rest is the degree-2 seeding
  phase, lexicographic bond order, and couplings chosen by `next() & 1`.

Note: because phase 1 enforces degree >= 2 before the `|E| < m` loop, the
actual bond count can exceed `m` on small instances (e.g. `n=8, m=10` gives
11 bonds). `run.json` always records the real bond list. The requested
`n=22, m=52` used here yields exactly 52 bonds.

## Results: `--spins 22 --edges 52 --count 16 --seed 2026`

| metric | value |
|---|---|
| LP bound | **-52.0** for all 16 instances |
| integer optimum | -44 … -35 (mean -38.25) |
| gap (int - LP) | **mean 13.75**, max 17 |
| relative gap | mean 0.3645, max 0.4857 |
| fractional spins | 22 / 22 on every instance |
| nearest-rounded energy | mean -4.0 |
| excess over integer optimum | mean 34.25, max 60 |
| instances where rounding is not optimal | 16 / 16 |

Key observation: at `x_i = 1/2` every bond constraint allows the value that
minimises that bond alone (`z_e = 1` for `J_e = +1`, `z_e = 0` for
`J_e = -1`). Hence the LP bound is exactly `-m = -52` for *every* instance,
independently of the couplings. The relaxation carries no instance-specific
information, the gap is essentially `m + E_integer`, and nearest rounding is
worse than the integer optimum on all 16 instances. This is the motivation for
the later branching-rule comparison.

Benchmarks required by the design:

- `square` (cycle 0-1-2-3-0, `J = +1,+1,+1,-1`, `h = 0`): LP energy
  **-4** at `x_i = 1/2`, integer energy **-2**, nearest rounding gives
  **+2** (all `x_i = 1`, i.e. all spins -1). The LP relaxation is weak, not
  tight, on this frustrated odd cycle.
- `workshop` (`max 5x1 + 6x2`, `x1+x2 <= 5`, `4x1+7x2 <= 28`): LP optimum
  **83/3 = 27.666667** at `(7/3, 8/3)`; nearest rounding `(2, 3)` is
  **infeasible** (`4*2 + 7*3 = 29 > 28`); exact integer optimum **27** at
  `(3, 2)`.

Runtime (release build): 16 instances take ~1.09 s total (mean 68 ms, max
133 ms); almost all of it is HiGHS MILP work, which is why release and debug
timings are close.

## Figure

```sh
python plot_gap.py            # reads artifacts/gap/run.json
```

Writes `artifacts/gap.png`: panel (a) shows the LP lower bound and exact
ground-state energy of each instance with connecting lines, panel (b) the
grouped integrality-gap and rounding-excess bars.  Requires matplotlib and
numpy.  The same run prints the square, workshop and 16-instance mean values.
The script only reads the saved run; it does not call the solver or the
generator.

## Tests and verification

```sh
cargo test --offline
```

- SplitMix64 matches published reference vectors.
- Generator determinism, structure (sorted unique bonds, degree >= 2,
  `J in {+-1}`, `h in {-1,0,1}`) and seed/id sensitivity.
- `square` and `workshop` values above.
- LP bound <= integer optimum; MILP energy equals the Ising energy of the
  reported spins; rounded energy >= integer optimum.
- End-to-end CLI: stdout header, four tab-separated columns, `run.json`
  schema/parameters/instance count.
- Independent check used for this run (`artifacts/gap/verify.py`, not tracked):
  re-implements the generator in Python, reproduces all 16 instances and
  energy identities, and brute-forces the MILP optimum for 4 instances with
  `n=12` (all agree). Rerunning the same command reproduces `run.json` exactly
  apart from `runtime_ms`.

## Files

```
branchopt.design.toml   contract (given)
Cargo.toml, Cargo.lock  Rust package, HiGHS bindings pinned by the lock
src/splitmix.rs         SplitMix64 exactly as specified
src/instance.rs         generator, energies, spin conventions
src/model.rs            LP/MILP models, square and workshop benchmarks
src/run.rs              gap study, summary, TSV and run.json evidence
src/main.rs             CLI
tests/gap.rs            unit/integration tests
tests/cli.rs            binary contract tests
plot_gap.py             two-panel figure from artifacts/gap/run.json
```

`artifacts/`, `runs/` and `target/` are ignored.
