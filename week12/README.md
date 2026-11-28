# Week 12: `branchopt`

Solve random Spin Glass integer programs with HiGHS and study the integrality
gap between the LP relaxation and the integer optimum. The contract is `branchopt.design.toml`; `--mode gap` (Part 1) and
`--mode bnb` (most-frac and strong branching) are implemented, `--mode eval`
is reserved for a later step.

## Usage

```sh
cargo build --offline

# Part 1: gap study
./target/debug/branchopt --mode gap --spins 22 --edges 52 --count 16 \
    --seed 2026 --out artifacts/gap

# Branch-and-Bound with a branching rule
./target/debug/branchopt --mode bnb --policy most-frac --spins 22 --edges 52 \
    --count 16 --seed 2026 --out artifacts/bnb-most-frac
./target/debug/branchopt --mode bnb --policy strong --spins 22 --edges 52 \
    --count 16 --seed 2026 --out artifacts/bnb-strong

# Strong Branching training labels for Part 3
./target/debug/branchopt --mode bnb --policy strong --spins 22 --edges 52 \
    --count 48 --seed 2026 --export-labels --out artifacts/bnb-labels
```

Every command writes a tab-separated table to stdout (`mode, metric, value,
runtime_ms`) and all raw evidence to `<out>/run.json`.  The `neural` and
`root-neural` policies are evaluated through `--mode eval` and are rejected by
`--mode bnb`, which only exposes the exact strong-branching label path.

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

## Branch-and-Bound (`--mode bnb`)

Depth-first search with no initial incumbent.  A node LP is pruned when it is
infeasible or its bound is `>= incumbent - 1e-6`; a spin is free when
`1e-6 < x_i < 1 - 1e-6`.  Children are visited with the one nearer the LP
value first, and at `x_i = 0.5` the `x_i = 1` child first.

- `most-frac`: branch on the free spin closest to 0.5 (ties: lowest index).
- `strong`: probe both child LPs of every free spin and maximise
  `max(d0, 1e-6) * max(d1, 1e-6)`, where a gain is the child bound minus the
  parent bound, or `1e6` for an infeasible/pruned child.  Probes are counted in
  `lp_solves` but never update the incumbent; ties go to the lowest index.

`nodes` counts Branch-and-Bound nodes whose LP was solved; `lp_solves` also
includes the strong-branching trial LPs.

### Workshop trace (required by the design)

| node | branch | status | LP bound | x |
|---:|---|---|---:|---|
| 0 | root | branched | 27.666667 | (2.333333, 2.666667) |
| 1 | x2 <= 2 | integral | 27.000000 | (3, 2) |
| 2 | x2 >= 3 | pruned_bound | 26.750000 | (1.75, 3) |

The root splits on `x2` and visits `x2 <= 2` first, which is integral
(optimum 27); the sibling is pruned at 26.75.

### Results: 16 instances, n=22, m=52, seed=2026

| metric | most-frac | strong |
|---|---:|---:|
| ground states matching HiGHS | 16 / 16 | 16 / 16 |
| max abs error vs HiGHS | 0.0 | 0.0 |
| mean nodes | 44.875 | **14.250** |
| max nodes | 97 | 27 |
| mean LP solves | 44.875 | 265.250 |
| total LP solves | 718 | 4244 |
| total search time (release) | **1.28 s** | 7.57 s |
| mean search time per instance | 80 ms | 473 ms |

Both rules return exactly the same 16 ground-state energies.  Strong
branching cuts the tree by ~3.1x but needs ~5.9x more LP solves, so on these
small instances most-frac is ~5.9x faster in wall-clock time.  Reruns
reproduce energies, node counts and LP counts exactly (only timings vary).

## Label export (`--export-labels`)

Only valid with `--mode bnb --policy strong`: the labels are the child gains
that strong branching already probes, so export adds no LP solves and cannot
change the search.  The flag writes `<out>/dataset.json` alongside `run.json`.

- Up to 80 nodes per instance with at least 2 free-spin candidates are
  recorded (first ones in DFS order).
- Instances 0-35 are `train`, 36-47 are `validate`; every node records its
  instance, split, DFS node ordinal, depth, parent bound, incumbent, the
  chosen spin and every candidate.
- Each candidate stores `gains` (0/1 child), `score =
  max(g0,1e-6)*max(g1,1e-6)`, `pruned_children`, and the 12 features
  `x_val, frac_dist, field_h, abs_field_h, deg_norm, bond_bias, eff_field,
  abs_eff_field, mean_bond_dual, mean_bond_gap, mean_nbr_frac, gap_ratio`
  exactly as defined in the design (duals come from the node LP).

The 48-instance run used for Part 3 records 360 nodes (276 train, 84
validate) and 6,514 candidates (4,952 train, 1,562 validate); the largest
per-instance count is 19, well under the 80 cap.  Its search metrics are
identical to the validated `bnb_strong` run (same energies, nodes, LP solves
and spins for all 48 instances), and Part 1 still reports mean gap 13.75.

## Branch-score model (`train_branch.py`)

Implements `train_branch.design.toml`: a shared 12-48-1 `tanh` MLP scores
every candidate spin, trained with masked softmax cross-entropy against the
uniform-over-ties Strong Branching target, Adam (lr 4e-3, batch 64, 120
epochs, seed 2026), and weight decay 2e-4 on weights only.  JAX runs in
float64 on CPU.

```sh
uv run --with jax==0.12.1 python train_branch.py \
    --dataset artifacts/bnb_strong/dataset.json --out artifacts/model.json
```

The dataset (`artifacts/bnb_strong/dataset.json`, copied from the label run)
has 276 training nodes over 36 instances and 84 validation nodes over 12
instances, with zero instance overlap.  Standardization uses training-candidate
mean/std with a 1e-6 floor.

Training results: initial cross-entropy 3.0323 (train) / 3.0375 (validation);
final 1.5718 / 1.7672; the best checkpoint (epoch 1 and every fifth epoch) is
**epoch 95 with validation cross-entropy 1.7461**.  `model.json` stores the
weights, training mean/std, the full 120-epoch history and 6 validation parity
probes (features, logits, probabilities).  Reruns are bit-identical, and a
pure-numpy forward pass reproduces the saved validation CE and every probe
(logit difference < 2e-15).

```sh
uv run --with jax==0.12.1 --with pytest python -m pytest -q test_train_branch.py
```

## Neural evaluation (`--mode eval`)

```sh
branchopt --mode eval --model artifacts/model.json --spins 22 --edges 52 \
    --count 48 --seed 2026 --out artifacts/eval
```

`eval` loads the weights and training statistics from `model.json`, checks
the Rust f64 forward pass against all six saved JAX probes (and aborts if the
parity tolerance of 1e-8 is not met), then runs all four policies on the same
instances with the normal exact pruning rules.  The neural policies only choose
the branching spin; they perform **no** strong-branching trial LPs, so
`lp_solves == nodes`.

- `neural` scores every free spin at each node.
- `root-neural` scores all `n` spins once at the root and z-scores those
  scores (subtract the mean, divide by `max(std, 1e-6)`); each branch
  maximises `root_score_i + 3 * 2 min(x_i, 1 - x_i)` over the free spins.

Timing is reported separately: `runtime_ms` is total search wall time,
`lp_ms` is time inside HiGHS (including strong-branching trial LPs) and
`inference_ms` is feature extraction plus MLP inference (zero for most-frac
and strong, since they never touch the network).

Results on 48 unseen seed-3026 instances (release build):

| policy | mean nodes | mean LP solves | mean total | mean LP time | mean inference | max abs error |
|---|---:|---:|---:|---:|---:|---:|
| most-frac | 47.000 | 47.000 | 83.7 ms | 83.6 ms | 0.00 ms | 0.0 |
| strong | **16.208** | 294.417 | 530.3 ms | 530.2 ms | 0.00 ms | 0.0 |
| neural | 16.917 | **16.917** | 30.6 ms | 30.2 ms | 0.45 ms | 0.0 |
| root-neural | 17.958 | 17.958 | **31.9 ms** | 31.8 ms | 0.07 ms | 0.0 |

Parity: max logit difference 3.6e-15 and max probability difference 3.3e-16.
Every policy returns the exact HiGHS ground state on all 48 instances;
most-frac, strong and neural reproduce the earlier 16-instance unseen run on
the shared ids.  Root-neural needs only a single root scoring pass (0.07 ms
mean inference) but its static root ordering costs ~1.0 node versus neural
and ~1.8 versus strong; it remains ~2.6x faster than most-frac in wall time
because it avoids both the larger tree and strong lookahead.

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

```sh
python plot_bnb.py            # reads artifacts/bnb_most and bnb_strong
```

Writes `artifacts/bnb.png`: panel (a) the sorted explored-node curves of the
two branching rules on the 48 Part 2 instances, panel (b) their sorted LP-solve
curves, with mean values in the legends and the tree-reduction and LP-cost
ratios annotated.  It also prints the per-rule means and the complete
workshop trace.

```sh
python plot_neural_bnb.py     # reads model.json, bnb_strong dataset, eval_test
```

```sh
python plot_eval.py            # reads eval_test and eval_transfer runs
```

Writes `artifacts/eval.png`: panel (a) grouped mean-node bars for all four
policies on the 22-spin and 30-spin graph sets, panel (b) the 30-spin mean
wall time split into HiGHS LP time, feature-plus-inference time and other.
It prints the requested means, the maximum HiGHS error and the
`lp_solves == nodes` checks.

Writes `artifacts/neural_bnb.png` (from `plot_neural_bnb.py`): panel (a)
training/validation
cross-entropy with the best checkpoint marked, panel (b) independently sorted
explored nodes for most-frac, neural and strong on the 16 unseen seed-3026
instances.  It prints the split counts, parity error, exactness checks, mean
nodes/times and the largest neural saving with its first two splits.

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
src/bnb.rs              Branch-and-Bound, policies, workshop trace
src/main.rs             CLI
tests/gap.rs            Part 1 unit/integration tests
tests/bnb.rs            B&B, policy and trace tests
tests/labels.rs         feature formulas, splits and export invariance
tests/eval.rs           neural forward, parity, and eval-mode tests
tests/cli.rs            binary contract tests
src/neural.rs           trained 12-48-1 MLP and JAX parity checks
src/eval.rs             three-policy evaluation and neural-vs-most splits
plot_gap.py             two-panel figure from artifacts/gap/run.json
```

`artifacts/`, `runs/` and `target/` are ignored.
