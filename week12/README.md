# Week 12: spin-glass branching study (`branchopt`)

Four connected parts, all driven by the two design contracts in this directory:

1. **Part 1 — gap study**: solve the spin-glass LP relaxation and MILP, measure
   the integrality gap and the quality of naive rounding.
2. **Part 2 — Branch-and-Bound**: compare most-frac and strong branching with
   exact LP pruning, and trace the workshop problem.
3. **Part 3 — labels and model**: export Strong Branching labels, train a shared
   per-spin MLP in JAX, and verify the Rust reimplementation against JAX.
4. **Part 4 — evaluation**: compare most-frac, strong, neural and root-neural on
   22-spin and 30-spin graphs, with LP and inference time separated.

`branchopt.design.toml` is the Rust contract, `train_branch.design.toml` the
JAX training contract. `artifacts/` holds regenerable evidence and figures and
is **not** committed.

## Environment

| Component | Version / setting |
|---|---|
| OS / CPU | Linux x86_64, 2 cores |
| Rust / Cargo | 1.98.1 |
| LP/MILP solver | `highs` 2.4.0 (`highs-sys` 1.16.0), presolve off, 1 thread |
| Python (plots/tests) | 3.14.4, matplotlib 3.11.2, numpy 2.5.5 |
| JAX | 0.12.1 on CPU, `jax_enable_x64 = True` (float64) |
| Training runner | `uv run --with jax==0.12.1 ...` |

Release build and installation:

```sh
cd week12
cargo install --path .        # installs branchopt (release) into ~/.cargo/bin
```

`cargo build --release` plus `./target/release/branchopt` works too.

## Files

```
branchopt.design.toml      Rust design (Part 1-4 flags, models, evidence)
train_branch.design.toml   model/training design for train_branch.py
Cargo.toml, Cargo.lock     Rust package; HiGHS bindings pinned by the lock
src/main.rs                CLI
src/run.rs                 Part 1 gap study, TSV and run.json evidence
src/bnb.rs                 B&B search, policies, label export, workshop trace
src/neural.rs              trained 12-48-1 MLP in f64 and JAX parity checks
src/eval.rs                four-policy evaluation and timing breakdown
src/instance.rs            SplitMix64 instance generator and energies
src/model.rs               HiGHS LP/MILP models and benchmarks
src/splitmix.rs            SplitMix64 exactly as specified
plot_gap.py                Part 1 figure
plot_bnb.py                Part 2 figure
plot_neural_bnb.py         Part 3/4 training + unseen-instance figure
plot_eval.py               Part 4 four-policy figure
train_branch.py            JAX training and model.json export
test_train_branch.py       Python tests for the training pipeline
tests/gap.rs               Part 1 tests
tests/bnb.rs               Part 2 B&B and trace tests
tests/labels.rs            feature formulas, splits, export invariance
tests/eval.rs              neural forward, parity, four-policy eval
tests/cli.rs               binary contract tests
```

## Reproduction

All commands run from `week12/`. They are deterministic for the recorded seeds;
only wall-clock measurements vary.

```sh
# Part 1: gap study (16 x 22 spins, seed 2026)
branchopt --mode gap --spins 22 --edges 52 --count 16 --seed 2026 \
    --out artifacts/gap

# Part 2: Branch-and-Bound on 48 x 22 spins, seed 2026
branchopt --mode bnb --spins 22 --edges 52 --count 48 --policy most-frac \
    --seed 2026 --out artifacts/bnb_most
branchopt --mode bnb --spins 22 --edges 52 --count 48 --policy strong \
    --seed 2026 --out artifacts/bnb_strong

# Part 3: Strong Branching labels, JAX model
branchopt --mode bnb --spins 22 --edges 52 --count 48 --policy strong \
    --seed 2026 --export-labels --out artifacts/bnb_labels
cp artifacts/bnb_labels/dataset.json artifacts/bnb_strong/dataset.json
uv run --with jax==0.12.1 python train_branch.py \
    --dataset artifacts/bnb_strong/dataset.json --out artifacts/model.json

# Part 4: official evaluation (unseen graphs)
branchopt --mode eval --spins 22 --edges 52 --count 16 --seed 3026 \
    --model artifacts/model.json --out artifacts/eval_test
branchopt --mode eval --spins 30 --edges 72 --count 8 --seed 4026 \
    --model artifacts/model.json --out artifacts/eval_transfer

# Figures (matplotlib + numpy required; any suitable venv works)
python plot_gap.py
python plot_bnb.py
python plot_neural_bnb.py
python plot_eval.py
```

On this machine the plotting scripts were run with an existing venv:
`../week9/.venv/bin/python plot_gap.py` etc. The scripts only read saved
`run.json`/`dataset.json`/`model.json` files; they never call the solver or
retrain.

## Part 1 — integrality gap (`--mode gap`)

Model, with `s_i = 1 - 2x_i` and `z_e = |x_u - x_v|` at integer points:

```
min  sum_e J_e (1 - 2 z_e) + sum_i h_i (1 - 2 x_i)
     z_e <= x_u + x_v,  z_e <= 2 - x_u - x_v,
     z_e >= x_u - x_v,  z_e >= x_v - x_u
x_i binary (MILP) or in [0,1] (LP), z_e in [0,1]
```

Instances: SplitMix64 generator from the design (degree >= 2 seeding,
lexicographic bonds, `J = +1` iff `next() & 1 == 0`, `h = next() mod 3 - 1`).
Settings: HiGHS presolve off, 1 thread, 16 instances, n=22, m=52, seed 2026.

### Results

| metric | value |
|---|---:|
| mean LP bound | **-52.0** (all 16) |
| mean integer optimum | -38.25 |
| mean integrality gap | **13.75** |
| max gap | 17 |
| mean / max relative gap | 0.3645 / 0.4857 |
| mean fractional spins | 22 / 22 |
| mean rounded energy | -4.0 |
| mean / max rounding excess | 34.25 / 60 |
| instances where rounding is optimal | 0 / 16 |

The LP bound is exactly `-m = -52` for every instance: at `x_i = 1/2` each bond
can independently take its minimum (`z_e = 1` for `J_e = +1`, `z_e = 0` for
`J_e = -1`). The relaxation therefore carries no instance information and the
gap is essentially `m + E_integer`; nearest rounding is never optimal.

Opening benchmarks:

| benchmark | LP | integer | nearest rounding |
|---|---:|---:|---:|
| square (J = +1,+1,+1,-1) | -4 at `x=1/2` | -2 | +2 (all spins -1) |
| workshop (max 5x1+6x2) | 83/3 = 27.666667 at (7/3, 8/3) | 27 at (3,2) | (2,3), **infeasible** |

## Part 2 — Branch-and-Bound (`--mode bnb`)

Depth-first B&B, no initial incumbent, prune infeasible LPs and nodes with
`bound >= incumbent - 1e-6`; branch on a spin with `1e-6 < x_i < 1 - 1e-6`;
visit the child nearer its LP value first (`x_i = 0.5` visits `x_i = 1` first).

- **most-frac**: free spin closest to 0.5, ties lowest index.
- **strong**: probe both child LPs of every candidate, maximise
  `max(d0,1e-6) * max(d1,1e-6)`; a gain is child bound minus parent bound, or
  `1e6` when the child is infeasible/pruned. Probes are counted in `lp_solves`
  but never update the incumbent; ties go to the lowest index.

Settings: n=22, m=52, 48 instances, seed 2026, presolve off, 1 thread.

### Workshop trace

| node | branch | status | LP bound | x |
|---:|---|---|---:|---|
| 0 | root | branched | 27.666667 | (2.333333, 2.666667) |
| 1 | x2 <= 2 | integral | 27.000000 | (3, 2) |
| 2 | x2 >= 3 | pruned_bound | 26.750000 | (1.75, 3) |

### Results (release)

| metric | most-frac | strong |
|---|---:|---:|
| instances matching HiGHS | 48 / 48 | 48 / 48 |
| max abs error vs HiGHS | 0.0 | 0.0 |
| mean nodes | 50.875 | **16.000** |
| max nodes | 251 | 39 |
| mean LP solves | 50.875 | 287.417 |
| total LP solves | 2,442 | 13,796 |
| mean search time | **89.6 ms** | 510.4 ms |
| total search time | 4.30 s | 24.50 s |

Strong branching shrinks the tree by ~3.2x but needs ~5.6x more LP solves, so
most-frac is ~5.7x faster in wall-clock time on these instances. Both rules
return exactly the same 48 ground-state energies; reruns reproduce energies,
nodes and LP counts exactly.

## Part 3 — Strong Branching labels and the JAX model

### Labels (`--export-labels`)

The export reuses the probes strong branching already performs, so it adds no
LP solves and cannot change the search:

- up to 80 nodes per instance with at least 2 free-spin candidates;
- instances 0-35 are `train`, 36-47 `validate`;
- candidates store both child gains, product score, pruned-child count and the
  12 features `x_val, frac_dist, field_h, abs_field_h, deg_norm, bond_bias,
  eff_field, abs_eff_field, mean_bond_dual, mean_bond_gap, mean_nbr_frac,
  gap_ratio` (row duals come from the node LP).

48-instance export: **360 nodes** (276 train / 84 validate) and **6,514
candidates** (4,952 / 1,562); at most 19 nodes per instance. The labelled run's
search metrics are identical to `bnb_strong` (same energies, nodes, LP solves
and spins).

### Training (`train_branch.py`)

Shared 12-48-1 `tanh` MLP in float64; features standardized with training
candidate mean/std, std floored at 1e-6; target uniform over scores within
`1e-9 * max(1,|best|)` of the best; loss = masked-softmax cross-entropy +
`2e-4 * sum(weight^2)` (biases excluded); Adam, lr 4e-3, batch 64, 120 epochs,
seed 2026; checkpoint = lowest validation CE among epoch 1 and every fifth
epoch.

| metric | value |
|---|---:|
| training / validation nodes | 276 / 84 |
| training / validation instances | 36 / 12 |
| instance overlap | 0 |
| pre-training CE (train / val) | 3.0323 / 3.0375 |
| after epoch 1 (train / val) | 2.7102 / 2.7143 |
| final epoch 120 (train / val) | 1.5718 / 1.7672 |
| best checkpoint | **epoch 95**, val CE **1.746098** |
| parity probes | 6 |
| max Rust-vs-JAX logit / probability error | 3.55e-15 / 3.33e-16 |

`model.json` stores the weights, training mean/std, all 120 CE pairs and six
validation probes (features, logits, probabilities). Retraining is
bit-identical; a pure-numpy forward pass reproduces the saved validation CE and
probes.

## Part 4 — Four-policy evaluation (`--mode eval`)

`eval` verifies the six JAX probes first (tolerance 1e-8) and aborts on a
mismatch, then runs most-frac, strong, neural and root-neural with the same
exact pruning rules.

- `neural` scores every free spin at each node with the trained MLP.
- `root-neural` scores all n spins once at the root, z-scores those scores
  (subtract mean, divide by `max(std,1e-6)`), and at each branch maximises
  `root_score_i + 3 * 2 min(x_i, 1 - x_i)`.
- Neither neural policy performs strong-branching trial LPs, so
  `lp_solves == nodes`.
- `runtime_ms` is total search wall time, `lp_ms` is time inside HiGHS
  (strong trial LPs included), `inference_ms` is feature extraction + MLP
  inference.

### 22-spin graphs: 16 instances, m=52, seed 3026 (unseen)

| policy | mean nodes | mean LP solves | mean total | mean LP time | mean inference | max HiGHS error |
|---|---:|---:|---:|---:|---:|---:|
| most-frac | 50.875 | 50.875 | 91.5 ms | 91.5 ms | 0.000 ms | 0.0 |
| strong | 15.625 | 287.750 | 515.8 ms | 515.7 ms | 0.000 ms | 0.0 |
| neural | 15.750 | **15.750** | 28.7 ms | 28.2 ms | 0.447 ms | 0.0 |
| root-neural | **15.500** | 15.500 | **27.7 ms** | 27.6 ms | **0.071 ms** | 0.0 |

### 30-spin transfer graphs: 8 instances, m=72, seed 4026 (unseen, larger)

| policy | mean nodes | mean LP solves | mean total | mean LP time | mean inference | max HiGHS error |
|---|---:|---:|---:|---:|---:|---:|
| most-frac | 177.750 | 177.750 | 371.3 ms | 371.1 ms | 0.000 ms | 0.0 |
| strong | **38.000** | 899.250 | 1937.0 ms | 1936.6 ms | 0.000 ms | 0.0 |
| neural | 38.750 | **38.750** | **83.9 ms** | 82.4 ms | 1.496 ms | 0.0 |
| root-neural | 53.000 | 53.000 | 110.7 ms | 110.6 ms | **0.103 ms** | 0.0 |

### Conclusions

- Every policy returns the exact HiGHS ground state on all instances
  (maximum error 0.0), and every instance satisfies
  `lp_ms + inference_ms <= runtime_ms`.
- On seen-size 22-spin graphs, neural matches strong's tree size without
  lookahead: ~17.7x fewer LP solves and ~17.5x less wall time than strong, and
  ~3.1x fewer nodes than most-frac. Root-neural is slightly better still here.
- On the larger 30-spin transfer set, neural keeps the tree at 38.75 nodes
  (vs 177.75 for most-frac) and stays ~23x faster than strong, while
  root-neural's static root ordering degrades to 53 nodes and 110.7 ms.
- Inference overhead is small: at most 1.5 ms mean on the 30-spin set
  (root-neural 0.1 ms), versus hundreds of milliseconds of strong LP time.

## Figures

| figure | script | content |
|---|---|---|
| `artifacts/gap.png` | `plot_gap.py` | LP bound vs exact energy, and gap vs rounding excess (16 instances) |
| `artifacts/bnb.png` | `plot_bnb.py` | sorted node and LP-solve curves for most-frac/strong on 48 instances |
| `artifacts/neural_bnb.png` | `plot_neural_bnb.py` | training/validation CE with best checkpoint, and sorted nodes for three policies on 16 unseen graphs |
| `artifacts/eval.png` | `plot_eval.py` | grouped mean nodes by policy/graph size, and 30-spin wall-time split into LP and inference |

All four figures were regenerated from the saved runs and verified locally as
valid PNGs.

## Raw evidence (ignored by Git)

| path | content |
|---|---|
| `artifacts/gap/run.json` | Part 1, 16 instances |
| `artifacts/bnb_most/run.json`, `artifacts/bnb_strong/run.json` | Part 2, 48 instances each |
| `artifacts/bnb_labels/run.json`, `artifacts/bnb_labels/dataset.json` | Part 3 label run |
| `artifacts/bnb_strong/dataset.json` | copy used for training (360 nodes) |
| `artifacts/model.json` | weights, mean/std, 120-epoch history, 6 probes |
| `artifacts/eval_test/run.json` | Part 4, 4 policies x 16 x 22-spin |
| `artifacts/eval_transfer/run.json` | Part 4, 4 policies x 8 x 30-spin |

`artifacts/` (and `target/`, `runs/`, Python caches) are ignored; the evidence
can be regenerated with the commands above.

## Tests

```sh
cargo test --offline
# 35 tests: 5 B&B, 9 CLI, 7 eval, 7 gap, 7 labels

uv run --with jax==0.12.1 --with pytest python -m pytest -q test_train_branch.py
# 11 tests: targets, standardization, masked softmax, splits, checkpoint
# rule, deterministic training, output schema
```

Rust coverage includes SplitMix64 reference vectors, generator structure, the
square/workshop values, LP-bound/rounding sanity, the workshop trace, policy
parity with HiGHS, label-feature formulas, export invariance, the 12-48-1
forward pass, six-probe parity, four-policy eval and timing invariants.
`cargo fmt --check` and `cargo clippy --all-targets` are clean.
