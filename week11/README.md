# Week 11 — `tnsample` (Rust)

`tnsample` encodes hard problems as magnets and tensor networks. The frozen
interface is [`tnsample.design.toml`](tnsample.design.toml). Four modes are
implemented:

| Mode | Purpose |
|---|---|
| `gadgets` | enumerate every truth-table state of the gate energy gadgets |
| `plan` | optimize a contraction tree with `omeco`; report `tc` and `sc` |
| `count` | exact `log Z` and exact min-plus ground-state energy/degeneracy |
| `sample` | stored-tree conditional (Boltzmann or uniform) sampling |

## Environment

The recorded runs and figures were produced on:

| Item | Version |
|---|---|
| OS | Ubuntu 26.04 LTS |
| Rust | `rustc 1.98.1 (48a229cea 2026-09-01)` |
| Cargo | `cargo 1.98.1 (797e8a9bc 2026-08-05)` |
| Python | 3.14.4 |
| numpy / matplotlib | 2.5.4 / 3.11.2 (week6 virtual environment) |
| `pred` | **0.6.0** |
| `omeco` | 0.2.6 (pinned in `Cargo.lock`) |
| `rand` | 0.9.5 (pinned in `Cargo.lock`) |

The plotting scripts need numpy and matplotlib. System Python does not have
them; `verify_all.py` uses `../week6/.venv/bin/python` by default. Override
with `PLOT_PYTHON=/path/to/python`.

## Build and test

```sh
cd week11
cargo build --release -j 1 --offline
cargo test  -j 1 --offline
```

55 tests pass (41 library tests, 3 gadgets CLI tests, 7 magnet CLI tests,
4 N-queens CLI tests). Build jobs are limited to one with `-j 1`. The
`--offline` flag works when the crates are already cached.

## Contract

```
tnsample --mode <gadgets|plan|count|sample> --seed <SEED> --out <DIR> [mode args]
```

`--mode`, `--seed` and `--out` are always required; there are no unstated
defaults. `plan`, `count` and `sample` need exactly one network:

* `--l L --p-af P` — an open `L x L` square lattice; or
* `--input FILE` — a `pred` SpinGlass bundle; or
* `--n N` — the N-queens carry network.

`--beta` is required for magnet `count`/`sample`; `--samples` is required for
`sample`. `--order greedy|treesa` selects the `omeco` planner and defaults to
`treesa`. `gadgets` takes none of the magnet/N-queens arguments.

## Reproduction

Run everything from `week11/` after building the release binary. **Every saved
run uses seed 2026.** `--order treesa` is used for the recorded runs unless the
command explicitly compares greedy and treesa.

### Regenerate the `pred` bundles (pred 0.6.0)

`runs/` is Git-ignored, so the source problems and bundles are recreated with
`pred 0.6.0`:

```sh
mkdir -p runs/pred

pred create Factoring --m 2 --n 2 --target 6  -o runs/pred/factor_6.json
pred create Factoring --m 2 --n 2 --target 7  -o runs/pred/factor_7.json
pred create Factoring --m 2 --n 3 --target 15 -o runs/pred/factor_15.json
for k in 2 3 4 5 6 7 8; do
  pred create Factoring --m "$k" --n "$k" \
    --target "$(( (2 ** k - 1) ** 2 ))" \
    -o "runs/pred/scale_${k}.json"
done
for stem in factor_6 factor_7 factor_15 \
            scale_2 scale_3 scale_4 scale_5 scale_6 scale_7 scale_8; do
  pred reduce "runs/pred/${stem}.json" --to SpinGlass \
    -o "runs/pred/${stem}.bundle.json" --quiet
done
```

The `scale_k` targets are `(2^k - 1)^2`: 9, 49, 225, 961, 3969, 16129, 65025.
`pred reduce ... --to SpinGlass` reproduces the provided bundles exactly.

### Gadgets, lattice and factor runs

```sh
# Gadgets
./target/release/tnsample --mode gadgets --seed 2026 --out runs/gadgets

# Open lattice: plan and count
./target/release/tnsample --mode plan  --seed 2026 --out runs/l3_plan \
  --l 3 --p-af 0.3 --order treesa
./target/release/tnsample --mode count --seed 2026 --out runs/l3_count \
  --l 3 --p-af 0.3 --beta 0.5 --order treesa

# Factor bundles at beta = 0.5
./target/release/tnsample --mode count --seed 2026 --out runs/f6_count \
  --input runs/pred/factor_6.bundle.json --beta 0.5 --order treesa
./target/release/tnsample --mode count --seed 2026 --out runs/f7_count \
  --input runs/pred/factor_7.bundle.json --beta 0.5 --order treesa
./target/release/tnsample --mode count --seed 2026 --out runs/f15_count \
  --input runs/pred/factor_15.bundle.json --beta 0.5 --order treesa
./target/release/tnsample --mode plan --seed 2026 --out runs/f15_treesa \
  --input runs/pred/factor_15.bundle.json --order treesa
./target/release/tnsample --mode sample --seed 2026 --out runs/f15_sample_treesa \
  --input runs/pred/factor_15.bundle.json --beta 0.5 --samples 2000 --order treesa

# N=15 energy histogram / predicted ground-state hits (beta = 2.0)
./target/release/tnsample --mode count --seed 2026 --out runs/count_f15 \
  --input runs/pred/factor_15.bundle.json --beta 2.0 --order treesa
./target/release/tnsample --mode sample --seed 2026 --out runs/sample_f15 \
  --input runs/pred/factor_15.bundle.json --beta 2.0 --samples 2000 --order treesa

# Factoring scale-up: both planners for k = 2..8
for k in 2 3 4 5 6 7 8; do
  for order in greedy treesa; do
    ./target/release/tnsample --mode plan --seed 2026 \
      --out "runs/plan_k${k}_${order}" \
      --input "runs/pred/scale_${k}.bundle.json" --order "$order"
  done
done
```

### N-queens runs

```sh
# Exact counts N = 4..10
for n in 4 5 6 7 8 9 10; do
  ./target/release/tnsample --mode count --seed 2026 \
    --out "runs/nq_count_${n}" --n "$n" --order treesa
done

# Uniform samples, exactly 200 draws each
./target/release/tnsample --mode sample --seed 2026 --out runs/nq6_sample \
  --n 6 --samples 200 --order treesa
./target/release/tnsample --mode sample --seed 2026 --out runs/nq8_sample \
  --n 8 --samples 200 --order treesa

# Plan evidence for N=8
./target/release/tnsample --mode plan --seed 2026 --out runs/nq8_plan_t \
  --n 8 --order treesa
```

### Settings and seeds

| Run group | Seed | Order | `beta` | Samples | Network / settings |
|---|---:|---|---:|---:|---|
| gadgets | 2026 | – | – | – | gates + circuit |
| lattice plan/count | 2026 | treesa | 0.5 | – | L=3, p_af=0.3 |
| factor_6/7/15 counts | 2026 | treesa | 0.5 | – | `pred` bundles |
| factor_15 plan/sample | 2026 | treesa | 0.5 | 2000 | `factor_15` bundle |
| N=15 histogram | 2026 | treesa | 2.0 | 2000 | `factor_15` bundle |
| scale_k plans | 2026 | greedy + treesa | – | – | k=2..8, target `(2^k-1)^2` |
| N-queens counts | 2026 | treesa | – | – | N=4..10 |
| N-queens samples | 2026 | treesa | – | 200 each | N=6 and N=8 |
| N-queens plan | 2026 | treesa | – | – | N=8 |

`--seed` fixes the lattice bonds and the sampling stream. For `plan`/`count`
the network itself is deterministic; for `sample` the stored tree and seed
determine the draws. The omeco tree can vary between processes; see
[Reproducibility and `omeco`](#reproducibility-and-omeco).

## Gadgets mode

```sh
./target/release/tnsample --mode gadgets --seed 2026 --out runs/gadgets
```

Bits map to spins `s = 2x - 1`. Every state of `AND`, `OR`, `NOT`, `COPY`,
`SET0`, `SET1`, `XOR` is enumerated (XOR minimized over its helper spin `w`),
and all 16 states of `AND(a,b,t)+NOT(t,out)+SET1(out)` are reported. The stdout
table has the header `mode metric value runtime_ms` and 52 rows.

Verified ground states: `AND`/`OR` energy -3 (4 rows each), `NOT`/`COPY` -1
(2 rows each), `SET0`/`SET1` -1 (1 row each), `XOR` -4 (4 rows), and the
circuit -5 at `(0,0,0,1)`, `(0,1,0,1)`, `(1,0,0,1)`.

## Magnet models

### Energy conventions

Spins are `s in {+1,-1}` and tensor index `0` is `s=-1`, index `1` is `s=+1`
(the same map as gadgets). Boltzmann weight is `exp(-beta * E)`.

| Input | Energy `E` | Notes |
|---|---|---|
| Lattice | `H = -sum_bonds J_ij s_i s_j` | stored coupling is `-J_ij` |
| Bundle | `E = +sum_edges J_ij s_i s_j + sum_i h_i s_i` | `pred` convention |

On the lattice each bond is `J = -1` with probability `--p-af`, otherwise
`J = +1`. Bonds are visited row-major (all horizontal, then all vertical); the
draws come from a self-contained SplitMix64 stream seeded by `--seed`, so the
bond signs are fixed by `(L, p-af, seed)`. On the bundle the edges are
normalized to `u < v`; couplings and fields are read from
`target.data.{graph,couplings,fields}`.

### Tensor network

One two-leg tensor is created per bond,
`f(s_u,s_v) = exp(-beta * coupling * s_u * s_v)`, and one one-leg tensor per
field, `f(s_i) = exp(-beta * h_i * s_i)`. Every lattice variable has a field
tensor (with `h = 0`), so every variable occurs in the network. The network
output is the empty (scalar) set of indices.

### `plan`

```sh
./target/release/tnsample --mode plan --seed 2026 --out runs/plan \
  --l 3 --p-af 0.3 --order treesa
./target/release/tnsample --mode plan --seed 2026 --out runs/f15_plan \
  --input runs/pred/factor_15.bundle.json --order treesa
```

`omeco` builds a binary contraction tree without contracting any tensor. stdout
reports `num_vars`, `tc` (log2 FLOPs) and `sc` (log2 largest intermediate
entries); `run.json` stores the complete tree (`output` and `summed` indices at
every node), the input labels, and `tc/sc/rwc`.

### `count`

```sh
./target/release/tnsample --mode count --seed 2026 --out runs/count \
  --l 3 --p-af 0.3 --beta 0.5 --order treesa
./target/release/tnsample --mode count --seed 2026 --out runs/f15_count \
  --input runs/pred/factor_15.bundle.json --beta 0.5 --order treesa
```

Two exact contractions share the planned tree:

1. **`log Z`.** Every input tensor and every intermediate is divided by its
   largest absolute entry; the logarithms of those scales are accumulated. The
   scalar root is normalized too, so `log Z` is the accumulated log scale sum.
2. **Ground state.** A second contraction uses the `MinCount` min-plus
   semiring on `(energy, count)` pairs: `add` keeps the smaller energy and adds
   counts on ties, `mul` adds energies and multiplies counts. The scalar root
   gives the lowest energy and the number of spin configurations attaining it.

stdout reports `sc`, `tc`, `log_z`, `min_energy`, `min_energy_count`.

### `sample`

```sh
./target/release/tnsample --mode sample --seed 2026 --out runs/sample \
  --l 2 --p-af 0.5 --beta 0.6 --samples 2000 --order treesa
./target/release/tnsample --mode sample --seed 2026 --out runs/f15_sample \
  --input runs/pred/factor_15.bundle.json --beta 0.5 --samples 2000 --order treesa
```

The network is contracted once along the planned tree and **every intermediate
tensor is stored** (normalized, with its log scale). For each draw the sampler
walks down from the root. At a node whose output indices are already fixed by
its ancestors, it forms the product of the two child tensors over the indices
that node sums, draws that multi-index with probability proportional to the
product, and recurses. At a leaf every index is fixed. The result is a full
spin configuration; `run.json` records every `{spins, energy}` pair, and
`log Z` from the same contraction.

## N-queens mode

`--n N` selects the N-queens carry network for `plan`, `count` and `sample`.
It cannot be combined with `--l`, `--p-af`, `--beta` or `--input`; `sample`
still needs `--samples`.

Each square `(r,c)` has one bit `x[r][c]`. Four carry tensors
`T(c_in,x,c_out)` belong to its row, column and both diagonals:

```
T(0,0,0) = T(0,1,1) = T(1,0,1) = 1,   all other entries 0.
```

Rows and columns start at carry 0 and end at carry 1 (exactly one queen per
line); diagonals start at 0 and their final carry is free (at most one queen
per diagonal). Boundary vectors select the start/end carries. The network
therefore counts exactly the valid boards, and every valid board has weight 1.

`plan` uses omeco on the network labels. `count` contracts the 0/1 network
with **sparse integer tensors**: only nonzero entries are stored, and pairwise
contractions join the stored entries rather than materializing the dense
`2^sc` tensor. The exact board count is the scalar root. `sample` stores the
sparse intermediates and walks the tree from the root: at each node it
restricts both child tensors to the already-fixed output values, joins them on
the summed labels, and draws the summed assignment from the resulting sparse
weights. Because every valid board has weight 1, the draws are uniform.

```sh
./target/release/tnsample --mode plan   --seed 2026 --out runs/nq8_plan_t --n 8 --order treesa
./target/release/tnsample --mode count  --seed 2026 --out runs/nq_count_8 --n 8 --order treesa
./target/release/tnsample --mode sample --seed 2026 --out runs/nq8_sample --n 8 --samples 200 --order treesa
```

Known counts (A000170); the test suite checks N=1..8:

| N | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| boards | 1 | 0 | 0 | 2 | 10 | 4 | 40 | 92 |

The independent verifier also reproduces N=9 (352) and N=10 (724) from saved
treesa runs.

For N=8, treesa gives `sc = 22` (the dense metric; the sparse contraction
stores far fewer entries) and counts 92 boards; greedy gives `sc = 64`.
`sample` records each board as `rows` (one queen column per row) and `bits`
(the row-major `N*N` indicator), and also reports `board_count`.

## Outputs

Every mode prints one tab-separated table with the design header:

```
mode	metric	value	runtime_ms
```

and writes `<out>/run.json` with `schema_version`, `mode`, `seed`,
`parameters`, `model` (full bond/field evidence), `network`, `plan`, and a
`summary`. `count` additionally stores `log_z`, `log_scale_sum`,
`root_normalized`, `min_energy`, `min_energy_count`; `sample` stores every
sample and the energy summary. Counts that exceed `u64` are stored as decimal
strings so no precision is lost.

## Final verification

```sh
cd week11
python3 verify_all.py
```

`verify_all.py` checks every canonical saved run and regenerates the three main
figures:

* gadgets (`verify.py`);
* lattice plan/count, factor_6/7/15 plan/count/sample, and the beta=2.0 N=15
  runs (`verify_magnet.py`);
* the greedy/treesa scale-up plans (`verify_magnet.py`);
* the factor_15 decode and ground-state-hit prediction (`verify_factoring.py`);
* N-queens counts N=4..10 and the N=6/N=8 sample runs
  (`verify_nqueens_runs.py`, `verify_nqueens.py`);
* `artifacts/gates.png`, `artifacts/factoring.png` and `artifacts/nqueens.png`.

It uses `../week6/.venv/bin/python` for plotting; set
`PLOT_PYTHON=/path/to/python` to override.

Individual verifiers:

```sh
python3 verify.py            runs/gadgets/run.json
python3 verify_magnet.py     runs/l3_count/run.json
python3 verify_magnet.py     runs/f15_sample_treesa/run.json
python3 verify_factoring.py                       # writes factoring_evidence.json
python3 verify_nqueens.py    runs/nq8_sample/run.json
python3 verify_nqueens_runs.py                    # writes nqueens_evidence.json
```

`verify.py` re-derives every gadget energy from the design formulas.
`verify_magnet.py` re-checks the serialized plan, brute-forces small models
(≤ 22 variables), and recomputes every saved sample energy.
`verify_factoring.py` runs `pred extract` on a ground-state sample, checks the
decoded factors with `pred evaluate`, and checks the predicted ground-state
hit count. `verify_nqueens*.py` brute-force the board counts and validate every
sampled board.

## Figures

The three main figures are regenerated by `verify_all.py`:

```sh
./target/release/tnsample ...                # produce the saved runs first
python3 verify_all.py

# or individually, with a numpy+matplotlib Python:
../week6/.venv/bin/python plot_gates.py     runs/gadgets/run.json artifacts/gates.png
../week6/.venv/bin/python plot_factoring.py artifacts/factoring.png
../week6/.venv/bin/python plot_nqueens.py   artifacts/nqueens.png
```

| Figure | Panels |
|---|---|
| `artifacts/gates.png` | (a) every gate state with valid/invalid rows; (b) all 16 circuit states |
| `artifacts/factoring.png` | (a) greedy vs treesa `sc` for k=2..8; (b) N=15 energy histogram and predicted ground-state hits |
| `artifacts/nqueens.png` | (a) exact counts N=4..10; (b) N=6 sample frequencies vs uniform |

Two auxiliary figures are also available:

```sh
../week6/.venv/bin/python plot_gadgets.py runs/gadgets/run.json artifacts/gadgets.png
../week6/.venv/bin/python plot_samples.py runs/f15_sample_treesa/run.json artifacts/samples.png
```

`gadgets.png` shows one energy landscape per gate; `samples.png` shows the
factor_15 sample-energy histogram and running mean. All figures read only the
saved `run.json`/evidence files.

## Factoring figure and `pred extract`

The `scale_k` bundles are Factoring instances with `m = n = k` and target
`(2^k - 1)^2`; the network sizes (`num_vars`) grow from 72 (k=2) to 960 (k=8).
`plot_factoring.py` produces a two-panel figure from the saved runs:

* **(a)** greedy vs treesa `sc` for `k = 2..8`. Treesa keeps `sc` at
  4, 7, 9, 11, 13, 15, 17, while greedy grows to 5, 10, 17, 21, 30, 36, 47.
* **(b)** the N=15 energy histogram from `runs/sample_f15` (2000 draws,
  `beta = 2.0`). `runs/count_f15` gives the ground energy -299, the degeneracy
  `g0 = 1`, and `log Z = 598.3179...`. The expected number of ground-state
  samples is
  `N g0 exp(-beta Emin - log Z) = 2000 * 1 * exp(2*299 - 598.3179...) = 1455.3`,
  and the saved samples hit the ground state 1462/2000 times. The figure shows
  both the degeneracy `g0 = 1` and the predicted hit count; they are different
  quantities.

A ground-state sample is decoded back to the source problem with `pred extract`:

```sh
pred extract runs/pred/factor_15.bundle.json --config <104 target bits> --json
```

`verify_factoring.py` performs that call, checks the returned Factoring
solution with `pred evaluate`, checks the predicted ground-state hit count
`N g0 exp(-beta Emin - log Z)` against the observed count (within five
binomial standard deviations), and writes
[`factoring_evidence.json`](factoring_evidence.json). The decoded solution is
`[1,1,1,0,1]`; Factoring stores the factors as little-endian bit vectors (first
`m = 2` bits, then `n = 3` bits), giving `3 x 5 = 15`. The target evaluation
is `Min(-299)` and the source evaluation is `Min(0)`.

## Reproducibility and `omeco`

`omeco` 0.2.6 iterates randomized hash sets internally, so its planner can
choose a different (equally valid) binary tree between processes. Consequences:

* `plan`, `count` and `sample` each plan their own tree, so their reported
  `tc`/`sc` can differ slightly between runs.
* `log Z`, `min_energy`, `min_energy_count`, and every N-queens board count
  are properties of the model and are invariant (verified to ~1e-15).
* `--seed` fixes the lattice bonds and the sampling random stream. Given one
  stored tree and a seed, repeated draws are identical; different seeds
  diverge. The exact sample sequence across two separate processes may differ
  because the tree may differ, while the sampled distribution does not.

## Example bundle results

These were produced with `--beta 0.5 --order treesa` from the provided
`runs/pred/` bundles. The tree varied between runs but the listed values did
not.

| Bundle | `log Z` | lowest energy | number of states |
|---|---:|---:|---:|
| `factor_6` | 111.61409056062963 | -204 | 2 |
| `factor_7` | 111.53305507913991 | -202 | 24 |
| `factor_15` | 162.90793793211975 | -299 | 1 |

For `factor_6` the degeneracy 2 matches the two ordered factorizations of 6
into two 2-bit factors.

### N-queens figure results (seed 2026, `--order treesa`)

| Quantity | Result |
|---|---|
| Exact counts N=4..10 | 2, 10, 4, 40, 92, 352, 724 |
| N=6 sample (200 draws) | 4/4 boards, frequencies 0.215-0.285, chi² = 2.000 (3 dof, 5% critical 7.815), max deviation 0.035 |
| N=8 sample (200 draws) | 79/92 distinct boards (uniform coupon-collector expectation ≈ 81.7), all valid |

The N=8 distinct count is checked against the coupon-collector expectation
`92 * (1 - (91/92)^200)` rather than requiring all 92 boards. Evidence:
[`nqueens_evidence.json`](nqueens_evidence.json).

## Git-ignored outputs

`runs/` (raw evidence), `artifacts/` (figures) and Rust `target/` are ignored by
`week11/.gitignore`. The small `tests/data/tiny.bundle.json` fixture and the
two evidence JSON files are committed.
