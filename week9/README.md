# Week 9 — Parts 2–3: Exact Inference and Contraction Planning

Status: **Part 2 complete — every required check PASS. Part 3 complete — every
required check PASS.** Part 1, Part 4, belief propagation and Promedus_14 were
not started. Part 2 results are preserved and unchanged by the Part 3 work.

This exercise parses the ASIA network from `asia.uai`, builds its factors as
tenferro tensors, contracts them on the CPU with `tenferro-einsum`, and checks
the result against an independent exhaustive enumeration. It also validates the
tensor path on a 2×2 matrix product and a three-spin Ising ring using NumPy as
the independent oracle.

## Environment

| Item | Value |
|---|---|
| Rust | **1.96.0** (`cargo +1.96.0`, `rustc +1.96.0`) |
| Tensor stack | `tenferro-tensor` **0.12.0**, `tenferro-cpu` **0.12.0**, `tenferro-einsum` **0.12.0** |
| Contraction-order optimizer | `omeco` **0.2.6** (`GreedyMethod`) |
| Precision | `f64` |
| Backend | serial CPU (`CpuEngine::serial()`), **no GPU**, **no autodiff** |
| Python | CPython **3.14.4** |
| NumPy | **2.5.5** |
| Matplotlib | **3.11.2** |
| Package manager | `uv` **0.13.0** |

`Cargo.toml` pins the tenferro crates and `omeco` to exact versions, sets
`rust-version = "1.96"`, and keeps the einsum crate at its default features
(which exclude `autodiff`, `cuda` and the GPU crates).

## Data and model

The data source is the supplied `asia.uai` (a UAI `MARKOV` file) together with
the CLI contract in `infer.design.toml`.

| Property | Value |
|---|---|
| Format | `MARKOV` |
| Variables | 8 binary variables |
| Factors | 8 |
| Assignments | \(2^8 = 256\) |
| Variable IDs | 0=A, 1=T, 2=S, 3=L, 4=B, 5=E, 6=X, 7=D |
| State meaning | 0 = **yes**, 1 = **no** |

UAI factor scopes and values are preserved exactly as written. The parser reads
**all scopes first**, then one value block per factor, which is the actual UAI
layout. The last variable in each scope changes fastest (row-major UAI order).

tenferro buffers are column-major (leftmost axis fastest). To preserve the UAI
value order without reordering any numbers, each factor is built with its scope
and shape **reversed**:

```text
UAI scope [T, A], values [P(T=0,A=0), P(T=0,A=1), P(T=1,A=0), P(T=1,A=1)]
        -> tenferro shape [A, T], same value buffer, axes [A, T]
```

The original factor values therefore remain byte-for-byte the parsed values,
and the axis ordering is documented in `run.json` as `vars` (UAI order) and
`tensor_axes` (tenferro order).

## Method

1. **Parse** `asia.uai` with a two-phase UAI reader: all scopes, then all value
   tables. Reject malformed counts, out-of-range variables and duplicate scope
   variables.
2. **Capture evidence** as delta factors, not by mutating the original factors:
   - `prior`: no observations;
   - `AD`: \(A=0, D=0\);
   - `ADX`: \(A=0, D=0, X=0\).
3. **Contract** the factor network with `tenferro-einsum` on a serial
   `CpuEngine`:
   - evidence mass: all axes summed (`->`);
   - each node marginal: that variable left open (`-> A`, `-> T`, …);
   - T,L joint: both variables left open (`-> bd`, i.e. T then L).
4. **Enumerate independently** over all 256 assignments using the original
   factors and UAI last-variable-fastest indexing. This path does not call
   tenferro.
5. **Compare** the two results and verify normalization and T,L dependence.
6. **Validate the tensor path** on matrix multiplication, `tr(AB)`, and the
   three-spin Ising ring. A separate NumPy script recomputes both problems and
   enforces absolute error `< 1e-12`.

## Commands

All commands below are run from `week9/`.

```sh
# Build/install exactly the required binary.
cargo +1.96.0 install --locked --path .

# The three required inference runs, using the installed executable.
infer --model asia.uai --evidence prior --out artifacts/prior
infer --model asia.uai --evidence AD    --out artifacts/AD
infer --model asia.uai --evidence ADX   --out artifacts/ADX

# Rust tests.
cargo +1.96.0 test --release

# Python environment and verification/plots.
uv sync
uv run python scripts/validate_numpy.py
uv run python scripts/plot_evidence.py
uv run python scripts/plot_graph.py
```

`scripts/run_all.sh` runs the whole sequence.

## Results

### Evidence mass

| Case | Observations | Evidence mass |
|---|---|---:|
| prior | none | **1.00000000000000000** |
| AD | A=0, D=0 | **0.004501375000000001** |
| ADX | A=0, D=0, X=0 | **0.0009882267499999999** |

### All eight node marginals

Each cell is \(P(\text{node state} \mid \text{evidence})\); state 0 = yes,
state 1 = no.

| Node | prior yes | prior no | AD yes | AD no | ADX yes | ADX no |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.0100000000 | 0.9900000000 | 1.0000000000 | 0.0000000000 | 1.0000000000 | 0.0000000000 |
| T | 0.0104000000 | 0.9896000000 | 0.0877509650 | 0.9122490350 | 0.3917117200 | 0.6082882800 |
| S | 0.5000000000 | 0.5000000000 | 0.6259198578 | 0.3740801422 | 0.7020251172 | 0.2979748828 |
| L | 0.0550000000 | 0.9450000000 | 0.0995251451 | 0.9004748549 | 0.4442705078 | 0.5557294922 |
| B | 0.4500000000 | 0.5500000000 | 0.8114020716 | 0.1885979284 | 0.6288217760 | 0.3711782240 |
| E | 0.0648280000 | 0.9351720000 | 0.1822998528 | 0.8177001472 | 0.8137687024 | 0.1862312976 |
| X | 0.1102900400 | 0.8897099600 | 0.2195388631 | 0.7804611369 | 1.0000000000 | 0.0000000000 |
| D | 0.4359706000 | 0.5640294000 | 1.0000000000 | 0.0000000000 | 1.0000000000 | 0.0000000000 |

### T,L joint marginal and dependence

Rows are T (yes, no), columns are L (yes, no). The dependence matrix is

\[
D_{TL}(t,l) = P(T=t, L=l) - P(T=t)\,P(L=l).
\]

| Case | Joint \(P(T,L)\) | Dependence \(P(T,L)-P(T)P(L)\) | max abs |
|---|---|---|---:|
| prior | [[0.0005720000, 0.0098280000], [0.0544280000, 0.9351720000]] | [[1.1e-19, 1.7e-18], [6.9e-18, 1.1e-16]] | **1.110e-16** |
| AD | [[0.0049762573, 0.0827747077], [0.0945488878, 0.8177001472]] | [[−0.0037571703, +0.0037571703], [+0.0037571703, −0.0037571703]] | **3.757e-3** |
| ADX | [[0.0222135254, 0.3694981946], [0.4220569824, 0.1862312976]] | [[−0.1518124394, +0.1518124394], [+0.1518124394, −0.1518124394]] | **1.518e-1** |

In the prior, T and L are numerically independent (dependence at machine
precision). Conditioning on A=0 (AD) introduces a small T–L dependence; adding
X=0 (ADX) makes it much larger and negative on the (T=yes, L=yes) and
(T=no, L=no) cells.

### Enumeration vs contraction and normalization

| Case | Max abs marginal error | Relative evidence-mass error | Max marginal normalization error | Joint normalization error |
|---|---:|---:|---:|---:|
| prior | **1.110e-16** | **0.000e0** | 1.110e-16 | 0.000e0 |
| AD | **3.331e-16** | **3.854e-16** | 2.220e-16 | 2.220e-16 |
| ADX | **2.220e-16** | **0.000e0** | 2.220e-16 | 2.220e-16 |

Acceptance limits:

- maximum absolute marginal error `< 1e-10` ✅
- relative evidence-mass error `< 1e-10` ✅
- every node marginal sums to 1 within `1e-12` ✅
- the T,L joint sums to 1 within `1e-12` ✅

### Matrix and Ising tensor validations

Matrix problem:

\[
A = \begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
B = \begin{bmatrix}2&0\\1&2\end{bmatrix}
\]

| Quantity | tenferro | NumPy | Absolute error |
|---|---:|---:|---:|
| \(AB\) | [[4, 4], [10, 8]] | [[4, 4], [10, 8]] | **0.0** |
| \(\operatorname{tr}(AB)\) | 12.0 | 12.0 | **0.0** |

Three-spin Ising ring, \(H=-J\sum_i s_i s_{i+1}\), \(J=1\), \(\beta=0.5\),
\(s_i\in\{-1,+1\}\), periodic:

| Quantity | tenferro | NumPy | Absolute error |
|---|---:|---:|---:|
| Partition function \(Z\) | 12.602562098951932 | 12.602562098951928 | **3.553e-15** |
| Free energy \(F=-\ln Z/\beta\) | −5.067800268946153 | −5.0678002689461525 | **8.882e-16** |
| \(\langle s_0 s_1\rangle\) | 0.6149794589701251 | 0.6149794589701252 | **1.110e-16** |
| \(\langle s_0\rangle\) | 0.0 | 0.0 | **0.0** |

Overall maximum absolute error: **3.553e-15**, below the required `1e-12`. ✅

### AD tensor network

`evidence/graphs.svg` draws the AD tuberculosis-query tensor network
(A=0, D=0). A and D are clamped by delta factors, S/L/B/E/X are summed
internally, and **T is the only open output edge**. The figure labels original
UAI factors, evidence factors, observed variables and the open query.

## Generated files

| Path | Purpose |
|---|---|
| `artifacts/prior/run.json` | prior observations, evidence mass, marginals, T,L joint, dependence, checks |
| `artifacts/AD/run.json` | same for A=0, D=0 |
| `artifacts/ADX/run.json` | same for A=0, D=0, X=0 |
| `artifacts/validation.json` | tenferro matrix and Ising values |
| `artifacts/validation_numpy.json` | independent NumPy values, errors and PASS flag |
| `evidence/graphs.svg` | AD tensor network with only T open |
| `evidence/posteriors.png` | all eight node marginals for the three cases |
| `evidence/joint.png` | T,L joint, product of marginals, and dependence |
| `runs/prior.txt`, `runs/AD.txt`, `runs/ADX.txt` | captured stdout of the three installed `infer` runs |

`artifacts/` is ignored by default; the five small required Part 2 result
JSONs were explicitly committed. Part 3 `order.json`, `complexity.json` and
`verify.json` files under `runs/` are tracked; scratch console/text logs remain
ignored.

## Source files

| Path | Purpose |
|---|---|
| `src/uai.rs` | Two-phase UAI parser, factor evaluation with last-variable-fastest indexing |
| `src/network.rs` | Factor-to-tensor conversion, evidence factors, tenferro einsum contractions |
| `src/enumeration.rs` | Independent 256-assignment enumeration, comparison, normalization, dependence |
| `src/validation.rs` | Matrix \(AB\), \(\operatorname{tr}(AB)\) and three-spin Ising ring via tenferro |
| `src/report.rs` | `run.json` schema and stdout report |
| `src/case.rs` | prior / AD / ADX evidence definitions |
| `src/main.rs` | CLI (`--model`, `--evidence`, `--out`, plus Part 3 ordering modes) |
| `src/plan.rs` | Contraction planning, retention, serialization, independent cost analysis |
| `src/plan_exec.rs` | Replay of saved plans with tenferro CPU einsum |
| `tests/part2.rs` | Parser, axis-order, enumeration-vs-contraction and validation tests |
| `tests/part3.rs` | Random/greedy planning, retention, replay, analysis and CLI-rule tests |
| `scripts/validate_numpy.py` | Independent NumPy oracle and `< 1e-12` enforcement |
| `scripts/plot_evidence.py` | `posteriors.png` and `joint.png` |
| `scripts/plot_graph.py` | AD tensor-network `graphs.svg` |
| `scripts/plot_orders.py` | Saved random/greedy trees and complexity comparison (`orders.png`) |
| `scripts/run_all.sh` | Part 2 reproduction sequence |
| `scripts/run_part3.sh` | Part 3 reproduction sequence |

# Week 9 — Part 3: Make Exact Contraction Cheaper

## What was added

Part 3 keeps the Part 2 binary path intact and adds scalar-query contraction
planning. The new CLI arguments are appended to `infer.design.toml`:

- `--order [random|greedy]`, with `--seed N` required only for `random`;
- `--plan <order.json>` to replay a saved plan;
- `--analyze <order.json>` to recount a saved plan without contraction.

`--order`, `--plan` and `--analyze` are mutually exclusive. `--seed` is rejected
outside `--order random`. With no ordering argument, the Part 2 full-inference
path runs exactly as before.

## Implementation

| Path | Role |
|---|---|
| `src/plan.rs` | Label-only planning, retention rule, plan JSON, independent complexity analysis. No tenferro imports. |
| `src/plan_exec.rs` | Numerical replay of saved steps with tenferro CPU `EinsumOps`. |
| `src/uai.rs` | Shared `factors_with_evidence` moved here so planning does not depend on the tensor layer. |
| `src/main.rs` | Mutually exclusive CLI modes and Part 2 regression path. |

Planning inputs are the 8 original factors plus one delta factor per
observation. For AD, the scalar query therefore has 10 inputs and 9 pairwise
steps.

- **Random:** a SplitMix64 PRNG seeded by `--seed` chooses a uniformly random
  pair at each step. Equal seeds reproduce the same tree.
- **Greedy:** `omeco::optimize_code` with the actual
  `omeco::GreedyMethod::default()` supplies the binary contraction tree.
- **Retention:** when two tensors are contracted, a label is retained only if
  it appears in a tensor that is still active or in the final output. Retained
  labels are stored in canonical variable-ID order. This is the assignment's
  retention rule.
- **Important omeco detail:** omeco's nested-einsum output labels are not always
  minimal (they may keep labels occurring on only one side). We preserve
  omeco's optimized tree/pairings but recompute every intermediate's retained
  labels with the assignment rule. This keeps the comparison honest and avoids
  inflating intermediate tensors.
- **Work:** sum over steps of the product of dimensions in the union of the
  two input-label sets.
- **Largest tensor:** maximum entry count over all inputs and all intermediate
  outputs. The largest intermediate is reported separately.

`order.json` stores method, seed, input labels, every step's left/right/union/
retained/contracted labels, costs, output sizes, the root ID, the tree implied
by the steps, the complexity summary and numerical checks. `complexity.json`
stores the same per-step recount data, the largest tensor and largest
intermediate, plus analysis metadata.

`--analyze` loads only the plan JSON. It calls `src/plan.rs`; it never constructs
a tensor and never calls tenferro. Its metadata records
`performed_without_contraction: true` and compares the independent recount with
the saved costs. `--plan` loads the same JSON and executes each saved step with
real tenferro CPU einsum contractions.

## Required experiments

```sh
cargo +1.96.0 install --locked --path .

infer --model asia.uai --evidence AD --order random --seed 42 --out runs/random
infer --model asia.uai --evidence AD --order greedy --out runs/greedy
infer --model asia.uai --evidence AD --analyze runs/random/order.json --out runs/analysis
infer --model asia.uai --evidence AD --plan runs/greedy/order.json --out runs/replay
```

## Actual results

All masses are for the AD scalar evidence query.

| Method | Work | Largest tensor | Largest intermediate | Planned evidence mass | Rel. error vs enumeration | Rel. error vs Part 2 reference |
|---|---:|---|---|---:|---:|---:|
| random, seed 42 | **296** | **64** entries, intermediate `s6`, labels A,T,S,L,B,E | **64** entries, `s6`, labels A,T,S,L,B,E | 0.004501375 | **1.927e-16** | **1.927e-16** |
| greedy, omeco | **52** | **8** entries, input `F5`, labels T,L,E | **4** entries, `s0`, labels S,B | 0.004501375 | **3.854e-16** | **0.0** |

Complexity comparison:

| Quantity | Random | Greedy | Greedy relative to random |
|---|---:|---:|---:|
| Work | 296 | **52** | **17.57%** (82.43% less) |
| Largest tensor | 64 | **8** | **12.5%** (87.5% smaller) |
| Largest intermediate | 64 | **4** | **6.25%** (93.75% smaller) |

Per-step costs:

```text
random: [16, 16, 16, 8, 16, 64, 64, 64, 32]   sum = 296
greedy: [ 4,  8,  2, 4,  8,  8,  8,  8,  2]   sum =  52
```

Independent enumeration gives
`0.004501374999999999`; the Part 2 one-shot tenferro reference gives
`0.004501375000000001`.

## Analysis and replay checks

`--analyze runs/random/order.json`:

- `performed_without_contraction: true`
- recounted work **296** vs saved **296**
- recounted largest tensor **64** vs saved **64**
- retained labels match: **true**
- step count match: **true**

`--plan runs/greedy/order.json`:

- replayed evidence mass **0.004501375000000001**
- replay matches saved plan: **true**
- replay matches Part 2 reference: **true**
- replay work **52**, largest tensor **8**, largest intermediate **4**

The independent enumeration/contraction threshold is `< 1e-10`; the maximum
measured relative evidence-mass error in Part 3 is **3.854e-16**.

## Evidence figure

`evidence/orders.png` shows:

- the actual saved random tree with every node's retained labels and size;
- the actual saved greedy tree with every node's retained labels and size;
- gold highlighting on each tree's largest intermediate;
- a work comparison bar chart (296 vs 52);
- a largest-tensor/largest-intermediate comparison (64/64 vs 8/4).

## Part 3 files

| Path | Purpose |
|---|---|
| `src/plan.rs` | Planning, retention, plan JSON, cost recount and analysis |
| `src/plan_exec.rs` | Tenferro execution of saved plans |
| `tests/part3.rs` | 7 Part 3 tests, including CLI mutual-exclusion rules |
| `scripts/plot_orders.py` | `evidence/orders.png` |
| `scripts/verify_orders.py` | Independent Python recount and evidence/replay checks |
| `scripts/run_part3.sh` | Full Part 3 reproduction sequence |
| `runs/random/order.json` | Saved random plan, seed 42 |
| `runs/random/complexity.json` | Random per-step costs and largest tensors |
| `runs/random/verify.json` | Independent Python recount/evidence check for random |
| `runs/greedy/order.json` | Saved omeco greedy plan |
| `runs/greedy/complexity.json` | Greedy per-step costs and largest tensors |
| `runs/greedy/verify.json` | Independent Python recount/evidence check for greedy |
| `runs/analysis/order.json` | Analysis copy with `performed_without_contraction: true` |
| `runs/analysis/complexity.json` | Independent recount of the random plan |
| `runs/analysis/verify.json` | Verification of the analysis mode |
| `runs/replay/order.json` | Replay result and metadata |
| `runs/replay/complexity.json` | Replayed plan complexity |
| `runs/replay/verify.json` | Verification that replay matches the saved result |
| `evidence/orders.png` | Saved trees, retained labels, sizes and cost comparison |

## Reproduce Part 3

```sh
cd week9
bash scripts/run_part3.sh
```

Or run the four `infer` commands above, then:

```sh
uv sync
uv run python scripts/plot_orders.py
uv run python scripts/verify_orders.py
cargo +1.96.0 test --release   # 13 tests: 6 Part 2 + 7 Part 3
```

## Limitations

- Part 3 plans the **scalar evidence query** only. The default no-ordering path
  remains the Part 2 full inference over all marginals and T,L joint.
- The random planner is a uniform random-pair baseline, not an optimizer.
- omeco's tree is used, but its nested output labels are recomputed because
  they are not always minimal. Work and tensor sizes therefore follow the
  assignment's retention/cost definitions, not omeco's own complexity report.
- No slicing, GPU execution or autodiff is used; all tensor execution is serial
  CPU `f64`.
- A saved plan is tied to its model path, evidence case and 10-input factor
  ordering. The CLI rejects a plan whose model path or evidence case does not
  match the current request.
- `--order` without a method defaults to greedy. `--seed` is valid only with
  `--order random`.
- omeco's `GreedyMethod` uses hash-map iteration internally, so fresh greedy
  runs can choose different equal-cost pairings. The saved `runs/greedy` plan is
  one actual omeco result; replay and analysis of that saved plan are
  deterministic. The reported work (52) and tree belong to that saved plan.

## Reproduce everything

```sh
cd week9
bash scripts/run_all.sh       # Part 2: infer runs, NumPy check, Part 2 figures, tests
bash scripts/run_part3.sh     # Part 3: order/analyze/replay, orders.png, tests
```

Or follow the individual commands in the **Commands** and **Required
experiments** sections. The full Rust test suite currently has **13 passing
tests** (6 Part 2 + 7 Part 3), and the NumPy validation prints `result: PASS`.
