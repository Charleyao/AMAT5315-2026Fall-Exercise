# Week 9 — Exact Inference, Contraction Planning, BP and Promedus_14

Status: **Part 2 complete — PASS. Part 3 complete — PASS. Part 4 complete —
PASS. Promedus_14 benchmark complete — PASS.** Part 1 was not started. Parts
2–4 implementations and evidence are preserved.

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
| `evidence/posteriors.png` | all eight node marginals for the three cases, contraction with enumeration overlay |
| `evidence/joint.png` | T,L joint, product of marginals, and dependence |
| `runs/prior.txt`, `runs/AD.txt`, `runs/ADX.txt` | captured stdout of the three installed `infer` runs |

`artifacts/` remains ignored by default except for the explicitly tracked
Part 2 result JSONs and Part 4 BP `run.json`/`verify.json` files. Part 3
`order.json`, `complexity.json` and `verify.json` under `runs/` are tracked;
scratch console/text logs remain ignored.

## Source files

| Path | Purpose |
|---|---|
| `src/uai.rs` | Two-phase UAI parser, factor evaluation with last-variable-fastest indexing |
| `src/network.rs` | Factor-to-tensor conversion, evidence factors, tenferro einsum contractions |
| `src/enumeration.rs` | Independent 256-assignment enumeration, comparison, normalization, dependence |
| `src/validation.rs` | Matrix \(AB\), \(\operatorname{tr}(AB)\) and three-spin Ising ring via tenferro |
| `src/report.rs` | `run.json` schema and stdout report |
| `src/case.rs` | prior / AD / ADX evidence definitions |
| `src/main.rs` | CLI (`--model`, `--evidence`, `--out`, Part 3 ordering modes, Part 4 BP mode) |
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
| `src/bp.rs` | Sum-product loopy BP, messages, residuals, convergence/accuracy status |
| `src/bp_report.rs` | BP run.json and console report |
| `src/large.rs` | Scaled large-plan execution, memory estimation and log10 bookkeeping |
| `src/promedus.rs` | Promedus data validation, exact/BP benchmark orchestration and artifacts |
| `src/bin/promedus.rs` | Promedus exact/BP command-line driver |
| `tests/promedus.rs` | Data, scaled-execution and saved-artifact tests |
| `scripts/validate_promedus_data.py` | Checksum/format/dimension/observation validation |
| `scripts/verify_promedus.py` | Independent exact PR/MAR and BP residual/belief verification |
| `scripts/plot_promedus.py` | `promedus_orders.png`, `promedus_bp.png`, `promedus_marginals.png` |
| `scripts/run_promedus.sh` | Full Promedus benchmark reproduction with thread/job limits |
| `tests/part4.rs` | Nonuniform-tree, observation, residual/bookkeeping and zero-sum tests |
| `scripts/verify_bp.py` | Independent Python recomputation of BP residual/beliefs |
| `scripts/plot_bp.py` | `evidence/bp.png` |
| `scripts/run_part4.sh` | Part 4 reproduction sequence |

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

# Week 9 — Part 4: Reuse Partial Contractions with Belief Propagation

## Implementation

Part 4 adds sum-product loopy BP on the UAI factor graph. The default
no-method path remains Part 2 exact inference, and the Part 3 ordering modes are
unchanged.

| Path | Role |
|---|---|
| `src/bp.rs` | Message passing, damping, residual, beliefs, history and convergence/accuracy status |
| `src/bp_report.rs` | BP `run.json` and stdout report |
| `tests/part4.rs` | Nonuniform-tree, observation, bookkeeping, zero-normalization and settings tests |
| `scripts/verify_bp.py` | Independent Python recomputation of F(m), residual and beliefs |
| `scripts/plot_bp.py` | `evidence/bp.png` |
| `scripts/run_part4.sh` | Full Part 4 reproduction sequence |

Observations are applied as unary delta factors appended to the original factor
list. Original UAI factor tables are not mutated. Messages are initialized
uniformly and updated synchronously.

## Equations

Variable-to-factor message:

$$
m_{v\to f}(x_v) \propto \prod_{g\in N(v)\setminus\{f\}} m_{g\to v}(x_v)
$$

Factor-to-variable message:

$$
m_{f\to v}(x_v) \propto
\sum_{\mathbf{x}_{f\setminus v}}
\psi_f(\mathbf{x}_f)
\prod_{u\in N(f)\setminus\{v\}} m_{u\to f}(x_u)
$$

Damping:

$$
m^{(t+1)} = (1-\lambda)\,m^{(t)} + \lambda\,F(m^{(t)})
$$

Undamped fixed-point residual:

$$
r_t = \max_{\text{messages},\,x} \left|F(m^{(t)})(x) - m^{(t)}(x)\right|
$$

Belief:

$$
b_v(x_v) \propto \prod_{f\in N(v)} m_{f\to v}(x_v)
$$

The recorded beliefs and residual are evaluated at the same message state,
including the final returned state. The residual is never the damped step size.

Work is the cumulative count of scalar multiplications in message proposals and
belief computations. Runtime is wall-clock time around the BP loop.

## Required experiments

```sh
cargo +1.96.0 install --locked --path .

infer --model asia.uai --evidence prior --method bp --damping 0.5 --tolerance 1e-10 --max-sweeps 1000 --out artifacts/bp-prior
infer --model asia.uai --evidence AD    --method bp --damping 0.5 --tolerance 1e-10 --max-sweeps 1000 --out artifacts/bp-AD
infer --model asia.uai --evidence ADX   --method bp --damping 0.5 --tolerance 1e-10 --max-sweeps 1000 --out artifacts/bp-ADX
```

## Actual convergence results

| Case | Recorded states | Message updates | Final residual | Converged | Accuracy status | Max abs marginal error | Cumulative work | Runtime (latest run) |
|---|---:|---:|---:|---|---|---:|---:|---:|
| prior | 54 | **53** | **7.025593e-11** | **true** | `converged_but_inaccurate` | **3.339900e-3** | 10800 | 0.000808 s |
| AD | 97 | **96** | **8.318732e-11** | **true** | `converged_but_inaccurate` | **1.140696e-2** | 20952 | 0.001394 s |
| ADX | 99 | **98** | **7.893486e-11** | **true** | `converged_but_inaccurate` | **1.061175e-2** | 21978 | 0.001685 s |

All three cases reach the undamped residual threshold `1e-10`. This is
convergence of the message iteration, not a claim of exactness.

## Final BP and exact probabilities

Values are \(P(\text{node}=0\text{ yes}\mid\text{evidence})\), rounded to six
decimals. Full precision is in the saved `run.json` files.

| Node | prior BP | prior exact | AD BP | AD exact | ADX BP | ADX exact |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.010000 | 0.010000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| T | 0.010400 | 0.010400 | 0.085964 | 0.087751 | 0.381100 | 0.391712 |
| S | 0.500000 | 0.500000 | 0.622333 | 0.625920 | 0.696179 | 0.702025 |
| L | 0.055000 | 0.055000 | 0.110932 | 0.099525 | 0.445883 | 0.444271 |
| B | 0.450000 | 0.450000 | 0.802532 | 0.811402 | 0.625094 | 0.628822 |
| E | 0.064828 | 0.064828 | 0.191349 | 0.182300 | 0.804689 | 0.813769 |
| X | 0.110290 | 0.110290 | 0.227955 | 0.219539 | 1.000000 | 1.000000 |
| D | 0.439311 | 0.435971 | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

Largest per-node errors:

- prior: D **3.339900e-3**; X 7.860e-11; other nodes below 1e-12.
- AD: L **1.140696e-2**, E 9.049e-3, B 8.870e-3, X 8.416e-3, S 3.587e-3, T 1.787e-3.
- ADX: T **1.061175e-2**, E 9.080e-3, S 5.846e-3, B 3.728e-3, L 1.613e-3.

These nonzero errors are genuine loopy-BP approximation errors and were not
artificially removed or corrected using the exact result.

## Verification

`scripts/verify_bp.py` independently rebuilds the factor graph, recomputes
`F(m)` from the saved final messages, recomputes beliefs, and checks every
history entry against the saved exact marginals. Results:

| Case | Residual abs error | Beliefs max abs error | Exact-error recount diff | Convergence status match | Accuracy status match | All history errors match |
|---|---:|---:|---:|---|---|---|
| prior | **0.0** | **0.0** | **0.0** | true | true | true |
| AD | **0.0** | **0.0** | **0.0** | true | true | true |
| ADX | **0.0** | **0.0** | **0.0** | true | true | true |

The exact reference is computed by independent enumeration for per-sweep error
history and verification only; it is never used in the BP messages.

Nonuniform tree test: a 3-variable binary tree with nonuniform factors
converges in 58 updates with final residual **7.225e-13** and maximum marginal
error **6.439e-14** versus independent enumeration.

Zero-normalization handling is explicitly tested: zero and non-finite
normalization sums return a descriptive error instead of dividing by zero.

## Evidence figure

`evidence/bp.png` contains, for prior, AD and ADX:

- undamped residual versus sweeps on a logarithmic axis;
- maximum absolute marginal error versus sweeps on a logarithmic axis;
- the `1e-10` convergence threshold;
- final BP versus exact \(P(\text{yes})\) for all eight nodes;
- the actual convergence and accuracy statuses.

The figure visibly distinguishes convergence (residual below `1e-10`) from
accuracy (marginal errors around `1e-2` in loopy cases).

## Part 4 files

| Path | Purpose |
|---|---|
| `src/bp.rs` | Loopy sum-product BP engine |
| `src/bp_report.rs` | BP run artifact and console report |
| `tests/part4.rs` | 5 Part 4 tests |
| `scripts/verify_bp.py` | Independent residual/belief/history verification |
| `scripts/plot_bp.py` | `evidence/bp.png` |
| `scripts/run_part4.sh` | Full Part 4 reproduction |
| `artifacts/bp-prior/run.json`, `artifacts/bp-prior/verify.json` | prior BP results and verification |
| `artifacts/bp-AD/run.json`, `artifacts/bp-AD/verify.json` | AD BP results and verification |
| `artifacts/bp-ADX/run.json`, `artifacts/bp-ADX/verify.json` | ADX BP results and verification |
| `evidence/bp.png` | Residual, marginal error and final probability figure |

The BP `run.json` and `verify.json` files are explicitly tracked through
`week9/.gitignore` exceptions; other files under `artifacts/` remain ignored.

## Reproduce Part 4

```sh
cd week9
bash scripts/run_part4.sh
```

Or run the three `infer` commands above, then:

```sh
uv sync
uv run python scripts/verify_bp.py
uv run python scripts/plot_bp.py
cargo +1.96.0 test --release   # 18 tests: 6 Part 2 + 7 Part 3 + 5 Part 4
```

## Limitations

- ASIA is loopy, so BP converges to an approximate fixed point. All three cases
  are converged but inaccurate at the `1e-2` level for some nodes.
- The exact reference is used only for diagnostics; message updates never use it.
- BP does not estimate the evidence mass. The exact evidence mass is reported
  only as a reference.
- The experiments use synchronous updates with damping `0.5`; no schedule or
  damping tuning was performed.
- `--max-sweeps` is an iteration limit, not a convergence guarantee. If the
  residual is still above tolerance, the result is recorded as
  `max_sweeps_reached` rather than claimed as converged.
- Update work is a scalar-multiplication count, not wall-clock work; runtime
  includes only the BP loop.

# Promedus_14: Large-Scale Exact and Approximate Inference

## Data and validation

Source:

```text
https://raw.githubusercontent.com/mroavi/uai-2014-inference-competition/22005844423f5bca62798548df808cc418fc0d7d/uai2014/
```

Files are stored under `promedus/` and validated by
`scripts/validate_promedus_data.py`.

| File | SHA-256 |
|---|---|
| `Promedus_14.uai` | `f213b76a7f145a06f39daa9061408981dbd525e4ce2e5156edb83a7073d71349` |
| `Promedus_14.uai.evid` | `e345a4ebecf02cdd9fdaf42e7456afa5f6ecafa989b6a3c15ef525abe736a403` |
| `Promedus_14.uai.PR` | `d52ca345f79e79f0385f7bd91a3c2e3521eff165b3dcb7b29be1e56ca5f96dfc` |
| `Promedus_14.uai.MAR` | `06e3145bb59fd0a22af235af43bc7c45bee71a764647e152314bdded4f0d256f` |

Validated structure:

- **414** binary variables;
- **414** factors: 141 unary, 8 binary, 265 ternary;
- **2,434** factor values;
- **9** observations: variables 41, 47, 26, 29, 28, 14, 123, 4 and 147, all observed in state 1;
- 414 MAR entries, each binary;
- published PR value **−7.80675**.

The validation artifact is `promedus/validation.json`.

## Implementation

| Path | Role |
|---|---|
| `src/large.rs` | Large-plan execution, per-step rescaling, accumulated log10 scale, memory estimate |
| `src/promedus.rs` | Data loading, exact Greedy/TreeSA benchmark, BP benchmark and artifact writers |
| `src/bin/promedus.rs` | `promedus exact` / `promedus bp` CLI |
| `tests/promedus.rs` | Data, scaled-execution and saved-artifact regression tests |
| `scripts/validate_promedus_data.py` | Checksum, dimension, observation and MAR/PR validation |
| `scripts/verify_promedus.py` | Independent PR/MAR and BP residual/belief verification |
| `scripts/plot_promedus.py` | The three Promedus evidence figures |

Planning and execution:

- actual `omeco 0.2.6` `GreedyMethod`, run as **12 independent starts**; the saved
  plan is the minimum-work plan that passes the memory limit;
- actual `omeco` TreeSA with `ScoreFunction::time_optimized()`, seed metadata
  `42`, 10 trials, 50 iterations per temperature, 300 beta values, greedy
  initialization and tree decomposition;
- omeco's TreeSA internally seeds trial `t` with `42 + t`; the stored seed
  identifies the search configuration, not a directly injected RNG seed;
- tenferro CPU `f64` contractions for every pairwise step;
- every intermediate tensor is divided by its maximum absolute entry, with the
  log10 scale accumulated;
- memory is estimated before execution as
  `largest_entries × 8 bytes × 4 copies`; plans above the `2048 MiB` limit are
  rejected before any contraction;
- no exhaustive enumeration of the 414-variable model is attempted.

## Exact inference results

| Method | log10 Z | Published PR abs error | Scalar work | Query work | Largest tensor | Planning | Execution | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy (best of 12) | **−7.806746304582436** | **3.695418e-6** | 161,563,963 | 302,086,618 | 1,048,576 | 0.6095 s | 0.1252 s | 0.7346 s |
| TreeSA | **−7.806746304582434** | **3.695418e-6** | 10,666,098 | 10,547,912 | 131,072 | 6.4175 s | 0.0543 s | 6.4718 s |

Memory estimates: Greedy **32 MiB**, TreeSA **4 MiB**, both below the
**2048 MiB** limit.

Query marginals, state order `[P(state=0), P(state=1)]`:

| Variable | Greedy exact | TreeSA exact | Published MAR |
|---|---|---|---|
| 59 | `[0.8024117418110254, 0.1975882581889748]` | `[0.8024117418110250, 0.1975882581889750]` | `[0.802412, 0.197588]` |
| 102 | `[0.8502465676808095, 0.14975343231919064]` | `[0.8502465676808094, 0.14975343231919053]` | `[0.850247, 0.149753]` |
| 139 | `[0.3824779816191097, 0.6175220183808905]` | `[0.3824779816191098, 0.6175220183808903]` | `[0.382478, 0.617522]` |

Validation:

- Greedy vs TreeSA log10 absolute error: **1.776e-15** (limit `1e-10`);
- Greedy vs TreeSA maximum marginal absolute error: **3.331e-16** (limit `1e-10`);
- published PR maximum absolute error: **3.695e-6** (limit `1e-4`);
- published MAR maximum absolute error: **4.323e-7** (limit `1e-5`);
- scalar-plan and query-plan log10 estimates agree within **8.882e-16**.

## Belief propagation results

BP uses the existing synchronous sum-product engine with uniform initialization,
damping `0.5`, tolerance `1e-10` and max sweeps `1000`. It computes all 414 node
beliefs; exact inference queries only variables 59, 102 and 139.

| Quantity | Result |
|---|---|
| Converged | **false** |
| Convergence status | `max_sweeps_reached` |
| Message updates | **1000** |
| Recorded states | 1001 |
| Final undamped residual | **2.5594115715676935e-10** |
| Cumulative update work | **17,807,790** |
| Runtime | **3.9305 s** |
| Accuracy status | `not_converged_and_query_inaccurate` |
| Maximum selected-query error | **0.3823529174354593** |

Selected-query comparison:

| Variable | BP \(P(\text{yes})\) | Exact \(P(\text{yes})\) | Abs error |
|---|---:|---:|---:|
| 59 | 0.9999143820197244 | 0.8024117418110254 | **0.1975026402086992** |
| 102 | 0.999749239463536 | 0.8502465676808095 | **0.1495026717827267** |
| 139 | 0.0001250641836503785 | 0.3824779816191097 | **0.3823529174354593** |

These are genuine loopy-BP failures on this benchmark and are preserved, not
corrected using the exact answer.

The Promedus BP trace stores residual/work plus selected-query beliefs at every
sweep, all 414 final marginals, and compact final messages. Full all-node beliefs
for every sweep are computed in memory but are not serialized, to keep the
artifact manageable; this is documented as a trace-format limitation.

## Independent verification

`scripts/verify_promedus.py` independently:

- re-reads the UAI, evidence, PR and MAR files;
- verifies data-validation status;
- recomputes exact log10 and marginal errors;
- verifies the query joint and the scalar/query log10 consistency;
- rebuilds the factor graph and recomputes BP `F(m)`, the residual and all final
  beliefs from the saved compact messages;
- recomputes selected-query errors against exact Greedy.

Results:

| Check | Result |
|---|---|
| Data checksums/structure | **PASS** |
| Greedy vs TreeSA log10 | **1.776e-15** |
| Greedy vs TreeSA marginal | **3.331e-16** |
| Published PR error | **3.695e-6** |
| Published MAR error | **4.323e-7** |
| BP residual absolute recount difference | **0.0** |
| BP final-marginal absolute recount difference | **0.0** |
| BP selected-query error recount difference | **0.0** |
| BP convergence status match | **true** |
| BP accuracy status match | **true** |
| Overall | **PASS** |

Artifacts:

- `artifacts/promedus-verification.json`
- `artifacts/promedus-exact-comparison.json`

## Evidence figures

- `evidence/promedus_orders.png` — Greedy vs TreeSA work, largest tensors,
  per-step cost and cumulative work;
- `evidence/promedus_bp.png` — undamped residual, selected-query error versus
  sweep, final BP vs exact query probabilities, and actual statuses;
- `evidence/promedus_marginals.png` — published all-node MAR with query nodes
  highlighted, selected-query comparison, and exact/BP error magnitudes.

## Promedus files

```text
promedus/Promedus_14.uai
promedus/Promedus_14.uai.evid
promedus/Promedus_14.uai.PR
promedus/Promedus_14.uai.MAR
promedus/validation.json

artifacts/promedus-greedy/run.json
artifacts/promedus-greedy/order-scalar.json
artifacts/promedus-greedy/order-query.json
artifacts/promedus-greedy/complexity-scalar.json
artifacts/promedus-greedy/complexity-query.json
artifacts/promedus-treesa/run.json
artifacts/promedus-treesa/order-scalar.json
artifacts/promedus-treesa/order-query.json
artifacts/promedus-treesa/complexity-scalar.json
artifacts/promedus-treesa/complexity-query.json
artifacts/promedus-bp/run.json
artifacts/promedus-exact-comparison.json
artifacts/promedus-verification.json

evidence/promedus_orders.png
evidence/promedus_bp.png
evidence/promedus_marginals.png
```

## Reproduce Promedus_14

Compilation and computation are deliberately limited to one build job and two
threads:

```sh
cd week9
export CARGO_BUILD_JOBS=1
export RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

cargo +1.96.0 install --locked --path . --jobs 1

promedus exact \
  --model promedus/Promedus_14.uai \
  --evidence promedus/Promedus_14.uai.evid \
  --pr promedus/Promedus_14.uai.PR \
  --mar promedus/Promedus_14.uai.MAR \
  --out artifacts --greedy-runs 12 --tree-seed 42 --memory-limit-mib 2048

promedus bp \
  --model promedus/Promedus_14.uai \
  --evidence promedus/Promedus_14.uai.evid \
  --pr promedus/Promedus_14.uai.PR \
  --mar promedus/Promedus_14.uai.MAR \
  --exact artifacts/promedus-greedy/run.json \
  --out artifacts/promedus-bp \
  --damping 0.5 --tolerance 1e-10 --max-sweeps 1000

uv sync
uv run python scripts/validate_promedus_data.py
uv run python scripts/verify_promedus.py
uv run python scripts/plot_promedus.py
cargo +1.96.0 test --release --jobs 1
```

`scripts/run_promedus.sh` runs the same sequence sequentially.

## Limitations

- Greedy tie-breaking is nondeterministic; 12 actual omeco GreedyMethod starts
  are compared and the best memory-feasible plan is saved. A fresh reproduction
  can therefore select a different Greedy plan and different work.
- **TreeSA seeding audit:** the stored `--tree-seed 42` does **not** control
  omeco 0.2.6's internal TreeSA randomness. omeco hard-codes trial `t` to
  `SmallRng::seed_from_u64(42 + t)` in `treesa.rs`. The saved seed is search
  metadata only; the plan is reproducible because omeco's internal trial seeds
  are fixed, not because the saved seed is injected. Fixing this would require
  patching or vendoring omeco.
- BP does not converge within 1000 sweeps on Promedus_14 and its selected-query
  marginals are substantially wrong. This is reported honestly.
- Exact inference returns only the three requested query marginals; BP returns
  all 414 beliefs. The comparison is therefore asymmetric by design.
- The BP trace stores selected-query beliefs per sweep and all final beliefs,
  not every all-node belief at every sweep.
- Memory estimates use four simultaneous copies and are conservative; the
  largest measured plan is 1,048,576 entries (32 MiB estimated).
- No exhaustive enumeration is used for Promedus_14.

## Reproduce everything



```sh
cd week9
bash scripts/run_all.sh       # Part 2: infer runs, NumPy check, Part 2 figures, tests
bash scripts/run_part3.sh     # Part 3: order/analyze/replay, orders.png, tests
bash scripts/run_part4.sh     # Part 4: BP runs, verification, bp.png, tests
bash scripts/run_promedus.sh  # Promedus_14 exact/BP runs, verification, figures, tests
```

Or follow the individual commands in the **Commands**, **Required experiments**,
**Reproduce Part 4** and **Reproduce Promedus_14** sections. The full Rust test
suite currently has **21 passing tests** (6 Part 2 + 7 Part 3 + 5 Part 4 + 3
Promedus), the NumPy validation prints `result: PASS`, the BP verifier prints
`overall: PASS`, and the Promedus verifier prints `overall: PASS`.
