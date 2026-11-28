# Week 9 — Part 2: Exact Inference by Tensor Contraction

Status: **Part 2 complete — every required check PASS**. Part 1 and Parts 3–4
were not started.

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
| Precision | `f64` |
| Backend | serial CPU (`CpuEngine::serial()`), **no GPU**, **no autodiff** |
| Python | CPython **3.14.4** |
| NumPy | **2.5.5** |
| Matplotlib | **3.11.2** |
| Package manager | `uv` **0.13.0** |

`Cargo.toml` pins the tenferro crates to `=0.12.0`, sets `rust-version = "1.96"`,
and keeps the einsum crate at its default features (which exclude
`autodiff`, `cuda` and the GPU crates).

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

`artifacts/` is excluded from Git by the repository `.gitignore`; the files are
present locally after the reproduction commands above.

## Source files

| Path | Purpose |
|---|---|
| `src/uai.rs` | Two-phase UAI parser, factor evaluation with last-variable-fastest indexing |
| `src/network.rs` | Factor-to-tensor conversion, evidence factors, tenferro einsum contractions |
| `src/enumeration.rs` | Independent 256-assignment enumeration, comparison, normalization, dependence |
| `src/validation.rs` | Matrix \(AB\), \(\operatorname{tr}(AB)\) and three-spin Ising ring via tenferro |
| `src/report.rs` | `run.json` schema and stdout report |
| `src/case.rs` | prior / AD / ADX evidence definitions |
| `src/main.rs` | CLI (`--model`, `--evidence`, `--out`) |
| `tests/part2.rs` | Parser, axis-order, enumeration-vs-contraction and validation tests |
| `scripts/validate_numpy.py` | Independent NumPy oracle and `< 1e-12` enforcement |
| `scripts/plot_evidence.py` | `posteriors.png` and `joint.png` |
| `scripts/plot_graph.py` | AD tensor-network `graphs.svg` |
| `scripts/run_all.sh` | Full reproduction sequence |

## Reproduce everything

```sh
cd week9
bash scripts/run_all.sh
```

Or follow the individual commands in the **Commands** section. The full Rust
test suite currently has **6 passing tests**, and the NumPy validation prints
`result: PASS`.
