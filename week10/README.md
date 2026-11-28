# Week 10 — Gaussian SVD, Boundary MPS and Periodic TRG (Rust)

Week 10 contains three parts: Gaussian-matrix SVD (Part 1), the open-square
boundary MPS and its temperature study (Part 2), and the periodic TRG solver and
its critical-temperature study (Part 3).

Generate a 512×512 matrix of independent standard-normal Gaussian entries with a
fixed seed, compute its singular values, and save the matrix together with
truncated-SVD reconstructions at ranks 16, 64, 128, 256, and 512.

All generated numerical data lives under `runs/` and all figures under
`artifacts/`; both are Git-ignored.

## Scope, environment and data sources

| Part | Program | Boundary condition | Main output |
|---|---|---|---|
| 1 | `src/main.rs` (`week10-svd`) | dense 512×512 matrix, no lattice | matrix, singular values, truncated-SVD reconstructions, `artifacts/svd.png` |
| 2 | `thermo --method boundary` | open square edges | logZ/g, MPS evidence, `artifacts/boundary-critical.png` |
| 3 | `thermo --method trg` | periodic square | per-step TRG evidence, `artifacts/trg-critical.png` |

**Environment.** Rust 1.98.1 (`rustc`/`cargo` 1.98.1) and Python 3.14 with
NumPy 2.5.4 and Matplotlib 3.11.2. Verification and plotting use the repository
virtual environment, e.g. `../week6/.venv/bin/python`.

**Data sources.** No external data are used. The Part 1 matrix is generated
from `rand::rngs::StdRng` seeded with 2026; the Ising inputs are generated from
the Boltzmann weights at the stated `K` and bond dimension `chi`. Exact
reference values are computed independently in the verification scripts by
exhaustive spin enumeration (small lattices) or the Onsager formula.

**Execution.** The solvers run sequentially (`Par::Seq`); the sweep scripts run
one solver process at a time. Peak memory is about 13 MB for the L=1024 chi=16
TRG run and about 128 MB for a chi=32 TRG run.

## Random generator

| Item | Value |
|---|---|
| RNG | `rand::rngs::StdRng` — ChaCha block cipher, 12 rounds (`ChaCha12Rng`) |
| Seeding | `SeedableRng::seed_from_u64(2026)` (`rand_core` PCG32 seed expansion) |
| Distribution | `rand_distr::StandardNormal` (one independent draw per entry) |
| Fill order | row-major: entry `(i, j)` receives RNG draw `k = i * 512 + j` |

The seed, RNG, distribution, and fill order together pin the exact matrix. The
same information is recorded in `runs/svd/manifest.json`.

Note: `StdRng`'s algorithm is documented as non-portable across `rand` releases;
the committed `Cargo.lock` pins `rand = 0.9.5` so reproduction stays exact.

## Dependencies

Resolved versions are pinned in `Cargo.lock`.

| Crate | Version | Purpose |
|---|---|---|
| `t4a-faer` | 0.33.0 | linear algebra (`Mat`, full SVD `Mat::svd`) |
| `rand` | 0.9.5 | seeded `StdRng` |
| `rand_distr` | 0.5.1 | `StandardNormal` distribution |

`t4a-faer` is used with its default feature set; `Mat::svd` is run with
`Par::Seq` (sequential, deterministic execution).

Python verification and plotting use `numpy` 2.5.4 and `matplotlib` 3.11.2 from
the repository virtual environment (`../week6/.venv`).

## Reproduce

```sh
cd week10
cargo run --release
```

This writes the following files under `runs/svd/`:

| File | Contents |
|---|---|
| `matrix.npy` | the 512×512 Gaussian matrix (f64) |
| `singular_values.npy` | 512 singular values, nonnegative, descending |
| `recon_rank16.npy` | rank-16 truncated-SVD reconstruction |
| `recon_rank64.npy` | rank-64 truncated-SVD reconstruction |
| `recon_rank128.npy` | rank-128 truncated-SVD reconstruction |
| `recon_rank256.npy` | rank-256 truncated-SVD reconstruction |
| `recon_rank512.npy` | rank-512 reconstruction (equals the matrix) |
| `manifest.json` | seed / RNG / distribution / fill order / file list |

SVD convention: `A = U S V^H` (real case: `A = U S Vᵀ`); rank-k reconstruction
is `A_k = U[:, :k] · diag(s[:k]) · V[:, :k]ᵀ`.

`.npy` files use format v1.0, `'<f8'` little-endian, C order
(`fortran_order = False`), and load directly with `numpy.load`.

## Verify

All required files are present, load as f64 arrays of the expected shapes, and
match an independent NumPy SVD of the saved matrix:

```sh
cd week10
python - <<'PY'
import numpy as np
A = np.load("runs/svd/matrix.npy")
s = np.load("runs/svd/singular_values.npy")
assert A.shape == (512, 512) and s.shape == (512,)
assert (s >= 0).all() and (np.diff(s) <= 0).all()
u, s_np, vt = np.linalg.svd(A, full_matrices=True)
assert np.max(np.abs(s - s_np)) < 1e-11
for k in (16, 64, 128, 256, 512):
    Ak = np.load(f"runs/svd/recon_rank{k}.npy")
    assert Ak.shape == (512, 512)
    assert np.allclose(Ak, (u[:, :k] * s_np[:k]) @ vt[:k, :], atol=1e-11)
assert np.allclose(np.load("runs/svd/recon_rank512.npy"), A, atol=1e-12)
print("ok")
PY
```

Verified on the machine that produced the data: matrix mean ≈ -0.0037, std ≈
0.9998; largest singular value ≈ 45.72, smallest ≈ 1.62e-3; rank-512
reconstruction matches the matrix to relative Frobenius error ≈ 8.8e-15, and
every reconstruction matches NumPy's truncated SVD to within ~1e-13.

## Independent verification & figure

`verify.py` re-derives everything from the saved files only — it never
regenerates the random matrix. It

1. recomputes the relative Frobenius error of each saved reconstruction,
2. computes the discarded-spectrum prediction for every integer rank 1..512,
3. checks the two agree within 1e-8 at the five saved ranks,
4. checks the full-rank reconstruction error is below 1e-8, and
5. finds the minimum rank meeting the 10% error threshold and its two-factor
   storage ratio.

```sh
cd week10
../week6/.venv/bin/python verify.py   # any Python with numpy + matplotlib works
```

Outputs (both Git-ignored):

| File | Contents |
|---|---|
| `runs/svd/verification.json` | measured/predicted errors, checks, minimum rank, storage ratio |
| `runs/svd/discarded_spectrum_error.csv` | predicted relative error for ranks 1..512 |
| `artifacts/svd.png` | (a) singular spectrum; (b) error vs retained rank with prediction, measured points, rank-256 storage break-even, 10% threshold, and minimum qualifying rank |

### Results

| Retained rank k | Measured rel. Frobenius error | Predicted (discarded spectrum) |
|---|---|---|
| 16 | 0.941708 | 0.941708 |
| 64 | 0.788669 | 0.788669 |
| 128 | 0.612647 | 0.612647 |
| 256 | 0.323842 | 0.323842 |
| 512 | 8.85e-15 | 0 |

- Max |measured − predicted| = 8.8e-15 < 1e-8 at all five saved ranks.
- Full-rank (512) measured error = 8.85e-15 < 1e-8.
- Minimum rank with relative error ≤ 10%: **k = 394** (predicted error ≈ 0.0996).
- Two-factor storage at k = 394: `2·512·394 / 512² ≈ 1.539` of the original.

**Conclusion:** at 10% relative error, truncated SVD does **not** save storage.
The minimum qualifying rank (394) sits above the rank-256 break-even point, so
storing the two factors `U` and `V` costs ≈1.54× the original matrix storage.
Storage savings only occur below rank 256, where the error is > 32.4%.

## Part 2 — Boundary-MPS Ising solver (`thermo`)

`src/bin/thermo.rs` implements the solver specified by `thermo.design.toml`.
It computes the zero-field partition function of the open square Ising model

```
H = -Σ_edges s_i s_j,   s_i = ±1,   J = k_B = 1,   K = 1/T,
```

using the boundary-MPS row absorption with

```
W = [[√cosh K, √sinh K], [√cosh K, -√sinh K]]
A[r,u,l,d] = Σ_s W[s,r] W[s,u] W[s,l] W[s,d]
b = [1/√cosh K, 0]   on every missing bond.
```

It follows Algorithms 3–4 of the Week 10 sheet: initialise the boundary MPS
with `b`, absorb each row, run an exact right-to-left SVD sweep, run a
left-to-right SVD sweep truncated to `--chi`, normalise only the last core and
accumulate the logarithmic scales, close the bottom boundary with `b`, then
report `logZ` and `g = logZ / L²`.

### Build and run

Part 1 is preserved: `cargo run --release` still runs the SVD program
(`default-run = "week10-svd"`). The solver is a separate binary:

```sh
cd week10
cargo build --release --bin thermo
cargo run --release --bin thermo -- \
    --method boundary --l 64 --k 0.45 --chi 16 --out runs/boundary64
```

All five arguments are required (no unstated defaults): `--method boundary`,
`--l ≥ 2`, `--k ≥ 0`, `--chi ≥ 1`, `--out <dir>`.

### Evidence written to `--out`

| File | Contents |
|---|---|
| `evidence.json` | model/geometry/settings, `logZ`, `g`, solver time, per-row normalisation log scales, boundary vector `b`, final bond dimensions, per-bond truncation diagnostics (rank before/after, discarded weight, largest discarded singular value), and the reduced contraction matrices |
| `mps.json` | final MPS tensors `(Dl, 2, Dr)` at full f64 precision |

An independent contraction of `mps.json` with `b`, plus the saved log scales,
reproduces `logZ` exactly (checked below).

### Verification

```sh
cd week10
../week6/.venv/bin/python verify_thermo.py   # any Python with numpy
```

The script runs the binary and checks it against independent exact enumeration
of all 2^16 spin configurations of the open 4×4 lattice at `chi = 8`:

| K | g (thermo) | g (exact) | absolute error |
|---|---|---|---|
| 0.00 | 0.693147180559945 | 0.693147180559945 | 0 |
| 0.44 | 0.854222024013768 | 0.854222024013768 | 0 |
| 0.70 | 1.131723040312631 | 1.131723040312631 | 2.2e-16 |

All are far below the required 1e-8. The same script re-contracts the saved
`mps.json` independently (error 0), and checks the specific heat at `K = 0.44`
from a finite difference in `K` with step `h = 0.0025`:

```
C = K²/L² · d²logZ/dK² = K²/L² · Var(H) = (1/L²) ∂E/∂T
```

| Quantity | Finite difference | Exact from variance | absolute error |
|---|---|---|---|
| specific heat C | 0.439393072578 | 0.439396912160 | 3.8e-6 |
| variance per site (diagnostic) | 2.269592317035 | 2.269612149586 | 2.0e-5 |

Both are below the required 1e-3. The report is written to
`runs/thermo/verification.json` (Git-ignored).

The large-scale temperature sweep and TRG are intentionally **not** implemented
in this part.

### Required L=64 case (installed binary)

Install the binaries (both `thermo` and Part 1's `week10-svd`) with:

```sh
cd week10
cargo install --path .
```

Then run the exact case from the learning sheet:

```sh
thermo --method boundary --l 64 --k 0.45 --chi 16 --out runs/boundary64
```

The solver runs sequentially (`Par::Seq`), so it does not spawn worker threads;
the run used about 8 MB peak RSS and finished in a few seconds.

| Quantity | Value |
|---|---|
| `logZ` | 3837.481617319013 |
| `g = logZ / L²` | 0.936885160478 |
| solver time | ≈ 2.3 s |
| maximum retained bond dimension | 16 (`chi`); max before truncation 32 |
| maximum discarded weight | 3.66e-11 |
| final MPS tensors | 64 |
| peak memory | ≈ 8 MB |

Evidence is written to `runs/boundary64/` (`evidence.json`, `mps.json`).

#### Verify the saved evidence

```sh
cd week10
../week6/.venv/bin/python verify_boundary64.py
```

The script reads only the saved evidence and:

- confirms `evidence.json` / `mps.json` and every required record (settings,
  `logZ`, `g`, solver time, 64 final MPS tensors, 64 per-row normalization
  scales, truncation diagnostics) are present and finite;
- independently reconstructs
  `logZ = Σ per-row log scales + ln(∏_j Σ_v M_j[a,v,b] b[v])` from the saved
  final tensors and normalization scales, obtaining `g = 0.936885160478` with
  absolute error **0** (< 1e-8);
- checks physical reasonableness: `ln2 ≤ g ≤ ln2 + 2K(L−1)/L`, and compares
  with the exact Onsager infinite-lattice value `g∞ = 0.943383773099`
  (`|g − g∞| = 6.5e-3 < 0.05`, consistent with the open L=64 surface).

The report is written to `runs/boundary64/verification.json` (Git-ignored).

### Temperature sweep, peak refinement, and Tc extrapolation

`sweep_boundary.py` performs the Part 2 temperature study with the verified
solver. It runs strictly sequentially (the solver uses `Par::Seq`) and is
resumable.

**Environment:** Rust 1.98.1 (`cargo build --release --bin thermo`), Python
3.14 with NumPy 2.5.4. Peak memory of the largest run (`L=64`, `chi=32`) was
about 12 MB.

**Settings:**

| Stage | L | chi | K range | c_V step h |
|---|---|---|---|---|
| coarse sweep | 16, 32, 64 | 16 | 0.40 … 0.50, step 0.0025 (41 points) | 0.0025 |
| refinement | 16, 32, 64 | 16 and 32 | 9 points, step 0.00125, centred on the coarse peak | 0.00125 |
| wider-step check | 16, 32, 64 | 32 | every other refined sample (step 0.0025) | 0.0025 |

Specific heat per spin: `c_V(K; h) = K² [g(K+h) − 2g(K) + g(K−h)] / h²`, with
`g = logZ/L²`. Peaks are located with a three-point parabola in `K` and
converted with `T_peak = 1/K_peak`.

**Reproduce:**

```sh
cd week10
cargo build --release --bin thermo      # or: cargo install --path .
../week6/.venv/bin/python sweep_boundary.py
```

Every case is cached under `runs/sweep/cases/<tag>/` (`evidence.json`,
`mps.json`). Before reuse, a cached case is re-validated: model/settings must
match and `g` must be reproducible from the saved final tensors, boundary
vector and normalization scales to < 1e-8. Progress is saved to
`runs/sweep/results.json` after every case; an interrupted run resumes without
repeating validated cases (a second invocation reported 177 cache reuses and 0
reruns).

#### Coarse peaks

| L | K_peak | T_peak | c_V,max |
|---|---|---|---|
| 16 | 0.477500 | 2.094240838 | 1.115338844 |
| 32 | 0.460000 | 2.173913043 | 1.386318237 |
| 64 | 0.450000 | 2.222222222 | 1.681416494 |

#### Refined peaks

| L | chi=16, h=0.00125 | chi=32, h=0.00125 | chi=32, h=0.0025 |
|---|---|---|---|
| 16 | 2.093104912 | 2.093104913 | 2.093074661 |
| 32 | 2.179676209 | 2.179676246 | 2.179655128 |
| 64 | 2.224219480 | 2.224220423 | 2.224194294 |

All parabola curvatures are negative (genuine maxima). Peak changes:

| L | relative change chi=16 → 32 | relative change h=0.00125 → 0.0025 |
|---|---|---|
| 16 | 0.0000 % | 0.0014 % |
| 32 | 0.0000 % | 0.0010 % |
| 64 | 0.0000 % | 0.0012 % |

Both are far inside the 1 % target.

#### Tc extrapolation (refined chi=32)

| Source | Fit range | Tc | a | relative error vs Onsager |
|---|---|---|---|---|
| h=0.00125 | L=16,32,64 | 2.267506 | −2.793295 | 0.074 % |
| h=0.00125 | L=32,64 | 2.268765 | −2.850827 | 0.019 % |
| h=0.0025 | L=16,32,64 | 2.267485 | −2.793413 | 0.075 % |
| h=0.0025 | L=32,64 | 2.268733 | −2.850507 | 0.020 % |

Onsager `Tc = 2/log(1+√2) = 2.269185314213`. Every fit is within 0.08 % of the
exact value, well inside the 1 % target, and the `h` choice changes `Tc` by
< 0.002 %.

#### Checks and saved evidence

- The finite-size `c_V` peaks move monotonically toward `Tc` as `L` grows
  (T_peak ≈ 1.66 for exact L=4, 1.93 for exact L=8, then 2.093, 2.180, 2.224).
  Exact L=4 enumeration and the exact L=8 `chi=16` run confirm this is a real
  finite-size shift, not a solver artifact.
- The previous small-lattice verifications are preserved
  (`runs/thermo/verification.json`, `runs/boundary64/verification.json`) and
  copied together to `runs/sweep/small_lattice_verification.json`.
- Tables: `runs/sweep/coarse/L*.csv`, `runs/sweep/refined/L*_chi*.csv`
  (K, T, g, logZ, solver time, c_V); summaries in `coarse_peaks.json`,
  `refined_peaks.json`, `chi_h_comparison.json`, `extrapolation.json`,
  `summary.json`, `env.json`, `results.json`.
- Full per-run evidence for every case (including all L=64 peak-fit runs) is in
  `runs/sweep/cases/`.
- Figure: `artifacts/boundary-critical.png` — (a) c_V versus T for L=16,32,64,
  with coarse points and refined chi=32 points; (b) T_peak versus 1/L with both
  extrapolation fits and the exact Onsager Tc.
- Generated data and the figure are Git-ignored.

## Part 3 — Periodic TRG (`thermo --method trg`)

`thermo` now also implements the periodic tensor-renormalization-group
contraction of Algorithm 5 for a periodic `L x L` square with power-of-two `L`.
It uses periodic boundary conditions, counts one bond per site in each positive
direction (so the distinct parallel bonds at `L=2` are kept separate), and
follows the two diagonal SVD splits / regroup from the reference
`BackwardsLinalg.jl/examples/trg.jl`.

Algorithm per run:

1. build the site tensor `A[r,u,l,d] = sum_s W[s,r]W[s,u]W[s,l]W[s,d]`;
2. for `n = 2 log2(L)` steps: normalize by `max|A|`, accumulate
   `N log(c)` where `N` is the current tensor count, split `A` along
   `(l,u)|(r,d)` and `(d,l)|(u,r)` sharing `sqrt(s)`, regroup with
   `A'[r,u,l,d] = sum S1[w,a,r] S2[a,b,u] S3[l,b,g] S4[d,g,w]`, and halve the
   tensor count;
3. close the final tensor with the periodic contraction
   `z = sum_{i,j} A[i,j,i,j]` (two independent sums);
4. report `logZ = accumulated_log_scale + log(z)` and `g = logZ/L^2`.

```sh
cd week10
cargo build --release --bin thermo      # or: cargo install --path .
thermo --method trg --l 2 --k 0.44 --chi 16 --out runs/trg/l2-k0.44-chi16
thermo --method trg --l 4 --k 0.44 --chi 8  --out runs/trg/l4-k0.44-chi8
```

### TRG evidence

| File | Contents |
|---|---|
| `evidence.json` | model/settings, `logZ`, `g`, solver time, steps, final dimension, per-step scale and log contribution, closure |
| `step_scales.csv` | step, sites before, bond dimension before, retained rank, scale, log contribution |
| `steps/step_XX/s1.bin` … `s4.bin` | split factors, little-endian f64, orders `S1(l,u,q)`, `S2(d,l,q)`, `S3(q,r,d)`, `S4(q,u,r)` |
| `steps/step_XX/singular_values_{1,2}.csv` | retained singular values at full precision |
| `steps/step_XX/metadata.txt` | shapes, axis orders, scale, log contribution |
| `final_tensor.bin` | final tensor, little-endian f64, order `(r,u,l,d)` |

### TRG verification

```sh
cd week10
../week6/.venv/bin/python verify_trg.py   # any Python with numpy
```

The script compares against exact periodic spin enumeration and re-derives
`logZ` from the saved scales and split factors only.

| Check | Result | Required |
|---|---|---|
| `L=2`, `chi=16`, `K=0.44` | `g = 1.094341622631323`, exact `1.094341622631323`, error `4.4e-16` | < 1e-8 |
| `L=4`, `chi=8`, `K=0.44` | `g = 0.968939769377495`, exact `0.969045408669885`, error `1.06e-4` | < 2e-3 |
| `L=2`, `h=0.0025` specific heat | `c_V = 0.404281937494261`, exact `0.404278232807900`, error `3.7e-6` | < 1e-3 |
| Rebuild `logZ` from saved scales + split factors | error `0` / `1.8e-15`; final-tensor difference `~1e-16` | < 1e-8 |

### Required L=1024 case

Reinstalled and run with:

```sh
cd week10
cargo install --path . --force
thermo --method trg --l 1024 --k 0.44 --chi 16 --out runs/trg1024
```

| Quantity | Value |
|---|---|
| `logZ` | 973837.657783215749077 |
| `g = logZ/L²` | 0.928723962577072 |
| solver time | 1.186640 s |
| TRG steps | 20 |
| maximum retained bond dimension | 16 |
| final tensor dimension | 16 |
| periodic closure `z` | 1.978318730791388 |
| peak RSS | ≈ 13 MB |

The run is sequential (`Par::Seq` SVD, no worker threads), so it is safe on WSL.

```sh
cd week10
../week6/.venv/bin/python verify_trg1024.py
```

The verifier checks all 20 step directories, the binary split-factor and
singular-value files, `log_contribution = N log(scale)` and the cumulative
scale, and rebuilds the final tensor from the saved factors and scales.
Reconstructed `logZ` and `g` agree with the reported values to **0** absolute
error, and the rebuilt final tensor differs from `final_tensor.bin` by
`2.8e-16`. All checks pass.

All TRG jobs run sequentially (`Par::Seq` SVD, no worker threads), and the
regrouping uses the matrix-product contraction `X Y` for efficiency. Part 1 and
the Boundary-MPS path are unchanged.

### TRG specific-heat peak study

`sweep_trg.py` runs the periodic TRG peak study sequentially and resumably.

| Stage | L | chi | K range | c_V step h |
|---|---|---|---|---|
| coarse sweep | 64, 256, 1024 | 16 | 0.40 … 0.50, step 0.0025 | 0.0025 |
| refinement | 64, 256, 1024 | 16 and 32 | 9 points, step 0.00125, centred on the coarse peak | 0.00125 |
| wider-step check | 64, 256, 1024 | 32 | every other refined sample | 0.0025 |

```sh
cd week10
cargo install --path . --force
../week6/.venv/bin/python sweep_trg.py
```

Every run is cached under `runs/trg_study/cases/<tag>/`. Before reuse the cache
is validated (model/settings, `2 log2(L)` steps, cumulative scale, closure,
logZ, per-step split-factor sizes). A second invocation reported **177 cache
reuses and 0 reruns**.

**Coarse peaks**

| L | K_peak | T_peak | c_V,max |
|---|---|---|---|
| 64 | 0.437500 | 2.285714286 | 2.251705862 |
| 256 | 0.440000 | 2.272727273 | 2.824851558 |
| 1024 | 0.440000 | 2.272727273 | 2.948088041 |

**Refined peaks**

| L | chi=16, h=0.00125 | chi=32, h=0.00125 | chi=32, h=0.0025 |
|---|---|---|---|
| 64 | 2.283843868 | 2.281601855 | 2.281598316 |
| 256 | 2.272536962 | 2.272260190 | 2.271899889 |
| 1024 | 2.270812696 | 2.270012404 | 2.270708648 |

**Peak stability**

| L | chi=16 → chi=32 | h=0.00125 → h=0.0025 |
|---|---|---|
| 64 | 0.098 % | 0.0002 % |
| 256 | 0.012 % | 0.016 % |
| 1024 | 0.035 % | 0.031 % |

All are far inside the 1 % target.

**Tc extrapolation** (`T_peak = Tc + a/L`, refined chi=32)

| Source | Fit range | Tc | relative error vs Onsager |
|---|---|---|---|
| h=0.00125 | L=64,256,1024 | 2.269205 | 0.0009 % |
| h=0.00125 | L=256,1024 | 2.269263 | 0.0034 % |
| h=0.0025 | L=64,256,1024 | 2.269489 | 0.0134 % |
| h=0.0025 | L=256,1024 | 2.270312 | 0.0496 % |

Onsager `Tc = 2.269185314213`; every estimate is within 0.05 %.

**Full evidence reconstruction.** `verify_trg_study.py` rebuilds the final
tensor of all nine L=1024 chi=32 peak-fit runs from the saved initial tensor,
normalization scales and `S1..S4` factors, then recomputes the closure, `logZ`
and `g`:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    ../week6/.venv/bin/python verify_trg_study.py
```

Max errors over the nine runs: `|logZ| = 2.3e-10`, `|g| = 2.2e-16`, final-tensor
difference `4.4e-16`. All pass. The earlier small-lattice checks
(`verify_trg.py`, `verify_trg1024.py`) are preserved and copied to
`runs/trg_study/small_lattice_verification.json`.

Saved evidence: `runs/trg_study/coarse/L*.csv|json`,
`runs/trg_study/refined/L*_chi*.csv|json`, `coarse_peaks.json`,
`refined_peaks.json`, `chi_h_comparison.json`, `extrapolation.json`,
`summary.json`, `env.json`, `results.json`, `full_reconstruction.json`, and the
full per-run evidence under `runs/trg_study/cases/` (~926 MB). Figure:
`artifacts/trg-critical.png` — (a) `c_V` versus `T` for L=64,256,1024 with
coarse and refined points; (b) `T_peak` versus `1/L` with both fits and the
Onsager value. Generated data and the figure are Git-ignored. Everything ran
sequentially (`Par::Seq`), with peak RSS ≤ ~128 MB per chi=32 run.

