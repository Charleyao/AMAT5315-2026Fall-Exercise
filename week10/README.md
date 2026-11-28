# Week 10 — Gaussian matrix SVD (Rust)

Generate a 512×512 matrix of independent standard-normal Gaussian entries with a
fixed seed, compute its singular values, and save the matrix together with
truncated-SVD reconstructions at ranks 16, 64, 128, 256, and 512.

All generated numerical data lives in `runs/svd/` (Git-ignored).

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
