#!/usr/bin/env python3
"""Independent verification of the week10 SVD artifacts.

Reads the saved matrix, singular values, and five truncated-SVD
reconstructions from runs/svd/ (it does NOT regenerate the random matrix),
recomputes relative Frobenius errors, and checks them against the
discarded-spectrum prediction.

Outputs (all git-ignored):
  runs/svd/verification.json             numerical verification summary
  runs/svd/discarded_spectrum_error.csv  predicted error curve, ranks 1..512
  artifacts/svd.png                      two-panel figure
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "runs" / "svd"
ARTIFACTS_DIR = HERE / "artifacts"

N = 512
SAVED_RANKS = (16, 64, 128, 256, 512)
ERROR_THRESHOLD = 0.10
# Two-factor storage (U: N x k, V: N x k) equals the original N x N matrix
# storage when 2 * N * k == N * N, i.e. k == N / 2 == 256.
BREAK_EVEN_RANK = N // 2


def relative_frobenius_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main() -> int:
    matrix = np.load(DATA_DIR / "matrix.npy")
    singular = np.load(DATA_DIR / "singular_values.npy")
    if matrix.shape != (N, N):
        raise SystemExit(f"matrix.npy has shape {matrix.shape}, expected {(N, N)}")
    if singular.shape != (N,):
        raise SystemExit(f"singular_values.npy has shape {singular.shape}, expected {(N,)}")
    if not np.all(singular >= 0.0) or not np.all(np.diff(singular) <= 0.0):
        raise SystemExit("singular values must be nonnegative and nonincreasing")

    total = float(np.sum(singular**2))

    # Discarded-spectrum prediction for retained rank k = 0..N:
    #   err(k) = sqrt(sum_{i>k} sigma_i^2) / sqrt(sum_i sigma_i^2)
    # tail[m] = sum of the m smallest squared singular values (m = 0..N).
    tail = np.concatenate(([0.0], np.cumsum(singular[::-1] ** 2)))
    discarded = np.sqrt(tail[N - np.arange(N + 1)] / total)

    measured = {}
    for k in SAVED_RANKS:
        recon = np.load(DATA_DIR / f"recon_rank{k}.npy")
        if recon.shape != (N, N):
            raise SystemExit(f"recon_rank{k}.npy has shape {recon.shape}, expected {(N, N)}")
        measured[k] = relative_frobenius_error(recon, matrix)

    diffs = {k: abs(measured[k] - float(discarded[k])) for k in SAVED_RANKS}
    agreement_ok = all(d < 1e-8 for d in diffs.values())
    full_rank_ok = measured[N] < 1e-8

    qualifying = np.flatnonzero(discarded[1:] <= ERROR_THRESHOLD) + 1  # ranks 1..512
    if qualifying.size == 0:
        raise SystemExit("no rank achieves the 10% error threshold")
    k_min = int(qualifying[0])
    storage_ratio = (2 * N * k_min) / (N * N)  # == 2 * k / N

    results = {
        "n": N,
        "saved_ranks": list(SAVED_RANKS),
        "measured_relative_frobenius_errors": {str(k): measured[k] for k in SAVED_RANKS},
        "predicted_discarded_spectrum_errors": {
            str(k): float(discarded[k]) for k in SAVED_RANKS
        },
        "absolute_differences": {str(k): diffs[k] for k in SAVED_RANKS},
        "agreement_within_1e-8": agreement_ok,
        "full_rank_error_below_1e-8": full_rank_ok,
        "error_threshold": ERROR_THRESHOLD,
        "min_qualifying_rank": k_min,
        "predicted_error_at_min_rank": float(discarded[k_min]),
        "two_factor_storage_ratio_at_min_rank": storage_ratio,
        "storage_break_even_rank": BREAK_EVEN_RANK,
        "compression_saves_storage_at_10_percent_error": bool(storage_ratio < 1.0),
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_DIR / "verification.json", "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")

    with open(DATA_DIR / "discarded_spectrum_error.csv", "w") as fh:
        fh.write("rank,relative_error\n")
        for k in range(1, N + 1):
            fh.write(f"{k},{discarded[k]:.17g}\n")

    # ---- figure -------------------------------------------------------------
    fig, (ax_spectrum, ax_error) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    ax_spectrum.semilogy(np.arange(1, N + 1), singular, lw=1.0, color="tab:blue")
    ax_spectrum.set_xlabel("Index i")
    ax_spectrum.set_ylabel(r"Singular value $\sigma_i$")
    ax_spectrum.set_title("(a) Singular spectrum")
    ax_spectrum.grid(True, which="both", ls=":", alpha=0.4)

    # Predicted error is positive for k = 1..N-1 and exactly 0 at k = N, so the
    # line is drawn over k = 1..N-1; the measured full-rank point is shown as a
    # marker instead.
    ks = np.arange(1, N)
    ax_error.semilogy(
        ks,
        discarded[ks],
        lw=1.4,
        color="tab:blue",
        label="discarded-spectrum prediction",
    )
    ax_error.semilogy(
        SAVED_RANKS,
        [measured[k] for k in SAVED_RANKS],
        "o",
        color="tab:red",
        ms=6,
        label="measured (saved reconstructions)",
    )
    ax_error.axvline(
        BREAK_EVEN_RANK,
        color="tab:green",
        ls="--",
        lw=1.2,
        label=f"storage break-even (rank {BREAK_EVEN_RANK})",
    )
    ax_error.axhline(
        ERROR_THRESHOLD,
        color="tab:orange",
        ls="--",
        lw=1.2,
        label="10% error threshold",
    )
    ax_error.axvline(
        k_min,
        color="tab:purple",
        ls=":",
        lw=1.6,
        label=f"min rank for 10% error (k = {k_min})",
    )
    ax_error.set_xlabel("Retained rank k")
    ax_error.set_ylabel(r"Relative Frobenius error $\|A - A_k\|_F / \|A\|_F$")
    ax_error.set_title("(b) Reconstruction error vs retained rank")
    ax_error.set_ylim(1e-15, 2.0)
    ax_error.grid(True, which="both", ls=":", alpha=0.4)
    ax_error.legend(fontsize="small", loc="best")

    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "svd.png", dpi=150)
    plt.close(fig)

    # ---- stdout report ------------------------------------------------------
    print("measured relative Frobenius errors (from saved reconstructions):")
    for k in SAVED_RANKS:
        print(
            f"  rank {k:>3}: measured = {measured[k]:.6e}"
            f"   predicted = {discarded[k]:.6e}   diff = {diffs[k]:.3e}"
        )
    print(
        f"max |measured - predicted| = {max(diffs.values()):.3e}"
        f"  (agreement < 1e-8: {agreement_ok})"
    )
    print(f"full-rank (512) measured error = {measured[N]:.6e}  (< 1e-8: {full_rank_ok})")
    print(
        f"min rank with relative error <= 10%: k = {k_min}"
        f"  (predicted error = {discarded[k_min]:.6e})"
    )
    print(
        f"two-factor storage ratio at k = {k_min}: {storage_ratio:.6f}"
        f"  (break-even rank {BREAK_EVEN_RANK})"
    )
    print(f"storage-saving compression at 10% error: {bool(storage_ratio < 1.0)}")
    print(
        "wrote:",
        DATA_DIR / "verification.json",
        ",",
        DATA_DIR / "discarded_spectrum_error.csv",
        ",",
        ARTIFACTS_DIR / "svd.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
