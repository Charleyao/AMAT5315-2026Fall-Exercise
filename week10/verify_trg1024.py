#!/usr/bin/env python3
"""Verify the required L=1024, K=0.44, chi=16 periodic TRG run.

Reads the saved evidence only (it does not rerun the solver) and checks:

  * all 20 TRG steps are present;
  * every step's normalization scale is finite and its recorded log
    contribution equals sites_before * log(scale); the cumulative sum matches
    evidence.json;
  * every step's split factors S1..S4 have the documented shapes and sizes;
  * every singular-value table is finite, non-negative and non-increasing;
  * the final tensor has shape 16^4 and is reproduced by applying the saved
    scales and split factors to the initial site tensor;
  * logZ and g are reconstructed independently from the saved evidence:
        z = sum_{i,j} A[i,j,i,j]
        logZ = sum(log_scale_contributions) + log(z)
        g = logZ / L^2

Writes runs/trg1024/verification.json (Git-ignored).

Run:
    cd week10
    thermo --method trg --l 1024 --k 0.44 --chi 16 --out runs/trg1024
    ../week6/.venv/bin/python verify_trg1024.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "trg1024"

L = 1024
K = 0.44
CHI = 16
STEPS = 20
FINAL_DIM = 16
LOGZ_TOL = 1e-8
TENSOR_TOL = 1e-10


def site_tensor(k: float) -> np.ndarray:
    ch, sh = math.cosh(k), math.sinh(k)
    w = np.array([[math.sqrt(ch), math.sqrt(sh)], [math.sqrt(ch), -math.sqrt(sh)]])
    a = np.zeros((2, 2, 2, 2))
    for r in range(2):
        for u in range(2):
            for l in range(2):
                for d in range(2):
                    a[r, u, l, d] = sum(w[s, r] * w[s, u] * w[s, l] * w[s, d] for s in range(2))
    return a


def load_bin(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f8")


def read_step_scales(path: Path) -> list[dict]:
    rows = []
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        for line in fh:
            if not line.strip():
                continue
            rows.append(dict(zip(header, line.strip().split(","))))
    return rows


def main() -> int:
    failures: list[str] = []

    evidence_path = OUT / "evidence.json"
    scales_path = OUT / "step_scales.csv"
    final_path = OUT / "final_tensor.bin"
    for path in (evidence_path, scales_path, final_path):
        if not path.is_file():
            print(f"FAILED: missing {path}")
            return 1

    ev = json.loads(evidence_path.read_text())
    if ev["model"]["l"] != L or abs(ev["model"]["k"] - K) > 1e-12:
        failures.append("evidence model does not match L=1024, K=0.44")
    if ev["settings"]["method"] != "trg" or ev["settings"]["chi"] != CHI:
        failures.append("evidence settings do not match method=trg, chi=16")
    if ev["model"]["boundary"] != "periodic":
        failures.append("boundary is not periodic")
    if int(ev["steps"]) != STEPS:
        failures.append(f"evidence steps={ev['steps']}, expected {STEPS}")
    if int(ev["final_bond_dimension"]) != FINAL_DIM:
        failures.append(f"final bond dimension={ev['final_bond_dimension']}, expected {FINAL_DIM}")

    scales = read_step_scales(scales_path)
    if len(scales) != STEPS:
        failures.append(f"step_scales.csv has {len(scales)} rows, expected {STEPS}")

    n_sites_expected = L * L
    cumulative_from_csv = 0.0
    max_rank = 0
    step_checks = []

    a = site_tensor(K)
    for step_index, row in enumerate(scales, start=1):
        step = int(row["step"])
        sites_before = int(row["sites_before"])
        old_dim = int(row["bond_dim_before"])
        rank = int(row["rank_after"])
        scale = float(row["scale"])
        log_contrib = float(row["log_scale_contribution"])

        if step != step_index:
            failures.append(f"step {step_index}: recorded step is {step}")
        if sites_before != n_sites_expected:
            failures.append(
                f"step {step_index}: sites_before={sites_before}, expected {n_sites_expected}"
            )
        if not (math.isfinite(scale) and scale > 0.0):
            failures.append(f"step {step_index}: invalid scale {scale}")
        expected_log = sites_before * math.log(scale) if scale > 0 else float("nan")
        if abs(log_contrib - expected_log) > 1e-9 * max(1.0, abs(expected_log)):
            failures.append(
                f"step {step_index}: log contribution {log_contrib} != N log(c) {expected_log}"
            )
        cumulative_from_csv += log_contrib
        max_rank = max(max_rank, rank)

        step_dir = OUT / "steps" / f"step_{step:02d}"
        for name in ("s1.bin", "s2.bin", "s3.bin", "s4.bin", "metadata.txt"):
            if not (step_dir / name).is_file():
                failures.append(f"step {step_index}: missing {name}")

        expected_sizes = {
            "s1.bin": old_dim * old_dim * rank,
            "s2.bin": old_dim * old_dim * rank,
            "s3.bin": rank * old_dim * old_dim,
            "s4.bin": rank * old_dim * old_dim,
        }
        for name, count in expected_sizes.items():
            path = step_dir / name
            if path.is_file():
                actual = path.stat().st_size // 8
                if actual != count:
                    failures.append(
                        f"step {step_index}: {name} has {actual} f64, expected {count}"
                    )

        sing_ok = True
        for which in (1, 2):
            csv_path = step_dir / f"singular_values_{which}.csv"
            if not csv_path.is_file():
                failures.append(f"step {step_index}: missing singular_values_{which}.csv")
                sing_ok = False
                continue
            vals = np.atleast_1d(
                np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=1)
            )
            if vals.size != rank:
                failures.append(
                    f"step {step_index}: singular_values_{which} count {vals.size} != rank {rank}"
                )
            if not np.all(np.isfinite(vals)):
                failures.append(f"step {step_index}: non-finite singular values")
            if np.any(vals < 0.0):
                failures.append(f"step {step_index}: negative singular values")
            if np.any(np.diff(vals) > 1e-12):
                failures.append(f"step {step_index}: singular values not descending")

        # Rebuild the next tensor from this step's saved factors.
        step_dir_bins = step_dir
        a = a / scale
        if a.shape[0] != old_dim:
            failures.append(
                f"step {step_index}: reconstructed dimension {a.shape[0]} != recorded {old_dim}"
            )
        s1 = load_bin(step_dir_bins / "s1.bin").reshape(old_dim, old_dim, rank)
        s2 = load_bin(step_dir_bins / "s2.bin").reshape(old_dim, old_dim, rank)
        s3 = load_bin(step_dir_bins / "s3.bin").reshape(rank, old_dim, old_dim)
        s4 = load_bin(step_dir_bins / "s4.bin").reshape(rank, old_dim, old_dim)
        a = np.einsum("war,abu,lbg,dgw->ruld", s1, s2, s3, s4, optimize=True)

        step_checks.append(
            {
                "step": step,
                "sites_before": sites_before,
                "bond_dim_before": old_dim,
                "rank_after": rank,
                "scale": scale,
                "log_scale_contribution": log_contrib,
                "singular_values_valid": bool(sing_ok),
            }
        )
        n_sites_expected //= 2

    # ---- normalization consistency ---------------------------------------
    reported_ell = float(ev["normalization"]["cumulative_log_scale"])
    ell_err = abs(cumulative_from_csv - reported_ell)
    if ell_err > 1e-8 * max(1.0, abs(reported_ell)):
        failures.append(
            f"cumulative log scale mismatch: csv={cumulative_from_csv}, evidence={reported_ell}"
        )

    # ---- final tensor and independent logZ/g -----------------------------
    final = load_bin(final_path)
    expected_final_shape = (FINAL_DIM,) * 4
    if final.size != FINAL_DIM**4:
        failures.append(f"final_tensor.bin has {final.size} f64, expected {FINAL_DIM**4}")
        return 1
    final = final.reshape(expected_final_shape)
    tensor_diff = float(np.max(np.abs(a - final)))
    if tensor_diff > TENSOR_TOL:
        failures.append(f"final tensor reconstruction differs by {tensor_diff:.3e}")

    z = float(np.einsum("ijij->", final))
    if not (math.isfinite(z) and z > 0.0):
        failures.append(f"invalid periodic closure z={z}")
    log_z_recon = cumulative_from_csv + math.log(z)
    g_recon = log_z_recon / float(L * L)
    logz_err = abs(log_z_recon - float(ev["logZ"]))
    g_err = abs(g_recon - float(ev["g"]))
    if logz_err > LOGZ_TOL:
        failures.append(f"logZ reconstruction error {logz_err:.3e}")
    if g_err > LOGZ_TOL:
        failures.append(f"g reconstruction error {g_err:.3e}")

    report = {
        "case": {"l": L, "k": K, "chi": CHI, "method": "trg", "boundary": "periodic"},
        "steps": STEPS,
        "final_bond_dimension": int(final.shape[0]),
        "max_retained_bond_dimension": max_rank,
        "reported": {
            "logZ": float(ev["logZ"]),
            "g": float(ev["g"]),
            "solver_time_seconds": float(ev["solver_time_seconds"]),
        },
        "reconstruction": {
            "closure_z": z,
            "cumulative_log_scale_csv": cumulative_from_csv,
            "cumulative_log_scale_evidence": reported_ell,
            "abs_error_cumulative_log_scale": ell_err,
            "logZ_from_saved_evidence": log_z_recon,
            "g_from_saved_evidence": g_recon,
            "abs_error_logZ": logz_err,
            "abs_error_g": g_err,
            "max_abs_final_tensor_difference": tensor_diff,
        },
        "per_step": step_checks,
        "all_pass": len(failures) == 0,
        "failures": failures,
    }
    with open(OUT / "verification.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print(f"L={L} K={K} chi={CHI}: {STEPS} TRG steps verified")
    print(f"  reported logZ = {float(ev['logZ']):.15f}")
    print(f"  reported g    = {float(ev['g']):.15f}")
    print(f"  solver time   = {float(ev['solver_time_seconds']):.6f} s")
    print(f"  max retained bond dimension = {max_rank}, final dimension = {final.shape[0]}")
    print(f"  closure z     = {z:.15f}")
    print(f"  cumulative log scale: csv vs evidence error = {ell_err:.3e}")
    print(f"  reconstructed logZ = {log_z_recon:.15f}  (error {logz_err:.3e})")
    print(f"  reconstructed g    = {g_recon:.15f}  (error {g_err:.3e})")
    print(f"  max |rebuilt - saved final tensor| = {tensor_diff:.3e}")
    print(f"  wrote {OUT / 'verification.json'}")
    if failures:
        print("SOME CHECKS FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
