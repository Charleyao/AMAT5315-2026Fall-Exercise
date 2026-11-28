#!/usr/bin/env python3
"""Full evidence reconstruction for the L=1024 chi=32 TRG peak-fit runs.

The coarse/refinement study caches every run under
`runs/trg_study/cases/`.  This script takes the nine L=1024 chi=32 refined runs
that support the L=1024 peak fit and, using only their saved evidence

  * checks every step's split-factor sizes and singular-value tables;
  * rebuilds the final tensor from the initial site tensor, the saved
    normalization scales and the saved S1..S4 factors;
  * recomputes the periodic closure z = sum_{i,j} A[i,j,i,j];
  * recomputes logZ = sum(log_scale_contributions) + log(z) and g = logZ/L^2.

Run:
    cd week10
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        ../week6/.venv/bin/python verify_trg_study.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE / "runs" / "trg_study"
CASES = STUDY / "cases"

L = 1024
CHI = 32
K_CENTER = 0.44
REFINE_STEP = 0.00125
REFINE_HALF = 4
TOL = 1e-8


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


def read_step_scales(path: Path) -> list[dict]:
    rows = []
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        for line in fh:
            if line.strip():
                rows.append(dict(zip(header, line.strip().split(","))))
    return rows


def load_bin(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f8")


def regroup(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray, s4: np.ndarray) -> np.ndarray:
    d = s1.shape[0]
    q = s1.shape[2]
    # X[(r,u),(w,b)] = sum_a S1[w,a,r] S2[a,b,u]
    x = np.einsum("war,abu->ruwb", s1, s2, optimize=True).reshape(q * q, d * d)
    # Y[(w,b),(l,down)] = sum_g S3[l,b,g] S4[down,g,w]
    y = np.einsum("lbg,dgw->wbld", s3, s4, optimize=True).reshape(d * d, q * q)
    p = x @ y
    return p.reshape(q, q, q, q)


def check_case(k: float) -> dict:
    tag = f"L{L}_K{k:.6f}_chi{CHI}".replace(".", "p")
    out = CASES / tag
    with open(out / "evidence.json") as fh:
        ev = json.load(fh)
    scales = read_step_scales(out / "step_scales.csv")
    final = load_bin(out / "final_tensor.bin")
    d_final = int(ev["final_bond_dimension"])
    final = final.reshape(d_final, d_final, d_final, d_final)

    a = site_tensor(k)
    for row in scales:
        step = int(row["step"])
        old = int(row["bond_dim_before"])
        rank = int(row["rank_after"])
        scale = float(row["scale"])
        step_dir = out / "steps" / f"step_{step:02d}"
        for name, count in (
            ("s1.bin", old * old * rank),
            ("s2.bin", old * old * rank),
            ("s3.bin", rank * old * old),
            ("s4.bin", rank * old * old),
        ):
            path = step_dir / name
            if not path.is_file() or path.stat().st_size // 8 != count:
                raise AssertionError(f"{tag} step {step}: bad {name}")
        vals1 = np.atleast_1d(
            np.loadtxt(step_dir / "singular_values_1.csv", delimiter=",", skiprows=1, usecols=1)
        )
        vals2 = np.atleast_1d(
            np.loadtxt(step_dir / "singular_values_2.csv", delimiter=",", skiprows=1, usecols=1)
        )
        for vals in (vals1, vals2):
            if vals.size != rank or np.any(vals < 0) or np.any(np.diff(vals) > 1e-12):
                raise AssertionError(f"{tag} step {step}: bad singular values")
        a = a / scale
        s1 = load_bin(step_dir / "s1.bin").reshape(old, old, rank)
        s2 = load_bin(step_dir / "s2.bin").reshape(old, old, rank)
        s3 = load_bin(step_dir / "s3.bin").reshape(rank, old, old)
        s4 = load_bin(step_dir / "s4.bin").reshape(rank, old, old)
        a = regroup(s1, s2, s3, s4)

    tensor_diff = float(np.max(np.abs(a - final)))
    z = float(np.einsum("ijij->", final))
    ell = float(sum(float(r["log_scale_contribution"]) for r in scales))
    log_z = ell + math.log(z)
    g = log_z / float(L * L)
    return {
        "k": k,
        "tag": tag,
        "steps": len(scales),
        "final_dimension": d_final,
        "closure_z": z,
        "logZ_reported": float(ev["logZ"]),
        "logZ_rebuilt": log_z,
        "abs_error_logZ": abs(log_z - float(ev["logZ"])),
        "g_reported": float(ev["g"]),
        "g_rebuilt": g,
        "abs_error_g": abs(g - float(ev["g"])),
        "max_abs_final_tensor_difference": tensor_diff,
    }


def main() -> int:
    k_values = [
        round(K_CENTER + j * REFINE_STEP, 6)
        for j in range(-REFINE_HALF, REFINE_HALF + 1)
    ]
    rows = []
    failures = []
    for k in k_values:
        row = check_case(k)
        rows.append(row)
        if row["abs_error_logZ"] > TOL or row["abs_error_g"] > TOL:
            failures.append(f"K={k}: logZ err {row['abs_error_logZ']:.3e}, g err {row['abs_error_g']:.3e}")
        if row["max_abs_final_tensor_difference"] > 1e-10:
            failures.append(f"K={k}: final tensor diff {row['max_abs_final_tensor_difference']:.3e}")

    report = {
        "case": {"l": L, "chi": CHI, "k_center": K_CENTER, "refine_step": REFINE_STEP},
        "num_runs": len(rows),
        "max_abs_error_logZ": max(r["abs_error_logZ"] for r in rows),
        "max_abs_error_g": max(r["abs_error_g"] for r in rows),
        "max_abs_final_tensor_difference": max(r["max_abs_final_tensor_difference"] for r in rows),
        "runs": rows,
        "all_pass": len(failures) == 0,
        "failures": failures,
    }
    with open(STUDY / "full_reconstruction.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    for row in rows:
        print(
            f"K={row['k']:.6f}: logZ err={row['abs_error_logZ']:.2e}, "
            f"g err={row['abs_error_g']:.2e}, tensor diff={row['max_abs_final_tensor_difference']:.2e}"
        )
    print(
        f"max over {len(rows)} L={L} chi={CHI} runs: "
        f"logZ err={report['max_abs_error_logZ']:.3e}, "
        f"g err={report['max_abs_error_g']:.3e}, "
        f"tensor diff={report['max_abs_final_tensor_difference']:.3e}"
    )
    print(f"wrote {STUDY / 'full_reconstruction.json'}")
    if failures:
        print("SOME CHECKS FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
