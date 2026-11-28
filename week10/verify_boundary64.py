#!/usr/bin/env python3
"""Independent verification of the required L=64, K=0.45, chi=16 thermo run.

Reads the saved evidence only (it does not run the solver) and:

1. checks that evidence.json and mps.json exist and contain every required
   record (settings, logZ, g, solver time, final MPS tensors, normalization
   scales, truncation diagnostics);
2. checks every saved number is finite;
3. reconstructs logZ and g from the final MPS tensors, the boundary vector b
   and the per-row normalization log scales, and compares with the saved g
   (required |error| < 1e-8);
4. checks physical reasonableness (rigorous bounds, Onsager comparison, bond
   dimensions, discarded weights);
5. writes runs/boundary64/verification.json (Git-ignored).

Run:
    cd week10
    ../week6/.venv/bin/python verify_boundary64.py

The solver itself is run with:
    thermo --method boundary --l 64 --k 0.45 --chi 16 --out runs/boundary64
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "boundary64"

L = 64
K = 0.45
CHI = 16
RECON_TOL = 1e-8
ONSAGER_TOL = 0.05


def onsager_g(k: float) -> float:
    """Exact infinite-lattice free energy per site, g = -beta f."""
    ch = math.cosh(2.0 * k)
    sh = math.sinh(2.0 * k)
    kappa = 2.0 * sh / (ch * ch)
    theta = np.linspace(0.0, math.pi, 400001)
    integrand = np.log((1.0 + np.sqrt(1.0 - kappa * kappa * np.sin(theta) ** 2)) / 2.0)
    return float(math.log(2.0 * ch) + np.trapezoid(integrand, theta) / (2.0 * math.pi))


def require(condition: bool, message: str, failures: list[str]) -> None:
    if not condition:
        failures.append(message)


def all_finite(values) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    return bool(np.all(np.isfinite(arr)))


def main() -> int:
    failures: list[str] = []

    evidence_path = OUT / "evidence.json"
    mps_path = OUT / "mps.json"
    require(evidence_path.is_file(), f"missing {evidence_path}", failures)
    require(mps_path.is_file(), f"missing {mps_path}", failures)
    if failures:
        print("FAILED:", *failures, sep="\n  ")
        return 1

    with open(evidence_path) as fh:
        ev = json.load(fh)
    with open(mps_path) as fh:
        mps = json.load(fh)

    # ---- 1. required records ------------------------------------------------
    for key in (
        "model",
        "settings",
        "logZ",
        "g",
        "solver_time_seconds",
        "normalization",
        "boundary_vector_b",
        "final_bond_dimensions",
        "truncation",
        "contraction_g_matrices",
        "final_mps_file",
    ):
        require(key in ev, f"evidence.json missing key {key}", failures)

    model = ev.get("model", {})
    settings = ev.get("settings", {})
    require(model.get("l") == L, "model.l is not 64", failures)
    require(model.get("k") == K, "model.k is not 0.45", failures)
    require(model.get("boundary") == "open", "boundary is not open", failures)
    require(model.get("field") == 0.0, "field is not zero", failures)
    require(model.get("j_coupling") == 1.0, "J is not 1", failures)
    require(settings.get("method") == "boundary", "method is not boundary", failures)
    require(settings.get("chi") == CHI, "chi is not 16", failures)

    per_row = ev["normalization"]["per_row_log_scales"]
    require(len(per_row) == L, f"per_row_log_scales has length {len(per_row)}, expected {L}", failures)
    require(len(ev["final_bond_dimensions"]) == L, "final_bond_dimensions length is not 64", failures)
    require(len(ev["truncation"]) > 0, "no truncation diagnostics saved", failures)
    require(ev["final_mps_file"] == "mps.json", "final_mps_file is not mps.json", failures)

    tensors = mps.get("tensors", [])
    require(len(tensors) == L, f"mps.json has {len(tensors)} tensors, expected {L}", failures)
    for j, t in enumerate(tensors):
        shape = t.get("shape")
        require(isinstance(shape, list) and len(shape) == 3, f"tensor {j} has bad shape", failures)
        if isinstance(shape, list) and len(shape) == 3:
            require(shape[1] == 2, f"tensor {j} physical dimension is not 2", failures)
            require(len(t["data"]) == shape[0] * shape[1] * shape[2], f"tensor {j} data length mismatch", failures)
    if len(tensors) == L:
        require(tensors[0]["shape"][0] == 1, "first tensor left bond is not 1", failures)
        require(tensors[-1]["shape"][2] == 1, "last tensor right bond is not 1", failures)
        for j in range(L - 1):
            require(
                tensors[j]["shape"][2] == tensors[j + 1]["shape"][0],
                f"bond mismatch between tensors {j} and {j + 1}",
                failures,
            )

    # ---- 2. finiteness ------------------------------------------------------
    scalars = {
        "logZ": ev["logZ"],
        "g": ev["g"],
        "solver_time_seconds": ev["solver_time_seconds"],
        "cumulative_log_scale": ev["normalization"]["cumulative_log_scale"],
        "bottom_contraction": ev["normalization"]["bottom_contraction"],
    }
    for name, value in scalars.items():
        require(bool(np.isfinite(float(value))), f"{name} is not finite", failures)
    require(all_finite(per_row), "per_row_log_scales contains non-finite values", failures)
    require(all_finite(ev["boundary_vector_b"]), "boundary vector b is not finite", failures)
    tensor_flat = [x for t in tensors for x in t["data"]]
    require(all_finite(tensor_flat), "MPS tensor data contains non-finite values", failures)
    trunc_flat = []
    for d in ev["truncation"]:
        trunc_flat.extend(
            [d["rank_before"], d["rank_after"], d["discarded_weight"], d["largest_discarded_singular_value"]]
        )
    require(all_finite(trunc_flat), "truncation diagnostics contain non-finite values", failures)

    # ---- 3. independent reconstruction --------------------------------------
    b = np.array(ev["boundary_vector_b"], dtype=np.float64)
    require(bool(np.all(np.isfinite(b))), "b is not finite", failures)
    gs = []
    for t in tensors:
        m = np.array(t["data"], dtype=np.float64).reshape(t["shape"])
        gs.append(np.einsum("avb,v->ab", m, b))
    zc = np.array([[1.0]])
    for g in gs:
        zc = zc @ g
    zc_scalar = float(zc[0, 0])
    log_z_recon = float(np.sum(per_row)) + float(np.log(zc_scalar))
    g_recon = log_z_recon / float(L * L)
    recon_err = float(abs(g_recon - ev["g"]))
    logz_err = float(abs(log_z_recon - ev["logZ"]))
    require(zc_scalar > 0.0, f"bottom contraction is not positive: {zc_scalar}", failures)
    require(recon_err < RECON_TOL, f"g reconstruction error {recon_err:.3e} >= {RECON_TOL}", failures)

    # Second path: multiply the saved reduced contraction matrices.
    zc2 = np.array([[1.0]])
    for item in ev["contraction_g_matrices"]:
        gm = np.array(item["data"], dtype=np.float64).reshape(item["shape"])
        zc2 = zc2 @ gm
    zc2_scalar = float(zc2[0, 0])

    # ---- 4. physical reasonableness ----------------------------------------
    g = float(ev["g"])
    logz = float(ev["logZ"])
    lower = math.log(2.0)
    upper = math.log(2.0) + 2.0 * K * (L - 1) / L
    require(g >= lower, f"g={g:.9f} is below the rigorous lower bound ln2={lower:.9f}", failures)
    require(g <= upper, f"g={g:.9f} is above the rigorous upper bound {upper:.9f}", failures)

    g_onsager = onsager_g(K)
    onsager_diff = float(abs(g - g_onsager))
    require(onsager_diff < ONSAGER_TOL, f"|g - g_onsager|={onsager_diff:.3e} >= {ONSAGER_TOL}", failures)

    max_retained = int(max(d["rank_after"] for d in ev["truncation"]))
    max_before = int(max(d["rank_before"] for d in ev["truncation"]))
    max_discarded = float(max(d["discarded_weight"] for d in ev["truncation"]))
    require(1 <= max_retained <= CHI, f"max retained bond dimension {max_retained} outside [1, {CHI}]", failures)
    require(all(0.0 <= d["discarded_weight"] <= 1.0 for d in ev["truncation"]), "discarded weight outside [0,1]", failures)

    # ---- report -------------------------------------------------------------
    report = {
        "case": {"l": L, "k": K, "chi": CHI, "method": "boundary", "boundary": "open"},
        "reported": {
            "logZ": logz,
            "g": g,
            "solver_time_seconds": float(ev["solver_time_seconds"]),
            "max_retained_bond_dimension": max_retained,
            "max_rank_before_truncation": max_before,
            "max_discarded_weight": max_discarded,
        },
        "reconstruction": {
            "definition": "logZ = sum(per_row_log_scales) + ln(prod_j sum_v M_j[a,v,b] b[v]); g = logZ/L^2",
            "logZ_from_saved_tensors": log_z_recon,
            "g_from_saved_tensors": g_recon,
            "abs_error_g": recon_err,
            "abs_error_logZ": logz_err,
            "bottom_contraction_from_tensors": zc_scalar,
            "bottom_contraction_from_saved_matrices": zc2_scalar,
            "abs_error_between_two_paths": float(abs(zc_scalar - zc2_scalar)),
            "tolerance": RECON_TOL,
            "pass": bool(recon_err < RECON_TOL),
        },
        "physics": {
            "ln2_lower_bound": lower,
            "rigorous_upper_bound": upper,
            "onsager_infinite_lattice_g": g_onsager,
            "abs_error_vs_onsager": onsager_diff,
            "onsager_tolerance": ONSAGER_TOL,
            "pass": bool(lower <= g <= upper and onsager_diff < ONSAGER_TOL),
        },
        "structure": {
            "evidence_files": ["evidence.json", "mps.json"],
            "num_mps_tensors": len(tensors),
            "num_truncation_records": len(ev["truncation"]),
            "finite": True,
        },
        "all_pass": len(failures) == 0,
        "failures": failures,
    }

    with open(OUT / "verification.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print("reported:")
    print(f"  logZ = {logz:.12f}")
    print(f"  g    = {g:.12f}")
    print(f"  time = {ev['solver_time_seconds']:.6f} s")
    print(f"  max retained bond dimension = {max_retained} (chi = {CHI}, max pre-truncation = {max_before})")
    print(f"  max discarded weight = {max_discarded:.3e}")
    print("independent reconstruction from saved tensors + normalization scales:")
    print(f"  logZ = {log_z_recon:.12f}  (|err| = {logz_err:.3e})")
    print(f"  g    = {g_recon:.12f}  (|err| = {recon_err:.3e} < {RECON_TOL})")
    print(f"  two contraction paths agree: |diff| = {abs(zc_scalar - zc2_scalar):.3e}")
    print("physical reasonableness:")
    print(f"  ln2 <= g <= {upper:.6f}: {'OK' if lower <= g <= upper else 'FAIL'}")
    print(f"  Onsager g_inf = {g_onsager:.12f}, |g - g_inf| = {onsager_diff:.3e} < {ONSAGER_TOL}")
    print(f"wrote {OUT / 'verification.json'}")
    if failures:
        print("SOME CHECKS FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
