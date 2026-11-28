#!/usr/bin/env python3
"""Independent verification of the `thermo` boundary-MPS solver.

The Rust binary is run for an open 4x4 lattice at chi=8, and every result is
checked against an independent exact sum over all 2^(L*L) spin configurations.
The final MPS tensors saved in `mps.json` are also re-contracted here, so the
saved evidence is checked without trusting the Rust contraction.

Checks
------
1. g = logZ/L^2 against exact enumeration at K = 0, 0.44, 0.7 (|err| < 1e-8).
2. Full-rank logZ reconstructed from mps.json + b (|err| < 1e-8).
3. Specific heat at K = 0.44 from a finite difference with h = 0.0025,
   compared with the exact energy variance (|err| < 1e-3).

The numerical report is written to runs/thermo/verification.json (Git-ignored).
"""

from __future__ import annotations

import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIN = HERE / "target" / "release" / "thermo"
RUNS = HERE / "runs" / "thermo"

L = 4
CHI = 8
H = 0.0025
K_SPECIFIC_HEAT = 0.44
G_TOL = 1e-8
RECON_TOL = 1e-8
C_TOL = 1e-3


def build_binary() -> None:
    if BIN.exists():
        return
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "thermo"],
        cwd=HERE,
        check=True,
    )


def run_thermo(l: int, k: float, chi: int, tag: str) -> dict:
    out = RUNS / tag
    subprocess.run(
        [
            str(BIN),
            "--method",
            "boundary",
            "--l",
            str(l),
            "--k",
            format(k, ".17g"),
            "--chi",
            str(chi),
            "--out",
            str(out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with open(out / "evidence.json") as fh:
        evidence = json.load(fh)
    with open(out / "mps.json") as fh:
        mps = json.load(fh)
    return {"evidence": evidence, "mps": mps, "dir": out}


def exact_stats(l: int, k: float) -> tuple[float, float, float]:
    """Exact logZ, <sum_edges s_i s_j>, and Var(H) by full enumeration."""
    n = l * l
    edges = []
    for y in range(l):
        for x in range(l):
            i = y * l + x
            if x + 1 < l:
                edges.append((i, i + 1))
            if y + 1 < l:
                edges.append((i, i + l))
    e = np.array(edges, dtype=np.int64)

    idx = np.arange(1 << n, dtype=np.int64)
    bits = (idx[:, None] >> np.arange(n, dtype=np.int64)) & 1
    spins = 1 - 2 * bits  # bit 0 -> +1, bit 1 -> -1
    e_sum = (spins[:, e[:, 0]] * spins[:, e[:, 1]]).sum(axis=1).astype(np.float64)

    logw = k * e_sum
    shift = logw.max()
    w = np.exp(logw - shift)
    log_z = float(shift + np.log(w.sum()))
    p = w / w.sum()
    mean = float(np.sum(p * e_sum))
    var = float(np.sum(p * e_sum * e_sum) - mean * mean)
    return log_z, mean, var


def logz_from_saved_mps(mps: dict, b: np.ndarray) -> float:
    """Re-contract the saved final MPS with the bottom boundary b."""
    gs = []
    for tensor in mps["tensors"]:
        m = np.array(tensor["data"], dtype=np.float64).reshape(tensor["shape"])
        # M has shape (dl, 2, dr); contract the physical leg with b.
        gs.append(np.einsum("avb,v->ab", m, b))
    zc = np.array([[1.0]])
    for g in gs:
        zc = zc @ g
    return float(zc[0, 0])


def main() -> int:
    build_binary()
    RUNS.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "tool": "thermo",
        "method": "boundary",
        "l": L,
        "chi": CHI,
        "checks": {},
    }
    failures: list[str] = []

    # ---- 1 & 2: g and independent contraction at K = 0, 0.44, 0.7 ----------
    g_checks = []
    recon_checks = []
    for k in (0.0, 0.44, 0.7):
        tag = f"l{L}-k{k:g}-chi{CHI}"
        run = run_thermo(L, k, CHI, tag)
        ev = run["evidence"]
        log_z_exact, _, _ = exact_stats(L, k)
        g_exact = log_z_exact / (L * L)
        g_err = abs(ev["g"] - g_exact)
        ok = bool(g_err < G_TOL)
        g_checks.append(
            {
                "k": k,
                "chi": CHI,
                "g_thermo": ev["g"],
                "g_exact": g_exact,
                "abs_error": g_err,
                "pass": ok,
            }
        )
        if not ok:
            failures.append(f"g at K={k}: |err|={g_err:.3e} >= {G_TOL}")

        b = np.array(ev["boundary_vector_b"], dtype=np.float64)
        zc = logz_from_saved_mps(run["mps"], b)
        log_z_recon = float(np.sum(ev["normalization"]["per_row_log_scales"])) + float(np.log(zc))
        recon_err = float(abs(log_z_recon - ev["logZ"]))
        ok_recon = bool(recon_err < RECON_TOL)
        recon_checks.append(
            {
                "k": k,
                "logZ_evidence": ev["logZ"],
                "logZ_from_mps_plus_b": log_z_recon,
                "abs_error": recon_err,
                "pass": ok_recon,
            }
        )
        if not ok_recon:
            failures.append(
                f"re-contraction at K={k}: |err|={recon_err:.3e} >= {RECON_TOL}"
            )

    report["checks"]["g_vs_exact_enumeration"] = g_checks
    report["checks"]["independent_contraction"] = recon_checks

    # ---- 3: specific heat at K = 0.44 -------------------------------------
    km = K_SPECIFIC_HEAT - H
    kp = K_SPECIFIC_HEAT + H
    ev_m = run_thermo(L, km, CHI, f"l{L}-k{km:g}-chi{CHI}")["evidence"]
    ev_0 = run_thermo(L, K_SPECIFIC_HEAT, CHI, f"l{L}-k{K_SPECIFIC_HEAT:g}-chi{CHI}")[
        "evidence"
    ]
    ev_p = run_thermo(L, kp, CHI, f"l{L}-k{kp:g}-chi{CHI}")["evidence"]

    # Second derivative of logZ with respect to K.
    d2 = (ev_p["logZ"] - 2.0 * ev_0["logZ"] + ev_m["logZ"]) / (H * H)

    _, _, var_h = exact_stats(L, K_SPECIFIC_HEAT)

    # Physical heat capacity per site: C = dE/dT / L^2 = K^2 Var(H) / L^2.
    c_fd = (K_SPECIFIC_HEAT**2) * d2 / (L * L)
    c_exact = (K_SPECIFIC_HEAT**2) * var_h / (L * L)
    c_err = abs(c_fd - c_exact)
    c_ok = bool(c_err < C_TOL)
    if not c_ok:
        failures.append(f"specific heat: |err|={c_err:.3e} >= {C_TOL}")

    # Diagnostic: the second derivative is the energy variance itself.
    var_fd = d2 / (L * L)
    var_exact = var_h / (L * L)
    var_err = float(abs(var_fd - var_exact))

    report["checks"]["specific_heat"] = {
        "k": K_SPECIFIC_HEAT,
        "h": H,
        "logZ_minus": ev_m["logZ"],
        "logZ_0": ev_0["logZ"],
        "logZ_plus": ev_p["logZ"],
        "d2_logZ_dK2": d2,
        "specific_heat": {
            "definition": "C = K^2/L^2 * d^2 logZ/dK^2 = K^2/L^2 * Var(H) = dE/dT / L^2",
            "finite_difference": c_fd,
            "exact_from_energy_variance": c_exact,
            "abs_error": c_err,
            "pass": c_ok,
        },
        "energy_variance_per_site_check": {
            "definition": "(1/L^2) d^2 logZ/dK^2 = Var(H)/L^2",
            "finite_difference": var_fd,
            "exact": var_exact,
            "abs_error": var_err,
            "pass": bool(var_err < C_TOL),
        },
    }

    report["all_pass"] = len(failures) == 0
    report["failures"] = failures

    path = RUNS / "verification.json"
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    # ---- stdout summary ---------------------------------------------------
    print("g vs exact enumeration (open L=4, chi=8):")
    for row in g_checks:
        print(
            f"  K={row['k']:>4}: g_thermo={row['g_thermo']:.15f} "
            f"g_exact={row['g_exact']:.15f} |err|={row['abs_error']:.3e} "
            f"{'OK' if row['pass'] else 'FAIL'}"
        )
    print("independent re-contraction from mps.json + b:")
    for row in recon_checks:
        print(
            f"  K={row['k']:>4}: |logZ_evid - logZ_recon|={row['abs_error']:.3e} "
            f"{'OK' if row['pass'] else 'FAIL'}"
        )
    print("specific heat at K=0.44, h=0.0025:")
    sh = report["checks"]["specific_heat"]["specific_heat"]
    print(
        f"  C_fd={sh['finite_difference']:.12f} C_exact={sh['exact_from_energy_variance']:.12f} "
        f"|err|={sh['abs_error']:.3e} {'OK' if sh['pass'] else 'FAIL'}"
    )
    vv = report["checks"]["specific_heat"]["energy_variance_per_site_check"]
    print(
        f"  (variance/site: fd={vv['finite_difference']:.12f} exact={vv['exact']:.12f} "
        f"|err|={vv['abs_error']:.3e} {'OK' if vv['pass'] else 'FAIL'})"
    )
    print(f"wrote {path}")
    print("ALL CHECKS PASSED" if report["all_pass"] else "SOME CHECKS FAILED")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
