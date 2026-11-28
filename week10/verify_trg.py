#!/usr/bin/env python3
"""Independent verification of the `thermo --method trg` periodic TRG solver.

Checks the Week 10 requirements against exact periodic spin enumeration:

  * L=2, chi=16, K=0.44 : |g - g_exact| < 1e-8
  * L=4, chi=8,  K=0.44 : |g - g_exact| < 2e-3
  * L=2, h=0.0025       : |c_V(TRG) - K^2 Var(H)/4| < 1e-3

It also re-derives logZ from the saved evidence only: the per-step scales and
the saved S1..S4 split factors are used to rebuild the final tensor, whose
periodic closure plus the accumulated scale must reproduce the reported logZ.

The periodic bond count is one bond per site in each positive direction, so at
L=2 the parallel bonds are counted separately.

Run:
    cd week10
    cargo build --release --bin thermo
    ../week6/.venv/bin/python verify_trg.py
"""

from __future__ import annotations

import json
import math
import subprocess
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIN = HERE / "target" / "release" / "thermo"
RUNS = HERE / "runs" / "trg"

K = 0.44
H = 0.0025
G_TOL_L2 = 1e-8
G_TOL_L4 = 2e-3
C_TOL = 1e-3
RECON_TOL = 1e-8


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


def exact_periodic_stats(l: int, k: float) -> tuple[float, float]:
    """Exact logZ and Var(H) on the periodic LxL lattice (2L^2 bonds)."""
    n = l * l
    edges = []
    for y in range(l):
        for x in range(l):
            i = y * l + x
            edges.append((i, y * l + ((x + 1) % l)))
            edges.append((i, ((y + 1) % l) * l + x))
    e = np.array(edges, dtype=np.int64)
    idx = np.arange(1 << n, dtype=np.int64)
    bits = (idx[:, None] >> np.arange(n, dtype=np.int64)) & 1
    spins = 1 - 2 * bits
    e_sum = (spins[:, e[:, 0]] * spins[:, e[:, 1]]).sum(axis=1).astype(np.float64)
    logw = k * e_sum
    shift = logw.max()
    w = np.exp(logw - shift)
    log_z = float(shift + np.log(w.sum()))
    p = w / w.sum()
    mean = float(np.sum(p * e_sum))
    var = float(np.sum(p * e_sum * e_sum) - mean * mean)
    return log_z, var


def run(l: int, k: float, chi: int, tag: str) -> Path:
    out = RUNS / tag
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(BIN),
            "--method",
            "trg",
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
    return out


def load_bin(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f8")


def read_step_scales(path: Path) -> list[dict]:
    rows = []
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        for line in fh:
            if not line.strip():
                continue
            values = line.strip().split(",")
            rows.append({key: float(val) for key, val in zip(header, values)})
    return rows


def reconstruct_logz(out: Path, k: float) -> tuple[float, float, np.ndarray]:
    """Rebuild the final tensor from saved split factors and scales."""
    with open(out / "evidence.json") as fh:
        ev = json.load(fh)
    scales = read_step_scales(out / "step_scales.csv")
    a = site_tensor(k)
    for record in scales:
        step = int(record["step"])
        scale = record["scale"]
        a = a / scale
        d = a.shape[0]
        q = int(record["rank_after"])
        step_dir = out / "steps" / f"step_{step:02d}"
        s1 = load_bin(step_dir / "s1.bin").reshape(d, d, q)
        s2 = load_bin(step_dir / "s2.bin").reshape(d, d, q)
        s3 = load_bin(step_dir / "s3.bin").reshape(q, d, d)
        s4 = load_bin(step_dir / "s4.bin").reshape(q, d, d)
        a = np.einsum("war,abu,lbg,dgw->ruld", s1, s2, s3, s4, optimize=True)
    final = load_bin(out / "final_tensor.bin").reshape(
        ev["final_tensor_shape"]
    )
    max_tensor_diff = float(np.max(np.abs(a - final)))
    z = float(np.einsum("ijij->", final))
    ell = float(sum(r["log_scale_contribution"] for r in scales))
    log_z = ell + math.log(z)
    return log_z, max_tensor_diff, final


def main() -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    report: dict = {"binary": str(BIN), "checks": {}, "evidence": {}}

    if not BIN.exists():
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "thermo"], cwd=HERE, check=True
        )

    # ---- required g checks ------------------------------------------------
    g_checks = []
    for l, chi, tol, name in (("2", 16, G_TOL_L2, "l2_chi16"), ("4", 8, G_TOL_L4, "l4_chi8")):
        li = int(l)
        out = run(li, K, chi, f"l{li}-k{K:g}-chi{chi}")
        with open(out / "evidence.json") as fh:
            ev = json.load(fh)
        log_z_exact, _ = exact_periodic_stats(li, K)
        g_exact = log_z_exact / (li * li)
        err = abs(ev["g"] - g_exact)
        ok = bool(err < tol)
        if not ok:
            failures.append(f"{name}: |g error|={err:.3e} >= {tol}")
        g_checks.append(
            {
                "case": name,
                "l": li,
                "chi": chi,
                "g_trg": ev["g"],
                "g_exact": g_exact,
                "abs_error": err,
                "tolerance": tol,
                "pass": ok,
            }
        )

    report["checks"]["g_vs_exact_enumeration"] = g_checks

    # ---- specific heat at L=2 --------------------------------------------
    ev_m = json.loads((run(2, K - H, 16, "l2-k0.4375-chi16") / "evidence.json").read_text())
    ev_0 = json.loads((run(2, K, 16, "l2-k0.44-chi16") / "evidence.json").read_text())
    ev_p = json.loads((run(2, K + H, 16, "l2-k0.4425-chi16") / "evidence.json").read_text())
    c_v_trg = K * K * (ev_p["g"] - 2.0 * ev_0["g"] + ev_m["g"]) / (H * H)
    _, var_h = exact_periodic_stats(2, K)
    c_v_exact = K * K * var_h / 4.0
    c_err = abs(c_v_trg - c_v_exact)
    c_ok = bool(c_err < C_TOL)
    if not c_ok:
        failures.append(f"specific heat: |error|={c_err:.3e} >= {C_TOL}")
    report["checks"]["specific_heat_l2"] = {
        "k": K,
        "h": H,
        "g_minus": ev_m["g"],
        "g_0": ev_0["g"],
        "g_plus": ev_p["g"],
        "c_v_trg": c_v_trg,
        "c_v_exact": c_v_exact,
        "abs_error": c_err,
        "tolerance": C_TOL,
        "pass": c_ok,
    }

    # ---- evidence reconstruction -----------------------------------------
    for l, chi in ((2, 16), (4, 8)):
        out = RUNS / f"l{l}-k{K:g}-chi{chi}"
        with open(out / "evidence.json") as fh:
            ev = json.load(fh)
        log_z_recon, tensor_diff, final = reconstruct_logz(out, K)
        recon_err = abs(log_z_recon - ev["logZ"])
        ok = bool(recon_err < RECON_TOL and tensor_diff < 1e-10)
        if not ok:
            failures.append(
                f"evidence recon L={l} chi={chi}: logZ err={recon_err:.3e}, tensor diff={tensor_diff:.3e}"
            )
        # singular values must be finite, non-negative and non-increasing
        sing_ok = True
        for step in range(1, int(ev["steps"]) + 1):
            for which in (1, 2):
                vals = np.loadtxt(
                    out / "steps" / f"step_{step:02d}" / f"singular_values_{which}.csv",
                    delimiter=",",
                    skiprows=1,
                    usecols=1,
                )
                vals = np.atleast_1d(vals)
                if not np.all(np.isfinite(vals)) or np.any(vals < 0) or np.any(np.diff(vals) > 1e-12):
                    sing_ok = False
        if not sing_ok:
            failures.append(f"invalid singular values in L={l} chi={chi} evidence")
        report["evidence"][f"l{l}_chi{chi}"] = {
            "logZ_reported": ev["logZ"],
            "logZ_rebuilt": log_z_recon,
            "abs_error_logZ": recon_err,
            "max_abs_final_tensor_difference": tensor_diff,
            "closure_z": float(np.einsum("ijij->", final)),
            "final_bond_dimension": int(ev["final_bond_dimension"]),
            "steps": int(ev["steps"]),
            "singular_values_valid": sing_ok,
            "pass": ok,
        }

    report["all_pass"] = len(failures) == 0
    report["failures"] = failures
    with open(RUNS / "verification.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")

    print("g vs exact periodic enumeration (K=0.44):")
    for row in g_checks:
        print(
            f"  L={row['l']} chi={row['chi']}: g_trg={row['g_trg']:.15f} "
            f"g_exact={row['g_exact']:.15f} |err|={row['abs_error']:.3e} "
            f"(tol {row['tolerance']:.0e}) {'OK' if row['pass'] else 'FAIL'}"
        )
    sh = report["checks"]["specific_heat_l2"]
    print(
        f"specific heat L=2, h={H}: c_V_trg={sh['c_v_trg']:.15f} "
        f"c_V_exact={sh['c_v_exact']:.15f} |err|={sh['abs_error']:.3e} "
        f"{'OK' if sh['pass'] else 'FAIL'}"
    )
    print("evidence reconstruction from saved scales + split factors:")
    for name, row in report["evidence"].items():
        print(
            f"  {name}: |logZ err|={row['abs_error_logZ']:.3e}, "
            f"final-tensor diff={row['max_abs_final_tensor_difference']:.3e}, "
            f"sing. values {'OK' if row['singular_values_valid'] else 'BAD'}"
        )
    print(f"wrote {RUNS / 'verification.json'}")
    if failures:
        print("SOME CHECKS FAILED:")
        for f in failures:
            print("  -", f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
