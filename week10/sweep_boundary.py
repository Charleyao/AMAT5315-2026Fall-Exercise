#!/usr/bin/env python3
"""Week 10 Part 2: coarse sweep, peak refinement, and Tc extrapolation.

Runs the verified Rust `thermo` boundary-MPS solver sequentially (never in
parallel) for open L x L square Ising lattices.

Stages
------
1. Coarse sweep: L = 16, 32, 64 at chi = 16, K = 0.40 .. 0.50 step 0.0025.
   c_V(K; h) = K^2 [g(K+h) - 2 g(K) + g(K-h)] / h^2 with h = 0.0025.
2. Refinement: around each coarse peak, 9 K points spaced 0.00125, at
   chi = 16 and chi = 32; c_V with h = 0.00125, three-point parabola; at
   chi = 32 also every-other sample with h = 0.0025.
3. Tc extrapolation from the refined chi = 32 peaks: T_peak = Tc + a/L,
   fitted on L = 16, 32, 64 and on L = 32, 64.
4. Figure `artifacts/boundary-critical.png` and saved tables.

The script is resumable: every run is cached under `runs/sweep/cases/<tag>/`
(`evidence.json`, `mps.json`).  A cached case is reused only after it is
re-validated: its model/settings must match and g must be reproducible from
the saved final tensors, boundary vector and normalization scales to < 1e-8.
Progress is written to `runs/sweep/results.json` after every case.

Nothing here fabricates data: if a run or a check fails, the script reports it
and stops.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SWEEP = HERE / "runs" / "sweep"
CASES = SWEEP / "cases"
ARTIFACTS = HERE / "artifacts"

LS = [16, 32, 64]
CHI_COARSE = 16
K_MIN, K_MAX, K_STEP = 0.40, 0.50, 0.0025
REFINE_STEP = 0.00125
REFINE_HALF = 4  # -> 9 refined points
CHIS_REFINE = [16, 32]
VALIDATION_TOL = 1e-8
ONSAGER_TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


# ---------------------------------------------------------------------------
# binary and cache handling
# ---------------------------------------------------------------------------

def resolve_binary() -> Path:
    local = HERE / "target" / "release" / "thermo"
    if local.exists():
        return local
    found = shutil.which("thermo")
    if found:
        return Path(found)
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "thermo"], cwd=HERE, check=True
    )
    return local


BIN = resolve_binary()


def k_coarse_grid() -> list[float]:
    n = round((K_MAX - K_MIN) / K_STEP)
    return [round(K_MIN + i * K_STEP, 6) for i in range(n + 1)]


def case_tag(l: int, k: float, chi: int) -> str:
    return f"L{l}_K{k:.6f}_chi{chi}".replace(".", "p")


def g_from_saved_tensors(ev: dict, mps: dict) -> float:
    b = np.asarray(ev["boundary_vector_b"], dtype=np.float64)
    zc = np.array([[1.0]])
    for tensor in mps["tensors"]:
        m = np.asarray(tensor["data"], dtype=np.float64).reshape(tensor["shape"])
        zc = zc @ np.einsum("avb,v->ab", m, b)
    z = float(zc[0, 0])
    if not (np.isfinite(z) and z > 0.0):
        raise ValueError(f"invalid bottom contraction {z}")
    log_z = float(np.sum(ev["normalization"]["per_row_log_scales"])) + math.log(z)
    return log_z / float(ev["model"]["l"] ** 2)


def validate_cached(out: Path, l: int, k: float, chi: int) -> dict | None:
    """Return the evidence dict if the cached run is complete and consistent."""
    try:
        with open(out / "evidence.json") as fh:
            ev = json.load(fh)
        with open(out / "mps.json") as fh:
            mps = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    try:
        if ev["model"]["l"] != l or ev["settings"]["chi"] != chi:
            return None
        if ev["settings"]["method"] != "boundary" or ev["model"]["boundary"] != "open":
            return None
        if abs(float(ev["model"]["k"]) - k) > 1e-9:
            return None
        for value in (ev["logZ"], ev["g"], ev["solver_time_seconds"]):
            if not math.isfinite(float(value)):
                return None
        if len(ev["normalization"]["per_row_log_scales"]) != l:
            return None
        if len(ev["final_bond_dimensions"]) != l:
            return None
        if len(mps["tensors"]) != l or not ev["truncation"]:
            return None
        for tensor in mps["tensors"]:
            data = np.asarray(tensor["data"], dtype=np.float64)
            if not np.all(np.isfinite(data)):
                return None
        g_recon = g_from_saved_tensors(ev, mps)
        if abs(g_recon - float(ev["g"])) > VALIDATION_TOL:
            return None
        return ev
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def summarise(ev: dict, cached: bool) -> dict:
    truncation = ev["truncation"]
    return {
        "l": int(ev["model"]["l"]),
        "k": float(ev["model"]["k"]),
        "chi": int(ev["settings"]["chi"]),
        "logZ": float(ev["logZ"]),
        "g": float(ev["g"]),
        "solver_time_seconds": float(ev["solver_time_seconds"]),
        "max_retained_bond_dimension": int(max(d["rank_after"] for d in truncation)),
        "max_rank_before_truncation": int(max(d["rank_before"] for d in truncation)),
        "max_discarded_weight": float(max(d["discarded_weight"] for d in truncation)),
        "cached": bool(cached),
    }


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def run_case(l: int, k: float, chi: int, results: dict, progress: dict) -> dict:
    tag = case_tag(l, k, chi)
    out = CASES / tag
    ev = validate_cached(out, l, k, chi)
    cached = ev is not None
    if not cached:
        out.mkdir(parents=True, exist_ok=True)
        # Strictly sequential: one solver process at a time, and the solver
        # itself uses Par::Seq.
        subprocess.run(
            [
                str(BIN),
                "--method",
                "boundary",
                "--l",
                str(l),
                "--k",
                f"{k:.6f}",
                "--chi",
                str(chi),
                "--out",
                str(out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        ev = validate_cached(out, l, k, chi)
        if ev is None:
            raise RuntimeError(f"fresh run failed validation: {tag}")
    summary = summarise(ev, cached)
    results[tag] = summary
    save_json(SWEEP / "results.json", results)
    progress["done"] += 1
    print(
        f"[{progress['done']:>3}/{progress['total']}] {tag:<26} "
        f"cached={str(cached):<5} g={summary['g']:.12f} "
        f"t={summary['solver_time_seconds']:.3f}s",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# peak fitting
# ---------------------------------------------------------------------------

def parabola_vertex(ks: list[float], cs: list[float]):
    """Three-point parabola c(K) around the middle point; return vertex and coeffs."""
    x0 = 0.5 * (ks[0] + ks[-1])
    x = np.asarray([k - x0 for k in ks], dtype=np.float64)
    a_mat = np.vstack([x * x, x, np.ones(3)]).T
    a, b, c = np.linalg.solve(a_mat, np.asarray(cs, dtype=np.float64))
    if not np.isfinite(a) or a == 0.0:
        return None, (float(a), float(b), float(c))
    return float(x0 - b / (2.0 * a)), (float(a), float(b), float(c))


def specific_heat_row(k: float, g_minus: float, g_zero: float, g_plus: float, h: float) -> float:
    return k * k * (g_plus - 2.0 * g_zero + g_minus) / (h * h)


def three_point_indices(n: int, imax: int) -> list[int]:
    if imax <= 0:
        return [0, 1, 2]
    if imax >= n - 1:
        return [n - 3, n - 2, n - 1]
    return [imax - 1, imax, imax + 1]


def fit_tc(ls_used: list[int], t_peaks: list[float]):
    inv_l = np.asarray([1.0 / l for l in ls_used], dtype=np.float64)
    design = np.vstack([np.ones_like(inv_l), inv_l]).T
    coef, *_ = np.linalg.lstsq(design, np.asarray(t_peaks, dtype=np.float64), rcond=None)
    return float(coef[0]), float(coef[1])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    SWEEP.mkdir(parents=True, exist_ok=True)
    CASES.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    if (SWEEP / "results.json").exists():
        with open(SWEEP / "results.json") as fh:
            results = json.load(fh)

    coarse_grid = k_coarse_grid()
    total = len(LS) * len(coarse_grid) + len(LS) * len(CHIS_REFINE) * (2 * REFINE_HALF + 1)
    progress = {"done": 0, "total": total}

    # ---- 1. coarse sweep ---------------------------------------------------
    coarse: dict = {}
    for l in LS:
        rows = [run_case(l, k, CHI_COARSE, results, progress) for k in coarse_grid]
        c_v = []
        h = K_STEP
        for i in range(1, len(coarse_grid) - 1):
            c_v.append(
                specific_heat_row(
                    coarse_grid[i], rows[i - 1]["g"], rows[i]["g"], rows[i + 1]["g"], h
                )
            )
        table = []
        for i, row in enumerate(rows):
            entry = {
                "k": row["k"],
                "t": 1.0 / row["k"],
                "g": row["g"],
                "logZ": row["logZ"],
                "solver_time_seconds": row["solver_time_seconds"],
                "c_v": c_v[i - 1] if 1 <= i <= len(rows) - 2 else None,
            }
            table.append(entry)
        save_json(SWEEP / "coarse" / f"L{l}.json", table)
        with open(SWEEP / "coarse" / f"L{l}.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["K", "T", "g", "logZ", "solver_time_seconds", "c_v"])
            for entry in table:
                writer.writerow([
                    f"{entry['k']:.6f}",
                    f"{entry['t']:.12f}",
                    f"{entry['g']:.17g}",
                    f"{entry['logZ']:.17g}",
                    f"{entry['solver_time_seconds']:.6f}",
                    "" if entry["c_v"] is None else f"{entry['c_v']:.17g}",
                ])
        imax = int(np.argmax(c_v))
        coarse[l] = {
            "L": l,
            "chi": CHI_COARSE,
            "h": h,
            "k_peak": coarse_grid[imax + 1],
            "t_peak": 1.0 / coarse_grid[imax + 1],
            "c_v_max": c_v[imax],
            "table": table,
        }
        print(
            f"coarse L={l}: peak K={coarse[l]['k_peak']:.6f} "
            f"T={coarse[l]['t_peak']:.9f} c_V={coarse[l]['c_v_max']:.9f}",
            flush=True,
        )
    save_json(SWEEP / "coarse_peaks.json", {str(l): {k: v for k, v in coarse[l].items() if k != "table"} for l in LS})

    # ---- 2. refinement -----------------------------------------------------
    refined: dict = {}
    for l in LS:
        center = coarse[l]["k_peak"]
        k_ref = [round(center + j * REFINE_STEP, 6) for j in range(-REFINE_HALF, REFINE_HALF + 1)]
        for chi in CHIS_REFINE:
            rows = [run_case(l, k, chi, results, progress) for k in k_ref]
            h = REFINE_STEP
            c_v = []
            for t in range(1, len(k_ref) - 1):
                c_v.append(
                    specific_heat_row(k_ref[t], rows[t - 1]["g"], rows[t]["g"], rows[t + 1]["g"], h)
                )
            table = []
            for t, row in enumerate(rows):
                table.append({
                    "k": row["k"],
                    "t": 1.0 / row["k"],
                    "g": row["g"],
                    "logZ": row["logZ"],
                    "solver_time_seconds": row["solver_time_seconds"],
                    "c_v": c_v[t - 1] if 1 <= t <= len(rows) - 2 else None,
                })
            save_json(SWEEP / "refined" / f"L{l}_chi{chi}.json", table)
            with open(SWEEP / "refined" / f"L{l}_chi{chi}.csv", "w", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["K", "T", "g", "logZ", "solver_time_seconds", "c_v"])
                for entry in table:
                    writer.writerow([
                        f"{entry['k']:.6f}",
                        f"{entry['t']:.12f}",
                        f"{entry['g']:.17g}",
                        f"{entry['logZ']:.17g}",
                        f"{entry['solver_time_seconds']:.6f}",
                        "" if entry["c_v"] is None else f"{entry['c_v']:.17g}",
                    ])
            imax = int(np.argmax(c_v))
            idx = three_point_indices(len(c_v), imax)
            ks = [table[t + 1]["k"] for t in idx]
            cs = [c_v[t] for t in idx]
            k_peak, coeffs = parabola_vertex(ks, cs)
            refined[(l, chi)] = {
                "L": l,
                "chi": chi,
                "h": h,
                "center": center,
                "k_peak": k_peak,
                "t_peak": None if k_peak is None else 1.0 / k_peak,
                "c_v_max": float(max(c_v)),
                "parabola": coeffs,
                "fit_points": [{"k": k, "c_v": c} for k, c in zip(ks, cs)],
                "table": table,
            }
            print(
                f"refined L={l} chi={chi}: peak K={k_peak:.9f} "
                f"T={refined[(l, chi)]['t_peak']:.9f} c_V={refined[(l, chi)]['c_v_max']:.9f}",
                flush=True,
            )

    # Wider-step (h = 0.0025) estimate at chi = 32 from every other sample.
    wide: dict = {}
    for l in LS:
        center = coarse[l]["k_peak"]
        rows = refined[(l, 32)]["table"]
        k_ref = [round(center + j * REFINE_STEP, 6) for j in range(-REFINE_HALF, REFINE_HALF + 1)]
        g_w = [rows[2 * m]["g"] for m in range(REFINE_HALF + 1)]
        k_w = [k_ref[2 * m] for m in range(REFINE_HALF + 1)]
        h = 2.0 * REFINE_STEP
        c_w = []
        for m in range(1, len(k_w) - 1):
            c_w.append(specific_heat_row(k_w[m], g_w[m - 1], g_w[m], g_w[m + 1], h))
        ks = [k_w[1], k_w[2], k_w[3]]
        k_peak, coeffs = parabola_vertex(ks, c_w)
        wide[l] = {
            "L": l,
            "chi": 32,
            "h": h,
            "k_peak": k_peak,
            "t_peak": None if k_peak is None else 1.0 / k_peak,
            "c_v_max": float(max(c_w)),
            "parabola": coeffs,
            "fit_points": [{"k": k, "c_v": c} for k, c in zip(ks, c_w)],
        }
        print(
            f"wide    L={l} chi=32 h={h}: peak K={k_peak:.9f} "
            f"T={wide[l]['t_peak']:.9f} c_V={wide[l]['c_v_max']:.9f}",
            flush=True,
        )
    save_json(SWEEP / "refined_peaks.json", {
        "refined": {f"L{l}_chi{chi}": {k: v for k, v in refined[(l, chi)].items() if k != "table"} for l in LS for chi in CHIS_REFINE},
        "wide_chi32": {str(l): wide[l] for l in LS},
    })

    # ---- 3. chi / h comparisons -------------------------------------------
    comparisons: dict = {}
    for l in LS:
        t16 = refined[(l, 16)]["t_peak"]
        t32 = refined[(l, 32)]["t_peak"]
        tw = wide[l]["t_peak"]
        comparisons[l] = {
            "L": l,
            "t_peak_chi16_h0.00125": t16,
            "t_peak_chi32_h0.00125": t32,
            "t_peak_chi32_h0.0025": tw,
            "rel_diff_chi16_vs_chi32": abs(t16 - t32) / t32,
            "rel_diff_h_refined_vs_wide": abs(t32 - tw) / tw,
        }
    save_json(SWEEP / "chi_h_comparison.json", {str(l): comparisons[l] for l in LS})

    # ---- 4. Tc extrapolation ----------------------------------------------
    tpeak_chi32 = {l: refined[(l, 32)]["t_peak"] for l in LS}
    tpeak_wide = {l: wide[l]["t_peak"] for l in LS}

    tc_3, slope_3 = fit_tc([16, 32, 64], [tpeak_chi32[16], tpeak_chi32[32], tpeak_chi32[64]])
    tc_2, slope_2 = fit_tc([32, 64], [tpeak_chi32[32], tpeak_chi32[64]])
    tc_3w, slope_3w = fit_tc([16, 32, 64], [tpeak_wide[16], tpeak_wide[32], tpeak_wide[64]])
    tc_2w, slope_2w = fit_tc([32, 64], [tpeak_wide[32], tpeak_wide[64]])

    extrapolation = {
        "onsager_Tc": ONSAGER_TC,
        "primary": {
            "source": "refined chi=32, h=0.00125",
            "t_peak": {str(l): tpeak_chi32[l] for l in LS},
            "fit_L16_32_64": {"Tc": tc_3, "a": slope_3, "rel_error": abs(tc_3 - ONSAGER_TC) / ONSAGER_TC},
            "fit_L32_64": {"Tc": tc_2, "a": slope_2, "rel_error": abs(tc_2 - ONSAGER_TC) / ONSAGER_TC},
        },
        "crosscheck_wide_h0.0025": {
            "source": "refined chi=32, every-other sample h=0.0025",
            "t_peak": {str(l): tpeak_wide[l] for l in LS},
            "fit_L16_32_64": {"Tc": tc_3w, "a": slope_3w, "rel_error": abs(tc_3w - ONSAGER_TC) / ONSAGER_TC},
            "fit_L32_64": {"Tc": tc_2w, "a": slope_2w, "rel_error": abs(tc_2w - ONSAGER_TC) / ONSAGER_TC},
        },
    }
    save_json(SWEEP / "extrapolation.json", extrapolation)

    # ---- 5. figure ---------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {16: "tab:blue", 32: "tab:orange", 64: "tab:green"}
    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    for l in LS:
        coarse_table = coarse[l]["table"]
        ax_c.plot(
            [e["t"] for e in coarse_table if e["c_v"] is not None],
            [e["c_v"] for e in coarse_table if e["c_v"] is not None],
            "-",
            marker=".",
            ms=4,
            lw=1.0,
            color=colors[l],
            label=f"L={l} coarse ($\\chi$=16, h=0.0025)",
        )
        ref_table = refined[(l, 32)]["table"]
        ax_c.plot(
            [e["t"] for e in ref_table if e["c_v"] is not None],
            [e["c_v"] for e in ref_table if e["c_v"] is not None],
            "o",
            ms=5,
            mfc="none",
            color=colors[l],
            label=f"L={l} refined ($\\chi$=32, h=0.00125)",
        )
    ax_c.set_xlabel("Temperature T = 1/K")
    ax_c.set_ylabel(r"Specific heat per spin $c_V$")
    ax_c.set_title("(a) Specific heat vs temperature")
    ax_c.grid(True, ls=":", alpha=0.4)
    ax_c.legend(fontsize="small")

    inv_l = np.array([1.0 / l for l in LS])
    t_points = np.array([tpeak_chi32[l] for l in LS])
    ax_t.plot(inv_l, t_points, "o", ms=7, color="black", label="refined $\\chi$=32 peaks")
    x_line = np.linspace(0.0, 1.0 / min(LS), 200)
    ax_t.plot(
        x_line,
        tc_3 + slope_3 * x_line,
        "--",
        color="tab:blue",
        label=f"fit L=16,32,64: $T_c$={tc_3:.5f}",
    )
    ax_t.plot(
        x_line,
        tc_2 + slope_2 * x_line,
        ":",
        color="tab:red",
        label=f"fit L=32,64: $T_c$={tc_2:.5f}",
    )
    ax_t.axhline(ONSAGER_TC, color="tab:purple", lw=1.2, ls="-.", label=f"Onsager $T_c$={ONSAGER_TC:.6f}")
    ax_t.plot([0.0], [ONSAGER_TC], "*", ms=14, color="tab:purple")
    ax_t.set_xlabel("1/L")
    ax_t.set_ylabel(r"$T_{peak}$")
    ax_t.set_title("(b) Pseudo-critical temperature extrapolation")
    ax_t.grid(True, ls=":", alpha=0.4)
    ax_t.legend(fontsize="small")

    fig.tight_layout()
    fig.savefig(ARTIFACTS / "boundary-critical.png", dpi=150)
    plt.close(fig)

    # ---- 6. combined summary + preserved small-lattice verification -------
    small = {}
    for path in (HERE / "runs" / "thermo" / "verification.json", HERE / "runs" / "boundary64" / "verification.json"):
        if path.exists():
            with open(path) as fh:
                small[str(path.relative_to(HERE))] = json.load(fh)
    save_json(SWEEP / "small_lattice_verification.json", small)

    env = {
        "binary": str(BIN),
        "rustc": subprocess.check_output(["rustc", "--version"]).decode().strip(),
        "cargo": subprocess.check_output(["cargo", "--version"]).decode().strip(),
        "numpy": np.__version__,
        "chi_coarse": CHI_COARSE,
        "chi_refine": CHIS_REFINE,
        "k_min": K_MIN,
        "k_max": K_MAX,
        "k_step": K_STEP,
        "refine_step": REFINE_STEP,
        "refine_half": REFINE_HALF,
        "validation_tol": VALIDATION_TOL,
        "onsager_Tc": ONSAGER_TC,
        "parallelism": "sequential; solver uses Par::Seq",
    }
    save_json(SWEEP / "env.json", env)

    summary = {
        "coarse_peaks": {str(l): {k: v for k, v in coarse[l].items() if k != "table"} for l in LS},
        "refined_peaks": {f"L{l}_chi{chi}": {k: v for k, v in refined[(l, chi)].items() if k != "table"} for l in LS for chi in CHIS_REFINE},
        "wide_chi32": {str(l): wide[l] for l in LS},
        "comparisons": {str(l): comparisons[l] for l in LS},
        "extrapolation": extrapolation,
        "env": env,
    }
    save_json(SWEEP / "summary.json", summary)

    print("\nchi/h comparisons (target < 1%):")
    for l in LS:
        c = comparisons[l]
        print(
            f"  L={l}: |T16-T32|/T32={c['rel_diff_chi16_vs_chi32']*100:.3f}%  "
            f"|T_h1-T_h2|/T_h2={c['rel_diff_h_refined_vs_wide']*100:.3f}%"
        )
    print("Tc extrapolation (target < 1%):")
    for name, block in (("primary h=0.00125", extrapolation["primary"]), ("wide h=0.0025", extrapolation["crosscheck_wide_h0.0025"])):
        f3 = block["fit_L16_32_64"]
        f2 = block["fit_L32_64"]
        print(
            f"  {name}: L=16,32,64 Tc={f3['Tc']:.6f} ({f3['rel_error']*100:.3f}%); "
            f"L=32,64 Tc={f2['Tc']:.6f} ({f2['rel_error']*100:.3f}%)"
        )
    print(f"Onsager Tc = {ONSAGER_TC:.9f}")
    print(f"wrote {ARTIFACTS / 'boundary-critical.png'}")
    print(f"wrote tables under {SWEEP}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
