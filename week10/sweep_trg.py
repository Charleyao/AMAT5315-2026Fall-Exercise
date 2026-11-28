#!/usr/bin/env python3
"""Week 10 Part 3: periodic-TRG specific-heat peak study.

Runs the verified Rust `thermo --method trg` solver sequentially and never in
parallel.

Stages
------
1. Coarse sweep: L = 64, 256, 1024 at chi = 16, K = 0.40 .. 0.50 step 0.0025.
   c_V(K; h) = K^2 [g(K+h) - 2g(K) + g(K-h)] / h^2 with h = 0.0025.
2. Refinement: around each coarse peak, 9 K points spaced 0.00125, at chi = 16
   and chi = 32; c_V with h = 0.00125; three-point parabola in K.
3. At chi = 32, every-other sample gives the wider-step estimate with
   h = 0.0025.
4. Tc extrapolation from the refined chi = 32 peaks:
   T_peak = Tc + a/L for L = 64,256,1024 and L = 256,1024.
5. Figure `artifacts/trg-critical.png` and saved tables.

Resumability: every run is cached under `runs/trg_study/cases/<tag>/`
(`evidence.json`, `step_scales.csv`, `steps/`, `final_tensor.bin`).  A cached
run is reused only after validation: model/settings match, the recorded step
count is 2 log2 L, the cumulative scale equals the sum of the step
contributions, the final tensor reproduces the recorded closure and logZ, and
every per-step split-factor file has the recorded size.  Progress is written to
`runs/trg_study/results.json` after every case.

Run:
    cd week10
    ../week6/.venv/bin/python sweep_trg.py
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
STUDY = HERE / "runs" / "trg_study"
CASES = STUDY / "cases"
ARTIFACTS = HERE / "artifacts"

LS = [64, 256, 1024]
CHI_COARSE = 16
K_MIN, K_MAX, K_STEP = 0.40, 0.50, 0.0025
REFINE_STEP = 0.00125
REFINE_HALF = 4
CHIS_REFINE = [16, 32]
VALIDATION_TOL = 1e-8
ONSAGER_TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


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


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def read_step_scales(path: Path) -> list[dict]:
    rows = []
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        for line in fh:
            if line.strip():
                rows.append(dict(zip(header, line.strip().split(","))))
    return rows


def validate_cached(out: Path, l: int, k: float, chi: int) -> dict | None:
    """Cheap but strict consistency check of a cached TRG run."""
    try:
        with open(out / "evidence.json") as fh:
            ev = json.load(fh)
        scales = read_step_scales(out / "step_scales.csv")
        final = np.fromfile(out / "final_tensor.bin", dtype="<f8")
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    try:
        steps = 2 * int(round(math.log2(l)))
        if ev["model"]["l"] != l or abs(float(ev["model"]["k"]) - k) > 1e-9:
            return None
        if ev["settings"]["chi"] != chi or ev["settings"]["method"] != "trg":
            return None
        if ev["model"]["boundary"] != "periodic":
            return None
        if int(ev["steps"]) != steps or len(scales) != steps:
            return None
        d = int(ev["final_bond_dimension"])
        if final.size != d**4:
            return None
        ell = sum(float(r["log_scale_contribution"]) for r in scales)
        reported_ell = float(ev["normalization"]["cumulative_log_scale"])
        if abs(ell - reported_ell) > VALIDATION_TOL * max(1.0, abs(ell)):
            return None
        tensor = final.reshape(d, d, d, d)
        z = float(np.einsum("ijij->", tensor))
        if not (math.isfinite(z) and z > 0.0):
            return None
        if abs(z - float(ev["normalization"]["periodic_closure_z"])) > VALIDATION_TOL * max(1.0, abs(z)):
            return None
        log_z = ell + math.log(z)
        if abs(log_z - float(ev["logZ"])) > VALIDATION_TOL * max(1.0, abs(log_z)):
            return None
        if abs(log_z / (l * l) - float(ev["g"])) > 1e-10:
            return None
        for row in scales:
            step = int(row["step"])
            old = int(row["bond_dim_before"])
            rank = int(row["rank_after"])
            step_dir = out / "steps" / f"step_{step:02d}"
            sizes = {
                "s1.bin": old * old * rank,
                "s2.bin": old * old * rank,
                "s3.bin": rank * old * old,
                "s4.bin": rank * old * old,
            }
            for name, count in sizes.items():
                path = step_dir / name
                if not path.is_file() or path.stat().st_size // 8 != count:
                    return None
        return ev
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def summarise(ev: dict, scales: list[dict], cached: bool) -> dict:
    max_rank = max(int(r["rank_after"]) for r in scales)
    truncated = sum(
        1 for r in scales if int(r["rank_after"]) < int(r["bond_dim_before"]) ** 2
    )
    return {
        "l": int(ev["model"]["l"]),
        "k": float(ev["model"]["k"]),
        "chi": int(ev["settings"]["chi"]),
        "logZ": float(ev["logZ"]),
        "g": float(ev["g"]),
        "solver_time_seconds": float(ev["solver_time_seconds"]),
        "steps": int(ev["steps"]),
        "final_bond_dimension": int(ev["final_bond_dimension"]),
        "max_retained_bond_dimension": max_rank,
        "num_truncated_steps": truncated,
        "cached": bool(cached),
    }


def run_case(l: int, k: float, chi: int, results: dict, progress: dict) -> dict:
    tag = case_tag(l, k, chi)
    out = CASES / tag
    ev = validate_cached(out, l, k, chi)
    cached = ev is not None
    if not cached:
        out.mkdir(parents=True, exist_ok=True)
        # Strictly sequential: one solver process at a time; the solver uses
        # Par::Seq internally.
        subprocess.run(
            [
                str(BIN),
                "--method",
                "trg",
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
            raise RuntimeError(f"fresh TRG run failed validation: {tag}")
    scales = read_step_scales(out / "step_scales.csv")
    summary = summarise(ev, scales, cached)
    results[tag] = summary
    save_json(STUDY / "results.json", results)
    progress["done"] += 1
    print(
        f"[{progress['done']:>3}/{progress['total']}] {tag:<27} "
        f"cached={str(cached):<5} g={summary['g']:.12f} "
        f"t={summary['solver_time_seconds']:.3f}s D={summary['final_bond_dimension']}",
        flush=True,
    )
    return summary


def parabola_vertex(ks: list[float], cs: list[float]):
    x0 = 0.5 * (ks[0] + ks[-1])
    x = np.asarray([k - x0 for k in ks], dtype=np.float64)
    design = np.vstack([x * x, x, np.ones(3)]).T
    a, b, c = np.linalg.solve(design, np.asarray(cs, dtype=np.float64))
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


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["K", "T", "g", "logZ", "solver_time_seconds", "c_v"])
        for e in rows:
            writer.writerow([
                f"{e['k']:.6f}",
                f"{e['t']:.12f}",
                f"{e['g']:.17g}",
                f"{e['logZ']:.17g}",
                f"{e['solver_time_seconds']:.6f}",
                "" if e["c_v"] is None else f"{e['c_v']:.17g}",
            ])


def main() -> int:
    STUDY.mkdir(parents=True, exist_ok=True)
    CASES.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    results: dict = {}
    if (STUDY / "results.json").exists():
        with open(STUDY / "results.json") as fh:
            results = json.load(fh)

    coarse_grid = k_coarse_grid()
    total = (
        len(LS) * len(coarse_grid)
        + len(LS) * len(CHIS_REFINE) * (2 * REFINE_HALF + 1)
    )
    progress = {"done": 0, "total": total}

    # ---- 1. coarse sweep ---------------------------------------------------
    coarse: dict = {}
    for l in LS:
        rows = [run_case(l, k, CHI_COARSE, results, progress) for k in coarse_grid]
        h = K_STEP
        c_v = [
            specific_heat_row(
                coarse_grid[i], rows[i - 1]["g"], rows[i]["g"], rows[i + 1]["g"], h
            )
            for i in range(1, len(coarse_grid) - 1)
        ]
        table = []
        for i, row in enumerate(rows):
            table.append({
                "k": row["k"],
                "t": 1.0 / row["k"],
                "g": row["g"],
                "logZ": row["logZ"],
                "solver_time_seconds": row["solver_time_seconds"],
                "c_v": c_v[i - 1] if 1 <= i <= len(rows) - 2 else None,
            })
        save_json(STUDY / "coarse" / f"L{l}.json", table)
        write_csv(STUDY / "coarse" / f"L{l}.csv", table)
        imax = int(np.argmax(c_v))
        coarse[l] = {
            "L": l,
            "chi": CHI_COARSE,
            "h": h,
            "k_peak": coarse_grid[imax + 1],
            "t_peak": 1.0 / coarse_grid[imax + 1],
            "c_v_max": c_v[imax],
        }
        print(
            f"coarse L={l}: peak K={coarse[l]['k_peak']:.6f} "
            f"T={coarse[l]['t_peak']:.9f} c_V={coarse[l]['c_v_max']:.9f}",
            flush=True,
        )
    save_json(STUDY / "coarse_peaks.json", {str(l): coarse[l] for l in LS})

    # ---- 2. refinement -----------------------------------------------------
    refined: dict = {}
    for l in LS:
        center = coarse[l]["k_peak"]
        k_ref = [round(center + j * REFINE_STEP, 6) for j in range(-REFINE_HALF, REFINE_HALF + 1)]
        for chi in CHIS_REFINE:
            rows = [run_case(l, k, chi, results, progress) for k in k_ref]
            h = REFINE_STEP
            c_v = [
                specific_heat_row(k_ref[t], rows[t - 1]["g"], rows[t]["g"], rows[t + 1]["g"], h)
                for t in range(1, len(k_ref) - 1)
            ]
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
            save_json(STUDY / "refined" / f"L{l}_chi{chi}.json", table)
            write_csv(STUDY / "refined" / f"L{l}_chi{chi}.csv", table)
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
            }
            print(
                f"refined L={l} chi={chi}: peak K={k_peak:.9f} "
                f"T={refined[(l, chi)]['t_peak']:.9f} c_V={refined[(l, chi)]['c_v_max']:.9f}",
                flush=True,
            )

    # Wider-step estimate at chi = 32 from every other refined sample.
    wide: dict = {}
    for l in LS:
        center = coarse[l]["k_peak"]
        with open(STUDY / "refined" / f"L{l}_chi32.json") as fh:
            rows = json.load(fh)
        k_ref = [round(center + j * REFINE_STEP, 6) for j in range(-REFINE_HALF, REFINE_HALF + 1)]
        g_w = [rows[2 * m]["g"] for m in range(REFINE_HALF + 1)]
        k_w = [k_ref[2 * m] for m in range(REFINE_HALF + 1)]
        h = 2.0 * REFINE_STEP
        c_w = [
            specific_heat_row(k_w[m], g_w[m - 1], g_w[m], g_w[m + 1], h)
            for m in range(1, len(k_w) - 1)
        ]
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
    save_json(
        STUDY / "refined_peaks.json",
        {
            "refined": {f"L{l}_chi{chi}": refined[(l, chi)] for l in LS for chi in CHIS_REFINE},
            "wide_chi32": {str(l): wide[l] for l in LS},
        },
    )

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
    save_json(STUDY / "chi_h_comparison.json", {str(l): comparisons[l] for l in LS})

    # ---- 4. Tc extrapolation ----------------------------------------------
    tpeak_chi32 = {l: refined[(l, 32)]["t_peak"] for l in LS}
    tpeak_wide = {l: wide[l]["t_peak"] for l in LS}

    tc_3, slope_3 = fit_tc([64, 256, 1024], [tpeak_chi32[64], tpeak_chi32[256], tpeak_chi32[1024]])
    tc_2, slope_2 = fit_tc([256, 1024], [tpeak_chi32[256], tpeak_chi32[1024]])
    tc_3w, slope_3w = fit_tc([64, 256, 1024], [tpeak_wide[64], tpeak_wide[256], tpeak_wide[1024]])
    tc_2w, slope_2w = fit_tc([256, 1024], [tpeak_wide[256], tpeak_wide[1024]])

    extrapolation = {
        "onsager_Tc": ONSAGER_TC,
        "primary": {
            "source": "refined chi=32, h=0.00125",
            "t_peak": {str(l): tpeak_chi32[l] for l in LS},
            "fit_L64_256_1024": {
                "Tc": tc_3,
                "a": slope_3,
                "rel_error": abs(tc_3 - ONSAGER_TC) / ONSAGER_TC,
            },
            "fit_L256_1024": {
                "Tc": tc_2,
                "a": slope_2,
                "rel_error": abs(tc_2 - ONSAGER_TC) / ONSAGER_TC,
            },
        },
        "crosscheck_wide_h0.0025": {
            "source": "refined chi=32, every-other sample h=0.0025",
            "t_peak": {str(l): tpeak_wide[l] for l in LS},
            "fit_L64_256_1024": {
                "Tc": tc_3w,
                "a": slope_3w,
                "rel_error": abs(tc_3w - ONSAGER_TC) / ONSAGER_TC,
            },
            "fit_L256_1024": {
                "Tc": tc_2w,
                "a": slope_2w,
                "rel_error": abs(tc_2w - ONSAGER_TC) / ONSAGER_TC,
            },
        },
    }
    save_json(STUDY / "extrapolation.json", extrapolation)

    # ---- 5. figure ---------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {64: "tab:blue", 256: "tab:orange", 1024: "tab:green"}
    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    for l in LS:
        with open(STUDY / "coarse" / f"L{l}.json") as fh:
            coarse_table = json.load(fh)
        with open(STUDY / "refined" / f"L{l}_chi32.json") as fh:
            ref_table = json.load(fh)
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
    ax_c.set_title("(a) Periodic TRG specific heat")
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
        label=f"fit L=64,256,1024: $T_c$={tc_3:.5f}",
    )
    ax_t.plot(
        x_line,
        tc_2 + slope_2 * x_line,
        ":",
        color="tab:red",
        label=f"fit L=256,1024: $T_c$={tc_2:.5f}",
    )
    ax_t.axhline(
        ONSAGER_TC,
        color="tab:purple",
        lw=1.2,
        ls="-.",
        label=f"Onsager $T_c$={ONSAGER_TC:.6f}",
    )
    ax_t.plot([0.0], [ONSAGER_TC], "*", ms=14, color="tab:purple")
    ax_t.set_xlabel("1/L")
    ax_t.set_ylabel(r"$T_{peak}$")
    ax_t.set_title("(b) Periodic TRG pseudo-critical temperature")
    ax_t.grid(True, ls=":", alpha=0.4)
    ax_t.legend(fontsize="small")

    fig.tight_layout()
    fig.savefig(ARTIFACTS / "trg-critical.png", dpi=150)
    plt.close(fig)

    # ---- 6. preserved checks + environment + summary ----------------------
    small = {}
    for path in (
        HERE / "runs" / "thermo" / "verification.json",
        HERE / "runs" / "boundary64" / "verification.json",
        HERE / "runs" / "trg" / "verification.json",
        HERE / "runs" / "trg1024" / "verification.json",
    ):
        if path.exists():
            with open(path) as fh:
                small[str(path.relative_to(HERE))] = json.load(fh)
    save_json(STUDY / "small_lattice_verification.json", small)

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
    save_json(STUDY / "env.json", env)

    summary = {
        "coarse_peaks": {str(l): coarse[l] for l in LS},
        "refined_peaks": {
            f"L{l}_chi{chi}": refined[(l, chi)] for l in LS for chi in CHIS_REFINE
        },
        "wide_chi32": {str(l): wide[l] for l in LS},
        "comparisons": {str(l): comparisons[l] for l in LS},
        "extrapolation": extrapolation,
        "env": env,
    }
    save_json(STUDY / "summary.json", summary)

    print("\nchi/h comparisons (target < 1%):")
    for l in LS:
        c = comparisons[l]
        print(
            f"  L={l}: |T16-T32|/T32={c['rel_diff_chi16_vs_chi32']*100:.3f}%  "
            f"|T_h1-T_h2|/T_h2={c['rel_diff_h_refined_vs_wide']*100:.3f}%"
        )
    print("Tc extrapolation (target < 1%):")
    for name, block in (
        ("primary h=0.00125", extrapolation["primary"]),
        ("wide h=0.0025", extrapolation["crosscheck_wide_h0.0025"]),
    ):
        f3 = block["fit_L64_256_1024"]
        f2 = block["fit_L256_1024"]
        print(
            f"  {name}: L=64,256,1024 Tc={f3['Tc']:.6f} ({f3['rel_error']*100:.3f}%); "
            f"L=256,1024 Tc={f2['Tc']:.6f} ({f2['rel_error']*100:.3f}%)"
        )
    print(f"Onsager Tc = {ONSAGER_TC:.9f}")
    print(f"wrote {ARTIFACTS / 'trg-critical.png'}")
    print(f"wrote tables under {STUDY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
