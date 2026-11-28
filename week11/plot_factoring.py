#!/usr/bin/env python3
"""Plot artifacts/factoring.png from the saved runs.

Panel (a): greedy vs treesa space complexity `sc` for the `scale_k` bundles,
           k = 2..8.
Panel (b): energy histogram of the N=15 sample run, with the ground energy and
           the predicted ground-state count from the min-plus count run.  The
           factorisation decoded by `pred extract` (written to
           `factoring_evidence.json`) is annotated when available.

Usage:
    python plot_factoring.py [artifacts/factoring.png]
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
EVIDENCE = ROOT / "factoring_evidence.json"


def load(path):
    return json.loads(Path(path).read_text())


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/factoring.png"

    ks = list(range(2, 9))
    greedy = [load(RUNS / f"plan_k{k}_greedy/run.json")["summary"]["sc"] for k in ks]
    treesa = [load(RUNS / f"plan_k{k}_treesa/run.json")["summary"]["sc"] for k in ks]
    num_vars = [
        load(RUNS / f"plan_k{k}_greedy/run.json")["model"]["num_vars"] for k in ks
    ]

    count = load(RUNS / "count_f15/run.json")
    sample = load(RUNS / "sample_f15/run.json")
    evidence = load(EVIDENCE) if EVIDENCE.exists() else None

    fig, (ax_sc, ax_hist) = plt.subplots(
        1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.05, 1]}
    )

    # ------------------------------------------------------------- panel (a)
    ax_sc.plot(ks, greedy, "o-", color="#e76f51", linewidth=1.8, label="greedy")
    ax_sc.plot(ks, treesa, "s-", color="#2a9d8f", linewidth=1.8, label="treesa")
    for k, value in zip(ks, greedy):
        ax_sc.annotate(
            f"{value:g}", (k, value), textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=8, color="#e76f51",
        )
    for k, value in zip(ks, treesa):
        ax_sc.annotate(
            f"{value:g}", (k, value), textcoords="offset points", xytext=(0, -14),
            ha="center", fontsize=8, color="#2a9d8f",
        )
    ax_sc.set_xticks(ks)
    ax_sc.set_xticklabels([f"{k}\n$N$={nv}" for k, nv in zip(ks, num_vars)])
    ax_sc.set_xlabel(r"$k$ (factor bit width; target $=(2^k-1)^2$)")
    ax_sc.set_ylabel(r"space complexity $sc$ (log$_2$ largest entries)")
    ax_sc.set_title("(a) Contraction space complexity: greedy vs treesa")
    ax_sc.set_ylim(min(treesa) - 1.0, max(greedy) + 3.0)
    ax_sc.grid(alpha=0.25)
    ax_sc.legend(loc="upper left")

    # ------------------------------------------------------------- panel (b)
    energies = np.array([entry["energy"] for entry in sample["samples"]], dtype=int)
    ground = count["min_energy"]
    g0 = int(count["min_energy_count"])
    beta = sample["parameters"]["beta"]
    log_z = count["log_z"]
    num_samples = len(energies)
    # Expected number of ground-state samples, not the degeneracy g0 itself.
    ground_probability = g0 * math.exp(-beta * ground - log_z)
    predicted_hits = num_samples * ground_probability
    hits = int(np.sum(energies == ground))
    lo, hi = int(energies.min()), int(energies.max())
    # Energies are odd integers; two-wide bins centre each bar on its energy.
    edges = np.arange(lo - 1, hi + 2, 2)
    counts, _, patches = ax_hist.hist(
        energies, bins=edges, color="#4c72b0", edgecolor="black", linewidth=0.6
    )
    for patch, value in zip(patches, counts):
        if value > 0:
            ax_hist.annotate(
                f"{int(value)}",
                (patch.get_x() + patch.get_width() / 2, patch.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=8,
            )
    ax_hist.axvline(
        ground, color="#2a9d8f", linestyle="--", linewidth=1.5,
        label=f"ground energy = {ground}",
    )
    ax_hist.set_xlabel("energy")
    ax_hist.set_ylabel("sample count")
    ax_hist.set_title(
        f"(b) N=15 energy histogram ({len(energies)} draws, "
        f"$\\beta$={sample['parameters']['beta']})"
    )
    ax_hist.grid(axis="y", alpha=0.25)
    ax_hist.set_ylim(0, counts.max() * 1.15)
    ax_hist.legend(loc="upper right", fontsize=8)

    note = (
        f"ground-state count g0 = {g0}\n"
        f"predicted hits = {num_samples} g0 exp(-beta Emin - logZ)\n"
        f"               = {predicted_hits:.1f} / {num_samples}\n"
        f"observed hits  = {hits} / {num_samples}"
    )
    if evidence is not None:
        assert (
            abs(evidence["predicted_ground_state_hits"] - predicted_hits) < 1e-9
        ), (evidence["predicted_ground_state_hits"], predicted_hits)
        fact = evidence["factoring"]
        note += (
            f"\npred extract: {fact['first_factor']} x "
            f"{fact['second_factor']} = {fact['product']}"
        )
    ax_hist.text(
        0.97,
        0.72,
        note,
        transform=ax_hist.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92},
    )

    fig.suptitle(
        "tnsample: factoring contraction complexity and the N=15 ground state"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
