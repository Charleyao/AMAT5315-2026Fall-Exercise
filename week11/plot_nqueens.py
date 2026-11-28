#!/usr/bin/env python3
"""Plot artifacts/nqueens.png from the saved N-queens runs.

Panel (a): exact board counts for N=4..10 (verified by `tnsample count` and an
           independent brute force).
Panel (b): N=6 sample frequencies for the four valid boards, with the uniform
           expectation 1/4.  The N=8 distinct-board count is annotated in (a).

Usage:
    python plot_nqueens.py [artifacts/nqueens.png]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "nqueens_evidence.json"


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/nqueens.png"
    evidence = json.loads(EVIDENCE.read_text())

    counts = evidence["counts"]
    ns = counts["n"]
    exact = counts["brute_force"]
    sample8 = evidence["n8_sample"]
    sample6 = evidence["n6_sample"]

    fig, (ax_counts, ax_freq) = plt.subplots(
        1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1]}
    )

    # ------------------------------------------------------------- panel (a)
    positions = np.arange(len(ns))
    bars = ax_counts.bar(positions, exact, color="#4c72b0", edgecolor="black", linewidth=0.5)
    for position, value in zip(positions, exact):
        ax_counts.annotate(
            f"{value}",
            (position, value),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=9,
        )
    ax_counts.set_xticks(positions)
    ax_counts.set_xticklabels([f"N={n}" for n in ns])
    ax_counts.set_yscale("log")
    ax_counts.set_ylim(1, max(exact) * 3)
    ax_counts.set_ylabel("exact number of valid boards (log scale)")
    ax_counts.set_title("(a) Exact N-queens counts, N=4..10")
    ax_counts.grid(axis="y", alpha=0.25)
    ax_counts.text(
        0.03,
        0.97,
        f"N=8 sampling: {sample8['distinct_boards']}/"
        f"{sample8['board_count']} distinct boards\n"
        f"in {sample8['num_samples']} draws",
        transform=ax_counts.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92},
    )

    # ------------------------------------------------------------- panel (b)
    frequencies = sample6["frequencies"]
    labels = ["".join(str(column) for column in entry["rows"]) for entry in frequencies]
    observed = [entry["frequency"] for entry in frequencies]
    counts6 = [entry["count"] for entry in frequencies]
    positions = np.arange(len(frequencies))
    ax_freq.bar(positions, observed, color="#2a9d8f", edgecolor="black", linewidth=0.5)
    expected = sample6["expected_frequency"]
    ax_freq.axhline(
        expected,
        color="#e76f51",
        linestyle="--",
        linewidth=1.5,
        label=f"uniform expectation = {expected:.2f}",
    )
    for position, frequency, count in zip(positions, observed, counts6):
        ax_freq.annotate(
            f"{frequency:.3f}\n({count})",
            (position, frequency),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=8,
        )
    ax_freq.set_xticks(positions)
    ax_freq.set_xticklabels(labels, fontsize=10)
    ax_freq.set_xlabel("board (queen column per row, 0-based)")
    ax_freq.set_ylabel("sample frequency")
    ax_freq.set_ylim(0, max(observed) * 1.35)
    ax_freq.set_title(
        f"(b) N=6 sample frequencies ({sample6['num_samples']} draws, 4 boards)"
    )
    ax_freq.grid(axis="y", alpha=0.25)
    ax_freq.legend(loc="upper right", fontsize=9)
    ax_freq.text(
        0.03,
        0.97,
        f"$\\chi^2$ = {sample6['chi2']:.3f} (3 dof)\n"
        f"max deviation = {sample6['max_abs_deviation']:.4f}",
        transform=ax_freq.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92},
    )

    fig.suptitle("tnsample N-queens: exact counts and uniform stored-tree samples")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
