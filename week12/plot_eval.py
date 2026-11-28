#!/usr/bin/env python3
"""Part 4 evaluation figure: nodes and wall-time breakdown by policy.

Panel (a): grouped bars of mean explored nodes for all four policies on the
16 x 22-spin graphs and the 8 x 30-spin graph set.
Panel (b): mean total wall time on the 30-spin graphs, split into HiGHS LP
time, feature-plus-inference time and remaining overhead.

Reads only artifacts/eval_test/run.json and artifacts/eval_transfer/run.json;
it never runs the solver or retrains the model.

Usage:
    python plot_eval.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS = Path("artifacts")
POLICIES = ["most-frac", "strong", "neural", "root-neural"]
DATASET_A = ("eval_test", "22-spin (16 graphs)", "#264653")
DATASET_B = ("eval_transfer", "30-spin (8 graphs)", "#e9c46a")
LP_COLOR = "#457b9d"
INFERENCE_COLOR = "#e63946"
OTHER_COLOR = "#c9c9c9"


def load(name):
    return json.loads((ARTIFACTS / name / "run.json").read_text())


def policy_map(run):
    return {policy["policy"]: policy for policy in run["policies"]}


def main():
    run_a = load(DATASET_A[0])
    run_b = load(DATASET_B[0])

    # ---------------------------------------------------------------- printout
    def describe(label, run):
        p = run["parameters"]
        print(
            f"{label}: {p['spins']} spins, {p['edges']} edges, "
            f"{p['count']} instances, seed {run['seed']}"
        )
        print(
            f"{'policy':<13}{'mean nodes':>11}{'wall ms':>9}"
            f"{'LP ms':>9}{'infer ms':>10}{'max err':>9}"
        )
        for policy in POLICIES:
            summary = policy_map(run)[policy]["summary"]
            print(
                f"{policy:<13}{summary['mean_nodes']:>11.3f}"
                f"{summary['mean_runtime_ms']:>9.1f}"
                f"{summary['mean_lp_ms']:>9.1f}"
                f"{summary['mean_inference_ms']:>10.3f}"
                f"{summary['max_abs_error']:>9.3f}"
            )

    describe(DATASET_A[1], run_a)
    print()
    describe(DATASET_B[1], run_b)

    max_error = max(
        policy["summary"]["max_abs_error"]
        for run in (run_a, run_b)
        for policy in run["policies"]
    )
    print(f"\nmaximum HiGHS error across both datasets: {max_error:.6f}")

    print("LP solves == nodes for non-Strong policies:")
    for label, run in ((DATASET_A[1], run_a), (DATASET_B[1], run_b)):
        checks = []
        for policy in POLICIES:
            if policy == "strong":
                continue
            equal = all(
                instance["lp_solves"] == instance["nodes"]
                for instance in policy_map(run)[policy]["instances"]
            )
            checks.append(f"{policy}={equal}")
        print(f"  {label}: " + ", ".join(checks))

    # ------------------------------------------------------------- panel (a)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.6))

    map_a = policy_map(run_a)
    map_b = policy_map(run_b)
    x = np.arange(len(POLICIES))
    width = 0.38

    nodes_a = np.array([map_a[p]["summary"]["mean_nodes"] for p in POLICIES])
    nodes_b = np.array([map_b[p]["summary"]["mean_nodes"] for p in POLICIES])
    bars_a = ax_a.bar(
        x - width / 2, nodes_a, width, color=DATASET_A[2], label=DATASET_A[1],
        edgecolor="white",
    )
    bars_b = ax_a.bar(
        x + width / 2, nodes_b, width, color=DATASET_B[2], label=DATASET_B[1],
        edgecolor="0.3",
    )
    for bars in (bars_a, bars_b):
        ax_a.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(POLICIES, rotation=10)
    ax_a.set_ylabel("mean explored nodes")
    ax_a.set_title("(a) Mean B&B tree size by policy and graph size")
    ax_a.grid(axis="y", alpha=0.3)
    ax_a.legend(frameon=False)

    # ------------------------------------------------------------- panel (b)
    lp = np.array([map_b[p]["summary"]["mean_lp_ms"] for p in POLICIES])
    inference = np.array([map_b[p]["summary"]["mean_inference_ms"] for p in POLICIES])
    total = np.array([map_b[p]["summary"]["mean_runtime_ms"] for p in POLICIES])
    other = np.maximum(total - lp - inference, 0.0)

    ax_b.bar(x, lp, 0.55, color=LP_COLOR, label="HiGHS LP time")
    ax_b.bar(x, inference, 0.55, bottom=lp, color=INFERENCE_COLOR,
             label="feature + inference")
    ax_b.bar(x, other, 0.55, bottom=lp + inference, color=OTHER_COLOR,
             label="other")
    for index, value in enumerate(total):
        ax_b.text(
            index, value * 1.015,
            f"{value:.0f} ms\ninf {inference[index]:.2f} ms",
            ha="center", va="bottom", fontsize=8.5,
        )
    ax_b.set_ylim(0, total.max() * 1.16)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(POLICIES, rotation=10)
    ax_b.set_ylabel("mean wall time (ms)")
    ax_b.set_title("(b) 30-spin wall time split (LP vs inference)")
    ax_b.grid(axis="y", alpha=0.3)
    ax_b.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Part 4 evaluation: four branching policies on seen-size and transfer graphs",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path = ARTIFACTS / "eval.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
