#!/usr/bin/env python3
"""Two-panel summary of a saved `branchopt --mode gap` run.

Panel (a): for every Spin Glass instance, the LP lower bound and the exact
integer ground-state energy, joined by a vertical line (the integrality gap).
Panel (b): grouped bars with the integrality gap and the naive rounding excess
of each instance.

All numbers come from the saved `run.json`; nothing is recomputed or hardcoded.

Usage:
    python plot_gap.py [artifacts/gap/run.json] [artifacts/gap.png]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LP_COLOR = "#264653"
EXACT_COLOR = "#e76f51"
GAP_COLOR = "#2a9d8f"
EXCESS_COLOR = "#e9c46a"


def main():
    run_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/gap/run.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("artifacts/gap.png")

    run = json.loads(run_path.read_text())
    instances = run["instances"]
    summary = run["summary"]
    square = run["benchmarks"]["square"]
    workshop = run["benchmarks"]["workshop"]

    ids = np.array([inst["id"] for inst in instances])
    lp = np.array([inst["lp_bound"] for inst in instances], dtype=float)
    exact = np.array([inst["integer_opt"] for inst in instances], dtype=float)
    gap = np.array([inst["gap"] for inst in instances], dtype=float)
    excess = np.array([inst["excess"] for inst in instances], dtype=float)
    rounded = np.array([inst["rounded_energy"] for inst in instances], dtype=float)

    assert len(instances) == summary["instances"]
    assert np.allclose(gap, exact - lp)
    assert np.allclose(excess, rounded - exact)

    # ---------------------------------------------------------------- printout
    print("Opening 4-spin square (0-1-2-3-0, J = +1,+1,+1,-1, h = 0)")
    print(f"  LP bound       : {square['lp_energy']:+.6f}")
    print(f"  exact energy   : {square['integer_energy']:+.6f}")
    print(f"  rounded energy : {square['rounded_energy']:+.6f}")
    print()
    print("Workshop (max 5x1 + 6x2, x1+x2 <= 5, 4x1+7x2 <= 28)")
    print(f"  LP optimum        : {workshop['lp_value']:.6f} at x = ({workshop['lp_x'][0]:.6f}, {workshop['lp_x'][1]:.6f})")
    feasibility = "feasible" if workshop["rounded_feasible"] else "INFEASIBLE"
    rounded_x = ", ".join(f"{v:.0f}" for v in workshop["rounded_x"])
    print(f"  nearest rounding  : {feasibility} (x = ({rounded_x}))")
    print(f"  integer optimum   : {workshop['integer_value']:.6f} at x = ({workshop['integer_x'][0]:.0f}, {workshop['integer_x'][1]:.0f})")
    print()
    print(f"Means over {summary['instances']} instances (n={run['parameters']['spins']}, "
          f"m={run['parameters']['edges']}, seed={run['seed']})")
    print(f"  LP bound             : {summary['mean_lp_bound']:+.6f}")
    print(f"  exact energy         : {summary['mean_integer_opt']:+.6f}")
    print(f"  integrality gap      : {summary['mean_gap']:.6f}")
    print(f"  fractional spins     : {summary['mean_fractional_count']:.6f}")
    print(f"  suboptimal roundings : {summary['rounded_not_optimal']} / {summary['instances']}")
    print(f"  rounding excess      : {summary['mean_excess']:.6f}")

    # ------------------------------------------------------------- panel (a)
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.05, 1]}
    )

    for i, lo, hi in zip(ids, lp, exact):
        ax_a.plot([i, i], [lo, hi], color="0.55", lw=1.4, zorder=1)

    ax_a.scatter(
        ids, lp, marker="v", s=70, color=LP_COLOR, label="LP lower bound", zorder=3
    )
    ax_a.scatter(
        ids, exact, marker="o", s=70, color=EXACT_COLOR,
        label="exact ground state", zorder=3,
    )
    ax_a.set_xticks(ids)
    ax_a.set_xlabel("instance ID")
    ax_a.set_ylabel("energy")
    ax_a.set_title("(a) LP lower bound vs exact ground-state energy")
    ax_a.grid(axis="y", alpha=0.3)
    ax_a.legend(frameon=False)

    # ------------------------------------------------------------- panel (b)
    width = 0.38
    ax_b.bar(ids - width / 2, gap, width, color=GAP_COLOR,
             label="integrality gap  (exact - LP)")
    ax_b.bar(ids + width / 2, excess, width, color=EXCESS_COLOR,
             label="rounding excess  (rounded - exact)")
    ax_b.set_xticks(ids)
    ax_b.set_xlabel("instance ID")
    ax_b.set_ylabel("energy difference")
    ax_b.set_title("(b) Integrality gap and naive rounding excess")
    ax_b.grid(axis="y", alpha=0.3)
    ax_b.legend(frameon=False)

    fig.suptitle(
        f"Spin Glass: {summary['instances']} instances "
        f"(n={run['parameters']['spins']}, m={run['parameters']['edges']}, "
        f"seed={run['seed']}); mean gap {summary['mean_gap']:.3f}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
