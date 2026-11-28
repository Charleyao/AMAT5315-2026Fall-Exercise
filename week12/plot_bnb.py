#!/usr/bin/env python3
"""Two-panel comparison of the two Branch-and-Bound rules on 48 instances.

Panel (a): explored nodes (B&B tree size) per instance.
Panel (b): total HiGHS LP solves per instance (lookahead cost of strong
branching).  Curves are sorted independently from smallest to largest, so the
x axis is the rank within each rule, not the instance ID.

Means are shown in the legends; the mean tree-reduction and LP-cost ratios are
annotated in the panels.

Usage:
    python plot_bnb.py [artifacts/bnb_most/run.json artifacts/bnb_strong/run.json]
                       [artifacts/bnb.png]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MOST_COLOR = "#264653"
STRONG_COLOR = "#e76f51"


def load(path):
    run = json.loads(path.read_text())
    instances = run["instances"]
    assert len(instances) == run["summary"]["instances"]
    return run


def main():
    root = Path("artifacts")
    most_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "bnb_most/run.json"
    strong_path = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "bnb_strong/run.json"
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else root / "bnb.png"

    most = load(most_path)
    strong = load(strong_path)
    for run, label in ((most, "most-frac"), (strong, "strong")):
        assert run["mode"] == "bnb" and run["parameters"]["policy"] == label

    # ---------------------------------------------------------------- printout
    header = f"{'rule':<10} {'mean nodes':>11} {'mean LP solves':>15} {'mean time':>12} {'max |error|':>12}"
    print(header)
    print("-" * len(header))
    for run in (most, strong):
        s = run["summary"]
        print(
            f"{run['parameters']['policy']:<10} {s['mean_nodes']:>11.3f} "
            f"{s['mean_lp_solves']:>15.3f} {s['mean_runtime_ms']:>10.1f} ms "
            f"{s['max_abs_error']:>12.6f}"
        )
    worst_error = max(
        run["summary"]["max_abs_error"] for run in (most, strong)
    )
    print(f"\nlargest error against the HiGHS optimum: {worst_error:.6f}")

    print("\nworkshop search (identical trace in both runs)")
    trace = most["workshop_trace"]
    print(f"  LP optimum {trace['lp_optimum']:.6f}; integer optimum {trace['integer_optimum']:.6f}")
    for node in trace["nodes"]:
        parent = "-" if node["parent"] is None else node["parent"]
        x = ", ".join(f"{v:.6f}" for v in node["x"])
        print(
            f"  node {node['node']} (parent {parent}, depth {node['depth']}): "
            f"branch={node['branch']!r} status={node['status']:<12} "
            f"LP={node['lp_bound']:.6f} x=({x})"
        )

    # Sorted curves; each rule is sorted independently.
    nodes_most = np.sort([r["nodes"] for r in most["instances"]]).astype(float)
    nodes_strong = np.sort([r["nodes"] for r in strong["instances"]]).astype(float)
    lp_most = np.sort([r["lp_solves"] for r in most["instances"]]).astype(float)
    lp_strong = np.sort([r["lp_solves"] for r in strong["instances"]]).astype(float)
    rank = np.arange(1, len(nodes_most) + 1)

    tree_ratio = nodes_most.mean() / nodes_strong.mean()
    cost_ratio = lp_strong.mean() / lp_most.mean()
    print(f"\ntree reduction (mean nodes most-frac / strong): {tree_ratio:.3f}x")
    print(f"lookahead cost (mean LP solves strong / most-frac): {cost_ratio:.3f}x")

    # ------------------------------------------------------------- panel (a)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.6))

    ax_a.plot(
        rank, nodes_most, color=MOST_COLOR, lw=1.8, marker="o", ms=3.5,
        label=f"most-frac (mean {nodes_most.mean():.1f})",
    )
    ax_a.plot(
        rank, nodes_strong, color=STRONG_COLOR, lw=1.8, marker="s", ms=3.5,
        label=f"strong (mean {nodes_strong.mean():.1f})",
    )
    ax_a.set_xlabel("instance rank (sorted independently)")
    ax_a.set_ylabel("explored nodes (LP solved)")
    ax_a.set_title("(a) B&B tree size on 48 spin glasses")
    ax_a.grid(alpha=0.3)
    ax_a.legend(frameon=False, loc="upper left")
    ax_a.annotate(
        f"tree reduction: {tree_ratio:.2f}x",
        xy=(0.30, 0.85), xycoords="axes fraction", ha="left",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.7"},
    )

    # ------------------------------------------------------------- panel (b)
    ax_b.plot(
        rank, lp_most, color=MOST_COLOR, lw=1.8, marker="o", ms=3.5,
        label=f"most-frac (mean {lp_most.mean():.1f})",
    )
    ax_b.plot(
        rank, lp_strong, color=STRONG_COLOR, lw=1.8, marker="s", ms=3.5,
        label=f"strong (mean {lp_strong.mean():.1f})",
    )
    ax_b.set_xlabel("instance rank (sorted independently)")
    ax_b.set_ylabel("HiGHS LP solves (incl. strong-branching probes)")
    ax_b.set_title("(b) Total HiGHS LP solves (lookahead cost)")
    ax_b.grid(alpha=0.3)
    ax_b.legend(frameon=False, loc="upper left")
    ax_b.annotate(
        f"LP cost: {cost_ratio:.2f}x",
        xy=(0.30, 0.85), xycoords="axes fraction", ha="left",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.7"},
    )

    fig.suptitle(
        f"Branch-and-Bound on {most['summary']['instances']} spin glasses "
        f"(n={most['parameters']['spins']}, m={most['parameters']['edges']}, "
        f"seed={most['seed']})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
