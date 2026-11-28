#!/usr/bin/env python3
"""Draw the saved random and greedy contraction trees and complexity comparison.

Reads:
  runs/random/order.json
  runs/greedy/order.json
  runs/random/complexity.json
  runs/greedy/complexity.json

Writes:
  evidence/orders.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "orders.png"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path}; run the Part 3 infer commands first")
    return json.loads(path.read_text())


def build_nodes(plan: dict) -> dict[int, dict]:
    nodes: dict[int, dict] = {}
    for item in plan["inputs"]:
        nodes[item["id"]] = {
            "id": item["id"],
            "kind": "input",
            "labels": item["labels"],
            "label_names": item["label_names"],
            "size": item["size"],
            "children": [],
            "step": None,
        }
    for step in plan["steps"]:
        nodes[step["result"]] = {
            "id": step["result"],
            "kind": "intermediate",
            "labels": step["retained_labels"],
            "label_names": [
                plan["variable_names"][label] for label in step["retained_labels"]
            ],
            "size": step["output_size"],
            "children": [step["left"], step["right"]],
            "step": step["step"],
            "cost": step["cost"],
        }
    return nodes


def layout(nodes: dict[int, dict], root: int) -> tuple[dict[int, tuple[float, float]], int]:
    positions: dict[int, tuple[float, float]] = {}
    next_leaf = 0

    def visit(node_id: int, depth: int) -> float:
        nonlocal next_leaf
        node = nodes[node_id]
        if node["children"]:
            child_ys = [visit(child, depth + 1) for child in node["children"]]
            y = float(np.mean(child_ys))
        else:
            y = float(next_leaf)
            next_leaf += 1
        positions[node_id] = (float(depth), y)
        return y

    visit(root, 0)
    return positions, next_leaf


def draw_tree(ax, plan: dict, complexity: dict, title: str) -> None:
    nodes = build_nodes(plan)
    positions, leaf_count = layout(nodes, plan["root"])
    largest_intermediate_id = complexity["largest_intermediate"]["id"]

    # Edges first.
    for node in nodes.values():
        px, py = positions[node["id"]]
        for child in node["children"]:
            cx, cy = positions[child]
            ax.plot(
                [px, cx],
                [py, cy],
                color="#8a96a8",
                linewidth=1.0,
                zorder=1,
            )

    max_depth = int(max(x for x, _ in positions.values()))
    for node_id, (x, y) in positions.items():
        node = nodes[node_id]
        highlighted = node_id == largest_intermediate_id
        if node["kind"] == "input":
            facecolor = "#f7c948" if highlighted else "#dbe9f6"
            edgecolor = "#8a6d00" if highlighted else "#2c5d8a"
        else:
            facecolor = "#f7c948" if highlighted else "#d9f0d4"
            edgecolor = "#8a6d00" if highlighted else "#2d6a4f"
        linewidth = 2.6 if highlighted else 1.1

        ax.add_patch(
            FancyBboxPatch(
                (x - 0.40, y - 0.34),
                0.80,
                0.68,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                zorder=3,
            )
        )

        if node["kind"] == "input":
            prefix = f"F{node_id}"
        else:
            prefix = f"s{node['step']}"
        labels = ",".join(node["label_names"]) if node["label_names"] else "scalar"
        text = f"{prefix}\n{labels}\n{node['size']}"
        fontsize = 5.6 if len(labels) > 9 else 6.3
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            linespacing=0.92,
            zorder=4,
        )

    ax.set_xlim(-0.8, max_depth + 0.9)
    ax.set_ylim(-0.8, leaf_count - 0.2)
    ax.invert_yaxis()
    ax.set_xlabel("tree depth (root left, inputs right)")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(0, max_depth + 1))
    ax.set_yticks([])
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
    ax.set_facecolor("#fbfcfe")
    for spine in ax.spines.values():
        spine.set_color("#c9d1d9")


def main() -> None:
    runs = {
        "random": {
            "plan": load_json(ROOT / "runs/random/order.json"),
            "complexity": load_json(ROOT / "runs/random/complexity.json"),
        },
        "greedy": {
            "plan": load_json(ROOT / "runs/greedy/order.json"),
            "complexity": load_json(ROOT / "runs/greedy/complexity.json"),
        },
    }

    fig = plt.figure(figsize=(22, 14), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[3.3, 1.0])
    ax_random = fig.add_subplot(grid[0, 0])
    ax_greedy = fig.add_subplot(grid[0, 1])
    ax_work = fig.add_subplot(grid[1, 0])
    ax_largest = fig.add_subplot(grid[1, 1])

    random_plan = runs["random"]["plan"]
    greedy_plan = runs["greedy"]["plan"]
    random_c = runs["random"]["complexity"]
    greedy_c = runs["greedy"]["complexity"]

    draw_tree(
        ax_random,
        random_plan,
        random_c,
        "Random tree (seed 42): "
        f"work={random_c['work']}, largest intermediate={random_c['largest_intermediate']['size']}",
    )
    draw_tree(
        ax_greedy,
        greedy_plan,
        greedy_c,
        "Greedy tree (omeco GreedyMethod): "
        f"work={greedy_c['work']}, largest intermediate={greedy_c['largest_intermediate']['size']}",
    )

    # Work comparison.
    labels = ["random\nseed 42", "greedy\nomeco"]
    works = [random_c["work"], greedy_c["work"]]
    bars = ax_work.bar(labels, works, color=["#d95f02", "#1b9e77"], width=0.55)
    for bar, value in zip(bars, works):
        ax_work.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(works) * 0.02,
            str(value),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax_work.set_title("Work: sum of pairwise union-label products", fontsize=11)
    ax_work.set_ylabel("work (entries)")
    ax_work.set_ylim(0, max(works) * 1.18)
    ax_work.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    ax_work.set_facecolor("#fbfcfe")

    # Largest tensor comparison.
    x = np.arange(2)
    width = 0.34
    overall = [random_c["largest_tensor_size"], greedy_c["largest_tensor_size"]]
    intermediate = [
        random_c["largest_intermediate"]["size"],
        greedy_c["largest_intermediate"]["size"],
    ]
    bars1 = ax_largest.bar(
        x - width / 2,
        overall,
        width,
        label="largest tensor (input or intermediate)",
        color="#4c72b0",
    )
    bars2 = ax_largest.bar(
        x + width / 2,
        intermediate,
        width,
        label="largest intermediate",
        color="#f0ad4e",
    )
    for bars in (bars1, bars2):
        for bar in bars:
            value = bar.get_height()
            ax_largest.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(overall) * 0.02,
                str(int(value)),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax_largest.set_xticks(x, ["random", "greedy"])
    ax_largest.set_title("Largest tensor size (entries)", fontsize=11)
    ax_largest.set_ylabel("entries")
    ax_largest.set_ylim(0, max(overall) * 1.25)
    ax_largest.legend(frameon=False, fontsize=8.5)
    ax_largest.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    ax_largest.set_facecolor("#fbfcfe")

    # Largest-intermediate callout inside the comparison panel.
    random_li = random_c["largest_intermediate"]
    greedy_li = greedy_c["largest_intermediate"]
    ax_largest.text(
        0.50,
        0.58,
        "Gold nodes = largest intermediate:\n"
        f"random s{random_li['step']}  size {random_li['size']}  labels {random_li['label_names']}\n"
        f"greedy s{greedy_li['step']}  size {greedy_li['size']}  labels {greedy_li['label_names']}",
        transform=ax_largest.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color="#4d5656",
        bbox={"facecolor": "#fffdf5", "edgecolor": "#d8c78a", "boxstyle": "round,pad=0.3"},
    )

    legend = [
        Patch(facecolor="#dbe9f6", edgecolor="#2c5d8a", label="input factor / evidence"),
        Patch(facecolor="#d9f0d4", edgecolor="#2d6a4f", label="intermediate tensor"),
        Patch(facecolor="#f7c948", edgecolor="#8a6d00", label="largest intermediate"),
    ]
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Saved Part 3 contraction trees and complexity (AD evidence, scalar query)",
        fontsize=14,
        y=1.035,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
