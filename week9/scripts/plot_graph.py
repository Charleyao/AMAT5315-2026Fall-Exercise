#!/usr/bin/env python3
"""Draw the AD ASIA tensor network with only T left open.

The picture is a factor graph / tensor network for the AD query
(A = 0, D = 0).  A and D are clamped by delta factors; S, L, B, E and X are
summed internally; T is the single open output edge.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "graphs.svg"

# Variable positions (x, y).
VARIABLES = {
    "A": (0.0, 2.7),
    "T": (2.1, 2.7),
    "S": (2.1, 1.2),
    "L": (4.2, 2.7),
    "B": (4.2, 1.2),
    "E": (6.2, 2.7),
    "X": (7.7, 2.7),
    "D": (7.7, 1.2),
}

# Factor positions (x, y) and their incident variables.
FACTORS = [
    ("f0", "P(A)", (0.0, 3.9), ["A"]),
    ("f1", "P(T|A)", (1.05, 2.7), ["T", "A"]),
    ("f2", "P(S)", (2.1, 0.35), ["S"]),
    ("f3", "P(L|S)", (3.15, 1.95), ["L", "S"]),
    ("f4", "P(B|S)", (3.15, 1.2), ["B", "S"]),
    ("f5", "P(E|T,L)", (5.2, 2.7), ["E", "T", "L"]),
    ("f6", "P(X|E)", (6.95, 2.7), ["X", "E"]),
    ("f7", "P(D|E,B)", (5.85, 1.2), ["D", "E", "B"]),
]
EVIDENCE = [
    ("eA", "δ(A=0)", (0.0, 1.75), "A"),
    ("eD", "δ(D=0)", (8.55, 1.2), "D"),
]


def draw() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 6.4))
    ax.set_xlim(-1.2, 9.7)
    ax.set_ylim(-0.9, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Edges first so nodes cover their endpoints.
    for _, _, position, variables in FACTORS:
        for variable in variables:
            vx, vy = VARIABLES[variable]
            ax.plot(
                [position[0], vx],
                [position[1], vy],
                color="#8a96a8",
                linewidth=1.6,
                zorder=1,
            )
    for _, _, position, variable in EVIDENCE:
        vx, vy = VARIABLES[variable]
        ax.plot(
            [position[0], vx],
            [position[1], vy],
            color="#c0392b",
            linewidth=2.0,
            linestyle=(0, (4, 2)),
            zorder=1,
        )

    # Factor nodes (tensor cores).
    for name, label, (x, y), _ in FACTORS:
        ax.add_patch(
            Rectangle(
                (x - 0.24, y - 0.24),
                0.48,
                0.48,
                facecolor="#dbe9f6",
                edgecolor="#2c5d8a",
                linewidth=1.5,
                zorder=3,
            )
        )
        ax.text(x, y + 0.36, name, ha="center", va="bottom", fontsize=8, color="#2c5d8a")
        ax.text(x, y, label, ha="center", va="center", fontsize=7.2)

    # Evidence delta factors.
    for name, label, (x, y), _ in EVIDENCE:
        ax.add_patch(
            Rectangle(
                (x - 0.24, y - 0.24),
                0.48,
                0.48,
                facecolor="#f6d6d2",
                edgecolor="#a93226",
                linewidth=1.5,
                zorder=3,
            )
        )
        if name == "eA":
            ax.text(x, y - 0.36, name, ha="center", va="top", fontsize=8, color="#a93226")
        else:
            ax.text(x, y + 0.36, name, ha="center", va="bottom", fontsize=8, color="#a93226")
        ax.text(x, y, label, ha="center", va="center", fontsize=7.0)

    # Variable nodes (tensor indices).
    for variable, (x, y) in VARIABLES.items():
        if variable == "T":
            facecolor = "#f7c948"
            edgecolor = "#8a6d00"
            linewidth = 3.0
        elif variable in {"A", "D"}:
            facecolor = "#d5d8dc"
            edgecolor = "#566573"
            linewidth = 2.0
        else:
            facecolor = "#ffffff"
            edgecolor = "#34495e"
            linewidth = 1.6
        ax.add_patch(
            Circle(
                (x, y),
                0.30,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                zorder=4,
            )
        )
        ax.text(x, y, variable, ha="center", va="center", fontsize=12, weight="bold", zorder=5)

    # Clamped annotations.
    ax.text(0.0, 2.12, "clamped A=0", ha="center", va="top", fontsize=8.5, color="#566573")
    ax.text(8.55, 0.82, "clamped D=0", ha="center", va="top", fontsize=8.5, color="#a93226")

    # The single open output edge.
    arrow = FancyArrowPatch(
        (2.1, 3.0),
        (2.1, 4.25),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=3.0,
        color="#b77900",
        zorder=2,
    )
    ax.add_patch(arrow)
    ax.text(
        2.25,
        4.38,
        "open output  T",
        ha="left",
        va="center",
        fontsize=11,
        weight="bold",
        color="#8a6d00",
    )
    ax.text(
        2.1,
        3.62,
        "query\n(index left uncontracted)",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#8a6d00",
    )

    ax.text(
        -1.05,
        5.35,
        "AD tuberculosis-query tensor network",
        ha="left",
        va="top",
        fontsize=15,
        weight="bold",
    )
    ax.text(
        -1.05,
        5.02,
        "A=0 and D=0 are clamped by delta factors; S, L, B, E and X are summed; "
        "only T remains open.",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#4d5656",
    )

    legend = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#dbe9f6",
               markeredgecolor="#2c5d8a", markersize=12, label="original UAI factor"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#f6d6d2",
               markeredgecolor="#a93226", markersize=12, label="evidence delta factor"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#ffffff",
               markeredgecolor="#34495e", markersize=12, label="internal variable (summed)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#d5d8dc",
               markeredgecolor="#566573", markersize=12, label="observed variable"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#f7c948",
               markeredgecolor="#8a6d00", markersize=12, label="open output T"),
    ]
    ax.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=5,
        frameon=False,
        fontsize=8.5,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    draw()
