#!/usr/bin/env python3
"""Plot Promedus_14 contraction orders, BP trace and marginal comparison."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
EVIDENCE = ROOT / "evidence"
QUERY = [59, 102, 139]


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path}; run the Promedus benchmark first")
    return json.loads(path.read_text())


def parse_mar() -> list[list[float]]:
    tokens = (ROOT / "promedus/Promedus_14.uai.MAR").read_text().split()
    assert tokens[0] == "MAR"
    n = int(tokens[1])
    cursor = 2
    marginals = []
    for _ in range(n):
        states = int(tokens[cursor])
        cursor += 1
        marginals.append([float(tokens[cursor + i]) for i in range(states)])
        cursor += states
    return marginals


def plot_orders() -> None:
    comparison = load(ART / "promedus-exact-comparison.json")
    g_scalar = load(ART / "promedus-greedy/complexity-scalar.json")
    g_query = load(ART / "promedus-greedy/complexity-query.json")
    t_scalar = load(ART / "promedus-treesa/complexity-scalar.json")
    t_query = load(ART / "promedus-treesa/complexity-query.json")
    greedy = comparison["greedy"]
    treesa = comparison["treesa"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)

    ax = axes[0, 0]
    labels = ["Greedy\nscalar", "Greedy\nquery", "TreeSA\nscalar", "TreeSA\nquery"]
    works = [
        greedy["scalar_work"],
        greedy["query_work"],
        treesa["scalar_work"],
        treesa["query_work"],
    ]
    colors = ["#d95f02", "#fc8d62", "#1b9e77", "#66c2a5"]
    bars = ax.bar(labels, works, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(min(works) * 0.5, max(works) * 4.0)
    for bar, value in zip(bars, works):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.20,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=15,
        )
    ax.set_ylabel("arithmetic work (log scale)")
    ax.set_title("Independently recounted contraction work")
    ax.grid(axis="y", which="both", alpha=0.25)

    ax = axes[0, 1]
    largest = [
        greedy["scalar_largest_tensor_size"],
        greedy["query_largest_tensor_size"],
        treesa["scalar_largest_tensor_size"],
        treesa["query_largest_tensor_size"],
    ]
    bars = ax.bar(labels, largest, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(min(largest) * 0.5, max(largest) * 4.0)
    for bar, value in zip(bars, largest):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.20,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=15,
        )
    ax.set_ylabel("entries (log scale)")
    ax.set_title("Largest generated tensor")
    ax.grid(axis="y", which="both", alpha=0.25)

    ax = axes[1, 0]
    for name, data, color in (
        ("Greedy", g_scalar, "#d95f02"),
        ("TreeSA", t_scalar, "#1b9e77"),
    ):
        costs = np.maximum(np.array([step["cost"] for step in data["steps"]], dtype=float), 1)
        ax.semilogy(np.arange(len(costs)), costs, color=color, linewidth=1.3, label=name)
    ax.set_xlabel("pairwise step")
    ax.set_ylabel("pair cost (log scale)")
    ax.set_title("Scalar-plan per-step costs")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    for name, data, color in (
        ("Greedy", g_scalar, "#d95f02"),
        ("TreeSA", t_scalar, "#1b9e77"),
    ):
        costs = np.array([step["cost"] for step in data["steps"]], dtype=float)
        cumulative = np.cumsum(costs)
        ax.semilogy(np.arange(len(cumulative)), np.maximum(cumulative, 1), color=color, linewidth=1.3, label=name)
    ax.set_xlabel("pairwise step")
    ax.set_ylabel("cumulative work (log scale)")
    ax.set_title("Scalar-plan cumulative work")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)

    fig.suptitle(
        "Promedus_14: actual Greedy and time-optimized TreeSA contraction orders",
        fontsize=14,
    )
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    out = EVIDENCE / "promedus_orders.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def plot_bp() -> None:
    bp = load(ART / "promedus-bp/run.json")
    exact = np.array(bp["selected_query"]["exact_marginals"], dtype=float)
    sweeps = np.array([row["sweep"] for row in bp["history"]], dtype=float)
    residuals = np.maximum(
        np.array([row["residual"] for row in bp["history"]], dtype=float), 1e-16
    )
    errors = []
    for row in bp["history"]:
        sweep_error = 0.0
        for index, variable in enumerate(QUERY):
            bp_values = np.array(row["query_beliefs"][str(variable)], dtype=float)
            sweep_error = max(sweep_error, float(np.max(np.abs(bp_values - exact[index]))))
        errors.append(max(sweep_error, 1e-16))
    errors = np.array(errors)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    ax = axes[0]
    ax.semilogy(sweeps, residuals, color="#7570b3", linewidth=1.4)
    ax.axhline(bp["settings"]["tolerance"], color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("sweep")
    ax.set_ylabel("max |F(m)-m|")
    ax.set_title(
        "Undamped residual\n"
        f"final {bp['final_residual']:.3e}, converged={bp['converged']}"
    )
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1]
    ax.semilogy(sweeps, errors, color="#d95f02", linewidth=1.4)
    ax.axhline(bp["settings"]["tolerance"], color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("sweep")
    ax.set_ylabel("max selected-query error")
    ax.set_title(
        "Selected-query error vs exact\n"
        f"final {bp['selected_query']['max_abs_error']:.3e}"
    )
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[2]
    positions = np.arange(len(QUERY))
    width = 0.36
    bp_yes = [bp["selected_query"]["bp_marginals"][i][0] for i in range(len(QUERY))]
    ex_yes = [exact[i][0] for i in range(len(QUERY))]
    ax.bar(positions - width / 2, bp_yes, width, label="BP P(state=0)", color="#7570b3")
    ax.bar(
        positions + width / 2,
        ex_yes,
        width,
        label="exact P(state=0)",
        color="#b0b0b0",
        edgecolor="#555555",
    )
    ax.set_xticks(positions, [f"v{v}" for v in QUERY])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("P(state=0)")
    ax.set_title(
        "Final selected-query probabilities\n"
        f"{bp['convergence_status']}, {bp['accuracy_status']}"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Promedus_14 BP: damping 0.5, tolerance 1e-10, max 1000 sweeps",
        fontsize=14,
    )
    out = EVIDENCE / "promedus_bp.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def plot_marginals() -> None:
    mar = parse_mar()
    comparison = load(ART / "promedus-exact-comparison.json")
    greedy = load(ART / "promedus-greedy/run.json")
    treesa = load(ART / "promedus-treesa/run.json")
    bp = load(ART / "promedus-bp/run.json")
    published_yes = np.array([m[0] for m in mar], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    ax = axes[0]
    ax.plot(np.arange(len(mar)), published_yes, color="#999999", linewidth=0.8, label="published MAR P(state=0)")
    for variable in QUERY:
        ax.scatter(variable, mar[variable][0], color="#4c72b0", s=28, zorder=3)
        ax.scatter(variable, greedy["query_marginals"][str(variable)][0], color="#d95f02", marker="x", s=36, zorder=4)
        ax.scatter(variable, treesa["query_marginals"][str(variable)][0], color="#1b9e77", marker="+", s=44, zorder=4)
        ax.annotate(f"v{variable}", (variable, mar[variable][0]), textcoords="offset points", xytext=(3, 5), fontsize=7)
    ax.set_xlabel("variable ID")
    ax.set_ylabel("P(state=0)")
    ax.set_title("Published all-node MAR\nquery nodes highlighted")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    positions = np.arange(len(QUERY))
    width = 0.20
    series = [
        ("published", [mar[v][0] for v in QUERY], "#999999"),
        ("Greedy", [greedy["query_marginals"][str(v)][0] for v in QUERY], "#d95f02"),
        ("TreeSA", [treesa["query_marginals"][str(v)][0] for v in QUERY], "#1b9e77"),
        ("BP", [bp["selected_query"]["bp_marginals"][i][0] for i in range(len(QUERY))], "#7570b3"),
    ]
    for offset, (name, values, color) in zip(np.linspace(-1.5, 1.5, len(series)) * width, series):
        ax.bar(positions + offset, values, width, label=name, color=color)
    ax.set_xticks(positions, [f"v{v}" for v in QUERY])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("P(state=0)")
    ax.set_title("Selected-query marginals\npublished vs exact vs BP")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[2]
    names = [f"v{v}" for v in QUERY]
    exact_error = [
        max(
            abs(greedy["query_marginals"][str(v)][0] - mar[v][0]),
            abs(greedy["query_marginals"][str(v)][1] - mar[v][1]),
        )
        for v in QUERY
    ]
    bp_error = [bp["selected_query"]["errors"][i]["abs_error"][0] for i in range(len(QUERY))]
    x = np.arange(len(QUERY))
    width = 0.36
    ax.bar(x - width / 2, exact_error, width, label="exact vs published MAR", color="#1b9e77")
    ax.bar(x + width / 2, bp_error, width, label="BP vs exact", color="#7570b3")
    ax.set_yscale("log")
    ax.set_xticks(x, names)
    ax.set_ylabel("max absolute marginal error (log scale)")
    ax.set_title("Exact and BP marginal errors")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    fig.suptitle(
        "Promedus_14 marginal comparison: exact queries only three variables; BP computes all 414 beliefs",
        fontsize=13,
    )
    out = EVIDENCE / "promedus_marginals.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


def main() -> None:
    plot_orders()
    plot_bp()
    plot_marginals()


if __name__ == "__main__":
    main()
