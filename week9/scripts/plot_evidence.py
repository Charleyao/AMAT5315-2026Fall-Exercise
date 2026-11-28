#!/usr/bin/env python3
"""Plot the Part 2 evidence figures from the Rust run.json artifacts.

Outputs:
  evidence/posteriors.png  -- contraction marginals with enumeration overlay
  evidence/joint.png       -- T,L joint, product of marginals, and dependence
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EVIDENCE = ROOT / "evidence"
CASES = ("prior", "AD", "ADX")
VARIABLES = ("A", "T", "S", "L", "B", "E", "X", "D")


def load_runs() -> dict[str, dict]:
    runs = {}
    for case in CASES:
        path = ARTIFACTS / case / "run.json"
        if not path.exists():
            raise SystemExit(f"missing {path}; run the infer commands first")
        runs[case] = json.loads(path.read_text())
    return runs


def enumerate_marginals(run: dict) -> list[list[float]]:
    """Recount the saved factor model in Python for the enumeration overlay."""
    variables = run["model"]["variables"]
    n = run["model"]["num_variables"]
    dims = [0] * n
    for item in variables:
        dims[item["id"]] = item["cardinality"]
    factors = run["model"]["factors"]
    observations = {item["id"]: item["state"] for item in run["observation_list"]}

    marginals = [[0.0] * dim for dim in dims]
    mass = 0.0
    for code in range(math.prod(dims)):
        assignment = [0] * n
        remainder = code
        for variable in range(n):
            assignment[variable] = remainder % dims[variable]
            remainder //= dims[variable]
        if any(assignment[variable] != state for variable, state in observations.items()):
            continue
        weight = 1.0
        for factor in factors:
            index = 0
            for position, variable in enumerate(factor["vars"]):
                stride = math.prod(dims[later] for later in factor["vars"][position + 1 :])
                index += assignment[variable] * stride
            weight *= factor["values_uai_row_major"][index]
        mass += weight
        for variable in range(n):
            marginals[variable][assignment[variable]] += weight
    if not math.isfinite(mass) or mass <= 0.0:
        raise SystemExit(f"invalid enumeration mass {mass}")
    return [[value / mass for value in row] for row in marginals]


def plot_posteriors(runs: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.4), constrained_layout=True)
    image = None
    max_diff = 0.0
    for ax, case in zip(axes, CASES):
        contraction = np.array(
            [runs[case]["marginals"][name] for name in VARIABLES], dtype=float
        )
        enumeration = np.array(
            [enumerate_marginals(runs[case])[variable] for variable in range(len(VARIABLES))],
            dtype=float,
        )
        case_diff = float(np.max(np.abs(contraction - enumeration)))
        max_diff = max(max_diff, case_diff)
        image = ax.imshow(contraction, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        for row in range(contraction.shape[0]):
            for column in range(contraction.shape[1]):
                value = contraction[row, column]
                color = "white" if value < 0.55 else "black"
                ax.text(
                    column,
                    row,
                    f"{value:.4f}\nE {enumeration[row, column]:.4f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8.2,
                    linespacing=0.95,
                )
        ax.set_xticks([0, 1], ["yes (state 0)", "no (state 1)"])
        ax.set_yticks(range(len(VARIABLES)), VARIABLES)
        ax.set_title(
            f"{case}: mass {runs[case]['evidence_mass']:.6g}\n"
            f"max |C − E| = {case_diff:.1e}",
            fontsize=10,
        )
        ax.set_xlabel("node state")
    axes[0].set_ylabel("node")
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.82, label="contraction P(node state | evidence)")
    fig.suptitle(
        "ASIA node marginals: tenferro contraction (top) with exhaustive enumeration overlay (E)",
        fontsize=13,
    )
    fig.text(
        0.5,
        -0.02,
        f"Each cell: contraction top, enumeration bottom. Overall max |contraction − enumeration| = {max_diff:.2e}.",
        ha="center",
        va="top",
        fontsize=8.5,
        color="#4d5656",
    )
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / "posteriors.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def plot_joint(runs: dict[str, dict]) -> None:
    max_probability = max(
        max(max(row) for row in runs[case]["joint_T_L"]) for case in CASES
    )
    max_dependence = max(
        runs[case]["dependence_T_L_max_abs"] for case in CASES
    )

    fig, axes = plt.subplots(3, 3, figsize=(13.0, 11.2), constrained_layout=True)
    for row, case in enumerate(CASES):
        joint = np.array(runs[case]["joint_T_L"], dtype=float)
        marginals = runs[case]["marginals"]
        t_marginal = np.array(marginals["T"], dtype=float)
        l_marginal = np.array(marginals["L"], dtype=float)
        product = np.outer(t_marginal, l_marginal)
        dependence = joint - product

        for column, (title, data, diverging) in enumerate(
            (
                ("joint P(T,L)", joint, False),
                ("product P(T) P(L)", product, False),
                (f"dependence = joint − product", dependence, True),
            )
        ):
            ax = axes[row, column]
            if diverging:
                limit = max(max_dependence, 1e-12)
                image = ax.imshow(
                    data,
                    cmap="coolwarm",
                    vmin=-limit,
                    vmax=limit,
                    aspect="auto",
                )
                threshold = limit * 1e-6
            else:
                image = ax.imshow(
                    data,
                    cmap="magma",
                    vmin=0.0,
                    vmax=max_probability,
                    aspect="auto",
                )
                threshold = 0.0
            for ti in range(2):
                for li in range(2):
                    value = data[ti, li]
                    if diverging:
                        # Dark red/blue extremes need white text; values near
                        # zero sit on a pale background and need black text.
                        text_color = "white" if abs(value) > 0.55 * limit else "black"
                    else:
                        # magma is dark at low probability and pale at high
                        # probability.
                        text_color = "white" if value < 0.5 * max_probability else "black"
                    label = (
                        f"{value:+.4f}" if diverging and abs(value) > threshold else f"{value:.4f}"
                    )
                    ax.text(
                        li,
                        ti,
                        label,
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=10,
                    )
            ax.set_xticks([0, 1], ["L yes (0)", "L no (1)"])
            ax.set_yticks([0, 1], ["T yes (0)", "T no (1)"])
            ax.set_title(
                f"{case}: {title}" if column else f"{case}: {title}",
                fontsize=10.5,
            )
            fig.colorbar(image, ax=ax, shrink=0.78)
        axes[row, 0].set_ylabel("T state")

    fig.suptitle(
        "T,L dependence: joint marginal minus the product of individual marginals",
        fontsize=13,
    )
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / "joint.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    runs = load_runs()
    plot_posteriors(runs)
    plot_joint(runs)


if __name__ == "__main__":
    main()
