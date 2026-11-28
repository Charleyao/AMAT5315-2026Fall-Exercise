#!/usr/bin/env python3
"""Plot the Part 2 evidence figures from the Rust run.json artifacts.

Outputs:
  evidence/posteriors.png  -- all eight node marginals for prior, AD and ADX
  evidence/joint.png       -- T,L joint, product of marginals, and dependence
"""

from __future__ import annotations

import json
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


def plot_posteriors(runs: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0), constrained_layout=True)
    image = None
    for ax, case in zip(axes, CASES):
        data = np.array(
            [runs[case]["marginals"][name] for name in VARIABLES], dtype=float
        )
        image = ax.imshow(data, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
        for row in range(data.shape[0]):
            for column in range(data.shape[1]):
                value = data[row, column]
                color = "white" if value < 0.55 else "black"
                ax.text(
                    column,
                    row,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                )
        ax.set_xticks([0, 1], ["yes (state 0)", "no (state 1)"])
        ax.set_yticks(range(len(VARIABLES)), VARIABLES)
        ax.set_title(
            f"{case}: evidence mass {runs[case]['evidence_mass']:.6g}",
            fontsize=11,
        )
        ax.set_xlabel("node state")
    axes[0].set_ylabel("node")
    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.82, label="P(node state | evidence)")
    fig.suptitle(
        "ASIA node marginals: exhaustive enumeration and tenferro contraction agree",
        fontsize=13,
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
