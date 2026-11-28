#!/usr/bin/env python3
"""Plot Week 9 Part 4 BP residuals, marginal errors and final probabilities."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "bp.png"
CASES = {
    "prior": ("artifacts/bp-prior", "artifacts/prior", "#1b9e77"),
    "AD": ("artifacts/bp-AD", "artifacts/AD", "#d95f02"),
    "ADX": ("artifacts/bp-ADX", "artifacts/ADX", "#7570b3"),
}
VARIABLES = ["A", "T", "S", "L", "B", "E", "X", "D"]
TOLERANCE = 1e-10


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path}; run the Part 4 commands first")
    return json.loads(path.read_text())


def main() -> None:
    data = {
        case: {
            "bp": load(ROOT / bp_dir / "run.json"),
            "exact": load(ROOT / exact_dir / "run.json"),
            "color": color,
        }
        for case, (bp_dir, exact_dir, color) in CASES.items()
    }

    fig, axes = plt.subplots(3, 3, figsize=(18, 13), constrained_layout=True)

    for column, case in enumerate(CASES):
        bp = data[case]["bp"]
        color = data[case]["color"]
        history = bp["history"]
        sweeps = np.array([row["sweep"] for row in history], dtype=float)
        residuals = np.maximum(
            np.array([row["residual"] for row in history], dtype=float), 1e-16
        )
        errors = np.maximum(
            np.array([row["max_abs_marginal_error"] for row in history], dtype=float),
            1e-16,
        )

        ax = axes[0, column]
        ax.semilogy(sweeps, residuals, color=color, linewidth=1.6)
        ax.axhline(TOLERANCE, color="#555555", linestyle="--", linewidth=1.0,
                   label="tolerance 1e-10")
        ax.set_title(
            f"{case}: undamped residual\n"
            f"final {bp['final_residual']:.3e}, converged={bp['converged']}",
            fontsize=10,
        )
        ax.set_xlabel("sweep")
        ax.set_ylabel("max |F(m) - m|")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)

        ax = axes[1, column]
        ax.semilogy(sweeps, errors, color=color, linewidth=1.6)
        ax.axhline(TOLERANCE, color="#555555", linestyle="--", linewidth=1.0,
                   label="1e-10")
        ax.set_title(
            f"{case}: max |BP - exact| marginal\n"
            f"final {bp['verification']['max_abs_marginal_error']:.3e}, "
            f"{bp['accuracy_status']}",
            fontsize=10,
        )
        ax.set_xlabel("sweep")
        ax.set_ylabel("max absolute marginal error")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)

        ax = axes[2, column]
        bp_yes = [bp["marginals"][name][0] for name in VARIABLES]
        exact_yes = [data[case]["exact"]["marginals"][name][0] for name in VARIABLES]
        positions = np.arange(len(VARIABLES))
        width = 0.38
        ax.bar(positions - width / 2, bp_yes, width, label="BP P(yes)", color=color)
        ax.bar(
            positions + width / 2,
            exact_yes,
            width,
            label="exact P(yes)",
            color="#b0b0b0",
            edgecolor="#555555",
        )
        ax.set_xticks(positions, VARIABLES)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("P(state=0 yes)")
        ax.set_title(
            f"{case}: final probabilities\n"
            f"convergence_status={bp['convergence_status']}, "
            f"accuracy_status={bp['accuracy_status']}",
            fontsize=9.5,
        )
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False)

    fig.suptitle(
        "Week 9 Part 4: loopy BP convergence and accuracy (damping 0.5, tolerance 1e-10)",
        fontsize=14,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
