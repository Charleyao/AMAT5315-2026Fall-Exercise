#!/usr/bin/env python3
"""Two-panel summary of a saved `tnsample --mode gadgets` run.

Panel (a) shows every enumerated state of the seven gates; panel (b) shows all
16 states of the sample circuit.  A row is *valid* when its energy equals the
gate/circuit ground-state energy (the truth table is satisfied) and *invalid*
otherwise.

Usage:
    python plot_gates.py [runs/gadgets/run.json] [artifacts/gates.png]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

VALID_COLOR = "#2a9d8f"
INVALID_COLOR = "#e76f51"


def main():
    run_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/gadgets/run.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("artifacts/gates.png")

    report = json.loads(run_path.read_text())
    gates = report["gates"]
    circuit = report["circuit"]

    fig, (ax_gates, ax_circuit) = plt.subplots(
        1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.15, 1]}
    )

    # ---------------------------------------------------------------- panel (a)
    # One column per gate.  Small reproducible jitter keeps coincident states
    # (many gates have several rows at the same energy) visible.
    rng = np.random.default_rng(2026)
    valid_total = 0
    invalid_total = 0
    all_gate_energies = []

    for column, gate in enumerate(gates):
        ground = gate["ground_state_energy"]
        energies = np.array([state["energy"] for state in gate["states"]], dtype=float)
        all_gate_energies.extend(energies.tolist())
        valid = energies == ground
        valid_total += int(valid.sum())
        invalid_total += int((~valid).sum())

        x = column + rng.uniform(-0.20, 0.20, size=len(energies))
        # Valid rows: filled circles.  Invalid rows: crossed squares.
        ax_gates.scatter(
            x[valid],
            energies[valid],
            s=80,
            marker="o",
            color=VALID_COLOR,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ax_gates.scatter(
            x[~valid],
            energies[~valid],
            s=80,
            marker="s",
            color=INVALID_COLOR,
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        # Ground-energy level for this gate.
        ax_gates.hlines(
            ground, column - 0.34, column + 0.34, color="black", linestyle="--", linewidth=1.0
        )

    labels = [
        f"{gate['name']}\n({gate['ground_state_energy']:g})" for gate in gates
    ]
    ax_gates.set_xticks(range(len(gates)))
    ax_gates.set_xticklabels(labels)
    ax_gates.set_xlim(-0.6, len(gates) - 0.4)
    # Headroom keeps the legend clear of the highest invalid rows (energy 9).
    ax_gates.set_ylim(
        min(all_gate_energies) - 0.6, max(all_gate_energies) + 3.2
    )
    ax_gates.set_ylabel("energy")
    ax_gates.set_xlabel("gate (ground-state energy)")
    ax_gates.set_title("(a) Seven gates: every enumerated state")
    ax_gates.grid(axis="y", alpha=0.25)
    ax_gates.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=VALID_COLOR,
                markeredgecolor="black",
                markersize=9,
                label=f"valid / truth-table row ({valid_total})",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=INVALID_COLOR,
                markeredgecolor="black",
                markersize=9,
                label=f"invalid / violated row ({invalid_total})",
            ),
            Line2D([0], [0], color="black", linestyle="--", label="gate ground energy"),
        ],
        loc="upper left",
        fontsize=8,
        framealpha=0.95,
    )

    # ---------------------------------------------------------------- panel (b)
    states = circuit["states"]
    ground = circuit["ground_state_energy"]
    energies = np.array([state["energy"] for state in states], dtype=float)
    valid = energies == ground
    n_valid = int(valid.sum())
    n_invalid = int((~valid).sum())
    bit_labels = ["".join(str(bit) for bit in state["bits"]) for state in states]

    ax_circuit.bar(
        np.arange(len(states)),
        energies,
        color=[VALID_COLOR if is_valid else INVALID_COLOR for is_valid in valid],
        edgecolor="black",
        linewidth=0.5,
    )
    ax_circuit.axhline(
        ground, color="black", linestyle="--", linewidth=1.0, label=f"ground = {ground:g}"
    )
    # Headroom keeps the legend and the valid-row note clear of the energy-9 bars.
    ax_circuit.set_ylim(min(energies) - 0.8, max(energies) + 2.8)
    ax_circuit.set_xticks(np.arange(len(states)))
    ax_circuit.set_xticklabels(bit_labels, rotation=90, fontsize=8, family="monospace")
    ax_circuit.set_xlabel("state  (a b t out)")
    ax_circuit.set_ylabel("energy")
    ax_circuit.set_title(
        "(b) Circuit AND(a,b,t)+NOT(t,out)+SET1(out): all 16 states"
    )
    ax_circuit.grid(axis="y", alpha=0.25)
    ax_circuit.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=VALID_COLOR,
                markeredgecolor="black",
                markersize=9,
                label=f"valid / satisfied ({n_valid})",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=INVALID_COLOR,
                markeredgecolor="black",
                markersize=9,
                label=f"invalid / violated ({n_invalid})",
            ),
            Line2D([0], [0], color="black", linestyle="--", label=f"ground = {ground:g}"),
        ],
        loc="upper right",
        fontsize=8,
        framealpha=0.95,
    )

    # The three satisfying circuit rows, stated explicitly on the figure.
    satisfying = ", ".join(bit for bit, is_valid in zip(bit_labels, valid) if is_valid)
    ax_circuit.text(
        0.02,
        0.98,
        f"valid rows: {satisfying}",
        transform=ax_circuit.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )

    fig.suptitle(
        "tnsample --mode gadgets: valid vs invalid truth-table rows "
        f"(XOR minimized over w; seed {report['seed']})"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
