#!/usr/bin/env python3
"""Plot the enumerated energies saved by `tnsample --mode gadgets`.

Reads `<out>/run.json` and writes one energy-landscape bar chart per gate plus
the sample circuit.

Usage:
    python plot_gadgets.py [runs/gadgets/run.json] [artifacts/gadgets.png]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    run_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/gadgets/run.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("artifacts/gadgets.png")

    report = json.loads(run_path.read_text())
    panels = [(g["name"], g["states"], g["ground_state_energy"]) for g in report["gates"]]
    panels.append(
        (
            report["circuit"]["name"],
            report["circuit"]["states"],
            report["circuit"]["ground_state_energy"],
        )
    )

    ncols = 4
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.1 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, states, ground) in zip(axes, panels):
        energies = [s["energy"] for s in states]
        x = np.arange(len(energies))
        colors = ["#2a9d8f" if e == ground else "#e76f51" for e in energies]
        ax.bar(x, energies, color=colors)
        ax.axhline(ground, color="black", linestyle="--", linewidth=1.0,
                   label=f"ground = {ground:g}")
        ax.set_title(f"{name} ({len(energies)} states)")
        ax.set_xlabel("state index")
        ax.set_ylabel("energy")
        ax.legend(fontsize=8)

    for ax in axes[len(panels):]:
        ax.axis("off")

    fig.suptitle(
        "tnsample --mode gadgets: gate and circuit energy landscapes "
        f"(seed {report['seed']})"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
