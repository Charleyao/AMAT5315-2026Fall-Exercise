#!/usr/bin/env python3
"""Plot the energies of a saved `tnsample --mode sample` run.

Panel (a) is the histogram of sampled energies; panel (b) is the running mean
energy as the samples accumulate.  The reported minimum and mean are marked.

Usage:
    python plot_samples.py [runs/f15_sample/run.json] [artifacts/samples.png]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    run_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/f15_sample/run.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("artifacts/samples.png")

    report = json.loads(run_path.read_text())
    energies = np.array([sample["energy"] for sample in report["samples"]], dtype=float)
    mean = float(energies.mean())
    minimum = float(energies.min())
    maximum = float(energies.max())
    running = np.cumsum(energies) / np.arange(1, len(energies) + 1)

    fig, (ax_hist, ax_trace) = plt.subplots(
        1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.1, 1]}
    )

    ax_hist.hist(energies, bins=min(40, max(5, len(energies) // 10)),
                 color="#4c72b0", edgecolor="black", linewidth=0.5)
    ax_hist.axvline(minimum, color="#2a9d8f", linestyle="--", linewidth=1.5,
                    label=f"sample minimum = {minimum:g}")
    ax_hist.axvline(mean, color="#e76f51", linestyle="--", linewidth=1.5,
                    label=f"sample mean = {mean:.3f}")
    ax_hist.set_xlabel("energy")
    ax_hist.set_ylabel("count")
    ax_hist.set_title(
        f"(a) Sampled energies ({len(energies)} draws, seed {report['seed']})"
    )
    ax_hist.legend(fontsize=9)

    ax_trace.plot(np.arange(1, len(energies) + 1), running, color="#4c72b0", linewidth=1.5)
    ax_trace.axhline(mean, color="#e76f51", linestyle="--", linewidth=1.0,
                     label=f"final mean = {mean:.3f}")
    ax_trace.set_xlabel("sample index")
    ax_trace.set_ylabel("running mean energy")
    ax_trace.set_title("(b) Running mean energy")
    ax_trace.grid(alpha=0.25)
    ax_trace.legend(fontsize=9)

    beta = report["parameters"].get("beta")
    model = report["model"]
    fig.suptitle(
        f"tnsample --mode sample: {model['kind']} model, "
        f"beta={beta}, range [{minimum:g}, {maximum:g}]"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
