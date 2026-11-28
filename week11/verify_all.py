#!/usr/bin/env python3
"""Verify every canonical saved run and regenerate the three main figures.

The verifiers use only the Python standard library.  The plotting scripts need
numpy and matplotlib; they are run with the week6 virtual-environment Python by
default.  Override with `PLOT_PYTHON=/path/to/python` if needed.

Usage:
    python3 verify_all.py
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT.parent / "week6" / ".venv" / "bin" / "python"
PLOT_PYTHON = Path(
    os.environ.get(
        "PLOT_PYTHON",
        str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable,
    )
)


def run(python, args):
    command = [str(python), *map(str, args)]
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    verify = sys.executable

    # ---------------------------------------------------------------- gadgets
    run(verify, ["verify.py", "runs/gadgets/run.json"])

    # --------------------------------------------------------- magnet runs
    magnet_runs = [
        "runs/l3_plan/run.json",
        "runs/l3_count/run.json",
        "runs/f6_count/run.json",
        "runs/f7_count/run.json",
        "runs/f15_count/run.json",
        "runs/f15_treesa/run.json",
        "runs/f15_sample_treesa/run.json",
        "runs/count_f15/run.json",
        "runs/sample_f15/run.json",
    ]
    for path in magnet_runs:
        run(verify, ["verify_magnet.py", path])

    # Factoring scale-up plans: both planners for k = 2..8.
    for k in range(2, 9):
        for order in ("greedy", "treesa"):
            run(verify, ["verify_magnet.py", f"runs/plan_k{k}_{order}/run.json"])

    # Factoring decode, evidence, and N=15 ground-state count.
    run(verify, ["verify_factoring.py"])

    # --------------------------------------------------------- N-queens runs
    run(verify, ["verify_nqueens_runs.py"])
    for path in [
        "runs/nq8_plan_t/run.json",
        "runs/nq_count_8/run.json",
        "runs/nq6_sample/run.json",
        "runs/nq8_sample/run.json",
    ]:
        run(verify, ["verify_nqueens.py", path])

    # --------------------------------------------------------- three figures
    run(PLOT_PYTHON, ["plot_gates.py", "runs/gadgets/run.json", "artifacts/gates.png"])
    run(PLOT_PYTHON, ["plot_factoring.py", "artifacts/factoring.png"])
    run(PLOT_PYTHON, ["plot_nqueens.py", "artifacts/nqueens.png"])

    for name in ("gates.png", "factoring.png", "nqueens.png"):
        path = ROOT / "artifacts" / name
        assert path.exists() and path.stat().st_size > 0, path
        print(f"figure ok: artifacts/{name} ({path.stat().st_size} bytes)")

    print("verified all canonical runs and the three main figures")


if __name__ == "__main__":
    main()
