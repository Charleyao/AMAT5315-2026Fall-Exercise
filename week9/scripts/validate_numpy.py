#!/usr/bin/env python3
"""Independent NumPy cross-check of the tenferro Part 2 validations.

Reads the Rust-produced ``artifacts/validation.json``, recomputes matrix
multiplication, tr(AB) and the three-spin Ising ring with NumPy only, enforces
absolute error < 1e-12, and writes ``artifacts/validation_numpy.json``.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUST_PATH = ROOT / "artifacts" / "validation.json"
OUT_PATH = ROOT / "artifacts" / "validation_numpy.json"
THRESHOLD = 1e-12


def ising_ring(beta: float = 0.5, j: float = 1.0) -> dict[str, float]:
    """Enumerate all 2^3 spin configurations of a periodic three-spin ring."""
    spins = np.array([-1.0, 1.0], dtype=np.float64)
    configs = np.array(list(itertools.product(spins, repeat=3)), dtype=np.float64)
    energy = (
        configs[:, 0] * configs[:, 1]
        + configs[:, 1] * configs[:, 2]
        + configs[:, 2] * configs[:, 0]
    )
    weights = np.exp(beta * j * energy)
    z = float(weights.sum())
    return {
        "beta": beta,
        "j": j,
        "spins": 3,
        "partition_function": z,
        "free_energy": float(-np.log(z) / beta),
        "nearest_neighbor_correlation": float(
            np.sum(weights * configs[:, 0] * configs[:, 1]) / z
        ),
        "magnetization": float(np.sum(weights * configs[:, 0]) / z),
    }


def main() -> int:
    if not RUST_PATH.exists():
        print(
            f"missing {RUST_PATH}; run one of the infer commands first",
            file=sys.stderr,
        )
        return 2

    rust = json.loads(RUST_PATH.read_text())
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    b = np.array([[2.0, 0.0], [1.0, 2.0]], dtype=np.float64)
    ab = a @ b
    trace_ab = float(np.trace(ab))
    trace_einsum = float(np.einsum("ij,ji->", a, b))

    rust_ab = np.array(rust["matrix"]["ab_row_major"], dtype=np.float64)
    rust_trace = float(rust["matrix"]["tr_ab"])
    ab_error = float(np.max(np.abs(rust_ab - ab)))
    trace_error = abs(rust_trace - trace_ab)
    trace_einsum_error = abs(trace_einsum - trace_ab)

    ising = ising_ring()
    rust_ising = rust["ising_ring"]
    ising_errors = {
        key: abs(float(rust_ising[key]) - float(ising[key]))
        for key in (
            "partition_function",
            "free_energy",
            "nearest_neighbor_correlation",
            "magnetization",
        )
    }

    max_error = max(
        ab_error,
        trace_error,
        trace_einsum_error,
        *ising_errors.values(),
    )
    passed = max_error < THRESHOLD

    result = {
        "description": "Independent NumPy reference for the Part 2 tensor checks",
        "numpy_version": np.__version__,
        "matrix": {
            "a_row_major": a.tolist(),
            "b_row_major": b.tolist(),
            "ab_row_major": ab.tolist(),
            "trace_ab": trace_ab,
            "trace_ab_via_einsum": trace_einsum,
            "rust_ab_row_major": rust_ab.tolist(),
            "rust_trace_ab": rust_trace,
            "max_abs_error_ab": ab_error,
            "abs_error_trace_ab": trace_error,
            "abs_error_trace_einsum_vs_matmul": trace_einsum_error,
        },
        "ising_ring": {
            "numpy": ising,
            "rust": rust_ising,
            "abs_errors": ising_errors,
        },
        "threshold": THRESHOLD,
        "max_abs_error": max_error,
        "passed": passed,
        "rust_values_source": str(RUST_PATH.relative_to(ROOT)),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")

    print("NumPy independent cross-check")
    print(f"  AB (NumPy) = {ab.tolist()}")
    print(f"  tr(AB) (NumPy) = {trace_ab:.17f}")
    print(f"  max |AB_rust - AB_numpy| = {ab_error:.3e}")
    print(f"  |tr(AB)_rust - tr(AB)_numpy| = {trace_error:.3e}")
    print(f"  Ising Z (NumPy) = {ising['partition_function']:.17f}")
    print(
        "  Ising max absolute error = "
        f"{max(ising_errors.values()):.3e}"
    )
    print(f"  overall max absolute error = {max_error:.3e} (limit {THRESHOLD:.0e})")
    print(f"  result: {'PASS' if passed else 'FAIL'}")
    print(f"  wrote {OUT_PATH.relative_to(ROOT)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
