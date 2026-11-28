#!/usr/bin/env python3
"""Verify the saved N-queens count/sample runs and write the figure evidence.

* Counts N=4..10 from `runs/nq_count_<n>` against an independent brute force.
* N=6 sample run: every board valid, frequency of each of the 4 boards, and a
  chi-square check against the uniform distribution.
* N=8 sample run: every board valid, number of distinct boards drawn.

Writes `nqueens_evidence.json` for the plotting script.
"""

import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
EVIDENCE = ROOT / "nqueens_evidence.json"


def load(path):
    return json.loads(Path(path).read_text())


def brute_count(n):
    def recurse(row, columns, diagonal1, diagonal2):
        if row == n:
            return 1
        total = 0
        for column in range(n):
            first = 1 << (row + column)
            second = 1 << (row - column + n - 1)
            if columns & (1 << column) or diagonal1 & first or diagonal2 & second:
                continue
            total += recurse(
                row + 1,
                columns | (1 << column),
                diagonal1 | first,
                diagonal2 | second,
            )
        return total

    return recurse(0, 0, 0, 0)


def valid_board(rows, bits, n):
    if len(rows) != n or any(column < 0 or column >= n for column in rows):
        return False
    if len(set(rows)) != n:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if abs(rows[i] - rows[j]) == j - i:
                return False
    if len(bits) != n * n:
        return False
    for r in range(n):
        for c in range(n):
            if bits[r * n + c] != (1 if rows[r] == c else 0):
                return False
    return True


def sample_boards(report):
    n = report["network"]["n"]
    boards = []
    for sample in report["samples"]:
        rows = sample["rows"]
        bits = sample["bits"]
        assert valid_board(rows, bits, n), (n, rows)
        boards.append(tuple(rows))
    return boards


def main():
    ns = list(range(4, 11))
    tnsample_counts = []
    brute_counts = []
    sc = []
    tc = []
    for n in ns:
        report = load(RUNS / f"nq_count_{n}/run.json")
        assert report["mode"] == "count"
        assert report["network"]["kind"] == "nqueens"
        assert report["network"]["n"] == n
        saved = report["board_count"]
        if isinstance(saved, str):
            saved = int(saved)
        exact = brute_count(n)
        assert saved == exact, (n, saved, exact)
        tnsample_counts.append(saved)
        brute_counts.append(exact)
        sc.append(report["plan"]["sc"])
        tc.append(report["plan"]["tc"])
        print(f"N={n}: tnsample={saved}, brute force={exact}, sc={sc[-1]}, tc={tc[-1]:.3f}")

    # ---------------------------------------------------------- N=6 sample
    n6 = load(RUNS / "nq6_sample/run.json")
    assert n6["mode"] == "sample"
    assert n6["network"]["n"] == 6
    boards6 = sample_boards(n6)
    counts6 = Counter(boards6)
    board_count6 = int(n6["board_count"])
    assert len(counts6) == board_count6 == 4, (len(counts6), board_count6)
    draws6 = len(boards6)
    expected6 = 1.0 / board_count6
    frequencies = []
    chi2 = 0.0
    for rows, count in sorted(counts6.items()):
        frequency = count / draws6
        chi2 += (count - draws6 * expected6) ** 2 / (draws6 * expected6)
        frequencies.append(
            {
                "rows": list(rows),
                "count": count,
                "frequency": frequency,
            }
        )
    max_deviation = max(abs(f["frequency"] - expected6) for f in frequencies)
    # 3 degrees of freedom, 5% critical value 7.815.
    assert chi2 < 7.815, chi2
    print(
        f"N=6 sample: {draws6} draws, 4 boards, "
        f"chi2={chi2:.3f}, max|freq-0.25|={max_deviation:.4f}"
    )

    # ---------------------------------------------------------- N=8 sample
    n8 = load(RUNS / "nq8_sample/run.json")
    assert n8["mode"] == "sample"
    assert n8["network"]["n"] == 8
    boards8 = sample_boards(n8)
    board_count8 = int(n8["board_count"])
    assert board_count8 == 92
    distinct8 = len(set(boards8))
    # With 200 draws the sample cannot be expected to cover all 92 boards;
    # compare with the coupon-collector expectation instead of requiring 92.
    expected_distinct8 = board_count8 * (
        1.0 - (1.0 - 1.0 / board_count8) ** len(boards8)
    )
    assert abs(distinct8 - expected_distinct8) <= 10.0, (
        distinct8,
        expected_distinct8,
    )
    print(
        f"N=8 sample: {len(boards8)} draws, {distinct8}/{board_count8} distinct "
        f"boards (expected {expected_distinct8:.1f})"
    )

    evidence = {
        "seed": 2026,
        "order": "treesa",
        "counts": {
            "n": ns,
            "tnsample": tnsample_counts,
            "brute_force": brute_counts,
            "sc": sc,
            "tc": tc,
        },
        "n6_sample": {
            "run": "runs/nq6_sample/run.json",
            "num_samples": draws6,
            "board_count": board_count6,
            "expected_frequency": expected6,
            "max_abs_deviation": max_deviation,
            "chi2": chi2,
            "chi2_5pct_critical_3dof": 7.815,
            "frequencies": frequencies,
        },
        "n8_sample": {
            "run": "runs/nq8_sample/run.json",
            "num_samples": len(boards8),
            "board_count": board_count8,
            "distinct_boards": distinct8,
            "expected_distinct_boards": expected_distinct8,
            "all_boards_valid": True,
        },
    }
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"wrote {EVIDENCE}")


if __name__ == "__main__":
    main()
