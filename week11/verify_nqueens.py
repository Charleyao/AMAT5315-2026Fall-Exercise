#!/usr/bin/env python3
"""Independently verify a saved N-queens run.

* plan:  checks the serialized binary tree, that every label is drawn once,
         and recomputes `tc`/`sc`.
* count: brute-forces the N-queens count and compares it with `board_count`.
* sample: checks every sampled board is valid, matches its `rows`/`bits`, and
          compares `board_count` with the brute-force count.

Usage:
    python verify_nqueens.py runs/nq8_count/run.json
"""

import json
import math
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def brute_count(n, limit=14):
    if n > limit:
        return None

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


def valid_rows(rows, n):
    if len(rows) != n or any(column < 0 or column >= n for column in rows):
        return False
    if len(set(rows)) != n:
        return False
    for i in range(n):
        for j in range(i + 1, n):
            if abs(rows[i] - rows[j]) == j - i:
                return False
    return True


def count_from_json(value):
    if isinstance(value, str):
        return int(value)
    return int(value)


def check_plan(report):
    plan = report["plan"]
    nodes = plan["nodes"]
    n = plan["num_vars"]
    leaves = [node for node in nodes if node["kind"] == "leaf"]
    internal = [node for node in nodes if node["kind"] == "internal"]
    assert len(internal) == len(leaves) - 1
    root = nodes[plan["root"]]
    assert root["output"] == [], root

    drawn = []
    for node in nodes:
        drawn.extend(node["summed"])
        if node["kind"] == "internal":
            assert node["left"] < node["id"] and node["right"] < node["id"]
    drawn.sort()
    assert drawn == list(range(n)), (drawn, n)

    costs = []
    for node in internal:
        union = set(nodes[node["left"]]["output"]) | set(nodes[node["right"]]["output"])
        costs.append(len(union))
    tc = (
        math.log2(sum(2.0**cost for cost in costs))
        if costs
        else float(len(root["summed"]))
    )
    sc = max((len(node["output"]) for node in nodes), default=0)
    return tc, sc


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/nq8_count/run.json")
    report = load(path)
    mode = report.get("mode")
    network = report["network"]
    assert network["kind"] == "nqueens", network["kind"]
    n = network["n"]
    print(f"{path}  mode={mode}  n={n}  seed={report.get('seed')}")

    if mode == "plan":
        tc, sc = check_plan(report)
        assert abs(tc - report["plan"]["tc"]) < 1e-9, (tc, report["plan"]["tc"])
        assert abs(sc - report["plan"]["sc"]) < 1e-9, (sc, report["plan"]["sc"])
        print(f"  plan ok: tc={tc}, sc={sc}, num_vars={network['num_vars']}")
        return

    exact = brute_count(n)
    if exact is None:
        print(f"  (n={n} exceeds the brute-force limit; skipped exact count)")
        return
    saved = count_from_json(report["board_count"])
    assert saved == exact, (saved, exact)
    print(f"  exact N-queens count = {exact}")

    if mode == "count":
        print("  count ok")
        return

    if mode == "sample":
        samples = report["samples"]
        assert len(samples) == report["summary"]["num_samples"]
        seen = set()
        for sample in samples:
            rows = sample["rows"]
            bits = sample["bits"]
            assert valid_rows(rows, n), rows
            assert len(bits) == n * n
            for r in range(n):
                for c in range(n):
                    expected = 1 if rows[r] == c else 0
                    assert bits[r * n + c] == expected, (r, c, bits[r * n + c])
            seen.add(tuple(rows))
        print(f"  {len(samples)} valid samples, {len(seen)} distinct boards")
        return

    raise SystemExit(f"unsupported mode {mode!r}")


if __name__ == "__main__":
    main()
