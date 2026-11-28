#!/usr/bin/env python3
"""Validate the downloaded Promedus_14 benchmark files."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "promedus"
EXPECTED = {
    "Promedus_14.uai": "f213b76a7f145a06f39daa9061408981dbd525e4ce2e5156edb83a7073d71349",
    "Promedus_14.uai.evid": "e345a4ebecf02cdd9fdaf42e7456afa5f6ecafa989b6a3c15ef525abe736a403",
    "Promedus_14.uai.PR": "d52ca345f79e79f0385f7bd91a3c2e3521eff165b3dcb7b29be1e56ca5f96dfc",
    "Promedus_14.uai.MAR": "06e3145bb59fd0a22af235af43bc7c45bee71a764647e152314bdded4f0d256f",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_uai(path: Path) -> tuple[int, list[int], list[list[int]], list[float]]:
    tokens = path.read_text().split()
    cursor = 0
    assert tokens[cursor] == "MARKOV"
    cursor += 1
    n = int(tokens[cursor])
    cursor += 1
    dims = [int(tokens[cursor + i]) for i in range(n)]
    cursor += n
    factors = int(tokens[cursor])
    cursor += 1
    scopes = []
    for _ in range(factors):
        arity = int(tokens[cursor])
        cursor += 1
        scopes.append([int(tokens[cursor + i]) for i in range(arity)])
        cursor += arity
    counts = []
    total_values = 0
    for scope in scopes:
        count = int(tokens[cursor])
        cursor += 1
        expected = math.prod(dims[v] for v in scope)
        if count != expected:
            raise SystemExit(f"factor count {count} != expected {expected}")
        counts.append(count)
        total_values += count
        cursor += count
    if cursor != len(tokens):
        raise SystemExit(f"UAI has {len(tokens) - cursor} trailing tokens")
    for scope in scopes:
        if len(set(scope)) != len(scope):
            raise SystemExit(f"repeated variable in scope {scope}")
        if any(v < 0 or v >= n for v in scope):
            raise SystemExit(f"out-of-range variable in scope {scope}")
    return n, dims, scopes, counts


def parse_evid(path: Path) -> list[tuple[int, int]]:
    tokens = path.read_text().split()
    count = int(tokens[0])
    if len(tokens) != 1 + 2 * count:
        raise SystemExit("evidence token count mismatch")
    return [(int(tokens[1 + 2 * i]), int(tokens[2 + 2 * i])) for i in range(count)]


def parse_pr(path: Path) -> float:
    tokens = path.read_text().split()
    if tokens[0] != "PR":
        raise SystemExit("PR header missing")
    return float(tokens[1])


def parse_mar(path: Path) -> list[list[float]]:
    tokens = path.read_text().split()
    if tokens[0] != "MAR":
        raise SystemExit("MAR header missing")
    n = int(tokens[1])
    cursor = 2
    marginals = []
    for _ in range(n):
        states = int(tokens[cursor])
        cursor += 1
        if states != 2:
            raise SystemExit(f"non-binary MAR entry: {states}")
        marginal = [float(tokens[cursor]), float(tokens[cursor + 1])]
        cursor += 2
        marginals.append(marginal)
    if cursor != len(tokens):
        raise SystemExit("MAR token count mismatch")
    return marginals


def main() -> int:
    checks = {}
    for name, expected in EXPECTED.items():
        path = DATA / name
        if not path.exists():
            raise SystemExit(f"missing {path}")
        actual = sha256(path)
        checks[f"sha256_{name}"] = {
            "expected": expected,
            "actual": actual,
            "pass": actual == expected,
        }

    n, dims, scopes, counts = parse_uai(DATA / "Promedus_14.uai")
    observations = parse_evid(DATA / "Promedus_14.uai.evid")
    published_pr = parse_pr(DATA / "Promedus_14.uai.PR")
    mar = parse_mar(DATA / "Promedus_14.uai.MAR")

    arity = {}
    for scope in scopes:
        arity[len(scope)] = arity.get(len(scope), 0) + 1
    checks.update(
        {
            "variables": n,
            "all_binary": all(d == 2 for d in dims),
            "factors": len(scopes),
            "factor_arity_counts": arity,
            "factor_values": sum(counts),
            "observations": observations,
            "observation_count": len(observations),
            "published_log10_pr": published_pr,
            "mar_entries": len(mar),
            "mar_all_binary": all(len(m) == 2 for m in mar),
            "mar_max_sum_error": max(abs(sum(m) - 1.0) for m in mar),
        }
    )
    structural = (
        n == 414
        and all(d == 2 for d in dims)
        and len(scopes) == 414
        and sum(counts) == 2434
        and arity == {1: 141, 2: 8, 3: 265}
        and len(observations) == 9
        and len({v for v, _ in observations}) == 9
        and all(0 <= v < n and 0 <= s < 2 for v, s in observations)
        and len(mar) == 414
        and all(len(m) == 2 for m in mar)
        and math.isfinite(published_pr)
    )
    hashes = all(item["pass"] for key, item in checks.items() if key.startswith("sha256_"))
    checks["structural_pass"] = structural
    checks["checksum_pass"] = hashes
    checks["passed"] = bool(structural and hashes)

    out = DATA / "validation.json"
    out.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
