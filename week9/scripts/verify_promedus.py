#!/usr/bin/env python3
"""Independent verification of the Promedus_14 exact and BP results.

This script rebuilds the factor graph from the UAI/evidence files, recomputes
BP's F(m), residual and beliefs from the saved compact messages, and checks
exact results against the published PR/MAR files.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "promedus"
ARTIFACTS = ROOT / "artifacts"
QUERY_VARS = [59, 102, 139]
TOL_EXACT = 1e-10
TOL_PR = 1e-4
TOL_MAR = 1e-5
TOL_BP = 1e-12


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


def parse_uai() -> tuple[int, list[int], list[tuple[list[int], list[float]]]]:
    tokens = (DATA / "Promedus_14.uai").read_text().split()
    cursor = 0
    assert tokens[cursor] == "MARKOV"
    cursor += 1
    n = int(tokens[cursor])
    cursor += 1
    dims = [int(tokens[cursor + i]) for i in range(n)]
    cursor += n
    nf = int(tokens[cursor])
    cursor += 1
    scopes = []
    for _ in range(nf):
        arity = int(tokens[cursor])
        cursor += 1
        scopes.append([int(tokens[cursor + i]) for i in range(arity)])
        cursor += arity
    factors = []
    for scope in scopes:
        count = int(tokens[cursor])
        cursor += 1
        values = [float(tokens[cursor + i]) for i in range(count)]
        cursor += count
        factors.append((scope, values))
    assert cursor == len(tokens)
    return n, dims, factors


def parse_evidence() -> list[tuple[int, int]]:
    tokens = (DATA / "Promedus_14.uai.evid").read_text().split()
    count = int(tokens[0])
    return [(int(tokens[1 + 2 * i]), int(tokens[2 + 2 * i])) for i in range(count)]


def parse_pr() -> float:
    tokens = (DATA / "Promedus_14.uai.PR").read_text().split()
    assert tokens[0] == "PR"
    return float(tokens[1])


def parse_mar() -> list[list[float]]:
    tokens = (DATA / "Promedus_14.uai.MAR").read_text().split()
    assert tokens[0] == "MAR"
    n = int(tokens[1])
    cursor = 2
    marginals = []
    for _ in range(n):
        states = int(tokens[cursor])
        cursor += 1
        marginals.append([float(tokens[cursor + i]) for i in range(states)])
        cursor += states
    assert cursor == len(tokens)
    return marginals


def add_evidence(
    dims: list[int],
    factors: list[tuple[list[int], list[float]]],
    observations: list[tuple[int, int]],
) -> list[tuple[list[int], list[float]]]:
    result = list(factors)
    for variable, state in observations:
        values = [0.0] * dims[variable]
        values[state] = 1.0
        result.append(([variable], values))
    return result


def normalize(values: list[float], context: str) -> list[float]:
    total = float(sum(values))
    if not math.isfinite(total) or total <= 0.0:
        raise SystemExit(f"zero/non-finite normalization in {context}: {total}")
    return [value / total for value in values]


def decode(index: int, scope: list[int], dims: list[int]) -> list[int]:
    states = [0] * len(scope)
    remainder = index
    for position in range(len(scope) - 1, -1, -1):
        dimension = dims[scope[position]]
        states[position] = remainder % dimension
        remainder //= dimension
    return states


def recompute_bp(dims: list[int], factors: list[tuple[list[int], list[float]]],
                 run: dict) -> tuple[float, list[list[float]]]:
    n = len(dims)
    var_factors = [[] for _ in range(n)]
    for factor_index, (scope, _) in enumerate(factors):
        for variable in scope:
            var_factors[variable].append(factor_index)

    v2f = {}
    for item in run["final_messages"]["variable_to_factor"]:
        v2f[(item["variable"], item["factor"])] = list(item["values"])
    f2v = {}
    for item in run["final_messages"]["factor_to_variable"]:
        f2v[(item["factor"], item["position"])] = list(item["values"])

    new_v2f = {}
    for variable in range(n):
        for factor in var_factors[variable]:
            proposal = [1.0] * dims[variable]
            for other in var_factors[variable]:
                if other == factor:
                    continue
                position = factors[other][0].index(variable)
                for state in range(dims[variable]):
                    proposal[state] *= f2v[(other, position)][state]
            new_v2f[(variable, factor)] = normalize(
                proposal, f"v2f {variable}->{factor}"
            )

    new_f2v = {}
    for factor_index, (scope, values) in enumerate(factors):
        for target_position, target in enumerate(scope):
            proposal = [0.0] * dims[target]
            for index, value in enumerate(values):
                states = decode(index, scope, dims)
                product = value
                for position, variable in enumerate(scope):
                    if position == target_position:
                        continue
                    product *= v2f[(variable, factor_index)][states[position]]
                proposal[states[target_position]] += product
            new_f2v[(factor_index, target_position)] = normalize(
                proposal, f"f2v {factor_index}->{target}"
            )

    residual = 0.0
    for key, values in v2f.items():
        residual = max(
            residual, max(abs(a - b) for a, b in zip(values, new_v2f[key]))
        )
    for key, values in f2v.items():
        residual = max(
            residual, max(abs(a - b) for a, b in zip(values, new_f2v[key]))
        )

    beliefs = []
    for variable in range(n):
        belief = [1.0] * dims[variable]
        for factor in var_factors[variable]:
            position = factors[factor][0].index(variable)
            for state in range(dims[variable]):
                belief[state] *= f2v[(factor, position)][state]
        beliefs.append(normalize(belief, f"belief {variable}"))
    return residual, beliefs


def max_abs(left: list[float], right: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(left, right))


def main() -> int:
    data_validation = load(DATA / "validation.json")
    exact_comparison = load(ARTIFACTS / "promedus-exact-comparison.json")
    greedy = load(ARTIFACTS / "promedus-greedy/run.json")
    treesa = load(ARTIFACTS / "promedus-treesa/run.json")
    bp = load(ARTIFACTS / "promedus-bp/run.json")
    published_pr = parse_pr()
    published_mar = parse_mar()
    n, dims, base_factors = parse_uai()
    observations = parse_evidence()
    factors = add_evidence(dims, base_factors, observations)

    checks = {}
    checks["data_validation_passed"] = data_validation.get("passed") is True

    # Exact cross-method and published checks.
    exact_log10_diff = abs(greedy["log10_evidence"] - treesa["log10_evidence"])
    exact_marginal_max = 0.0
    for variable in QUERY_VARS:
        g = greedy["query_marginals"][str(variable)]
        t = treesa["query_marginals"][str(variable)]
        exact_marginal_max = max(exact_marginal_max, max_abs(g, t))
    pr_errors = {
        "greedy": abs(greedy["log10_evidence"] - published_pr),
        "treesa": abs(treesa["log10_evidence"] - published_pr),
    }
    mar_errors = {}
    for method, run in (("greedy", greedy), ("treesa", treesa)):
        mar_errors[method] = max(
            max_abs(run["query_marginals"][str(v)], published_mar[v])
            for v in QUERY_VARS
        )
    scalar_query_log10 = {
        "greedy": abs(greedy["log10_evidence"] - greedy["log10_evidence_from_query"]),
        "treesa": abs(treesa["log10_evidence"] - treesa["log10_evidence_from_query"]),
    }
    joint_checks = {}
    for method, run in (("greedy", greedy), ("treesa", treesa)):
        joint = run["query_joint"]
        joint_sum_error = abs(sum(joint) - 1.0)
        marginal_from_joint = []
        for axis in range(3):
            marginal = [0.0, 0.0]
            for index, value in enumerate(joint):
                marginal[(index >> axis) & 1] += value
            marginal_from_joint.append(marginal)
        marginal_joint_error = max(
            max_abs(marginal_from_joint[i], run["query_marginals"][str(QUERY_VARS[i])])
            for i in range(3)
        )
        memory = run["scalar"]["memory_estimate"]
        memory_bytes_expected = (
            run["scalar"]["largest_tensor_size"]
            * memory["bytes_per_entry"]
            * memory["simultaneous_copies"]
        )
        joint_checks[method] = {
            "joint_sum_error": joint_sum_error,
            "marginal_from_joint_max_abs_error": marginal_joint_error,
            "memory_bytes_match": memory["estimated_bytes"] == memory_bytes_expected,
            "memory_passes": memory["passes"],
        }
    checks["exact"] = {
        "greedy_vs_treesa_log10_abs_error": exact_log10_diff,
        "greedy_vs_treesa_marginal_max_abs_error": exact_marginal_max,
        "published_pr_abs_errors": pr_errors,
        "published_mar_max_abs_errors": mar_errors,
        "scalar_vs_query_log10_abs_errors": scalar_query_log10,
        "joint_checks": joint_checks,
        "passed": (
            exact_log10_diff <= TOL_EXACT
            and exact_marginal_max <= TOL_EXACT
            and max(pr_errors.values()) <= TOL_PR
            and max(mar_errors.values()) <= TOL_MAR
            and max(scalar_query_log10.values()) <= TOL_EXACT
            and all(
                item["joint_sum_error"] <= 1e-12
                and item["marginal_from_joint_max_abs_error"] <= 1e-12
                and item["memory_bytes_match"]
                and item["memory_passes"]
                for item in joint_checks.values()
            )
        ),
    }

    # Independent BP residual/belief recomputation.
    residual, beliefs = recompute_bp(dims, factors, bp)
    reported_residual = float(bp["final_residual"])
    bp_marginal_max = max(
        max_abs(beliefs[v], bp["marginals"][v]) for v in range(n)
    )
    query_bp_recomputed_errors = {
        str(variable): max_abs(beliefs[variable], greedy["query_marginals"][str(variable)])
        for variable in QUERY_VARS
    }
    query_bp_recorded_errors = {
        str(item["variable"]): max(item["abs_error"]) for item in bp["selected_query"]["errors"]
    }
    query_error_recount_diff = max(
        abs(query_bp_recomputed_errors[key] - query_bp_recorded_errors[key])
        for key in query_bp_recomputed_errors
    )
    max_query_error = max(query_bp_recomputed_errors.values())
    tolerance = float(bp["settings"]["tolerance"])
    converged_independent = residual <= tolerance
    expected_accuracy = {
        (True, True): "converged_and_query_accurate",
        (True, False): "converged_but_query_inaccurate",
        (False, True): "not_converged_but_query_accurate",
        (False, False): "not_converged_and_query_inaccurate",
    }[(bp["converged"], max_query_error <= tolerance)]
    last = bp["history"][-1]
    history_last_query_match = max(
        max_abs(last["query_beliefs"][str(v)], bp["marginals"][v]) for v in QUERY_VARS
    )
    checks["bp"] = {
        "recomputed_residual": residual,
        "reported_residual": reported_residual,
        "residual_abs_error": abs(residual - reported_residual),
        "converged_reported": bp["converged"],
        "converged_independent": converged_independent,
        "all_final_marginal_max_abs_error": bp_marginal_max,
        "query_error_recount_max_diff": query_error_recount_diff,
        "query_errors_recomputed": query_bp_recomputed_errors,
        "max_query_error": max_query_error,
        "expected_accuracy_status": expected_accuracy,
        "reported_accuracy_status": bp["accuracy_status"],
        "history_last_query_beliefs_error": history_last_query_match,
        "history_last_residual": last["residual"],
        "history_last_work": last["cumulative_update_work"],
        "passed": (
            abs(residual - reported_residual) <= TOL_BP
            and bp_marginal_max <= TOL_BP
            and query_error_recount_diff <= TOL_BP
            and bp["converged"] == converged_independent
            and bp["accuracy_status"] == expected_accuracy
            and history_last_query_match <= TOL_BP
            and abs(last["residual"] - reported_residual) <= TOL_BP
            and last["cumulative_update_work"] == bp["cumulative_update_work"]
        ),
    }
    checks["passed"] = checks["data_validation_passed"] and checks["exact"]["passed"] and checks["bp"]["passed"]
    out = ARTIFACTS / "promedus-verification.json"
    out.write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"overall: {'PASS' if checks['passed'] else 'FAIL'}")
    return 0 if checks["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
