#!/usr/bin/env python3
"""Independent NumPy/Python verification of Week 9 Part 4 BP runs.

For prior, AD and ADX this script:
  * rebuilds the UAI factor graph (including evidence delta factors);
  * recomputes F(m) from the saved final messages and checks the residual;
  * recomputes beliefs at the returned message state;
  * verifies every history entry's maximum marginal error against saved exact;
  * checks convergence status independently;
  * writes artifacts/bp-<case>/verify.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "prior": ("artifacts/bp-prior", "artifacts/prior"),
    "AD": ("artifacts/bp-AD", "artifacts/AD"),
    "ADX": ("artifacts/bp-ADX", "artifacts/ADX"),
}
VARIABLES = ["A", "T", "S", "L", "B", "E", "X", "D"]
TOL = 1e-12


def parse_uai(path: Path) -> tuple[list[int], list[tuple[list[int], list[float]]]]:
    tokens = path.read_text().split()
    cursor = 0
    assert tokens[cursor] == "MARKOV"
    cursor += 1
    n = int(tokens[cursor])
    cursor += 1
    dims = [int(tokens[cursor + i]) for i in range(n)]
    cursor += n
    m = int(tokens[cursor])
    cursor += 1
    scopes = []
    for _ in range(m):
        arity = int(tokens[cursor])
        cursor += 1
        scope = [int(tokens[cursor + i]) for i in range(arity)]
        cursor += arity
        scopes.append(scope)
    factors = []
    for scope in scopes:
        count = int(tokens[cursor])
        cursor += 1
        values = [float(tokens[cursor + i]) for i in range(count)]
        cursor += count
        factors.append((scope, values))
    assert cursor == len(tokens)
    return dims, factors


def factor_value(scope: list[int], values: list[float], dims: list[int],
                 assignment: list[int]) -> float:
    index = 0
    for k, variable in enumerate(scope):
        stride = 1
        for later in scope[k + 1:]:
            stride *= dims[later]
        index += assignment[variable] * stride
    return values[index]


def normalize(values: list[float], context: str) -> list[float]:
    total = float(sum(values))
    if not math.isfinite(total) or total <= 0.0:
        raise SystemExit(f"zero/non-finite normalization in {context}: {total}")
    return [value / total for value in values]


def build_graph(run: dict) -> tuple[list[int], list[tuple[list[int], list[float]]],
                                    list[list[int]]]:
    dims, factors = parse_uai(ROOT / "asia.uai")
    for obs in run["observation_list"]:
        variable = obs["id"]
        values = [0.0] * dims[variable]
        values[obs["state"]] = 1.0
        factors.append(([variable], values))
    var_factors = [[] for _ in dims]
    for factor_index, (scope, _) in enumerate(factors):
        for variable in scope:
            var_factors[variable].append(factor_index)
    return dims, factors, var_factors


def recompute(run: dict) -> tuple[float, list[list[float]], dict]:
    dims, factors, var_factors = build_graph(run)
    v2f = run["final_messages"]["variable_to_factor"]
    f2v = run["final_messages"]["factor_to_variable"]
    num_vars = len(dims)
    num_factors = len(factors)

    new_v2f = [[[] for _ in range(num_factors)] for _ in range(num_vars)]
    for variable in range(num_vars):
        for factor in var_factors[variable]:
            proposal = [1.0] * dims[variable]
            for other in var_factors[variable]:
                if other == factor:
                    continue
                position = factors[other][0].index(variable)
                for state in range(dims[variable]):
                    proposal[state] *= f2v[other][position][state]
            new_v2f[variable][factor] = normalize(
                proposal, f"variable {variable} -> factor {factor}"
            )

    new_f2v = []
    for factor_index, (scope, values) in enumerate(factors):
        arity = len(scope)
        messages = []
        for target_position in range(arity):
            target = scope[target_position]
            proposal = [0.0] * dims[target]
            for index in range(len(values)):
                states = [0] * arity
                remainder = index
                for position in range(arity - 1, -1, -1):
                    dimension = dims[scope[position]]
                    states[position] = remainder % dimension
                    remainder //= dimension
                product = values[index]
                for position in range(arity):
                    if position == target_position:
                        continue
                    variable = scope[position]
                    product *= v2f[variable][factor_index][states[position]]
                proposal[states[target_position]] += product
            messages.append(
                normalize(
                    proposal,
                    f"factor {factor_index} -> variable {target} (position {target_position})",
                )
            )
        new_f2v.append(messages)

    residual = 0.0
    for variable in range(num_vars):
        for factor in range(num_factors):
            if v2f[variable][factor]:
                residual = max(
                    residual,
                    max(
                        abs(a - b)
                        for a, b in zip(v2f[variable][factor], new_v2f[variable][factor])
                    ),
                )
    for factor in range(num_factors):
        for position in range(len(f2v[factor])):
            residual = max(
                residual,
                max(
                    abs(a - b)
                    for a, b in zip(f2v[factor][position], new_f2v[factor][position])
                ),
            )

    beliefs = []
    for variable in range(num_vars):
        belief = [1.0] * dims[variable]
        for factor in var_factors[variable]:
            position = factors[factor][0].index(variable)
            for state in range(dims[variable]):
                belief[state] *= f2v[factor][position][state]
        beliefs.append(normalize(belief, f"belief of variable {variable}"))

    recomputed_messages = {
        "variable_to_factor": new_v2f,
        "factor_to_variable": new_f2v,
    }
    return residual, beliefs, recomputed_messages


def max_abs(left: list[list[float]], right: list[list[float]]) -> float:
    return max(
        (abs(a - b) for left_row, right_row in zip(left, right)
         for a, b in zip(left_row, right_row)),
        default=0.0,
    )


def verify_case(case: str, bp_dir: str, exact_dir: str) -> dict:
    run = json.loads((ROOT / bp_dir / "run.json").read_text())
    exact = json.loads((ROOT / exact_dir / "run.json").read_text())
    exact_marginals = [exact["marginals"][name] for name in VARIABLES]
    reported_marginals = [run["marginals"][name] for name in VARIABLES]

    residual, beliefs, _ = recompute(run)
    reported_residual = float(run["final_residual"])
    residual_error = abs(residual - reported_residual)
    beliefs_error = max_abs(beliefs, reported_marginals)
    exact_error_reported = max_abs(reported_marginals, exact_marginals)
    exact_error_recomputed = max_abs(beliefs, exact_marginals)
    tolerance = float(run["settings"]["tolerance"])
    converged_independent = residual <= tolerance
    converged_reported = bool(run["converged"])

    history_checks = []
    for record in run["history"]:
        recorded_beliefs = [record["beliefs"][name] for name in VARIABLES]
        error = max_abs(recorded_beliefs, exact_marginals)
        history_checks.append(
            {
                "sweep": record["sweep"],
                "recorded_error": record["max_abs_marginal_error"],
                "recomputed_error": error,
                "error_match": abs(error - record["max_abs_marginal_error"]) <= TOL,
            }
        )

    accuracy_expected = {
        (True, True): "converged_and_accurate",
        (True, False): "converged_but_inaccurate",
        (False, True): "not_converged_but_accurate",
        (False, False): "not_converged_and_inaccurate",
    }[(converged_reported, exact_error_recomputed <= tolerance)]

    exact_error_reported_vs_recomputed = abs(
        exact_error_reported - exact_error_recomputed
    )
    passed = (
        residual_error <= TOL
        and beliefs_error <= TOL
        and exact_error_reported_vs_recomputed <= TOL
        and abs(exact_error_reported - run["verification"]["max_abs_marginal_error"]) <= TOL
        and converged_reported == converged_independent
        and run["accuracy_status"] == accuracy_expected
        and all(check["error_match"] for check in history_checks)
    )

    result = {
        "schema": "infer-week9-part4-bp-verify-v1",
        "case": case,
        "bp_run": f"{bp_dir}/run.json",
        "exact_run": f"{exact_dir}/run.json",
        "recomputed": {
            "final_residual": residual,
            "converged": converged_independent,
            "beliefs": {name: beliefs[i] for i, name in enumerate(VARIABLES)},
            "max_abs_marginal_error_vs_exact": exact_error_recomputed,
        },
        "reported": {
            "final_residual": reported_residual,
            "converged": converged_reported,
            "convergence_status": run["convergence_status"],
            "accuracy_status": run["accuracy_status"],
            "max_abs_marginal_error_vs_exact": run["verification"]["max_abs_marginal_error"],
        },
        "checks": {
            "residual_abs_error": residual_error,
            "beliefs_max_abs_error": beliefs_error,
            "exact_error_reported_vs_recomputed": exact_error_reported_vs_recomputed,
            "converged_reported_matches_independent": converged_reported
            == converged_independent,
            "accuracy_status_expected": accuracy_expected,
            "accuracy_status_matches": run["accuracy_status"] == accuracy_expected,
            "history_error_entries": history_checks,
            "all_history_errors_match": all(
                check["error_match"] for check in history_checks
            ),
        },
        "passed": passed,
    }
    (ROOT / bp_dir / "verify.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> int:
    all_passed = True
    for case, (bp_dir, exact_dir) in CASES.items():
        result = verify_case(case, bp_dir, exact_dir)
        rec = result["recomputed"]
        reported = result["reported"]
        print(
            f"{case}: residual={rec['final_residual']:.6e} "
            f"(reported {reported['final_residual']:.6e}), "
            f"converged={rec['converged']}, "
            f"max_exact_error={rec['max_abs_marginal_error_vs_exact']:.6e}, "
            f"status={reported['accuracy_status']}, passed={result['passed']}"
        )
        print(f"  wrote {bp_dir}/verify.json")
        all_passed = all_passed and result["passed"]
    print(f"overall: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
