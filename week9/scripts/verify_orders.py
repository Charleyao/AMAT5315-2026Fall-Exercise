#!/usr/bin/env python3
"""Independently verify saved Part 3 plans from labels and dimensions.

For each of runs/random, runs/greedy, runs/analysis and runs/replay this script:
  * recounts work, largest tensor and largest intermediate from the saved tree;
  * compares the recount with the independently generated complexity.json;
  * checks the AD evidence mass against 0.004501375 at relative tolerance 1e-10;
  * checks replay and analysis metadata.

The recounts here are Python-only and do not use Rust or tenferro.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CASES = ("random", "greedy", "analysis", "replay")
REFERENCE_MASS = 0.004501375
REL_TOL = 1e-10


def model_dims() -> list[int]:
    tokens = (ROOT / "asia.uai").read_text().split()
    if tokens[0] != "MARKOV":
        raise SystemExit("asia.uai is not a MARKOV file")
    n = int(tokens[1])
    return [int(tokens[2 + i]) for i in range(n)]


def unique(labels: list[int]) -> list[int]:
    out: list[int] = []
    for label in labels:
        if label not in out:
            out.append(label)
    return out


def recount(plan: dict, dims: list[int]) -> dict:
    labels_by_node = {
        item["id"]: list(item["labels"]) for item in plan["inputs"]
    }
    active = [item["id"] for item in plan["inputs"]]
    output = list(plan["output_labels"])
    work = 0
    largest_tensor_size = 0
    largest_tensor = None
    largest_intermediate_size = 0
    largest_intermediate = None
    steps = []

    for item in plan["inputs"]:
        if item["size"] > largest_tensor_size:
            largest_tensor_size = item["size"]
            largest_tensor = {
                "kind": "input",
                "id": item["id"],
                "labels": list(item["labels"]),
                "size": item["size"],
            }

    for step in plan["steps"]:
        left = labels_by_node[step["left"]]
        right = labels_by_node[step["right"]]
        remaining = [
            labels_by_node[node_id]
            for node_id in active
            if node_id not in (step["left"], step["right"])
        ]
        needed = set(output)
        for labels in remaining:
            needed.update(labels)
        union = unique(left + right)
        retained = sorted(label for label in union if label in needed)
        cost = math.prod(dims[label] for label in union)
        output_size = math.prod(dims[label] for label in retained)
        work += cost
        if output_size > largest_intermediate_size:
            largest_intermediate_size = output_size
            largest_intermediate = {
                "step": step["step"],
                "labels": retained,
                "size": output_size,
            }
        if output_size > largest_tensor_size:
            largest_tensor_size = output_size
            largest_tensor = {
                "kind": "intermediate",
                "id": step["result"],
                "labels": retained,
                "size": output_size,
            }
        steps.append(
            {
                "step": step["step"],
                "left": step["left"],
                "right": step["right"],
                "result": step["result"],
                "union_labels": union,
                "retained_labels": retained,
                "cost": cost,
                "output_size": output_size,
            }
        )
        labels_by_node[step["result"]] = retained
        active = [node_id for node_id in active if node_id not in (step["left"], step["right"])]
        active.append(step["result"])

    if active != [plan["root"]]:
        raise SystemExit(f"unexpected final active nodes: {active}")
    if set(labels_by_node[plan["root"]]) != set(output):
        raise SystemExit("root labels do not match output labels")

    return {
        "work": work,
        "largest_tensor_size": largest_tensor_size,
        "largest_tensor": largest_tensor,
        "largest_intermediate_size": largest_intermediate_size,
        "largest_intermediate": largest_intermediate,
        "steps": steps,
    }


def verify(case: str, dims: list[int]) -> dict:
    order_path = RUNS / case / "order.json"
    complexity_path = RUNS / case / "complexity.json"
    if not order_path.exists() or not complexity_path.exists():
        raise SystemExit(f"missing {order_path} or {complexity_path}")
    plan = json.loads(order_path.read_text())
    complexity = json.loads(complexity_path.read_text())
    rec = recount(plan, dims)

    step_checks = []
    for stored, recounted in zip(complexity["steps"], rec["steps"]):
        step_checks.append(
            {
                "step": stored["step"],
                "cost_match": stored["cost"] == recounted["cost"],
                "output_size_match": stored["output_size"] == recounted["output_size"],
                "retained_labels_match": set(stored["retained_labels"])
                == set(recounted["retained_labels"]),
            }
        )

    stored_largest_inter = complexity["largest_intermediate"]
    recounted_largest_inter = rec["largest_intermediate"]
    largest_intermediate_match = (
        stored_largest_inter["size"] == recounted_largest_inter["size"]
        and stored_largest_inter["step"] == recounted_largest_inter["step"]
        and set(stored_largest_inter["labels"])
        == set(recounted_largest_inter["labels"])
    )
    stored_largest = complexity["largest_tensor"]
    recounted_largest = rec["largest_tensor"]
    largest_tensor_match = (
        stored_largest["size"] == recounted_largest["size"]
        and stored_largest["kind"] == recounted_largest["kind"]
        and set(stored_largest["labels"]) == set(recounted_largest["labels"])
    )

    matches_stored = (
        complexity["work"] == rec["work"]
        and complexity["largest_tensor_size"] == rec["largest_tensor_size"]
        and largest_tensor_match
        and largest_intermediate_match
        and all(
            check["cost_match"]
            and check["output_size_match"]
            and check["retained_labels_match"]
            for check in step_checks
        )
    )

    result = plan.get("result") or {}
    planned = result.get("planned_evidence_mass")
    reference = result.get("reference_evidence_mass")
    enumerated = result.get("enumeration_evidence_mass")
    evidence_checks = {}
    if planned is not None:
        evidence_checks = {
            "planned_evidence_mass": planned,
            "reference_evidence_mass": reference,
            "enumeration_evidence_mass": enumerated,
            "reference_target": REFERENCE_MASS,
            "relative_error_vs_target": abs(planned - REFERENCE_MASS) / REFERENCE_MASS,
            "relative_error_vs_enumeration": result.get("relative_error_vs_enumeration"),
            "relative_error_vs_reference": result.get("relative_error_vs_reference"),
            "reference_relative_error": abs(reference - REFERENCE_MASS) / REFERENCE_MASS
            if reference is not None
            else None,
            "passed": (
                abs(planned - REFERENCE_MASS) / REFERENCE_MASS <= REL_TOL
                and result.get("relative_error_vs_enumeration", 1.0) <= REL_TOL
                and result.get("relative_error_vs_reference", 1.0) <= REL_TOL
                and abs(reference - REFERENCE_MASS) / REFERENCE_MASS <= REL_TOL
            ),
        }

    analysis = plan.get("analysis") or {}
    analysis_checks = {}
    if case == "analysis":
        analysis_checks = {
            "performed_without_contraction": analysis.get(
                "performed_without_contraction"
            ),
            "recount_matches_saved": analysis.get("recount_matches_saved"),
            "stored_work": analysis.get("stored_work"),
            "recounted_work": analysis.get("recounted_work"),
            "stored_largest_tensor_size": analysis.get("stored_largest_tensor_size"),
            "recounted_largest_tensor_size": analysis.get(
                "recounted_largest_tensor_size"
            ),
            "passed": (
                analysis.get("performed_without_contraction") is True
                and analysis.get("recount_matches_saved") is True
                and analysis.get("recounted_work") == rec["work"]
                and analysis.get("recounted_largest_tensor_size")
                == rec["largest_tensor_size"]
            ),
        }

    replay_checks = {}
    if case == "replay":
        replayed = result.get("replay_evidence_mass")
        replay_checks = {
            "replayed_evidence_mass": replayed,
            "matches_plan": result.get("replay_matches_plan"),
            "matches_reference": result.get("replay_matches_reference"),
            "relative_error_vs_reference": abs(replayed - REFERENCE_MASS)
            / REFERENCE_MASS
            if replayed is not None
            else None,
            "passed": (
                result.get("replay_matches_plan") is True
                and result.get("replay_matches_reference") is True
                and replayed is not None
                and abs(replayed - REFERENCE_MASS) / REFERENCE_MASS <= REL_TOL
            ),
        }

    passed = matches_stored
    if evidence_checks:
        passed = passed and evidence_checks["passed"]
    if analysis_checks:
        passed = passed and analysis_checks["passed"]
    if replay_checks:
        passed = passed and replay_checks["passed"]

    return {
        "schema": "infer-week9-part3-verify-v1",
        "case": case,
        "order_file": str(order_path.relative_to(ROOT)),
        "complexity_file": str(complexity_path.relative_to(ROOT)),
        "method": plan["method"],
        "seed": plan["seed"],
        "recount": {
            "work": rec["work"],
            "largest_tensor_size": rec["largest_tensor_size"],
            "largest_tensor": rec["largest_tensor"],
            "largest_intermediate_size": rec["largest_intermediate_size"],
            "largest_intermediate": rec["largest_intermediate"],
            "per_step_costs": [step["cost"] for step in rec["steps"]],
            "per_step_retained_labels": [
                step["retained_labels"] for step in rec["steps"]
            ],
        },
        "stored": {
            "work": complexity["work"],
            "largest_tensor_size": complexity["largest_tensor_size"],
            "largest_tensor": stored_largest,
            "largest_intermediate": stored_largest_inter,
        },
        "step_checks": step_checks,
        "matches_stored_complexity": matches_stored,
        "evidence_checks": evidence_checks,
        "analysis_checks": analysis_checks,
        "replay_checks": replay_checks,
        "passed": passed,
    }


def main() -> int:
    dims = model_dims()
    all_passed = True
    for case in CASES:
        result = verify(case, dims)
        out = RUNS / case / "verify.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        rec = result["recount"]
        print(
            f"{case}: work={rec['work']}, largest={rec['largest_tensor_size']}, "
            f"largest_intermediate={rec['largest_intermediate_size']} "
            f"labels={rec['largest_intermediate']['labels']}, "
            f"matches_stored={result['matches_stored_complexity']}, "
            f"passed={result['passed']}"
        )
        all_passed = all_passed and result["passed"]
        print(f"  wrote {out.relative_to(ROOT)}")
    print(f"overall: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
