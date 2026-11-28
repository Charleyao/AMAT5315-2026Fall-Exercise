#!/usr/bin/env python3
"""Verify the saved factoring runs and decode an N=15 ground state.

Checks:

* the greedy/treesa `sc` table for `k = 2..8` from the saved plan runs;
* that the N=15 sample run reaches the count run's ground energy;
* that `pred extract` maps a ground-state target config back to a valid
  Factoring solution;
* the little-endian factor encoding (first `m` bits, then `n` bits).

Writes `factoring_evidence.json` next to this script for the plotting script
and for the committed record.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
EVIDENCE = ROOT / "factoring_evidence.json"


def load(path):
    return json.loads(Path(path).read_text())


def bits_from_spins(spins):
    return [1 if spin == 1 else 0 for spin in spins]


def bits_to_int_le(bits):
    return sum(bit << index for index, bit in enumerate(bits))


def run_pred(args):
    out = subprocess.run(
        ["pred", *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def main():
    # ---------------------------------------------------------- plan sc table
    ks = list(range(2, 9))
    num_vars = []
    greedy = []
    treesa = []
    for k in ks:
        g = load(RUNS / f"plan_k{k}_greedy/run.json")
        t = load(RUNS / f"plan_k{k}_treesa/run.json")
        assert g["mode"] == "plan" and t["mode"] == "plan"
        assert g["model"]["bundle"]["input"].endswith(f"scale_{k}.bundle.json")
        assert g["model"]["num_vars"] == t["model"]["num_vars"]
        assert t["summary"]["sc"] <= g["summary"]["sc"], (
            k,
            g["summary"]["sc"],
            t["summary"]["sc"],
        )
        num_vars.append(g["model"]["num_vars"])
        greedy.append(g["summary"]["sc"])
        treesa.append(t["summary"]["sc"])
    print("plan sc (k: greedy, treesa, num_vars):")
    for k, g, t, nv in zip(ks, greedy, treesa, num_vars):
        print(f"  k={k}: greedy={g:g}, treesa={t:g}, num_vars={nv}")

    # ------------------------------------------------------------- N=15 runs
    count = load(RUNS / "count_f15/run.json")
    sample = load(RUNS / "sample_f15/run.json")
    ground = count["min_energy"]
    g0 = int(count["min_energy_count"])
    beta = sample["parameters"]["beta"]
    assert abs(count["parameters"]["beta"] - beta) < 1e-12, (
        count["parameters"]["beta"],
        beta,
    )
    log_z = count["log_z"]
    num_samples = len(sample["samples"])
    # Probability that one draw is *any* ground state, and the expected number
    # of ground-state hits in `num_samples` independent draws.
    ground_probability = g0 * math.exp(-beta * ground - log_z)
    predicted_hits = num_samples * ground_probability
    hits_sigma = math.sqrt(
        num_samples * ground_probability * (1.0 - ground_probability)
    )
    assert 0.0 < ground_probability <= 1.0, ground_probability
    assert sample["summary"]["min_energy"] == ground, (
        sample["summary"]["min_energy"],
        ground,
    )
    hits = [
        (index, sample_entry)
        for index, sample_entry in enumerate(sample["samples"])
        if sample_entry["energy"] == ground
    ]
    assert hits, "the sample run contains no ground-state configuration"
    assert abs(len(hits) - predicted_hits) <= 5.0 * hits_sigma + 1.0, (
        len(hits),
        predicted_hits,
        hits_sigma,
    )
    sample_index, ground_sample = hits[0]
    bits = bits_from_spins(ground_sample["spins"])
    assert len(bits) == sample["model"]["num_vars"]
    print(
        f"N=15: beta={beta}, ground E={ground}, g0={g0}, logZ={log_z}"
    )
    print(
        f"  predicted ground-state hits = {num_samples} * g0 * "
        f"exp(-beta*Emin - logZ) = {predicted_hits:.3f} "
        f"(sigma {hits_sigma:.3f}); observed = {len(hits)}/{num_samples}"
    )

    # ------------------------------------------------- pred extract / decode
    bundle = RUNS / "pred" / "factor_15.bundle.json"
    source = RUNS / "pred" / "factor_15.json"
    config = ",".join(str(bit) for bit in bits)
    extracted = run_pred(["extract", str(bundle), "--config", config, "--json"])
    assert extracted["problem"] == "Factoring", extracted
    assert extracted["reduced_to"] == "SpinGlass", extracted
    assert extracted["evaluation"] == "Min(0)", extracted
    assert extracted["intermediate"]["solution"] == bits
    assert extracted["intermediate"]["evaluation"] == f"Min({ground})"

    solution = extracted["solution"]
    source_data = load(source)["data"]
    m, n, target = source_data["m"], source_data["n"], source_data["target"]
    assert len(solution) == m + n, (len(solution), m, n)
    # Factoring::read_factors uses little-endian bit vectors.
    first = bits_to_int_le(solution[:m])
    second = bits_to_int_le(solution[m : m + n])
    product = first * second
    assert product == target, (first, second, product, target)

    # Ask pred to evaluate the decoded source solution independently.
    evaluation = run_pred(
        [
            "evaluate",
            str(source),
            "--config",
            ",".join(str(bit) for bit in solution),
            "--json",
        ]
    )
    assert evaluation["result"] == "Min(0)", evaluation
    print(
        f"pred extract: solution={solution} -> "
        f"{first} x {second} = {product} (target {target}); "
        f"pred evaluate = {evaluation['result']}"
    )

    evidence = {
        "bundle": str(bundle.relative_to(ROOT)),
        "source": str(source.relative_to(ROOT)),
        "count_run": "runs/count_f15/run.json",
        "sample_run": "runs/sample_f15/run.json",
        "beta": sample["parameters"]["beta"],
        "num_samples": len(sample["samples"]),
        "ground_energy": ground,
        "log_z": log_z,
        "predicted_ground_state_count": g0,
        "boltzmann_ground_probability": ground_probability,
        "predicted_ground_state_hits": predicted_hits,
        "predicted_hits_sigma": hits_sigma,
        "predicted_hits_formula": (
            "num_samples * g0 * exp(-beta*Emin - logZ)"
        ),
        "observed_ground_state_hits": len(hits),
        "sample_index": sample_index,
        "target_config_bits": bits,
        "extracted_solution_bits": solution,
        "factoring": {
            "m": m,
            "n": n,
            "target": target,
            "first_factor": first,
            "second_factor": second,
            "product": product,
        },
        "target_evaluation": extracted["intermediate"]["evaluation"],
        "evaluation": extracted["evaluation"],
        "source_evaluation": evaluation["result"],
        "plan_sc": {
            "k": ks,
            "num_vars": num_vars,
            "greedy": greedy,
            "treesa": treesa,
        },
    }
    EVIDENCE.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"wrote {EVIDENCE}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        sys.exit(f"missing saved run: {error}")
    except subprocess.CalledProcessError as error:
        sys.exit(f"pred failed: {error.stderr}")
