#!/usr/bin/env python3
"""Independently check a saved `tnsample` plan/count/sample run.

The verifier never imports the Rust code.  It reads only `<out>/run.json`:

* plan:  checks that the serialized tree is a valid binary tree, that the root
         output is empty, and that every variable is drawn exactly once.
* count: rebuilds the model from the saved bond/field evidence and, for small
         models, brute-forces `log Z`, the ground-state energy and the number
         of ground states.
* sample: recomputes every sample's energy from the saved model evidence and
         checks the summary statistics.

Usage:
    python verify_magnet.py runs/f15_count/run.json
"""

import json
import math
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def model_energy(report, spins):
    energy = 0
    for bond in report["model"]["bonds"]:
        energy += bond["coupling"] * spins[bond["u"]] * spins[bond["v"]]
    for index, field in enumerate(report["model"]["fields"]):
        energy += field * spins[index]
    return energy


def brute_force(report, beta, limit=22):
    n = report["model"]["num_vars"]
    if n > limit:
        return None
    z = 0.0
    best = None
    count = 0
    for mask in range(1 << n):
        spins = [1 if (mask >> i) & 1 else -1 for i in range(n)]
        energy = model_energy(report, spins)
        z += math.exp(-beta * energy)
        if best is None or energy < best:
            best = energy
            count = 1
        elif energy == best:
            count += 1
    return math.log(z), best, count


def check_plan(report):
    plan = report["plan"]
    nodes = plan["nodes"]
    n = plan["num_vars"]
    leaves = [node for node in nodes if node["kind"] == "leaf"]
    internal = [node for node in nodes if node["kind"] == "internal"]
    assert len(leaves) == report["network"]["num_tensors"]
    assert len(internal) == len(leaves) - 1
    root = nodes[plan["root"]]
    assert root["output"] == [], root

    # Every variable must be drawn exactly once.
    drawn = []
    for node in nodes:
        drawn.extend(node["summed"])
        if node["kind"] == "internal":
            assert node["left"] < node["id"] and node["right"] < node["id"]
    drawn.sort()
    assert drawn == list(range(n)), (drawn, n)

    # Recompute the log2 complexities from the serialized label sets.
    # omeco defines tc = log2(sum_i 2^{cost_i}) and sc = max_i cost_i, where
    # cost_i is the number of binary indices in the i-th contraction.
    costs = []
    for node in internal:
        union = set(nodes[node["left"]]["output"]) | set(nodes[node["right"]]["output"])
        costs.append(len(union))
    if costs:
        tc = math.log2(sum(2.0 ** cost for cost in costs))
    else:
        # A single input tensor is reduced directly; its cost is the tensor size.
        tc = float(len(root["summed"]))
    sc = max((len(node["output"]) for node in nodes), default=0)
    return {
        "leaves": len(leaves),
        "tc_from_tree": tc,
        "sc_from_tree": sc,
        "reported_tc": plan["tc"],
        "reported_sc": plan["sc"],
    }


def check_count(report):
    beta = report["parameters"]["beta"]
    result = brute_force(report, beta)
    if result is None:
        print("  (model too large for brute force; skipped exact comparison)")
        return
    exact_log_z, exact_energy, exact_count = result
    print(f"  exact log Z = {exact_log_z!r}")
    print(f"  exact ground energy = {exact_energy}, count = {exact_count}")
    assert abs(report["log_z"] - exact_log_z) < 1e-9, (
        report["log_z"],
        exact_log_z,
    )
    assert report["min_energy"] == exact_energy
    saved_count = report["min_energy_count"]
    if isinstance(saved_count, str):
        saved_count = int(saved_count)
    assert saved_count == exact_count, (saved_count, exact_count)


def check_sample(report):
    samples = report["samples"]
    assert len(samples) == report["summary"]["num_samples"]
    energies = []
    for sample in samples:
        spins = sample["spins"]
        assert len(spins) == report["model"]["num_vars"]
        assert all(spin in (-1, 1) for spin in spins)
        energy = model_energy(report, spins)
        assert sample["energy"] == energy, (sample["energy"], energy)
        energies.append(energy)
    assert report["summary"]["min_energy"] == min(energies)
    assert report["summary"]["max_energy"] == max(energies)
    mean = sum(energies) / len(energies)
    assert abs(report["summary"]["mean_energy"] - mean) < 1e-9
    print(f"  {len(energies)} sample energies recomputed; mean = {mean:.6f}")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/gadgets/run.json")
    report = load(path)
    mode = report.get("mode")
    print(f"{path}  mode={mode}  seed={report.get('seed')}")
    if mode == "plan":
        info = check_plan(report)
        print(f"  plan ok: {info}")
    elif mode == "count":
        check_count(report)
        print("  count ok")
    elif mode == "sample":
        check_sample(report)
        print("  sample ok")
    elif mode == "gadgets":
        print("  gadgets runs are checked by verify.py")
    else:
        raise SystemExit(f"unsupported mode {mode!r}")


if __name__ == "__main__":
    main()
