#!/usr/bin/env python3
"""Independently re-derive every `tnsample --mode gadgets` energy.

This script does not import the Rust implementation. It re-evaluates the gate
formulas from `tnsample.design.toml` in plain Python and checks the full-
precision evidence saved in `<out>/run.json`.

Usage:
    python verify.py [runs/gadgets/run.json]
"""

import json
import sys
from pathlib import Path


def spin(bit):
    """Bit -> Ising spin: 0 -> -1, 1 -> +1."""
    return 2 * bit - 1


def AND(a, b, z):
    sa, sb, sz = spin(a), spin(b), spin(z)
    return sa * sb - 2 * sa * sz - 2 * sb * sz - sa - sb + 2 * sz


def OR(a, b, z):
    sa, sb, sz = spin(a), spin(b), spin(z)
    return sa * sb - 2 * sa * sz - 2 * sb * sz + sa + sb - 2 * sz


def NOT(a, z):
    return spin(a) * spin(z)


def COPY(a, z):
    return -spin(a) * spin(z)


def SET0(z):
    return spin(z)


def SET1(z):
    return -spin(z)


def XOR(a, b, z, w):
    sa, sb, sz, sw = spin(a), spin(b), spin(z), spin(w)
    return (
        sa * sb
        - sa * sz
        - 2 * sa * sw
        - sb * sz
        - 2 * sb * sw
        + 2 * sz * sw
        - sa
        - sb
        + sz
        + 2 * sw
    )


GATES = {
    "AND": AND,
    "OR": OR,
    "NOT": NOT,
    "COPY": COPY,
    "SET0": SET0,
    "SET1": SET1,
}


def check_gate(gate):
    name = gate["name"]
    states = gate["states"]
    if name == "XOR":
        energies = []
        for state in states:
            a, b, z = state["bits"]
            both = [XOR(a, b, z, 0), XOR(a, b, z, 1)]
            best = min(both)
            assert state["energy"] == best, (name, state["bits"], state["energy"], best)
            w = state["argmin_helper"]
            assert w in (0, 1), (name, "bad argmin_helper", w)
            assert XOR(a, b, z, w) == best, (name, "stored w is not optimal", state)
            energies.append(best)
    else:
        fn = GATES[name]
        energies = []
        for state in states:
            expected = fn(*state["bits"])
            assert state["energy"] == expected, (
                name,
                state["bits"],
                state["energy"],
                expected,
            )
            energies.append(expected)

    ground = min(energies)
    count = sum(e == ground for e in energies)
    assert gate["ground_state_energy"] == ground, (name, gate["ground_state_energy"], ground)
    assert gate["ground_state_count"] == count, (name, gate["ground_state_count"], count)
    return len(states)


def check_circuit(circuit):
    energies = []
    for state in circuit["states"]:
        a, b, t, out = state["bits"]
        expected = AND(a, b, t) + NOT(t, out) + SET1(out)
        assert state["energy"] == expected, (state["bits"], state["energy"], expected)
        energies.append(expected)

    ground = min(energies)
    count = sum(e == ground for e in energies)
    assert circuit["ground_state_energy"] == ground
    assert circuit["ground_state_count"] == count
    return len(energies)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/gadgets/run.json")
    report = json.loads(path.read_text())

    assert report["schema_version"] == 1, report["schema_version"]
    assert report["mode"] == "gadgets", report["mode"]
    assert report["seed"] == report["parameters"]["seed"]
    assert report["parameters"]["mode"] == "gadgets"

    gate_states = sum(check_gate(gate) for gate in report["gates"])
    circuit_states = check_circuit(report["circuit"])

    summary = report["summary"]
    assert summary["gate_count"] == len(report["gates"])
    assert summary["gate_state_count"] == gate_states
    assert summary["circuit_state_count"] == circuit_states
    assert summary["table_row_count"] == gate_states + circuit_states
    assert summary["circuit_ground_state_energy"] == report["circuit"]["ground_state_energy"]
    assert summary["circuit_ground_state_count"] == report["circuit"]["ground_state_count"]

    print(
        f"ok: {path} - verified {gate_states} gate states, "
        f"{circuit_states} circuit states, seed {report['seed']}"
    )


if __name__ == "__main__":
    main()
