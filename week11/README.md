# Week 11 — `tnsample` (Rust)

`tnsample` encodes hard problems as magnets and tensor networks. The frozen
interface is [`tnsample.design.toml`](tnsample.design.toml); this week implements
**`--mode gadgets`** only.

In `gadgets` mode the tool takes the gate energy functions from the design file,
maps each bit to an Ising spin

```
s = 2x - 1        (x = 0 -> s = -1, x = 1 -> s = +1)
```

and enumerates every state of every gate. For `XOR` the energy is minimized over
the helper spin `w`, exactly as the design file requires. It also enumerates the
16 states of the sample circuit

```
AND(a,b,t) + NOT(t,out) + SET1(out)
```

and reports each state's energy.

## Contract

```
tnsample --mode gadgets --seed 2026 --out runs/gadgets
```

`--mode`, `--seed` and `--out` are all **required**; there are no unstated
defaults. Only `--mode gadgets` is supported, and any other mode exits with a
non-zero status. `--seed` is recorded with the run. The gadgets enumeration is
deterministic and uses no random numbers, so the seed does not change the
results — it is kept because the design file makes it part of every run record.

## Build and run

```sh
cd week11
cargo run --release -- --mode gadgets --seed 2026 --out runs/gadgets
```

(Add `--offline` to `cargo` if the registry is not reachable; the needed crates
are already cached.)

This prints the TSV table to stdout and writes `runs/gadgets/run.json`.

## stdout

One tab-separated table with the header from the design file:

```
mode	metric	value	runtime_ms
gadgets	AND(0,0,0)	-3	0.000551
...
gadgets	CIRCUIT(1,1,1,1)	-3	0.000050
```

- `mode` is `gadgets`.
- `metric` names the gate/circuit and the exact bit assignment, e.g.
  `AND(0,1,0)` or `CIRCUIT(1,0,0,1)`. Bits appear in the gate's variable order
  (`a,b,z`; `a,z`; `z`; `a,b,t,out`).
- `value` is the energy for that state. For `XOR` it is the minimum over `w`.
- `runtime_ms` is the measured evaluation time for that row.

There are **52** data rows: 8 `AND` + 8 `OR` + 4 `NOT` + 4 `COPY` + 2 `SET0` +
2 `SET1` + 8 `XOR` + 16 `CIRCUIT`.

## `<out>/run.json` evidence

The JSON document keeps full `f64` precision and everything needed to recompute
the table independently:

| Field | Meaning |
|---|---|
| `schema_version` | evidence schema version (`1`) |
| `mode`, `seed` | mode string and the seed supplied on the command line |
| `parameters` | `mode`, `seed`, `out` actually used |
| `gates[]` | one entry per gate: `name`, `variables`, `formula`, `states[]`, `ground_state_energy`, `ground_state_count`, `runtime_ms` |
| `gates[].states[]` | `bits` (the full assignment), `energy`, and for `XOR` `argmin_helper` = the `w` achieving the reported minimum |
| `circuit` | `CIRCUIT` evidence: `variables`, `formula`, all 16 `states[]`, ground energy/count, runtime |
| `summary` | gate/circuit state counts, table row count, circuit ground energy/count, total runtime |

Ground-state energies are exact small integers represented as `f64`.

## Verified results

All values below were re-derived independently in Python (`verify.py`) from the
formulas in the design file, not from the Rust code.

| Gate | Ground energy | Ground-state count | Satisfied assignments |
|---|---:|---:|---|
| `AND(a,b,z)` | -3 | 4 | `z = a & b` |
| `OR(a,b,z)` | -3 | 4 | `z = a \| b` |
| `NOT(a,z)` | -1 | 2 | `z = !a` |
| `COPY(a,z)` | -1 | 2 | `z = a` |
| `SET0(z)` | -1 | 1 | `z = 0` |
| `SET1(z)` | -1 | 1 | `z = 1` |
| `XOR(a,b,z,w)` | -4 | 4 | `z = a ^ b` (minimized over `w`) |
| `CIRCUIT(a,b,t,out)` | -5 | 3 | `(0,0,0,1)`, `(0,1,0,1)`, `(1,0,0,1)` |

For `AND`, the four satisfying rows `(0,0,0)`, `(0,1,0)`, `(1,0,0)`, `(1,1,1)`
all have energy -3; violated rows have energy 1 or 9. `OR` is symmetric: the
four satisfying rows have energy -3, violated rows 1 or 9.

The circuit ground states are the assignments where `SET1` fixes `out = 1`,
`NOT` then forces `t = 0`, and `AND` is satisfied with `a & b = 0`.

## Tests

```sh
cd week11
cargo test --offline
```

12 tests pass:

- 9 unit tests: spin mapping, lexicographic enumeration, every gate's full
  energy vector, XOR minimization over `w` (including `argmin_helper`), the
  circuit's 16 energies and 3 ground states, summary consistency, and TSV shape.
- 3 integration tests: end-to-end CLI run (table + `run.json`), required
  arguments, and rejection of an unknown mode.

## Independent verification

```sh
cd week11
python3 verify.py runs/gadgets/run.json
```

This re-evaluates every gate and circuit formula in Python and checks all
energies, XOR helper minima, ground-state energies/counts, and the summary
against the saved evidence.

## Plot

Two figures can be produced from the saved run. Both read only
`runs/gadgets/run.json`.

```sh
cd week11
python plot_gadgets.py runs/gadgets/run.json artifacts/gadgets.png
python plot_gates.py   runs/gadgets/run.json artifacts/gates.png
```

- `plot_gadgets.py` → `artifacts/gadgets.png`: one energy-landscape bar chart
  per gate plus the circuit.
- `plot_gates.py` → `artifacts/gates.png`: the two-panel summary. Panel (a)
  shows every enumerated state of the seven gates (one column per gate); panel
  (b) shows all 16 circuit states. A row is **valid** (teal) when its energy
  equals the gate/circuit ground-state energy and **invalid** (orange)
  otherwise; the legends give the valid/invalid counts, and panel (b) lists the
  three satisfying circuit rows.

## Git-ignored outputs

`runs/` (raw evidence) and `artifacts/` (figures) are ignored by
`week11/.gitignore`, together with Rust `target/`. They are reproduced by the
commands above.
