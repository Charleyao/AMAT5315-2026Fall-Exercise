//! Gate energies for the `gadgets` mode of `tnsample`.
//!
//! A bit `b` is mapped to an Ising spin `s = 2b - 1` (`0 -> -1`, `1 -> +1`),
//! exactly as required by `tnsample.design.toml`.  Each gate returns the energy
//! of one complete bit assignment.  The gate ground state is its truth table:
//! assignments that satisfy the gate share the minimum energy, and violated
//! assignments cost more.
//!
//! The `gadgets` mode enumerates every state of every gate, minimizing the XOR
//! energy over the helper spin `w`, and also enumerates the 16 states of the
//! circuit `AND(a,b,t) + NOT(t,out) + SET1(out)`.

use std::fmt::Write as _;
use std::time::Instant;

use serde::Serialize;

pub mod model;
pub mod modes;
pub mod nqueens;
pub mod planner;
pub mod rng;
pub mod tensor;

/// Version of the `run.json` evidence schema written by this crate.
pub const SCHEMA_VERSION: u32 = 1;

/// The only mode implemented so far.
pub const MODE_GADGETS: &str = "gadgets";

/// Map a bit to an Ising spin: `0 -> -1`, `1 -> +1`.
#[inline]
pub fn spin(bit: u8) -> f64 {
    2.0 * f64::from(bit) - 1.0
}

/// `AND(a,b,z) = s_a s_b - 2 s_a s_z - 2 s_b s_z - s_a - s_b + 2 s_z`
#[inline]
pub fn and_energy(a: u8, b: u8, z: u8) -> f64 {
    let (sa, sb, sz) = (spin(a), spin(b), spin(z));
    sa * sb - 2.0 * sa * sz - 2.0 * sb * sz - sa - sb + 2.0 * sz
}

/// `OR(a,b,z) = s_a s_b - 2 s_a s_z - 2 s_b s_z + s_a + s_b - 2 s_z`
#[inline]
pub fn or_energy(a: u8, b: u8, z: u8) -> f64 {
    let (sa, sb, sz) = (spin(a), spin(b), spin(z));
    sa * sb - 2.0 * sa * sz - 2.0 * sb * sz + sa + sb - 2.0 * sz
}

/// `NOT(a,z) = s_a s_z`
#[inline]
pub fn not_energy(a: u8, z: u8) -> f64 {
    spin(a) * spin(z)
}

/// `COPY(a,z) = -s_a s_z`
#[inline]
pub fn copy_energy(a: u8, z: u8) -> f64 {
    -spin(a) * spin(z)
}

/// `SET0(z) = s_z`
#[inline]
pub fn set0_energy(z: u8) -> f64 {
    spin(z)
}

/// `SET1(z) = -s_z`
#[inline]
pub fn set1_energy(z: u8) -> f64 {
    -spin(z)
}

/// `XOR(a,b,z,w) = s_a s_b - s_a s_z - 2 s_a s_w - s_b s_z - 2 s_b s_w`
/// `              + 2 s_z s_w - s_a - s_b + s_z + 2 s_w`
#[inline]
pub fn xor_energy(a: u8, b: u8, z: u8, w: u8) -> f64 {
    let (sa, sb, sz, sw) = (spin(a), spin(b), spin(z), spin(w));
    sa * sb - sa * sz - 2.0 * sa * sw - sb * sz - 2.0 * sb * sw + 2.0 * sz * sw - sa - sb
        + sz
        + 2.0 * sw
}

/// Energy of the circuit `AND(a,b,t) + NOT(t,out) + SET1(out)`.
#[inline]
pub fn circuit_energy(a: u8, b: u8, t: u8, out: u8) -> f64 {
    and_energy(a, b, t) + not_energy(t, out) + set1_energy(out)
}

/// A single enumerated state: its bits, energy, and (for XOR) the helper spin
/// that realizes the reported minimum.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StateRecord {
    pub bits: Vec<u8>,
    pub energy: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub argmin_helper: Option<u8>,
}

/// Full-precision evidence for one gate.
#[derive(Debug, Clone, Serialize)]
pub struct GateEvidence {
    pub name: String,
    pub variables: Vec<String>,
    pub formula: String,
    pub states: Vec<StateRecord>,
    pub ground_state_energy: f64,
    pub ground_state_count: usize,
    pub runtime_ms: f64,
}

/// Full-precision evidence for the sample circuit.
#[derive(Debug, Clone, Serialize)]
pub struct CircuitEvidence {
    pub name: String,
    pub variables: Vec<String>,
    pub formula: String,
    pub states: Vec<StateRecord>,
    pub ground_state_energy: f64,
    pub ground_state_count: usize,
    pub runtime_ms: f64,
}

/// A metric value in the stdout table.
#[derive(Debug, Clone)]
pub enum MetricValue {
    Float(f64),
    Int(i128),
    Text(String),
}

impl MetricValue {
    fn format(&self) -> String {
        match self {
            MetricValue::Float(value) => format_value(*value),
            MetricValue::Int(value) => value.to_string(),
            MetricValue::Text(value) => value.clone(),
        }
    }
}

/// One row of the stdout table.
#[derive(Debug, Clone)]
pub struct TableRow {
    pub mode: String,
    pub metric: String,
    pub value: MetricValue,
    pub runtime_ms: f64,
}

/// Run parameters recorded in `run.json`.
#[derive(Debug, Clone, Serialize)]
pub struct RunParameters {
    pub mode: String,
    pub seed: u64,
    pub out: String,
}

/// Summary numbers recorded in `run.json`.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub gate_count: usize,
    pub gate_state_count: usize,
    pub circuit_state_count: usize,
    pub table_row_count: usize,
    pub circuit_ground_state_energy: f64,
    pub circuit_ground_state_count: usize,
    pub total_runtime_ms: f64,
}

/// The complete `run.json` document.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub schema_version: u32,
    pub mode: String,
    pub seed: u64,
    pub parameters: RunParameters,
    pub gates: Vec<GateEvidence>,
    pub circuit: CircuitEvidence,
    pub summary: Summary,
}

/// The gates named in `tnsample.design.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    And,
    Or,
    Not,
    Copy,
    Set0,
    Set1,
    Xor,
}

impl Gate {
    /// Every gate, in the order listed by the design file.
    pub const ALL: [Gate; 7] = [
        Gate::And,
        Gate::Or,
        Gate::Not,
        Gate::Copy,
        Gate::Set0,
        Gate::Set1,
        Gate::Xor,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Gate::And => "AND",
            Gate::Or => "OR",
            Gate::Not => "NOT",
            Gate::Copy => "COPY",
            Gate::Set0 => "SET0",
            Gate::Set1 => "SET1",
            Gate::Xor => "XOR",
        }
    }

    pub fn variables(self) -> &'static [&'static str] {
        match self {
            Gate::And | Gate::Or | Gate::Xor => &["a", "b", "z"],
            Gate::Not | Gate::Copy => &["a", "z"],
            Gate::Set0 | Gate::Set1 => &["z"],
        }
    }

    pub fn formula(self) -> &'static str {
        match self {
            Gate::And => "s_a s_b - 2 s_a s_z - 2 s_b s_z - s_a - s_b + 2 s_z",
            Gate::Or => "s_a s_b - 2 s_a s_z - 2 s_b s_z + s_a + s_b - 2 s_z",
            Gate::Not => "s_a s_z",
            Gate::Copy => "-s_a s_z",
            Gate::Set0 => "s_z",
            Gate::Set1 => "-s_z",
            Gate::Xor => {
                "s_a s_b - s_a s_z - 2 s_a s_w - s_b s_z - 2 s_b s_w + 2 s_z s_w \
                 - s_a - s_b + s_z + 2 s_w"
            }
        }
    }

    /// XOR is the only gate with a helper spin.
    pub fn has_helper(self) -> bool {
        matches!(self, Gate::Xor)
    }

    /// Energy of `bits` (in `variables()` order) with an explicit helper spin.
    /// The helper is ignored by gates without one.
    pub fn energy(self, bits: &[u8], helper: u8) -> f64 {
        match self {
            Gate::And => and_energy(bits[0], bits[1], bits[2]),
            Gate::Or => or_energy(bits[0], bits[1], bits[2]),
            Gate::Not => not_energy(bits[0], bits[1]),
            Gate::Copy => copy_energy(bits[0], bits[1]),
            Gate::Set0 => set0_energy(bits[0]),
            Gate::Set1 => set1_energy(bits[0]),
            Gate::Xor => xor_energy(bits[0], bits[1], bits[2], helper),
        }
    }
}

/// All `2^n` bit assignments in lexicographic order (last bit changes fastest).
pub fn assignments(n: usize) -> Vec<Vec<u8>> {
    (0..(1usize << n))
        .map(|mask| (0..n).map(|i| ((mask >> (n - 1 - i)) & 1) as u8).collect())
        .collect()
}

fn metric_name(name: &str, bits: &[u8]) -> String {
    let mut metric = String::from(name);
    metric.push('(');
    for (i, bit) in bits.iter().enumerate() {
        if i > 0 {
            metric.push(',');
        }
        let _ = write!(metric, "{bit}");
    }
    metric.push(')');
    metric
}

fn summarize(states: &[StateRecord]) -> (f64, usize) {
    let ground = states
        .iter()
        .map(|s| s.energy)
        .fold(f64::INFINITY, f64::min);
    let count = states.iter().filter(|s| s.energy == ground).count();
    (ground, count)
}

/// Enumerate every state of one gate, minimizing over `w` for XOR.
pub fn gate_evidence(gate: Gate) -> (GateEvidence, Vec<TableRow>) {
    let variables = gate.variables();
    let n = variables.len();
    let mut states = Vec::with_capacity(1 << n);
    let mut rows = Vec::with_capacity(1 << n);
    let mut runtime_ms = 0.0;

    for bits in assignments(n) {
        let start = Instant::now();
        let (energy, argmin_helper) = if gate.has_helper() {
            let mut best_energy = f64::INFINITY;
            let mut best_w = 0u8;
            for w in 0..=1u8 {
                let candidate = gate.energy(&bits, w);
                if candidate < best_energy {
                    best_energy = candidate;
                    best_w = w;
                }
            }
            (best_energy, Some(best_w))
        } else {
            (gate.energy(&bits, 0), None)
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;

        runtime_ms += elapsed;
        rows.push(TableRow {
            mode: MODE_GADGETS.to_string(),
            metric: metric_name(gate.name(), &bits),
            value: MetricValue::Float(energy),
            runtime_ms: elapsed,
        });
        states.push(StateRecord {
            bits,
            energy,
            argmin_helper,
        });
    }

    let (ground_state_energy, ground_state_count) = summarize(&states);
    let evidence = GateEvidence {
        name: gate.name().to_string(),
        variables: variables.iter().map(|v| v.to_string()).collect(),
        formula: gate.formula().to_string(),
        states,
        ground_state_energy,
        ground_state_count,
        runtime_ms,
    };
    (evidence, rows)
}

/// Enumerate the 16 states of `AND(a,b,t) + NOT(t,out) + SET1(out)`.
pub fn circuit_evidence() -> (CircuitEvidence, Vec<TableRow>) {
    let variables = ["a", "b", "t", "out"];
    let mut states = Vec::with_capacity(16);
    let mut rows = Vec::with_capacity(16);
    let mut runtime_ms = 0.0;

    for bits in assignments(variables.len()) {
        let start = Instant::now();
        let energy = circuit_energy(bits[0], bits[1], bits[2], bits[3]);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;

        runtime_ms += elapsed;
        rows.push(TableRow {
            mode: MODE_GADGETS.to_string(),
            metric: metric_name("CIRCUIT", &bits),
            value: MetricValue::Float(energy),
            runtime_ms: elapsed,
        });
        states.push(StateRecord {
            bits,
            energy,
            argmin_helper: None,
        });
    }

    let (ground_state_energy, ground_state_count) = summarize(&states);
    let evidence = CircuitEvidence {
        name: "CIRCUIT".to_string(),
        variables: variables.iter().map(|v| v.to_string()).collect(),
        formula: "AND(a,b,t) + NOT(t,out) + SET1(out)".to_string(),
        states,
        ground_state_energy,
        ground_state_count,
        runtime_ms,
    };
    (evidence, rows)
}

/// Build the `gadgets` report and its stdout table.
pub fn run_gadgets(seed: u64, out: &str) -> (RunReport, Vec<TableRow>) {
    let start = Instant::now();
    let mut gates = Vec::with_capacity(Gate::ALL.len());
    let mut table = Vec::new();

    for gate in Gate::ALL {
        let (evidence, rows) = gate_evidence(gate);
        gates.push(evidence);
        table.extend(rows);
    }

    let (circuit, circuit_rows) = circuit_evidence();
    table.extend(circuit_rows);

    let total_runtime_ms = start.elapsed().as_secs_f64() * 1000.0;
    let gate_state_count = gates.iter().map(|g| g.states.len()).sum();
    let summary = Summary {
        gate_count: gates.len(),
        gate_state_count,
        circuit_state_count: circuit.states.len(),
        table_row_count: table.len(),
        circuit_ground_state_energy: circuit.ground_state_energy,
        circuit_ground_state_count: circuit.ground_state_count,
        total_runtime_ms,
    };

    let report = RunReport {
        schema_version: SCHEMA_VERSION,
        mode: MODE_GADGETS.to_string(),
        seed,
        parameters: RunParameters {
            mode: MODE_GADGETS.to_string(),
            seed,
            out: out.to_string(),
        },
        gates,
        circuit,
        summary,
    };
    (report, table)
}

fn format_value(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.0}")
    } else {
        format!("{value}")
    }
}

/// Render the stdout table, including its header.
pub fn format_table(rows: &[TableRow]) -> String {
    let mut text = String::from("mode\tmetric\tvalue\truntime_ms\n");
    for row in rows {
        let _ = writeln!(
            text,
            "{}\t{}\t{}\t{:.6}",
            row.mode,
            row.metric,
            row.value.format(),
            row.runtime_ms
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn energies(gate: Gate) -> Vec<f64> {
        let (evidence, _) = gate_evidence(gate);
        evidence.states.iter().map(|s| s.energy).collect()
    }

    #[test]
    fn spin_maps_bits_to_pm_one() {
        assert_eq!(spin(0), -1.0);
        assert_eq!(spin(1), 1.0);
    }

    #[test]
    fn assignments_are_lexicographic_with_last_bit_fastest() {
        assert_eq!(
            assignments(2),
            vec![vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]
        );
        assert_eq!(assignments(3).len(), 8);
        assert_eq!(assignments(4).len(), 16);
    }

    #[test]
    fn and_energies_match_truth_table_minimum() {
        assert_eq!(
            energies(Gate::And),
            vec![-3.0, 9.0, -3.0, 1.0, -3.0, 1.0, 1.0, -3.0]
        );
        let (evidence, _) = gate_evidence(Gate::And);
        assert_eq!(evidence.ground_state_energy, -3.0);
        // a&b -> z holds for (0,0,0), (0,1,0), (1,0,0), (1,1,1).
        assert_eq!(evidence.ground_state_count, 4);
    }

    #[test]
    fn or_energies_match_truth_table_minimum() {
        assert_eq!(
            energies(Gate::Or),
            vec![-3.0, 1.0, 1.0, -3.0, 1.0, -3.0, 9.0, -3.0]
        );
        let (evidence, _) = gate_evidence(Gate::Or);
        assert_eq!(evidence.ground_state_energy, -3.0);
        assert_eq!(evidence.ground_state_count, 4);
    }

    #[test]
    fn not_and_copy_are_complements_within_a_sign() {
        assert_eq!(energies(Gate::Not), vec![1.0, -1.0, -1.0, 1.0]);
        assert_eq!(energies(Gate::Copy), vec![-1.0, 1.0, 1.0, -1.0]);
        assert_eq!(energies(Gate::Set0), vec![-1.0, 1.0]);
        assert_eq!(energies(Gate::Set1), vec![1.0, -1.0]);
    }

    #[test]
    fn xor_minimizes_over_helper_spin() {
        // Energy is minimized over w; the argmin is recorded for every row.
        assert_eq!(
            energies(Gate::Xor),
            vec![-4.0, -2.0, -2.0, -4.0, -2.0, -4.0, -4.0, -2.0]
        );
        let (evidence, _) = gate_evidence(Gate::Xor);
        let argmins: Vec<Option<u8>> = evidence.states.iter().map(|s| s.argmin_helper).collect();
        assert_eq!(
            argmins,
            vec![
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(0),
                Some(1),
                Some(0)
            ]
        );
        assert_eq!(evidence.ground_state_energy, -4.0);
        assert_eq!(evidence.ground_state_count, 4);
        // The stored minimum really is the minimum over both helper values.
        for state in &evidence.states {
            let w = state.argmin_helper.unwrap();
            let stored = xor_energy(state.bits[0], state.bits[1], state.bits[2], w);
            assert_eq!(stored, state.energy);
            for other in 0..=1u8 {
                let candidate = xor_energy(state.bits[0], state.bits[1], state.bits[2], other);
                assert!(state.energy <= candidate);
            }
        }
    }

    #[test]
    fn circuit_has_three_satisfying_states_at_minus_five() {
        let (evidence, _) = circuit_evidence();
        let energies: Vec<f64> = evidence.states.iter().map(|s| s.energy).collect();
        assert_eq!(
            energies,
            vec![
                -1.0, -5.0, 9.0, 9.0, -1.0, -5.0, 1.0, 1.0, -1.0, -5.0, 1.0, 1.0, 3.0, -1.0, -3.0,
                -3.0
            ]
        );
        assert_eq!(evidence.states.len(), 16);
        assert_eq!(evidence.ground_state_energy, -5.0);
        assert_eq!(evidence.ground_state_count, 3);
        let satisfying: Vec<Vec<u8>> = evidence
            .states
            .iter()
            .filter(|s| s.energy == evidence.ground_state_energy)
            .map(|s| s.bits.clone())
            .collect();
        assert_eq!(
            satisfying,
            vec![vec![0, 0, 0, 1], vec![0, 1, 0, 1], vec![1, 0, 0, 1]]
        );
    }

    #[test]
    fn report_has_every_row_and_consistent_summary() {
        let (report, table) = run_gadgets(2026, "runs/gadgets");
        assert_eq!(report.schema_version, SCHEMA_VERSION);
        assert_eq!(report.mode, MODE_GADGETS);
        assert_eq!(report.seed, 2026);
        assert_eq!(report.parameters.out, "runs/gadgets");
        assert_eq!(report.summary.gate_count, 7);
        assert_eq!(report.summary.gate_state_count, 36);
        assert_eq!(report.summary.circuit_state_count, 16);
        assert_eq!(report.summary.table_row_count, 52);
        assert_eq!(table.len(), 52);
        assert_eq!(report.summary.circuit_ground_state_energy, -5.0);
        assert_eq!(report.summary.circuit_ground_state_count, 3);
    }

    #[test]
    fn table_has_the_designed_header_and_four_columns() {
        let (_, table) = run_gadgets(2026, "runs/gadgets");
        let text = format_table(&table);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "mode\tmetric\tvalue\truntime_ms");
        assert_eq!(lines.len(), 53);
        for line in &lines[1..] {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 4, "bad row: {line}");
            assert_eq!(fields[0], "gadgets");
            assert!(fields[2].parse::<f64>().is_ok(), "value: {line}");
            assert!(fields[3].parse::<f64>().is_ok(), "runtime: {line}");
        }
        assert!(text.contains("gadgets\tAND(0,0,0)\t-3\t"));
        assert!(text.contains("gadgets\tXOR(1,1,0)\t-4\t"));
        assert!(text.contains("gadgets\tCIRCUIT(0,0,0,1)\t-5\t"));
    }
}
