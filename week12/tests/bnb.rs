//! Tests for `--mode bnb`: policy parsing, the workshop trace, and the
//! agreement of Branch-and-Bound with the HiGHS MILP reference.

use branchopt::bnb::{self, Policy};
use branchopt::instance::Instance;
use branchopt::model;
use branchopt::{format_table, run_bnb, BnbParams};

fn small_instances() -> Vec<Instance> {
    (0..3)
        .map(|id| Instance::generate(5, id, 12, 20).unwrap())
        .collect()
}

#[test]
fn policy_parsing() {
    assert_eq!(Policy::parse("most-frac").unwrap(), Policy::MostFrac);
    assert_eq!(Policy::parse("strong").unwrap(), Policy::Strong);
    assert_eq!(Policy::MostFrac.as_str(), "most-frac");
    assert_eq!(Policy::Strong.as_str(), "strong");
    assert!(Policy::parse("neural").is_err());
    assert!(Policy::parse("root-neural").is_err());
    assert!(Policy::parse("greedy").is_err());
}

#[test]
fn workshop_trace_matches_design() {
    let trace = bnb::workshop_trace().unwrap();
    assert!((trace.lp_optimum - 83.0 / 3.0).abs() < 1e-6);
    assert!((trace.integer_optimum - 27.0).abs() < 1e-6);
    assert_eq!(trace.nodes.len(), 3, "root plus the two x2 children");

    let root = &trace.nodes[0];
    assert_eq!(root.branch, "root");
    assert_eq!(root.status, "branched");
    assert_eq!(root.parent, None);
    assert!((root.lp_bound - 83.0 / 3.0).abs() < 1e-6);
    assert!((root.x[0] - 7.0 / 3.0).abs() < 1e-6);
    assert!((root.x[1] - 8.0 / 3.0).abs() < 1e-6);

    let lo = &trace.nodes[1];
    assert_eq!(lo.parent, Some(0));
    assert_eq!(lo.branch, "x2 <= 2");
    assert_eq!(lo.status, "integral");
    assert!((lo.lp_bound - 27.0).abs() < 1e-6);
    assert_eq!(lo.x, vec![3.0, 2.0]);

    let hi = &trace.nodes[2];
    assert_eq!(hi.parent, Some(0));
    assert_eq!(hi.branch, "x2 >= 3");
    assert_eq!(hi.status, "pruned_bound");
    assert!((hi.lp_bound - 26.75).abs() < 1e-6);
    assert_eq!(hi.x, vec![1.75, 3.0]);
}

#[test]
fn both_policies_match_highs() {
    for instance in small_instances() {
        let reference = model::solve_spinglass(&instance, true).unwrap().energy;
        for policy in [Policy::MostFrac, Policy::Strong] {
            let outcome = bnb::search(&instance, policy).unwrap();
            assert!(
                (outcome.energy - reference).abs() < 1e-9,
                "{policy:?} on instance {}: {} vs {}",
                instance.id,
                outcome.energy,
                reference
            );
            assert!(outcome.nodes >= 1);
            assert!(outcome.lp_solves >= outcome.nodes);
            assert_eq!(outcome.spins.len(), instance.n);
            assert!(outcome
                .spins
                .iter()
                .all(|s| (*s - 1.0).abs() < 1e-9 || (*s + 1.0).abs() < 1e-9));
        }
    }
}

#[test]
fn strong_branching_counts_trial_lps() {
    let instance = &small_instances()[0];
    let most = bnb::search(instance, Policy::MostFrac).unwrap();
    let strong = bnb::search(instance, Policy::Strong).unwrap();
    assert_eq!(
        most.lp_solves, most.nodes,
        "most-frac solves one LP per node"
    );
    assert!(
        strong.lp_solves > strong.nodes,
        "strong branching probes child LPs: {} solves for {} nodes",
        strong.lp_solves,
        strong.nodes
    );
    assert_eq!(most.energy, strong.energy);
}

#[test]
fn run_bnb_writes_trace_and_evidence() {
    let dir = tempfile::tempdir().unwrap();
    let params = BnbParams {
        spins: 12,
        edges: 20,
        count: 2,
    };
    let rows = run_bnb(params, 2026, Policy::MostFrac, dir.path(), false).unwrap();

    let table = format_table(&rows);
    assert_eq!(
        table.lines().next().unwrap(),
        "mode\tmetric\tvalue\truntime_ms"
    );
    for line in table.lines().skip(1) {
        assert_eq!(line.split('\t').count(), 4, "row: {line}");
        assert!(line.starts_with("bnb\t"), "row: {line}");
    }
    for metric in [
        "workshop.node0.lp_bound",
        "workshop.node1.status",
        "workshop.node2.branch",
        "inst00.energy",
        "inst00.highs_opt",
        "inst00.error",
        "inst00.nodes",
        "inst00.lp_solves",
        "mean_nodes",
        "total_lp_solves",
    ] {
        assert!(rows.iter().any(|r| r.metric == metric), "missing {metric}");
    }

    let raw = std::fs::read_to_string(dir.path().join("run.json")).unwrap();
    let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(json["mode"], "bnb");
    assert_eq!(json["seed"], 2026);
    assert_eq!(json["parameters"]["policy"], "most-frac");
    assert_eq!(json["highs"]["presolve"], false);
    assert_eq!(json["highs"]["threads"], 1);

    let trace = json["workshop_trace"]["nodes"].as_array().unwrap();
    assert_eq!(trace.len(), 3);
    assert_eq!(trace[1]["branch"], "x2 <= 2");
    assert_eq!(trace[2]["status"], "pruned_bound");

    let instances = json["instances"].as_array().unwrap();
    assert_eq!(instances.len(), 2);
    for (id, rec) in instances.iter().enumerate() {
        assert_eq!(rec["id"], id);
        assert!(
            (rec["energy"].as_f64().unwrap() - rec["highs_opt"].as_f64().unwrap()).abs() < 1e-9
        );
        assert_eq!(rec["error"].as_f64().unwrap(), 0.0);
        assert!(rec["nodes"].as_u64().unwrap() >= 1);
        assert!(rec["lp_solves"].as_u64().unwrap() >= rec["nodes"].as_u64().unwrap());
    }
    assert_eq!(json["summary"]["optimal_count"], 2);
}
