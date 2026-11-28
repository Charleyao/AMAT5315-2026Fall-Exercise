#!/usr/bin/env python3
"""Neural branch-score study: training curves and B&B size on unseen graphs.

Panel (a): training and validation cross-entropy versus epoch, with the best
checkpoint marked.  Panel (b): independently sorted explored nodes for
most-frac, neural and strong on the 16 unseen seed-3026 instances.

Reads artifacts/model.json, artifacts/bnb_strong/dataset.json and
artifacts/eval_test/run.json; it never trains or calls the solver.

Usage:
    python plot_neural_bnb.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS = Path("artifacts")
TRAIN_COLOR = "#264653"
VAL_COLOR = "#e76f51"
NEURAL_COLOR = "#2a9d8f"
STRONG_COLOR = "#e76f51"
MOST_COLOR = "#264653"


def load(path):
    return json.loads(path.read_text())


def main():
    model = load(ARTIFACTS / "model.json")
    dataset = load(ARTIFACTS / "bnb_strong/dataset.json")
    evaluation = load(ARTIFACTS / "eval_test/run.json")

    # ---------------------------------------------------------------- printout
    train_nodes = [n for n in dataset["nodes"] if n["split"] == "train"]
    val_nodes = [n for n in dataset["nodes"] if n["split"] == "validate"]
    train_instances = {n["instance"] for n in train_nodes}
    val_instances = {n["instance"] for n in val_nodes}
    overlap = train_instances & val_instances

    history = model["history"]
    checkpoint = model["checkpoint"]
    parity = evaluation["parity"]
    policies = {p["policy"]: p for p in evaluation["policies"]}

    print(
        f"training nodes   : {len(train_nodes)} over {len(train_instances)} instances\n"
        f"validation nodes : {len(val_nodes)} over {len(val_instances)} instances\n"
        f"instance overlap : {len(overlap)}"
    )
    print(
        f"best validation cross-entropy : {checkpoint['val_cross_entropy']:.9f} "
        f"(epoch {checkpoint['epoch']})"
    )
    print(
        f"max JAX parity error : logits {parity['max_abs_logit_error']:.3e}, "
        f"probabilities {parity['max_abs_probability_error']:.3e} "
        f"(passed={parity['passed']})"
    )
    max_highs = max(p["summary"]["max_abs_error"] for p in policies.values())
    print(f"max HiGHS error : {max_highs:.9f}")

    for name in ("most-frac", "neural"):
        equal = all(i["lp_solves"] == i["nodes"] for i in policies[name]["instances"])
        print(f"{name}: LP solves equal nodes on every instance : {equal}")
    for name in ("most-frac", "strong", "neural"):
        s = policies[name]["summary"]
        print(
            f"{name:<9}: mean nodes {s['mean_nodes']:.3f}, "
            f"mean time {s['mean_runtime_ms']:.1f} ms"
        )

    selected = evaluation["neural_vs_most"]
    by_policy = {
        name: {instance["id"]: instance for instance in policy["instances"]}
        for name, policy in policies.items()
    }
    instance_id = selected["instance"]
    print(
        f"\nlargest neural saving : instance {instance_id}, "
        f"{selected['nodes_saved']} nodes saved over most-frac"
    )
    for name in ("most-frac", "strong", "neural"):
        record = by_policy[name][instance_id]
        print(
            f"  {name:<9}: nodes {record['nodes']}, LP solves {record['lp_solves']}, "
            f"time {record['runtime_ms']:.1f} ms"
        )
    for label, splits in (
        ("most-frac", selected["most_frac_splits"]),
        ("neural", selected["neural_splits"]),
    ):
        for index, split in enumerate(splits):
            print(
                f"  {label} split {index}: node {split['node']}, depth {split['depth']}, "
                f"spin {split['spin']}, x={split['lp_value']:.6f}, "
                f"visit {split['first_child']:.0f} then {split['second_child']:.0f}"
            )

    # ------------------------------------------------------------- panel (a)
    epochs = np.asarray(history["epoch"])
    train_ce = np.asarray(history["train_cross_entropy"])
    val_ce = np.asarray(history["val_cross_entropy"])
    best_epoch = checkpoint["epoch"]
    best_val = checkpoint["val_cross_entropy"]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.15, 1]}
    )

    ax_a.plot(epochs, train_ce, color=TRAIN_COLOR, lw=1.8, label="training")
    ax_a.plot(epochs, val_ce, color=VAL_COLOR, lw=1.8, label="validation")
    ax_a.axvline(best_epoch, color="0.55", lw=1.2, ls="--", zorder=1)
    ax_a.scatter(
        [best_epoch], [best_val], s=90, marker="*", color="black", zorder=4,
        label=f"best checkpoint (epoch {best_epoch})",
    )
    ax_a.annotate(
        f"val CE {best_val:.4f}",
        xy=(best_epoch, best_val),
        xytext=(-70, 18),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "0.4"},
    )
    ax_a.set_xlabel("epoch")
    ax_a.set_ylabel("cross-entropy")
    ax_a.set_title("(a) Training and validation cross-entropy")
    ax_a.grid(alpha=0.3)
    ax_a.legend(frameon=False, loc="upper right")

    # ------------------------------------------------------------- panel (b)
    order = [("most-frac", MOST_COLOR, "o"), ("neural", NEURAL_COLOR, "D"), ("strong", STRONG_COLOR, "s")]
    for name, color, marker in order:
        s = policies[name]["summary"]
        nodes = np.sort([instance["nodes"] for instance in policies[name]["instances"]])
        ax_b.plot(
            np.arange(1, len(nodes) + 1),
            nodes,
            color=color,
            lw=1.8,
            marker=marker,
            ms=5,
            label=f"{name} (mean {s['mean_nodes']:.1f} nodes, {s['mean_runtime_ms']:.0f} ms)",
        )
    ax_b.set_xlabel("instance rank (sorted independently)")
    ax_b.set_ylabel("explored nodes (LP solved)")
    ax_b.set_title("(b) B&B tree size on 16 unseen graphs (seed 3026)")
    ax_b.set_xticks(np.arange(1, len(policies["neural"]["instances"]) + 1))
    ax_b.grid(alpha=0.3)
    ax_b.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle(
        f"Neural branch scores: {len(train_nodes)}+{len(val_nodes)} nodes "
        f"({len(train_instances)} train / {len(val_instances)} validation instances), "
        f"best val CE {best_val:.4f} at epoch {best_epoch}",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    out_path = ARTIFACTS / "neural_bnb.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
