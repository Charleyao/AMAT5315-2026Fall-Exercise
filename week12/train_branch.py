#!/usr/bin/env python3
"""Train the shared per-spin branching-score MLP on Strong Branching labels.

Design: `train_branch.design.toml`.

    uv run --with jax==0.12.1 python train_branch.py \
        --dataset artifacts/bnb_strong/dataset.json --out artifacts/model.json
"""

import argparse
import json
import math
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

EXPECTED_FEATURES = [
    "x_val",
    "frac_dist",
    "field_h",
    "abs_field_h",
    "deg_norm",
    "bond_bias",
    "eff_field",
    "abs_eff_field",
    "mean_bond_dual",
    "mean_bond_gap",
    "mean_nbr_frac",
    "gap_ratio",
]
N_FEATURES = len(EXPECTED_FEATURES)
HIDDEN = 48
EPOCHS = 120
LR = 4e-3
BATCH_SIZE = 64
SEED = 2026
WEIGHT_DECAY = 2e-4
TARGET_REL_TOL = 1e-9
N_PROBES = 6
STD_FLOOR = 1e-6


# ---------------------------------------------------------------- data
def load_dataset(path):
    document = json.loads(Path(path).read_text())
    if document.get("schema") != "branchopt/labels@1":
        raise ValueError(f"unexpected dataset schema: {document.get('schema')!r}")
    if document["features"] != EXPECTED_FEATURES:
        raise ValueError("dataset feature names/order do not match the design")

    nodes = document["nodes"]
    train_nodes = [node for node in nodes if node["split"] == "train"]
    validate_nodes = [node for node in nodes if node["split"] == "validate"]
    if not train_nodes or not validate_nodes:
        raise ValueError("dataset needs both training and validation nodes")

    train_instances = {node["instance"] for node in train_nodes}
    validate_instances = {node["instance"] for node in validate_nodes}
    overlap = train_instances & validate_instances
    if overlap:
        raise ValueError(f"train/validation instance overlap: {sorted(overlap)}")

    return {
        "document": document,
        "feature_names": document["features"],
        "train_nodes": train_nodes,
        "validate_nodes": validate_nodes,
        "train_instances": train_instances,
        "validate_instances": validate_instances,
        "overlap": overlap,
    }


def node_matrix(node):
    """Candidate feature matrix, scores and spins for one node."""
    candidates = node["candidates"]
    features = np.asarray(
        [[candidate["features"][name] for name in EXPECTED_FEATURES] for candidate in candidates],
        dtype=np.float64,
    )
    scores = np.asarray([candidate["score"] for candidate in candidates], dtype=np.float64)
    spins = np.asarray([candidate["spin"] for candidate in candidates], dtype=np.int64)
    return features, scores, spins


def node_target(scores):
    """Uniform over candidates within 1e-9 * max(1, |best|) of the best score."""
    scores = np.asarray(scores, dtype=np.float64)
    best = float(scores.max())
    tolerance = TARGET_REL_TOL * max(1.0, abs(best))
    winners = scores >= best - tolerance
    return winners.astype(np.float64) / winners.sum()


def fit_standardizer(nodes):
    """Mean and std over all training candidate rows; std floored at 1e-6."""
    rows = np.concatenate([node_matrix(node)[0] for node in nodes], axis=0)
    mean = rows.mean(axis=0)
    std = np.maximum(rows.std(axis=0), STD_FLOOR)
    return mean, std


def padded_batch(nodes, indices, mean, std):
    """Standardize and pad a set of nodes to a common candidate count."""
    matrices = []
    targets = []
    for index in indices:
        features, scores, _ = node_matrix(nodes[index])
        matrices.append((features - mean) / std)
        targets.append(node_target(scores))
    width = max(matrix.shape[0] for matrix in matrices)
    batch = len(matrices)
    x = np.zeros((batch, width, N_FEATURES), dtype=np.float64)
    y = np.zeros((batch, width), dtype=np.float64)
    mask = np.zeros((batch, width), dtype=bool)
    for row, (matrix, target) in enumerate(zip(matrices, targets)):
        k = matrix.shape[0]
        x[row, :k] = matrix
        y[row, :k] = target
        mask[row, :k] = True
    return jnp.asarray(x), jnp.asarray(y), jnp.asarray(mask)


# ---------------------------------------------------------------- model
def init_params(key):
    key_w1, key_w2 = jax.random.split(key)
    w1 = jax.random.normal(key_w1, (N_FEATURES, HIDDEN), dtype=jnp.float64) * math.sqrt(
        2.0 / (N_FEATURES + HIDDEN)
    )
    b1 = jnp.zeros((HIDDEN,), dtype=jnp.float64)
    w2 = jax.random.normal(key_w2, (HIDDEN,), dtype=jnp.float64) * math.sqrt(
        2.0 / (HIDDEN + 1)
    )
    b2 = jnp.zeros((), dtype=jnp.float64)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def candidate_logits(params, x):
    """x: [batch, candidates, 12] -> [batch, candidates]."""
    hidden = jnp.tanh(jnp.einsum("bki,ih->bkh", x, params["w1"]) + params["b1"])
    return jnp.einsum("bkh,h->bk", hidden, params["w2"]) + params["b2"]


def masked_log_softmax(logits, mask):
    masked = jnp.where(mask, logits, -jnp.inf)
    maximum = jnp.max(masked, axis=1, keepdims=True)
    shifted = masked - maximum
    log_normalizer = jnp.log(jnp.sum(jnp.exp(shifted) * mask, axis=1, keepdims=True))
    return shifted - log_normalizer


def cross_entropy(params, x, y, mask):
    log_probs = masked_log_softmax(candidate_logits(params, x), mask)
    # Padded candidates have log_prob = -inf; keep their 0 * -inf out of the sum.
    return -jnp.sum(jnp.where(mask, y * log_probs, 0.0)) / x.shape[0]


def regularization(params):
    """2e-4 times the sum of squared weights; biases excluded."""
    return WEIGHT_DECAY * (jnp.sum(params["w1"] ** 2) + jnp.sum(params["w2"] ** 2))


def loss(params, x, y, mask):
    return cross_entropy(params, x, y, mask) + regularization(params)


# ---------------------------------------------------------------- Adam
def init_optimizer(params):
    return {
        "m": jax.tree.map(jnp.zeros_like, params),
        "v": jax.tree.map(jnp.zeros_like, params),
    }


def adam_step(params, optimizer, grads, step, learning_rate=LR):
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    m = jax.tree.map(lambda m, g: beta1 * m + (1 - beta1) * g, optimizer["m"], grads)
    v = jax.tree.map(lambda v, g: beta2 * v + (1 - beta2) * g * g, optimizer["v"], grads)
    m_hat = jax.tree.map(lambda m: m / (1 - beta1**step), m)
    v_hat = jax.tree.map(lambda v: v / (1 - beta2**step), v)
    params = jax.tree.map(
        lambda p, mh, vh: p - learning_rate * mh / (jnp.sqrt(vh) + epsilon),
        params,
        m_hat,
        v_hat,
    )
    return params, {"m": m, "v": v}


@jax.jit
def train_step(params, optimizer, x, y, mask, step):
    grads = jax.grad(loss)(params, x, y, mask)
    return adam_step(params, optimizer, grads, step)


@jax.jit
def evaluate(params, x, y, mask):
    return cross_entropy(params, x, y, mask)


def checkpoint_epochs(epochs=EPOCHS):
    """Epoch 1 and every fifth epoch."""
    return [1] + [epoch for epoch in range(5, epochs + 1, 5)]


def dataset_tensors(nodes, mean, std):
    return padded_batch(nodes, list(range(len(nodes))), mean, std)


# ---------------------------------------------------------------- training
def train_model(dataset, epochs=EPOCHS, seed=SEED):
    train_nodes = dataset["train_nodes"]
    validate_nodes = dataset["validate_nodes"]
    mean, std = fit_standardizer(train_nodes)

    all_train = list(range(len(train_nodes)))
    x_train, y_train, m_train = padded_batch(train_nodes, all_train, mean, std)
    x_val, y_val, m_val = padded_batch(validate_nodes, list(range(len(validate_nodes))), mean, std)

    params = init_params(jax.random.PRNGKey(seed))
    optimizer = init_optimizer(params)

    initial_train = float(evaluate(params, x_train, y_train, m_train))
    initial_val = float(evaluate(params, x_val, y_val, m_val))

    allowed = checkpoint_epochs(epochs)
    history_epochs = []
    train_history = []
    val_history = []
    best = {"epoch": None, "val_ce": jnp.inf, "params": None}
    step = 0

    for epoch in range(1, epochs + 1):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), epoch)
        order = np.asarray(jax.random.permutation(key, len(all_train)))
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start : start + BATCH_SIZE]
            x, y, mask = padded_batch(train_nodes, indices, mean, std)
            step += 1
            params, optimizer = train_step(params, optimizer, x, y, mask, step)

        train_ce = float(evaluate(params, x_train, y_train, m_train))
        val_ce = float(evaluate(params, x_val, y_val, m_val))
        history_epochs.append(epoch)
        train_history.append(train_ce)
        val_history.append(val_ce)

        if epoch in allowed and val_ce < best["val_ce"]:
            best = {
                "epoch": epoch,
                "val_ce": val_ce,
                "params": jax.tree.map(lambda value: np.array(value), params),
            }

    if best["params"] is None:  # epochs < 1
        best = {
            "epoch": epochs,
            "val_ce": val_history[-1] if val_history else initial_val,
            "params": jax.tree.map(lambda value: np.array(value), params),
        }

    probes = select_probes(validate_nodes, mean, std, best["params"])
    return {
        "initial_train_ce": initial_train,
        "initial_val_ce": initial_val,
        "final_train_ce": train_history[-1],
        "final_val_ce": val_history[-1],
        "best_epoch": best["epoch"],
        "best_val_ce": float(best["val_ce"]),
        "history": {
            "epoch": history_epochs,
            "train_cross_entropy": train_history,
            "val_cross_entropy": val_history,
        },
        "mean": mean,
        "std": std,
        "params": {name: np.asarray(value) for name, value in best["params"].items()},
        "probes": probes,
        "allowed_checkpoints": allowed,
    }


def select_probes(nodes, mean, std, params, count=N_PROBES):
    """Six evenly spaced validation nodes, with logits and softmax probabilities."""
    ordered = sorted(range(len(nodes)), key=lambda i: (nodes[i]["instance"], nodes[i]["node"]))
    if len(ordered) <= count:
        chosen = ordered
    else:
        positions = np.linspace(0, len(ordered) - 1, count).round().astype(int)
        chosen = [ordered[position] for position in positions]

    probes = []
    for index in chosen:
        node = nodes[index]
        features, _, spins = node_matrix(node)
        x = jnp.asarray((features.reshape(1, *features.shape) - mean) / std)
        mask = jnp.ones((1, features.shape[0]), dtype=bool)
        logits = candidate_logits(params, x)[0]
        probabilities = jnp.exp(masked_log_softmax(logits[None, :], mask)[0])
        probes.append(
            {
                "instance": node["instance"],
                "node": node["node"],
                "split": node["split"],
                "spins": spins.tolist(),
                "features": features.tolist(),
                "logits": np.asarray(logits).tolist(),
                "probabilities": np.asarray(probabilities).tolist(),
            }
        )
    return probes


def build_output(dataset, result):
    weights = {
        "w1": result["params"]["w1"].tolist(),
        "b1": result["params"]["b1"].tolist(),
        "w2": result["params"]["w2"].tolist(),
        "b2": float(result["params"]["b2"]),
    }
    return {
        "schema": "branchopt/model@1",
        "design": "train_branch.design.toml",
        "precision": "float64",
        "features": EXPECTED_FEATURES,
        "model": {
            "input": N_FEATURES,
            "hidden": HIDDEN,
            "activation": "tanh",
            "shared_per_spin": True,
            "probability": "masked softmax over the node's candidates",
        },
        "standardization": {
            "mean": result["mean"].tolist(),
            "std": result["std"].tolist(),
            "std_floor": STD_FLOOR,
        },
        "weights": weights,
        "training": {
            "optimizer": "adam",
            "learning_rate": LR,
            "batch_size": BATCH_SIZE,
            "epochs": len(result["history"]["epoch"]),
            "seed": SEED,
            "weight_decay": WEIGHT_DECAY,
            "target_relative_tolerance": TARGET_REL_TOL,
            "checkpoint_rule": "epoch 1 and every fifth epoch",
        },
        "checkpoint": {
            "epoch": result["best_epoch"],
            "val_cross_entropy": result["best_val_ce"],
        },
        "history": result["history"],
        "probes": result["probes"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    dataset = load_dataset(args.dataset)
    train_instances = len(dataset["train_instances"])
    validate_instances = len(dataset["validate_instances"])

    print(f"training nodes   : {len(dataset['train_nodes'])}")
    print(f"validation nodes : {len(dataset['validate_nodes'])}")
    print(f"training instances   : {train_instances}")
    print(f"validation instances : {validate_instances}")
    print(f"instance overlap     : {len(dataset['overlap'])}")

    result = train_model(dataset)
    output = build_output(dataset, result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")

    print(f"initial train cross-entropy : {result['initial_train_ce']:.6f}")
    print(f"initial validation cross-entropy : {result['initial_val_ce']:.6f}")
    print(f"final train cross-entropy : {result['final_train_ce']:.6f}")
    print(f"final validation cross-entropy : {result['final_val_ce']:.6f}")
    print(f"best checkpoint epoch : {result['best_epoch']}")
    print(f"best validation cross-entropy : {result['best_val_ce']:.6f}")
    print(f"parity probes : {len(result['probes'])}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
