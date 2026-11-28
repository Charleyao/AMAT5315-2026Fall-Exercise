"""Tests for train_branch.py (run with jax available).

    uv run --with jax==0.12.1 --with pytest python -m pytest -q test_train_branch.py
"""

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import train_branch as tb


def node(instance, split, index, scores):
    candidates = []
    for spin, score in enumerate(scores):
        values = [(spin + 1) * 0.1 + name_index * 0.01 for name_index in range(12)]
        candidates.append(
            {
                "spin": spin,
                "gains": [1.0, 1.0],
                "score": float(score),
                "pruned_children": 0,
                "features": dict(zip(tb.EXPECTED_FEATURES, values)),
            }
        )
    return {
        "instance": instance,
        "split": split,
        "node": index,
        "depth": index,
        "lp_bound": -1.0,
        "incumbent": None,
        "chosen_spin": int(np.argmax(scores)),
        "candidates": candidates,
    }


def synthetic_nodes():
    nodes = [
        node(0, "train", 0, [1.0, 2.0, 0.5]),
        node(0, "train", 1, [0.2, 0.1]),
        node(1, "train", 0, [3.0, 3.0 - 1e-12]),
        node(1, "train", 1, [0.4, 0.6, 0.1]),
    ]
    nodes += [node(36, "validate", index, [0.5, 1.0, 0.25]) for index in range(6)]
    return nodes


def write_dataset(path, nodes, features=None):
    document = {
        "schema": "branchopt/labels@1",
        "mode": "bnb",
        "policy": "strong",
        "seed": 2026,
        "parameters": {"spins": 22, "edges": 52, "count": 48, "policy": "strong"},
        "features": features or tb.EXPECTED_FEATURES,
        "max_nodes_per_instance": 80,
        "summary": {},
        "nodes": nodes,
    }
    path.write_text(json.dumps(document))
    return path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "dataset.json"
    write_dataset(path, synthetic_nodes())
    return tb.load_dataset(path)


def test_feature_order_matches_design():
    assert tb.EXPECTED_FEATURES == [
        "x_val", "frac_dist", "field_h", "abs_field_h", "deg_norm", "bond_bias",
        "eff_field", "abs_eff_field", "mean_bond_dual", "mean_bond_gap",
        "mean_nbr_frac", "gap_ratio",
    ]
    assert len(tb.EXPECTED_FEATURES) == 12


def test_target_is_uniform_over_ties():
    target = tb.node_target([1.0, 1.0 - 1e-12, 0.5])
    assert np.allclose(target, [0.5, 0.5, 0.0])

    target = tb.node_target([1.0, 0.5, 0.25])
    assert np.allclose(target, [1.0, 0.0, 0.0])

    # Relative tolerance: 1e-9 * max(1, |best|). At best=100 the tie window
    # is 1e-7, so a gap of 1e-8 ties but a gap of 1e-5 does not.
    assert np.allclose(tb.node_target([100.0, 100.0 - 1e-8]), [0.5, 0.5])
    assert np.allclose(tb.node_target([100.0, 100.0 - 1e-5]), [1.0, 0.0])


def test_standardizer_uses_training_rows_and_floors_std(dataset):
    mean, std = tb.fit_standardizer(dataset["train_nodes"])
    rows = np.concatenate([tb.node_matrix(n)[0] for n in dataset["train_nodes"]])
    assert np.allclose(mean, rows.mean(axis=0))
    assert np.allclose(std, np.maximum(rows.std(axis=0), 1e-6))
    assert np.all(std >= 1e-6)

    # A constant feature must hit the 1e-6 floor.
    nodes = [node(0, "train", 0, [1.0, 2.0])]
    for candidate in nodes[0]["candidates"]:
        candidate["features"]["field_h"] = 7.0
    _, std = tb.fit_standardizer(nodes)
    assert std[tb.EXPECTED_FEATURES.index("field_h")] == 1e-6


def test_padded_batch_shapes_and_targets(dataset):
    mean, std = tb.fit_standardizer(dataset["train_nodes"])
    x, y, mask = tb.padded_batch(dataset["train_nodes"], [0, 2], mean, std)
    assert x.shape[0] == 2 and x.shape[2] == 12
    assert x.shape[1] == 3  # widest node in the batch
    assert mask.dtype == jnp.bool_
    assert np.allclose(np.asarray(mask).sum(axis=1), [3, 2])
    assert np.allclose(np.asarray(y).sum(axis=1), [1.0, 1.0])
    assert x.dtype == jnp.float64


def test_masked_softmax_is_normalized_and_honours_mask():
    logits = jnp.asarray([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)
    mask = jnp.asarray([[True, True, True], [True, True, False]])
    log_probs = tb.masked_log_softmax(logits, mask)
    probs = jnp.exp(log_probs)
    assert np.allclose(np.asarray(probs.sum(axis=1)), 1.0)
    assert float(probs[0, 2]) > float(probs[0, 0])
    assert float(probs[1, 2]) == 0.0
    assert np.allclose(np.asarray(probs[1, :2]), [0.5, 0.5])


def test_regularization_excludes_biases():
    params = tb.init_params(jax.random.PRNGKey(1))
    assert params["w1"].dtype == jnp.float64
    base = float(tb.regularization(params))
    expected = tb.WEIGHT_DECAY * (
        float(jnp.sum(params["w1"] ** 2)) + float(jnp.sum(params["w2"] ** 2))
    )
    assert base == pytest.approx(expected, rel=1e-12)

    changed = dict(params)
    changed["b1"] = params["b1"] + 100.0
    changed["b2"] = params["b2"] + 100.0
    assert float(tb.regularization(changed)) == pytest.approx(base, rel=1e-12)


def test_logits_shape_and_dtype():
    params = tb.init_params(jax.random.PRNGKey(2))
    x = jnp.zeros((2, 5, 12), dtype=jnp.float64)
    logits = tb.candidate_logits(params, x)
    assert logits.shape == (2, 5)
    assert logits.dtype == jnp.float64


def test_checkpoint_rule():
    epochs = tb.checkpoint_epochs(120)
    assert epochs[0] == 1
    assert epochs[1:] == list(range(5, 121, 5))
    assert epochs[-1] == 120


def test_split_overlap_is_rejected(tmp_path):
    nodes = synthetic_nodes()
    nodes[4]["instance"] = 0  # validation node reusing a training instance
    path = write_dataset(tmp_path / "overlap.json", nodes)
    with pytest.raises(ValueError, match="overlap"):
        tb.load_dataset(path)


def test_feature_order_is_checked(tmp_path):
    nodes = synthetic_nodes()
    features = tb.EXPECTED_FEATURES[::-1]
    path = write_dataset(tmp_path / "bad-order.json", nodes, features)
    with pytest.raises(ValueError, match="feature names"):
        tb.load_dataset(path)


def test_tiny_training_is_deterministic_and_writes_output(dataset):
    first = tb.train_model(dataset, epochs=3)
    second = tb.train_model(dataset, epochs=3)

    assert first["history"] == second["history"]
    for name in ("w1", "b1", "w2", "b2"):
        assert np.array_equal(first["params"][name], second["params"][name])

    assert len(first["history"]["epoch"]) == 3
    assert all(math.isfinite(v) for v in first["history"]["train_cross_entropy"])
    assert all(math.isfinite(v) for v in first["history"]["val_cross_entropy"])
    assert first["best_epoch"] in tb.checkpoint_epochs(3)
    assert first["best_val_ce"] <= max(first["history"]["val_cross_entropy"]) + 1e-12
    assert len(first["probes"]) == 6

    output = tb.build_output(dataset, first)
    json.dumps(output)  # must be serializable
    assert output["schema"] == "branchopt/model@1"
    assert len(output["features"]) == 12
    assert len(output["weights"]["w1"]) == 12
    assert len(output["weights"]["w1"][0]) == 48
    assert len(output["standardization"]["mean"]) == 12
    assert len(output["history"]["train_cross_entropy"]) == 3
    for probe in output["probes"]:
        assert len(probe["features"][0]) == 12
        assert len(probe["features"]) == len(probe["spins"])
        assert len(probe["logits"]) == len(probe["spins"])
        assert sum(probe["probabilities"]) == pytest.approx(1.0, abs=1e-12)
        assert all(p >= 0 for p in probe["probabilities"])
