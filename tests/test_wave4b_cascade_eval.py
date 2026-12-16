from types import SimpleNamespace

import numpy as np
import pytest

from retrieval.wave3a import Native
from retrieval.wave3b_cache import fold_indices
from retrieval.wave4b_cascade_eval import aligned_cache, evaluate, extra_features, pair_lookup


def test_only_missing_query_product_pairs_are_scored_and_cache_reused(tmp_path, monkeypatch):
    target = np.array([[8, 3, 7], [7, 8, 3]])
    candidates = np.array([[3, 8, 2], [8, 7, 2]])
    logits = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
    values, missing = pair_lookup(target, candidates, logits)
    np.testing.assert_array_equal(missing, [[False, False, True], [False, False, True]])
    assert np.isnan(values[missing]).all()
    np.testing.assert_array_equal(values[0, :2], logits[0, [1, 0]])

    calls = []
    def score(model, asset, ctx, rows, products, offline):
        calls.append((model, rows.tolist(), products.tolist()))
        return np.array([products] * 5).T, {"model_inputs": 10}
    monkeypatch.setattr("retrieval.wave4b_cascade_eval.sparse_score", score)
    args = SimpleNamespace(out=tmp_path, assets=tmp_path, offline=True)
    data = SimpleNamespace(ids=["q0", "q1"], ctx=None)
    identity = {"candidates": "fixture"}
    merged, _ = aligned_cache(data, target, missing, values.copy(), args, "minilm", "perreview-minilm.pt", identity, False)
    assert calls == [("minilm", [0, 1], [7, 3])]
    np.testing.assert_array_equal(merged[missing], [[7] * 5, [3] * 5])
    np.testing.assert_array_equal(merged[~missing], values[~missing])
    recovered, _ = aligned_cache(data, target, missing, values, args, "minilm", "perreview-minilm.pt", identity, True)
    np.testing.assert_array_equal(recovered, merged)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="fresh --out"):
        aligned_cache(data, target, missing, values, args, "minilm", "perreview-minilm.pt", {}, True)


def test_roberta_native_columns_use_the_original_rank_and_top200_distribution():
    ranks = np.array([[6, 9, 3], [3, 6, 9]])
    raw = np.array([[7., 4., 1.], [12., 10., 9.]])
    result = extra_features(np.array([[9, 7, 6], [6, 9, 3]]), Native(ranks, raw))
    np.testing.assert_allclose(result[0, 0], [4, 1 / 62, 0, 3])
    np.testing.assert_allclose(result[0, 2], [7, 1 / 61, 3 / raw[0].std(), 0])
    np.testing.assert_allclose(result[1, 0], [10, 1 / 62, (10 - raw[1].mean()) / raw[1].std(), 2])
    assert np.isnan(result[0, 1, [0, 2, 3]]).all() and result[0, 1, 1] == 0


def test_nested_query_folds_and_pilot_only_confirmation():
    n, width = 50, 12
    ctx = SimpleNamespace(pilot=np.arange(25), confirmation=np.arange(25, n), gold=np.arange(n) * 20)
    slots = ctx.gold[:, None] + np.arange(width)
    feature = np.broadcast_to(np.arange(n)[:, None, None], (n, width, 1))
    stages = []

    def spy(x, labels, train, held):
        actual_train = x[train, 0, 0].astype(int)
        actual_held = x[held, 0, 0].astype(int)
        assert not set(actual_train) & set(actual_held)
        stage = 1 if x.shape[-1] == 1 else 2
        stages.append((stage, set(actual_train), set(actual_held)))
        return np.tile(-np.arange(labels.shape[1]), (len(held), 1))

    scores, _, _ = evaluate(ctx, feature, slots, np.zeros_like(slots), fit=spy, depth=10)
    outer = [*fold_indices(ctx.pilot, 5), *fold_indices(np.arange(n), 5)]
    for i, (train, held) in enumerate(outer):
        block = stages[i * 7:(i + 1) * 7]
        for stage, fitted, scored in block[:5]:
            assert stage == 1 and fitted | scored == set(train) and not (fitted | scored) & set(held)
        assert block[-2:] == [(stage, set(train), set(held)) for stage in (1, 2)]
    assert stages[-2:] == [(stage, set(ctx.pilot), set(ctx.confirmation)) for stage in (1, 2)]
    assert {k: v["hits"] for k, v in scores.items()} == {
        "pilot_oof": 25, "confirmation": 25, "pooled_dev": 50, "all_dev_5fold_cv": 50,
    }
