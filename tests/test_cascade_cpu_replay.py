from types import SimpleNamespace

import numpy as np

from retrieval import cascade_cpu_replay as replay


def test_electra_router_features_exclude_unscored_logits():
    raw = np.random.default_rng(42).normal(size=(2, 20, 5))
    route = np.tile(np.arange(10), (2, 1))
    mini = raw.mean(-1)
    a = replay.electra_features(raw, route, mini, mini)
    raw[:, 10:, :] = 1e6
    b = replay.electra_features(raw, route, mini, mini)
    np.testing.assert_array_equal(a, b)
    assert np.isnan(a[:, 10:, :-1]).all() and not a[:, 10:, -1].any()


def test_query_fold_routing_and_head_upgrades(monkeypatch):
    rng = np.random.default_rng(7)
    n, k = 50, 50
    slots = np.tile(np.arange(k), (n, 1))
    gold = np.arange(n) % 3
    mini = rng.normal(size=(n, k, 5))
    x = rng.normal(size=(n, k, 2))
    x[..., 0] += (slots == gold[:, None]) * 10
    db = x[..., 0]
    catalog = [dict(title=f"Industrial adapter {i}", features=f"size {i} in") for i in range(k)]
    ctx = SimpleNamespace(pilot=np.arange(25), conf=np.arange(25, n), slots=slots, gold=gold, catalog=catalog)

    def fake_tree(features, target, fit, held):
        assert not np.intersect1d(fit, held).size
        return features[held, :, 0]

    monkeypatch.setattr(replay, "trees", fake_tree)
    configs = {(15, 10, "sequential"): ("lightgbm", "ensemble", "sibling"),
               (15, 10, "parallel"): ("lightgbm",), replay.CONTROL: ("lightgbm",)}
    results, weights = replay.predict_routes(ctx, x, db, mini, mini.copy(), ["fused_rank", "f2"], ctx.pilot, ctx.conf, configs)
    assert len(results) == 5 and len(weights) == 1
    for ranking in results.values():
        assert (ranking == gold[ctx.conf, None]).any(1).all()
    assert replay.estimate((20, 10, "parallel")) < 135 < replay.estimate((20, 15, "sequential"))
