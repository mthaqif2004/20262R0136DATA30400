import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval import option_b
from retrieval import wave3c_shipping_audit as audit
from retrieval.wave3a import Native, weighted_rrf
from retrieval.wave3b import NAMES, WEIGHTS


def test_contrastive_query_and_doc_gradients():
    reviews = torch.randn(10, 7, requires_grad=True)
    docs = torch.randn(5, 7, requires_grad=True)
    q = option_b.review_pool(torch, torch.nn.functional.normalize(reviews))
    torch.testing.assert_close(q.norm(dim=-1), torch.ones(2))
    loss = option_b.contrastive(torch, q, torch.nn.functional.normalize(docs), torch.tensor([0, 3]))
    loss.backward()
    assert torch.all(reviews.grad.norm(dim=-1) > 0) and torch.all(docs.grad.norm(dim=-1) > 0)
    assert [(len(x), n) for x, n in option_b.padded_batches(list(range(9)), 8)] == [(8, 8), (8, 1)]


def test_synthetic_fusion_cache_and_cascade(monkeypatch):
    n = 30
    base = np.tile(np.arange(200, dtype=np.int32), (n, 1))
    sources = {name: Native(base.copy(), (-base).astype(np.float32)) for name in NAMES}
    incumbent = weighted_rrf(tuple(x.ranks for x in sources.values()), WEIGHTS)
    gold = np.arange(70, 70+n, dtype=np.int32)
    changed = base.copy()
    for i, p in enumerate(gold):
        changed[i, 0], changed[i, p] = p, 0
    bge = Native(changed, (-base).astype(np.float32))
    p, c = np.arange(15), np.arange(15, n)
    fused, weights, passed = option_b.fusion_choice(sources, bge, incumbent, p, gold)
    assert passed and weights[-1] > 0
    _, same, _ = option_b.fusion_choice(sources, bge, incumbent, p, np.r_[gold[p], np.zeros(len(c))])
    assert same == weights
    slots = fused[:, :50]
    rng = np.random.default_rng(7)
    cached = rng.normal(size=(n, 50, 5)).astype(np.float32)
    mini, known = option_b.aligned_cache(incumbent[:, :50], cached, slots)
    assert 0 < known.sum() < known.size
    mini[~known] = .1
    static = ((slots == gold[:, None]) * 10 + rng.normal(size=slots.shape))[..., None]
    db = static[..., 0].copy()

    def fit(x, y, train, test):
        assert not np.intersect1d(train, test).size
        return x[test, :, 0]

    monkeypatch.setattr(audit, "fit_rank", fit)
    result = option_b.cascade_delta(SimpleNamespace(pilot=p, conf=c, gold=gold), slots, bge, static, mini, db, lambda: None)
    assert result["pilot_oof"]["10"]["hits"] == 15
    assert result["all_dev_5fold_cv"]["10"]["hits"] == int((slots == gold[:, None]).any(1).sum())


def test_cli_fails_closed_before_creating_a_gpu_run(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("sys.argv", ["option_b", "--dry-run", "--minutes", "90"])
    assert option_b.main() == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cpu_only"] and data["minutes"] == 90 and not data["provenance_cleared"]
    for extra in (["--minutes", "91"], []):
        out = tmp_path / "no-run"
        monkeypatch.setattr("sys.argv", ["option_b", "--out", str(out), *extra])
        with pytest.raises(SystemExit):
            option_b.main()
        assert not out.exists()
