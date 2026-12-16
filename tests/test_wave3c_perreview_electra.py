import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval import wave3c_perreview_electra as runner
from retrieval import wave3c_shipping_audit as shipping
from retrieval.data import file_hash
from retrieval.wave3c_electra_eval import shipping_decision, standalone, timing
from retrieval.wave3c_electra_train import HEAD, TrainingDeadline, load_local, train_and_publish
from retrieval.wave3c_perreview_train import PAIRS_PER_GROUP, accumulate
from retrieval.wave3c_probe_pack import PackedPairs
from retrieval.wave3c_probe_train import fit_updates


def test_electra_cpu_load_verifies_all_head_tensors(tmp_path):
    from transformers import ElectraConfig, ElectraForSequenceClassification

    config = ElectraConfig(vocab_size=24, hidden_size=16, embedding_size=16, intermediate_size=24,
        num_attention_heads=2, num_hidden_layers=1, max_position_embeddings=384, num_labels=1)
    fixture = ElectraForSequenceClassification(config)
    fixture.save_pretrained(tmp_path, safe_serialization=True)
    sha = file_hash(tmp_path / "model.safetensors")
    model, report = load_local(torch, tmp_path, sha)
    assert report["verified_head_tensors"] == list(HEAD) and report["score_direction"] == "higher_is_more_relevant"
    assert report["missing_keys"] == report["unexpected_keys"] == []
    inputs = torch.ones((PAIRS_PER_GROUP, 4), dtype=torch.long)
    assert model(inputs, token_type_ids=torch.zeros_like(inputs)).logits.shape == (40, 1)
    with pytest.raises(ValueError, match="SHA-256"):
        load_local(torch, tmp_path, "0" * 64)


def test_training_cutoff_keeps_last_update_and_publishes_for_evaluation(tmp_path):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(32, 1)

        def forward(self, input_ids, attention_mask, token_type_ids):
            return SimpleNamespace(logits=(self.embedding(input_ids)[..., 0] * attention_mask).sum(1, keepdim=True))

    class Timebox:
        calls = 0
        report = {}

        def check(self):
            self.calls += 1
            if self.calls == 2:
                raise TrainingDeadline("fixture deadline")

        def save(self):
            pass

    n = 3 * PAIRS_PER_GROUP
    raw = np.random.default_rng(23).integers(0, 32, size=(n, 8), dtype=np.int32)
    packed = PackedPairs(raw, np.full(n, 8, np.int16), np.full(n, 4, np.int16))
    sprint, model = Timebox(), Toy()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / 3)
    state = tmp_path / "checkpoint.pt"
    weights = tmp_path / "weights.pt"

    def fit():
        return fit_updates(torch, model, torch.device("cpu"), torch.float32, packed, opt, schedule,
                           {"effective_groups": 1, "updates": 3}, 1, sprint, state, accumulate_fn=accumulate)

    def publish():
        torch.save(model.state_dict(), weights)
        return {"path": str(weights)}

    result = train_and_publish(fit, publish, sprint)
    assert result["stop"] == "training_timebox" and result["record"]["step"] == 1
    checkpoint = torch.load(state, weights_only=True)
    assert checkpoint["progress"]["step"] == 1
    torch.testing.assert_close(torch.load(weights, weights_only=True)["embedding.weight"], checkpoint["model"]["embedding.weight"])
    assert model(torch.tensor([[1, 2]]), torch.ones(1, 2), None).logits.isfinite().all()
    assert runner.reserved_eval_seconds(.5, 1024, 500000) == 900
    assert runner.reserved_eval_seconds(2, 1024, 500000) > 900


def test_cascade_uses_disjoint_queries_and_returns_both_cutoffs(monkeypatch):
    rng = np.random.default_rng(11)
    n, w = 25, 50
    candidates = np.tile(np.arange(w), (n, 1))
    gold = np.arange(n)
    x = rng.normal(size=(n, w, 2))
    raw = rng.normal(size=(n, w, 5))
    raw[np.arange(n), gold] += 5
    x[np.arange(n), gold, 0] += 5
    ctx = SimpleNamespace(gold=gold, pilot=np.arange(10), conf=np.arange(10, n))
    monkeypatch.setattr(shipping, "fit_rank", lambda x, y, train, test: x[test, :, 0])
    result = shipping.evaluate(ctx, x, candidates, second_review_logits=raw, depths=(15, 20))
    assert set(result) == {"stage1", "linear@15", "linear@20", "lightgbm@15", "lightgbm@20"}
    assert result["lightgbm@15"]["confirmation"]["20"]["n"] == 15
    scores = standalone(ctx, candidates, raw, lambda: None)
    assert scores["sorted5_logistic"]["all_dev_5fold_cv"]["10"]["hits"] == n


def test_shipping_schema_pilot_winner_and_hard_cap(monkeypatch, capsys):
    t = timing(500000, 10, 440, 4)
    assert t["by_depth"]["50"]["test_pairs"] == 4_964_500
    assert t["by_depth"]["15"]["minilm_electra_pipeline_seconds"] > t["by_depth"]["15"]["electra_lightgbm_pipeline_seconds"]
    metrics = {"pilot_oof": {"10": {"hits": 399}}, "confirmation": {"10": {"hits": 0}}}
    options = {"electra_lightgbm": {"25": metrics}, "minilm_electra_cascade": {"linear@15": metrics}}
    result = shipping_decision(options, t)
    assert result["best_at_most_140_minutes"]["pilot_hits"] == 399
    assert result["fallback_at_most_125_minutes"]["seconds"] <= 7500
    monkeypatch.setattr("sys.argv", ["electra", "--dry-run"])
    assert runner.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["budget_minutes"] == 115 and report["training_hard_limit_minutes"] == 100 and report["dev_pairs"] == 500000
    monkeypatch.setattr("sys.argv", ["electra", "--dry-run", "--budget-minutes", "116"])
    with pytest.raises(SystemExit):
        runner.main()
