import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval import wave3c_perreview_eval as evaluation
from retrieval import wave3c_perreview_minilm as runner
from retrieval.wave3a import BudgetReached
from retrieval.wave3c_dual_reviews import POOL_RULES, pack_independent
from retrieval.wave3c_perreview_train import PAIRS_PER_GROUP, accumulate, pooled_loss, pretokenize, top50_negatives
from retrieval.wave3c_probe_train import fit_updates


class NumericTokenizer:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def encode(self, text, *, add_special_tokens, truncation=False, max_length=None):
        assert not add_special_tokens
        tokens = list(map(int, text.split()))
        return tokens[:max_length] if truncation else tokens


def fixture_groups(n):
    catalog = [dict(title=str(20 + i), store="", features="11 15", description="") for i in range(8)]
    rows = [{"reviews": [{"text": str(3 + (i + j) % 6)} for j in range(5)]} for i in range(n)]
    groups = np.tile(np.arange(8), (n, 1))
    return rows, catalog, groups


def test_40_pair_group_packing_matches_frozen_reference():
    rows, catalog, groups = fixture_groups(2)
    rows[0]["reviews"][0]["text"] = "10 " * 170
    catalog[0] = dict(title="12 " * 64, store="13 " * 16, features="14 " * 95, description="15 " * 39)
    packed, info = pretokenize(NumericTokenizer(), rows, catalog, groups, lambda: None)
    reference, _ = pack_independent(NumericTokenizer(), rows, catalog, groups, lambda: None)
    slots = np.r_[np.arange(40, 80), np.arange(40)]
    batch = packed.batch(slots)
    assert PAIRS_PER_GROUP == 40 and info["pairs"] == 80 and info["reviews_truncated_at_160"] == 1
    assert batch.ids.shape == (80, 384) and packed.lengths[0] == 380
    np.testing.assert_array_equal(batch.ids, reference.ids[slots])
    np.testing.assert_array_equal(batch.lengths, reference.lengths[slots])
    np.testing.assert_array_equal(batch.query_ends, reference.query_ends[slots])


def test_only_top50_negatives_and_max_two_variants():
    ranks = np.arange(100)
    variants = {1, 2, 4, 7, 51}
    wrong, n_variant, n_deep = top50_negatives(ranks, 0, variants.__contains__, None)
    assert wrong == [1, 2, 3, 5, 6, 8, 9] and n_variant == 2 and n_deep == 0
    wrong, n_variant, _ = top50_negatives(ranks, 0, lambda p: p > 50, None)
    assert wrong == list(range(1, 8)) and n_variant == 0
    wrong, n_variant, n_deep = top50_negatives(ranks, 0, lambda p: p < 49, None)
    assert wrong == [1, 2, 49, 0, 0, 0, 0] and n_variant == 2 and n_deep == 0
    wrong, n_variant, n_deep = top50_negatives(ranks, 0, lambda _: True, None)
    assert wrong == [1, 2, 0, 0, 0, 0, 0] and n_variant == 2 and n_deep == 0


def test_listwise_loss_backpropagates_to_all_five_reviews():
    logits = torch.zeros((2, 8, 5), requires_grad=True)
    loss, scores = pooled_loss(torch, logits, 2)
    assert scores.shape == (2, 8)
    assert loss.item() == pytest.approx(np.log(8))
    loss.backward()
    assert torch.all(logits.grad[:, 0] < 0)
    assert torch.all(logits.grad[:, 1:] > 0)
    torch.testing.assert_close(logits.grad.sum((1, 2)), torch.zeros(2))


def test_padding_cannot_compete_or_receive_a_gradient():
    rows, catalog, groups = fixture_groups(1)
    groups[0, 3:] = groups[0, 0]
    packed, _ = pretokenize(NumericTokenizer(), rows, catalog, groups, lambda: None)
    valid = torch.from_numpy(packed.candidate_valid)
    assert valid.tolist() == [[True, True, True, False, False, False, False, False]]
    logits = torch.zeros((1, 8, 5), requires_grad=True)
    with torch.no_grad():
        logits[:, 3:] = 1000
    loss, scores = pooled_loss(torch, logits, 1, valid)
    assert loss.item() == pytest.approx(np.log(3))
    assert torch.isneginf(scores[:, 3:]).all()
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, 3:]) == 0
    assert torch.all(logits.grad[:, 0] < 0) and torch.all(logits.grad[:, 1:3] > 0)


def test_budget_checkpoint_resume_is_exact_on_cpu(tmp_path):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.score = torch.nn.Sequential(torch.nn.Embedding(40, 5), torch.nn.Dropout(.2), torch.nn.Linear(5, 1))

        def forward(self, input_ids, attention_mask, token_type_ids):
            return SimpleNamespace(logits=(self.score(input_ids) * attention_mask[..., None]).sum(1))

    class Sprint:
        run_name = "Wave 3C Per-Review MiniLM"

        def __init__(self, stop=None):
            self.calls, self.stop, self.report = 0, stop, {}

        def check(self):
            self.calls += 1
            if self.calls == self.stop:
                raise BudgetReached("CPU fixture stop")

        def save(self):
            pass

    rows, catalog, groups = fixture_groups(16)
    groups[[0, 14], 3:] = 0
    packed, _ = pretokenize(NumericTokenizer(), rows, catalog, groups, lambda: None)
    recipe = {"updates": 4, "effective_groups": 4, "objective": "per-review"}

    def train(sprint, file, resume=None):
        model = Toy()
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda update: 1 - update / 4)
        fit_updates(torch, model, torch.device("cpu"), torch.float32, packed, opt, scheduler, recipe,
                    2, sprint, file, resume=resume, every=2, accumulate_fn=accumulate)
        return model

    torch.manual_seed(42)
    interrupted = Sprint(stop=4)
    ckpt = tmp_path / "partial.pt"
    with pytest.raises(BudgetReached):
        train(interrupted, ckpt)
    assert interrupted.report["checkpoint"]["step"] == 3 and interrupted.report["checkpoint"]["reason"] == "stopped"
    continued = train(Sprint(), tmp_path / "resume.pt", resume=ckpt)
    torch.manual_seed(42)
    full = train(Sprint(), tmp_path / "full.pt")
    for key, value in full.state_dict().items():
        torch.testing.assert_close(value, continued.state_dict()[key], rtol=0, atol=0)


def test_top100_to_top50_is_exact_prefix():
    ranks = np.tile(np.arange(100), (4, 1))
    values = np.arange(4 * 100 * 5).reshape(4, 100, 5)
    slots, scores = evaluation.slice_fifty(ranks, values, ranks[:, :50])
    np.testing.assert_array_equal(slots, ranks[:, :50])
    np.testing.assert_array_equal(scores, values[:, :50])
    with pytest.raises(ValueError, match="differs from the archived shortlist"):
        evaluation.slice_fifty(ranks, values, ranks[:, 50:])


def test_receipts_compare_pilot_ranks_against_the_pilot_only():
    fused = np.tile(np.arange(100), (7, 1))
    train_fused = np.tile(np.arange(100), (9, 1))
    pilot = np.asarray([1, 3, 6])
    ctx = SimpleNamespace(dev=[{"query_id": str(i)} for i in range(7)], pilot=pilot)
    probe = {"status": "complete", "dev_shortlist_sha256": runner.ranking_hash(fused),
             "training_shortlist_sha256": runner.ranking_hash(train_fused)}
    dual = {"status": "complete", "shortlist_sha256": runner.ranking_hash(fused[pilot, :50]),
            "scored_query_ids": ["1", "3", "6"]}
    runner.validate_receipts(ctx, fused, train_fused, probe, dual)
    wrong_scope = {**dual, "shortlist_sha256": runner.ranking_hash(fused[:, :50])}
    with pytest.raises(ValueError, match="pilot top-50 fingerprint differs"):
        runner.validate_receipts(ctx, fused, train_fused, probe, wrong_scope)
    with pytest.raises(ValueError, match="training shortlist fingerprint differs"):
        runner.validate_receipts(ctx, fused, train_fused[:, ::-1], probe, dual)


def test_evaluation_is_query_cross_fitted_and_selects_on_pilot(monkeypatch, tmp_path):
    rng = np.random.default_rng(18)
    rows = 25
    ranks = np.tile(np.arange(100), (rows, 1))
    raw = rng.standard_normal((rows, 100, 5))
    x = rng.standard_normal((rows, 100, 1))
    labels = np.arange(rows)
    raw[np.arange(rows), labels, :] += 6
    ctx = SimpleNamespace(pilot=np.arange(10), confirmation=np.arange(10, rows), gold=labels)
    slots, raw50 = evaluation.slice_fifty(ranks, raw, ranks[:, :50])
    written = []

    def base_predict(features, target, fit, held, check, model_file=None):
        assert len(np.intersect1d(fit, held)) == 0
        written.append((fit, held))
        return features[held, :, 0]

    monkeypatch.setattr(evaluation, "base_predict", base_predict)
    base = x[:, :50, 0]
    nested = np.stack([base[ctx.pilot]] * 5)
    result = evaluation.evaluate_reranking(ctx, slots, raw50, x[:, :50], base, nested, base, base, lambda: None)
    assert len(written) == 30
    assert set(result["methods"]) == set(POOL_RULES)
    for name, metrics in result["selected_metrics"].items():
        assert set(metrics) == {"pilot_oof", "confirmation", "pooled_dev", "all_dev_5fold_cv"}, name
        assert metrics["pilot_oof"]["10"]["hits"] == 10 and metrics["confirmation"]["20"]["n"] == 15
    promoted, final, cv = evaluation.evaluate_promotion(ctx, ranks, raw, x, tmp_path / "lgb.txt", lambda: None)
    assert final.shape == cv.shape == (rows, 50)
    changed = SimpleNamespace(**{**vars(ctx), "gold": np.r_[labels[:10], labels[10:] + 75]})
    edited, _, _ = evaluation.evaluate_promotion(changed, ranks, raw, x, tmp_path / "lgb.txt", lambda: None)
    assert edited["selected_method_by_pilot_oof"] == promoted["selected_method_by_pilot_oof"]


def test_report_schema_exact_gates_and_cap(monkeypatch, tmp_path, capsys):
    def record(standalone, three):
        return {"selected_metrics": {name: {"pooled_dev": {"10": {"hits": hits, "n": 2000}}}
                                      for name, hits in (("standalone", standalone), ("three_way", three))},
                "selected_pool_by_pilot_oof": {"standalone": "max", "three_way": "mean"}}

    assert not evaluation.go_gates(record(1315, 1489))["beat_rrf_standalone"]
    assert evaluation.go_gates(record(1316, 1490))["scale_to_heavy_backbone"]
    assert evaluation.go_gates(record(1380, 1300))["scale_to_heavy_backbone"]
    timing = evaluation.project_runtime(2000, 1000000, 15, 200, 2, 2527, 982, 6403, 6475)
    assert timing["projected_by_depth"]["50"]["test_pairs"] == 4964500
    assert timing["projected_by_depth"]["35"]["test_pairs"] == 3475150
    assert not timing["projected_by_depth"]["50"]["three_way_with_10min_headroom"]
    monkeypatch.setattr("sys.argv", ["perreview", "--dry-run"])
    assert runner.main() == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["budget_minutes"] == 60 and dry["holdout_records_decoded"] == 0
    assert dry["training_pairs_per_group"] == 40 and dry["checkpoint_interval"] == 250
    monkeypatch.setattr("sys.argv", ["perreview", "--dry-run", "--budget-minutes", "61"])
    with pytest.raises(SystemExit):
        runner.main()
    run = tmp_path / "sample"
    monkeypatch.setattr("sys.argv", ["perreview", "--out", str(run)])
    monkeypatch.setattr(runner, "run", lambda args, sprint: sprint.report.update(go_gates=evaluation.go_gates(record(1380, 1490))))
    assert runner.main() == 0
    report = json.loads((run / "report.json").read_text())
    assert report["status"] == "complete" and report["holdout_records_decoded"] == 0
