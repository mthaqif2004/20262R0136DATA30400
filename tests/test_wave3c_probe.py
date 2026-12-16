import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval import wave3c_probe as probe
from retrieval.wave3a import BudgetReached
from retrieval.wave3c_probe_pack import FORMATS, PackedPairs, PairPacker, window_scores
from retrieval.wave3c_probe_train import fit_updates, sample_negatives


class NumericTokenizer:
    pad_token_id, cls_token_id, sep_token_id, unk_token_id = 0, 1, 2, 3

    def __len__(self):
        return 400

    def encode(self, text, *, add_special_tokens=False, truncation=False, max_length=None):
        assert not add_special_tokens
        values = [int(token) for token in text.split() if token.isdecimal()]
        return values[:max_length] if truncation else values


def item(title):
    return {"title": title, "store": "70 " * 16, "features": "71 " * 140, "description": "72 " * 80}


def test_candidate_matching_and_static_parity_with_fixed_budget():
    tokenizer = NumericTokenizer()
    row = {"reviews": [{"text": "90 " * 35 + "34 " * 12 + "35 " * 13 + "93 " * 45}] * 5}
    packer = PairPacker(tokenizer, [item("34 " * 64), item("35 " * 64)])
    candidates = np.array([[0, 1]])
    static = packer.pack([row], candidates, "static_32")
    a = packer.pack([row], candidates, "snippet_32")
    b = packer.pack([row], candidates, "snippet_64")
    for packed in (static, a, b):
        assert packed.lengths.tolist() == [384, 384]
        assert packed.query_ends.tolist() == [166, 166]
        assert np.array_equal(packed.ids[:, 166:], static.ids[:, 166:])
    assert static.ids[0, :166].tolist().count(34) == 0
    assert a.ids[0, :166].tolist().count(34) == 60
    assert a.ids[1, :166].tolist().count(35) == 65
    assert b.ids[0, 1:65].tolist().count(34) > 0
    assert sum(x == 2 for x in b.ids[0]) == 9
    assert (packer.lookup == -1).all()


def test_window_starts_break_ties_at_the_first_position_and_handle_empty_review():
    score, start = window_scores(np.asarray([[0, 5, 0, 5, 0], [0, 0, 0, 0, 0]]), 2)
    np.testing.assert_array_equal(score, [5, 0])
    np.testing.assert_array_equal(start, [0, 0])
    score, start = window_scores(np.empty((2, 0)), 32)
    np.testing.assert_array_equal(score, [0, 0])
    np.testing.assert_array_equal(start, [0, 0])


def test_padding_and_token_types_are_dynamic_and_respect_query_listing_boundary():
    class Recorder(torch.nn.Module):
        def forward(self, input_ids, attention_mask, token_type_ids=None):
            self.ids, self.mask, self.segments = input_ids, attention_mask, token_type_ids
            return SimpleNamespace(logits=(input_ids * attention_mask).sum(1, keepdim=True).float())

    model = Recorder()
    rows = [{"reviews": [{"text": "30"}] * 5}]
    packer = PairPacker(NumericTokenizer(), [{"title": "34", "store": "", "features": "", "description": ""}])
    packed = packer.pack(rows, np.array([[0]]), "static_32")
    packed.forward(torch, model, torch.device("cpu"), torch.float32, np.array([0]), True)
    boundary, end = packed.query_ends[0], packed.lengths[0]
    assert model.ids.shape[1] == 16
    assert model.mask[0, :end].sum().item() == end
    assert model.segments[0, :boundary].sum().item() == 0
    assert model.segments[0, boundary:end].sum().item() == end - boundary
    assert not model.segments[0, end:].any()


def test_negative_sampling_uses_two_deep_strata_keeps_gold_out_and_caps_variants():
    ranking = np.arange(200)
    variants = {2, 3, 4, 52, 123}
    result, nv, nd = sample_negatives(ranking, 0, variants.__contains__, random.Random(42))
    assert len(result) == len(set(result)) == 7 and 0 not in result
    assert 2 == nv == len(variants.intersection(result))
    assert nd >= 2 and any(50 <= pid <= 99 for pid in result) and any(100 <= pid <= 149 for pid in result)
    assert result == sample_negatives(ranking, 0, variants.__contains__, random.Random(42))[0]
    with pytest.raises(ValueError, match="51–150"):
        sample_negatives(ranking, 0, lambda pid: pid >= 50, random.Random(42))


def test_budget_stop_resume_matches_uninterrupted_cpu_update(tmp_path):
    device = torch.device("cpu")

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Sequential(torch.nn.Embedding(40, 5), torch.nn.Dropout(.2), torch.nn.Linear(5, 1))

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            value = self.head(input_ids) * attention_mask[:, :, None]
            return SimpleNamespace(logits=value.sum(1))

    def fresh():
        model = ToyModel()
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        return model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1 - step / 4)

    class Sprint:
        def __init__(self, stop=None):
            self.report = {}
            self.stop = stop
            self.calls = 0

        def check(self):
            self.calls += 1
            if self.calls == self.stop:
                raise BudgetReached("test budget")

        def save(self):
            pass

    generator = np.random.default_rng(42)
    packed = PackedPairs(generator.integers(0, 40, (4 * 8 * 8, 8), dtype=np.int32),
                         np.full(256, 8, dtype=np.int16), np.full(256, 3, dtype=np.int16))
    recipe = {"effective_groups": 8, "updates": 4, "window": "test-only"}
    torch.manual_seed(63)
    model, opt, schedule = fresh()
    stopped = Sprint(stop=4)
    checkpoint = tmp_path / "interrupted.pt"
    with pytest.raises(BudgetReached):
        fit_updates(torch, model, device, torch.float32, packed, opt, schedule, recipe, 8, stopped, checkpoint, every=2)
    assert stopped.report["checkpoint"]["step"] == 3
    assert stopped.report["checkpoint"]["reason"] == "stopped"
    resumed, opt, schedule = fresh()
    fit_updates(torch, resumed, device, torch.float32, packed, opt, schedule, recipe, 8, Sprint(),
                tmp_path / "resumed.pt", resume=checkpoint, every=2)
    torch.manual_seed(63)
    uninterrupted, opt, schedule = fresh()
    fit_updates(torch, uninterrupted, device, torch.float32, packed, opt, schedule, recipe, 8, Sprint(),
                tmp_path / "full.pt", every=2)
    for a, b in zip(resumed.parameters(), uninterrupted.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_report_schema_and_selection_ignore_confirmation_labels():
    rng = np.random.default_rng(3)
    n = 12
    candidates = np.tile(np.arange(150, dtype=np.int32), (n, 1))
    mini, cpu, cpu_cv = (rng.random(candidates.shape) for _ in range(3))
    old = rng.random((n, 50))
    ctx = SimpleNamespace(pilot=np.arange(5), confirmation=np.arange(5, n), gold=np.arange(n))
    report, selected, cv = probe.evaluate_stage3(ctx, candidates, mini, cpu, cpu_cv, candidates[:, :50], old)
    assert selected.shape == cv.shape == (n, 50)
    for method in ("minilm_standalone", "minilm_lightgbm_rrf", "minilm_wave3b_lightgbm_overlap_blend"):
        data = report[method]
        assert set(data) == {"pilot_oof", "confirmation", "pooled_dev", "all_dev_5fold_cv"}
        assert set(data["pooled_dev"]) == {"10", "20", "30", "35", "50"}
        assert data["pilot_oof"]["10"]["n"] == 5 and data["confirmation"]["10"]["n"] == 7
    changed = SimpleNamespace(**{**vars(ctx), "gold": np.r_[ctx.gold[:5], np.full(7, 149)]})
    clean, _, _ = probe.evaluate_stage3(changed, candidates, mini, cpu, cpu_cv, candidates[:, :50], old)
    for key in ("selected_promotion_weights_minilm_lightgbm_rrf", "selected_blend_weights_minilm_wave3b_lightgbm"):
        assert clean[key] == report[key]


def test_stage1_blend_is_cross_fitted_for_each_candidate_format():
    rng = np.random.default_rng(13)
    candidates = np.tile(np.arange(50), (25, 1))
    gold = np.arange(25)
    layouts = {name: rng.normal(size=candidates.shape) for name in FORMATS}
    layouts["snippet_32"][np.arange(25), gold] = 50
    nested = rng.normal(size=(5, *candidates.shape))
    selected, values = probe.evaluate_formats(candidates, gold, layouts, nested)
    assert selected == "snippet_32"
    assert values[selected]["standalone"]["10"]["hits"] == 25
    assert values[selected]["wave3a_lightgbm_logistic_oof"]["20"]["n"] == 25


def test_dry_run_without_cuda_and_budget_ceiling(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["probe", "--dry-run"])
    assert probe.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["cpu_only"] and output["budget_minutes"] == 75 and tuple(output["stage1_formats"]) == FORMATS
    monkeypatch.setattr("sys.argv", ["probe", "--dry-run", "--budget-minutes", "76"])
    with pytest.raises(SystemExit):
        probe.main()
