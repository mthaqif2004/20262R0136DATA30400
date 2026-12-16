import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval import wave3c_dual_pilot as dual
from retrieval.late_interaction import ColBERT
from retrieval.wave3c_dual_colbert import fixed_groups, pad_catalog, parity, rank_fixed, safe_length
from retrieval.wave3c_dual_reviews import feature_sets, metrics_for_checkpoint, pack_independent, test_projections as project


def row(i):
    return {"query_id": str(i), "reviews": [{"text": str(i)}] * 5}


def test_colbert_token_budget_and_fixed_query_batch_tail():
    assert [safe_length(k, 512) for k in (32, 64, 96)] == [32, 64, 96]
    assert safe_length(96, 399) == 79
    with pytest.raises(ValueError):
        safe_length(32, 159)
    batch = list(fixed_groups([row(i) for i in range(10)], 8))
    assert [(len(x), n) for x, n in batch] == [(8, 8), (8, 2)]
    assert [r["query_id"] for r in batch[-1][0][:2]] == ["8", "9"]
    assert len(pad_catalog(list(range(129)))) == 256


def test_colbert_keeps_query_marker_and_mask_tokens_at_longer_lengths():
    class TinyTokenizer:
        pad_token_id = 0
        mask_token_id = 103

        def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
            assert max_length == 63 and padding == "max_length" and truncation
            ids = torch.zeros((len(texts), max_length), dtype=torch.long)
            ids[:, :3] = torch.tensor([101, 120, 102])
            output = SimpleNamespace(input_ids=ids, attention_mask=(ids != 0).long())
            output.to = lambda _: output
            return output

        def convert_tokens_to_ids(self, value):
            assert value == "[unused0]"
            return 1

    def encoder(ids, attention_mask):
        assert ids.shape == (2, 64)
        assert ids[0, :5].tolist() == [101, 1, 120, 102, 103]
        assert attention_mask[0, :5].tolist() == [1, 1, 1, 1, 0]
        return SimpleNamespace(last_hidden_state=torch.ones((2, 64, 4)))

    model = SimpleNamespace(tokenizer=TinyTokenizer(), model=encoder, device=torch.device("cpu"), linear=torch.eye(4))
    encoded, active = ColBERT.token_vectors(model, ["some", "text"], query=True, precision=torch.float32, review_length=64)
    assert encoded.shape == (2, 64, 4)
    assert active.all()


def test_cpu_colbert_rank_ties_and_tail_determinism():
    seen = []

    def tokens(text, *, query, precision, review_length):
        seen.append(len(text))
        assert query and precision == torch.float32 and review_length == 32
        return torch.ones((len(text), review_length, 128)), None

    model = SimpleNamespace(token_vectors=tokens, dtype=torch.float32)
    encoded = torch.ones((256, 1, 128)), torch.ones((256, 1), dtype=torch.bool)
    queries = [row(i) for i in range(10)]
    a = rank_fixed(torch, model, encoded, queries, 130, 32, lambda: None)
    b = rank_fixed(torch, model, encoded, queries, 130, 32, lambda: None)
    assert seen == [40, 40, 40, 40]
    np.testing.assert_array_equal(a, np.tile(np.arange(130), (10, 1)))
    assert parity(a, a, b)["fixed_batch_repeat_exact"]
    other = a.copy()
    other[9, :2] = [1, 0]
    audit = parity(a, other, b)
    assert audit["archive_rank_rows_changed"] == 1 and not audit["matches_archive_exactly"]


def test_per_review_token_budget_and_order():
    class NumericTokenizer:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def encode(self, text, *, add_special_tokens=False, truncation=False, max_length=None):
            assert not add_special_tokens
            values = list(map(int, text.split()))
            return values[:max_length] if truncation else values

    catalog = [dict(title="10 " * 64, store="11 " * 16, features="12 " * 95, description="13 " * 39),
               dict(title="17", store="", features="", description="")]
    queries = [{"reviews": [{"text": (str(90 + i) + " ") * (170 if i == 0 else 8)} for i in range(5)]}]
    pack, info = pack_independent(NumericTokenizer(), queries, catalog, np.array([[0, 1]]), lambda: None)
    assert pack.ids.shape == (10, 384)
    assert pack.query_ends.tolist() == [162, 10, 10, 10, 10] * 2
    assert pack.lengths[0] == 380 and pack.ids[5, 162] == 17
    assert pack.ids[:5, 1].tolist() == [90, 91, 92, 93, 94]
    assert np.count_nonzero(pack.ids[0] == 90) == 160
    assert info["reviews_truncated_at_160"] == info["queries_with_any_review_truncated"] == 1


def test_pooling_math_and_oof_schema():
    fixed, scores = feature_sets(np.array([[[1000, 999, 1, 0, -1]]]))
    assert scores.tolist() == [[[1000, 999, 1, 0, -1]]]
    assert fixed["max"].item() == 1000
    assert fixed["top2_mean"].item() == 999.5
    assert fixed["mean"].item() == 399.8
    assert np.isclose(fixed["logsumexp"].item(), 1000 + np.log1p(np.exp(-1)))
    rng = np.random.default_rng(42)
    candidates = np.tile(np.arange(50), (20, 1))
    raw = rng.standard_normal((20, 50, 5))
    gold = np.arange(20)
    raw[np.arange(20), gold] += 10
    result = metrics_for_checkpoint(candidates, gold, raw, rng.standard_normal((5, 20, 50)),
                                    rng.standard_normal((20, 50)))
    assert set(result) == {"max", "mean", "top2_mean", "logsumexp", "sorted5_logistic"}
    for data in result.values():
        assert set(data) == {"standalone", "with_lightgbm", "with_lightgbm_and_wave3b"}
        assert all(run["10"]["hits"] == 20 and run["20"]["n"] == 20 for run in data.values())
    projection = project({"scoring_seconds": 200}, 5, 15, 500)
    assert projection["50"]["pairs"] == 4964500 and projection["35"]["pairs"] == 3475150


def test_gate_thresholds_and_repeat_check():
    def metric(hits):
        return {"10": {"hits": hits, "recall": hits / 500, "n": 500}}
    a = {"settings": {"64_tok": {"fused_rrf": {"50": {"hits": 460}}, "query_encode_and_rank_seconds": 60,
                                  "cold_stage4_projection": {"total_seconds": 1950}}},
         "control": {"fixed_batch_repeat_exact": True, "standalone_recall_parity": True, "fused_recall_parity": True}}
    b = {"checkpoints": {"pretrained": {"rules": {"max": {"with_lightgbm": metric(372),
                                                            "with_lightgbm_and_wave3b": metric(376)}},
                                        "timing": {"cold_stage4_projection": {"50": {"projected_total_seconds": 3000},
                                                                               "35": {"projected_total_seconds": 2100}}}}}}
    gates = dual.gate_summary(a, b)
    assert gates["pilot_a_passed"] and not gates["pilot_b_passed"] and gates["pilot_b_three_way_passed"]
    a["control"]["fixed_batch_repeat_exact"] = False
    gates = dual.gate_summary(a, b)
    assert not gates["pilot_a_passed"] and gates["pilot_a_selected_hits"] == 460
    assert gates["a_plus_b_test_proxy_by_slots_seconds"]["35"] < gates["a_plus_b_test_proxy_by_slots_seconds"]["50"]


def test_report_header_dry_run_and_hard_budget(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("sys.argv", ["dual", "--dry-run"])
    assert dual.main() == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["cpu_only"] and dry["budget_minutes"] == 35 and dry["pilot_only"] == 500
    monkeypatch.setattr("sys.argv", ["dual", "--dry-run", "--budget-minutes", "36"])
    with pytest.raises(SystemExit):
        dual.main()
    path = tmp_path / "simulated"
    monkeypatch.setattr("sys.argv", ["dual", "--out", str(path)])
    monkeypatch.setattr(dual, "run", lambda args, sprint: sprint.report.update(go_gates={"fixture": True}))
    assert dual.main() == 0
    report = json.loads((path / "report.json").read_text())
    assert report["status"] == "complete" and report["training_updates"] == 0
    assert report["holdout_records_decoded"] == report["confirmation_records_decoded"] == 0
