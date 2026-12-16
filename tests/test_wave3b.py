import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from retrieval import wave3b
from retrieval.deberta_benchmark import pair_ids
from retrieval.wave3a import contriever_encoding, load_contriever, release_rows


class Tokenizer:
    cls_token_id = 1
    sep_token_id = 2

    def __init__(self):
        self.encode_calls = 0

    def encode(self, text, *, add_special_tokens, truncation, max_length):
        assert not add_special_tokens and truncation
        self.encode_calls += 1
        return list(map(int, text.split()))[:max_length]


def row(text):
    return {"reviews": [{"text": text}] * 5}


def test_token_caps_and_global_cached_pair_lengths():
    tokenizer = Tokenizer()
    verbose = row("10 " * 80)
    item = dict(title="20 " * 100, store="21 " * 30, features="22 " * 130, description="23 " * 100)
    short = dict(title="20", store="21", features="22", description="23")
    rows = [verbose, row("11")]
    old = wave3b.PrefixTokens(tokenizer, rows, [item, short], wave3b.OLD_BUDGET)
    assert old.pair(0, 0) == pair_ids(tokenizer, verbose, item, "prefix", max_length=384)
    cache = wave3b.PrefixTokens(tokenizer, rows, [item, short], wave3b.NEW_BUDGET)
    pair = cache.pair(0, 0)
    assert len(pair) == 384
    assert {token: pair.count(token) for token in (10, 20, 21, 22, 23)} == {10: 160, 20: 64, 21: 16, 22: 95, 23: 39}
    assert pair.count(1) == 1 and pair.count(2) == 9
    before = tokenizer.encode_calls
    candidates = np.array([[1, 0], [0, 1]])
    slots, lengths = wave3b.packed_order(cache, candidates)
    assert list(slots) == [3, 0, 2, 1]
    assert list(lengths) == [174, 384, 229, 19]
    assert tokenizer.encode_calls - before == 9  # Only the additional query and listing are encoded.


def test_global_scoring_scatters_logits_to_original_candidate_slots(monkeypatch):
    cuda = SimpleNamespace(synchronize=Mock(), reset_peak_memory_stats=Mock(), max_memory_allocated=Mock(return_value=0))
    fake_torch = SimpleNamespace(cuda=cuda, inference_mode=nullcontext, autocast=lambda *a, **kw: nullcontext())
    model = Mock()
    state = Tokenizer(), model, SimpleNamespace(type="cuda"), "bf16"
    rows = [row("10 " * 31), row("11")]
    catalog = [dict(title="20 " * 50, store="", features="", description=""),
               dict(title="21", store="", features="", description="")]
    candidates = np.array([[0, 1], [0, 1]])
    seen = []

    def predict(actual_model, tokenizer, device, dtype, texts):
        assert actual_model is model
        seen.extend(map(len, texts))
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.asarray(list(map(len, texts)))))

    monkeypatch.setattr(wave3b, "logits", predict)
    monkeypatch.setattr(wave3b, "SCORE_BATCH", 2)
    with patch.dict("sys.modules", {"torch": fake_torch}):
        scores, timing = wave3b.score_sorted(state, rows, catalog, candidates, wave3b.NEW_BUDGET, lambda: None)
    np.testing.assert_array_equal(scores, [[215, 166], [65, 16]])
    assert seen == [16, 65, 166, 215]
    assert timing["mean_padded_tokens"] == (72 * 2 + 216 * 2) / 4
    model.eval.assert_called_once()


def test_negative_mining_keeps_top_ranked_mistakes_passes_over_extra_variants():
    ranked = [0, 3, 4, 4, 1, 5, 2, 6, 7, 8, 9, 10]
    results, count = wave3b.choose_negatives(ranked, 0, {1, 2, 3, 5}.__contains__)
    assert count == 2
    assert results == [3, 1, 4, 6, 7, 8, 9]
    results, count = wave3b.choose_negatives(ranked, 0, {5}.__contains__)
    assert count == 1
    assert results == [5, 3, 4, 1, 2, 6, 7]


def test_too_few_regular_mistakes_produces_a_clear_error():
    with pytest.raises(ValueError, match="non-variant retrieval mistakes"):
        wave3b.choose_negatives(range(10), 0, lambda pid: pid < 9)


def test_retry_discards_partial_gradients_and_repeats_the_whole_update():
    class OOM(RuntimeError):
        pass

    events = []
    torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=OOM, empty_cache=lambda: events.append("empty")))
    optim = SimpleNamespace(zero_grad=lambda **kwargs: events.append(("zero", kwargs)))

    def attempt(groups):
        events.append(groups)
        if groups == 2:
            raise OOM("partial window")
        return "retried"

    output = wave3b.try_accumulate(torch, optim, attempt, 2, lambda: events.append("rng"), lambda: events.append("check"))
    assert output == ("retried", 1)
    assert events == [2, ("zero", {"set_to_none": True}), "empty", "rng", "check", 1]
    with pytest.raises(OOM):
        wave3b.try_accumulate(torch, optim, Mock(side_effect=OOM), 1, Mock(), Mock())
    with pytest.raises(ValueError):
        wave3b.try_accumulate(torch, optim, Mock(side_effect=ValueError), 2, Mock(), Mock())


def test_folds_exclude_outer_pilot_labels_and_only_use_frozen_model_for_confirmation():
    n, width = 27, 6
    pilot, confirmation = np.arange(25), np.arange(25, n)
    x = np.broadcast_to(np.arange(n)[:, None, None], (n, width, 1)).copy()
    targets = np.zeros((n, width), dtype=bool)
    targets[:, 0] = True
    fits = []

    def rank(train_x, train_y, arrays, destination, **kwargs):
        fit = frozenset(train_x[:, 0, 0])
        test = frozenset(arrays[0][:, 0, 0])
        assert not fit & test
        assert (fit | test) <= set(pilot)
        fits.append((fit, test))
        return (np.full(arrays[0].shape[:2], sum(fit), dtype=float),), {}

    class Booster:
        def __init__(self, model_file):
            assert model_file == "frozen.txt"

        def num_feature(self):
            return 1

        def predict(self, values, num_threads):
            assert set(values.ravel()) == set(confirmation)
            return np.full(len(values), 900.0)

    with patch.object(wave3b, "lightgbm_rank", rank), patch.dict("sys.modules", {"lightgbm": SimpleNamespace(Booster=Booster)}):
        scores, folds = wave3b.base_scores(x, targets, pilot, confirmation, Path("frozen.txt"), lambda: None)
    assert len(fits) == 30
    for fold, (fit, held, fold_scores) in enumerate(folds):
        assert set(fit) | set(held) == set(pilot)
        assert np.isfinite(fold_scores[pilot]).all() and np.isnan(fold_scores[confirmation]).all()
        for inner_fit, inner_held in fits[fold * 6 + 1: fold * 6 + 6]:
            assert not (inner_fit | inner_held) & set(held)
        np.testing.assert_array_equal(scores[held], fold_scores[held])
    assert (scores[confirmation] == 900).all()


def test_dev_selection_is_frozen_before_confirmation(tmp_path, monkeypatch):
    n, depth = 12, 12
    candidates = np.tile(np.arange(depth), (n, 1))
    x = np.zeros((n, depth, len(wave3b.COMPACT_FEATURES)), dtype=np.float32)
    neural, base = np.zeros((n, depth)), np.zeros((n, depth))
    p, c = np.arange(10), np.arange(10, n)
    ctx = SimpleNamespace(pilot=p, confirmation=c, gold=np.full(n, 11),
                          dev=[{"query_id": str(i)} for i in range(n)])
    folds = [(np.setdiff1d(p, held), held, base) for held in np.array_split(p, 5)]

    def predict(options, meta_x, z, targets, fit, score, destination=None):
        assert set(fit) <= set(p) and not set(fit) & set(score)
        out = {name: np.zeros((len(score), depth)) for name in options}
        out["stacker_full" if destination else "stacker_compact"][:, -1] = 1
        return out

    monkeypatch.setattr(wave3b, "fold_score", predict)
    result = wave3b.evaluate(ctx, SimpleNamespace(check=lambda: None), tmp_path, candidates, x, wave3b.COMPACT_FEATURES,
                            base, folds, neural)
    assert result["pilot_selected_blend"] == result["pilot_selected_stacker"] == "stacker_compact"
    assert result["metrics"]["stacker_full"]["confirmation"]["hits"] == 2
    with np.load(tmp_path / "dev-scores.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["candidates"], candidates)


def test_baseline_loads_the_model_in_the_state_tuple_and_rejects_changed_weights(tmp_path):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"checkpoint")
    sha = wave3b.file_hash(weights)
    (tmp_path / "training.json").write_text(json.dumps({"weights_sha256": sha, "settings": {
        "revision": wave3b.REVISION, "layout": "prefix", "epochs": 2, "train_groups": 16000,
        "token_budget": wave3b.OLD_BUDGET}}))
    (tmp_path / "comparison.json").write_text(json.dumps({"weights_sha256": sha, "shortlist": {"split": "fixed"}}))
    device = SimpleNamespace()
    model, loader = Mock(), Mock(return_value={"head": 1})
    ctx = SimpleNamespace(project=SimpleNamespace(split_id="fixed"))
    with patch.dict("sys.modules", {"torch": SimpleNamespace(load=loader)}):
        assert wave3b.old_checkpoint((None, model, device, None), ctx, tmp_path) == sha
        model.eval.assert_called_once_with()
        model.load_state_dict.assert_called_once_with({"head": 1}, strict=True)
        weights.write_bytes(b"damaged")
        with pytest.raises(ValueError, match="SHA-256"):
            wave3b.old_checkpoint((None, model, device, None), ctx, tmp_path)


def test_retriever_restore_calls_eval_on_the_inner_model(tmp_path):
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"checkpoint")
    inner = Mock()
    wrapper = SimpleNamespace(model=inner)  # No .eval() method on the wrapper.
    neural = SimpleNamespace(ENCODING={"product_tokens": 256}, torch=SimpleNamespace(device=str, load=Mock(return_value={})))
    project = SimpleNamespace(hashes={"catalog": "catalog"}, split_id="fixed")
    (tmp_path / "model.json").write_text(json.dumps({"weights_sha256": wave3b.file_hash(weights),
        "inputs": project.hashes, "split_id": project.split_id, "subset": "train", "encoding": contriever_encoding(neural, 320)}))
    with patch("retrieval.neural", neural, create=True):
        result, _ = load_contriever(SimpleNamespace(project=project), lambda device, cap: wrapper, tmp_path)
    assert result is wrapper
    inner.load_state_dict.assert_called_once_with({}, strict=True)
    inner.eval.assert_called_once_with()


def test_allowlist_never_decodes_the_holdout_record(tmp_path):
    release = tmp_path / "train_gold.json"
    sample = json.dumps({"query_id": "train", "reviews": [{}] * 5})
    # A malformed holdout payload would raise if the record were decoded.
    release.write_text(f'[{sample}, {{"query_id": "holdout", "reviews": INVALID}}]')
    assert list(release_rows(release, ["train"])) == ["train"]
