import hashlib
import json

import numpy as np
import pytest

from retrieval import stage4_assets as assets
from retrieval.stage4_assets import checked_files
from retrieval.stage4_cpu import export_submission, linear_scores, mean_tree_scores, validate_csv
from retrieval.stage4_infer import canonical_rows, gpu_stage, main, Run


def test_ckpt_fingerprint_and_missing_file(tmp_path):
    weights = tmp_path / "deberta.pt"
    expected = {weights.name: hashlib.sha256(b"weights").hexdigest()}
    with pytest.raises(ValueError, match="Missing Stage 4 assets"):
        checked_files(tmp_path, expected)
    weights.write_bytes(b"weights")
    assert checked_files(tmp_path, expected) == expected
    weights.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        checked_files(tmp_path, expected)


def test_preflight_checks_both_archives_and_every_checkpoint_on_cpu(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()

    def save(path, contents):
        path.write_bytes(contents)
        return hashlib.sha256(contents).hexdigest()

    expected = {name: save(tmp_path / name, name.encode()) for name in assets.LOCKED_FILES}
    monkeypatch.setattr(assets, "LOCKED_FILES", expected)
    catalog = save(data / "catalog.json", b"[]")
    test = save(data / "test_queries.json", b"[]")
    monkeypatch.setattr(assets, "CATALOG_SHA", catalog)
    monkeypatch.setattr(assets, "TEST_SHA", test)
    variant = save(tmp_path / "variants.pt", b"variants weights")
    receipt = {"subset": "train", "negative_source": "retrieval-upgrade-v1/variants", "split_id": assets.SPLIT_SHA,
               "inputs": {"catalog": catalog}, "weights_sha256": variant,
               "encoding": {"model": "facebook/contriever-msmarco", "revision": "abe8c1493371369031bcb1e02acb754cf4e162fa",
                            "product_tokens": 256, "review_tokens_each": 96}}
    (tmp_path / "variants-model.json").write_text(json.dumps(receipt), encoding="utf-8")
    assert assets.verify_assets(tmp_path, data)["variants.pt"] == variant
    (tmp_path / assets.BAG_ZIP).write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch.*bagged"):
        assets.verify_assets(tmp_path, data)


def test_export_parity_original_release_order_and_no_clobber(tmp_path):
    declared = ["TE00012", "TE00001", "TE00004"]
    rows = [{"query_id": identifier, "reviews": [{"text": "test review"}] * 5} for identifier in declared]
    canonical, original, reverse = canonical_rows(rows)
    assert declared == original and [row["query_id"] for row in canonical] == sorted(declared)
    ranks = np.tile(np.arange(10, dtype=np.int32), (3, 1)) + np.arange(3, dtype=np.int32)[:, None]
    items = [f"I{i:05d}" for i in range(12)]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    one = export_submission(a, declared, items, ranks[reverse])
    two = export_submission(b, declared, items, ranks[reverse], one["sha256"])
    assert one["sha256"] == two["sha256"] and a.read_bytes() == b.read_bytes()
    assert validate_csv(a.read_bytes(), declared, items) == 3
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_submission(a, declared, items, ranks[reverse][:, ::-1], "0" * 64)
    assert a.read_bytes() == b.read_bytes()


def test_validator_rejects_bad_header_duplicate_and_invalid_id(tmp_path):
    ids = ["TE00001", "TE00002"]
    items = [f"I{i:05d}" for i in range(10)]
    out = tmp_path / "test.csv"
    export_submission(out, ids, items, np.tile(np.arange(10), (2, 1)))
    raw = out.read_bytes()
    for data in (raw.replace(b"query_id", b"qid"), raw.replace(b"TE00002", b"TE00001"),
                 raw.replace(b"I00009", b"I00008"), raw.replace(b"I00009", b"NaN"),
                 raw.replace(b"I00009", b"I90000"), raw.replace(b"I00009", b'"I00009"'),
                 raw.replace(b"I00009", b" I00009"), raw.split(b"\r\nTE00002")[0] + b"\r\n"):
        with pytest.raises(ValueError):
            validate_csv(data, ids, items)


def test_cli_rejects_non_frozen_recipe_and_stops_at_missing_assets(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["infer", "--deberta-depth", "20", "--head", "linear"])
    with pytest.raises(SystemExit, match="2"):
        main()
    monkeypatch.setattr("sys.argv", ["infer", "--preflight", "--assets", str(tmp_path)])
    with pytest.raises(ValueError, match="Missing Stage 4 assets"):
        main()


def test_wave4b_checks_all_six_checkpoints_and_archive_on_cpu(tmp_path, monkeypatch):
    from retrieval import stage4_wave4b as wave4b

    def fixture(name):
        (tmp_path / name).write_bytes(name.encode("ascii"))
        return hashlib.sha256(name.encode("ascii")).hexdigest()

    actual_names = set(wave4b.NEURAL)
    assert actual_names == {"contriever-v3.pt", "colbert-4k.pt", "variants.pt", "roberta-large.pt",
                            "perreview-minilm.pt", "wave3b-deberta.pt"}
    monkeypatch.setattr(wave4b, "NEURAL", {name: fixture(name) for name in actual_names})
    monkeypatch.setattr(wave4b, "LOCKED_FILES", {wave4b.FEATURE_TOKENIZER: fixture(wave4b.FEATURE_TOKENIZER)})
    monkeypatch.setattr(wave4b, "CATALOG_SHA", fixture("catalog.json"))
    monkeypatch.setattr(wave4b, "TEST_SHA", fixture("test_queries.json"))
    bag_sha = fixture(wave4b.BAG)
    (tmp_path / (wave4b.BAG + ".sha256")).write_text(f"{bag_sha}  {wave4b.BAG}\n", encoding="ascii")
    assert actual_names <= wave4b.verify_assets(tmp_path, tmp_path).keys()
    for name in sorted(actual_names | {wave4b.BAG}):
        (tmp_path / name).write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            wave4b.verify_assets(tmp_path, tmp_path)
        fixture(name)


def test_saved_weight_architectures_prepare_on_cpu(tmp_path):
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertModel

    from retrieval.late_interaction import ColBERT, DIM
    from retrieval.stage4_gpu import FrozenDense, classifier

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[unused0]", "[unused1]", "blue", "adapter"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    config = BertConfig(vocab_size=len(vocab), hidden_size=8, num_attention_heads=2, num_hidden_layers=1,
                        intermediate_size=12, num_labels=1)
    config.save_pretrained(tmp_path)
    encoder = BertModel(config, add_pooling_layer=False)
    weights = tmp_path / "dense.pt"
    torch.save(encoder.state_dict(), weights)
    dense = FrozenDense(torch, tmp_path, weights, 320)
    assert dense.device.type == "cpu" and not dense.model.training and dense.product_tokens == 320
    state = {f"model.{name}": value for name, value in encoder.state_dict().items()}
    state["linear"] = torch.ones((DIM, config.hidden_size))
    colbert = ColBERT(torch.device("cpu"), snapshot=tmp_path, tuned_state=state)
    assert torch.equal(colbert.linear, state["linear"])
    reranker = BertForSequenceClassification(config)
    weights = tmp_path / "reranker.pt"
    torch.save(reranker.state_dict(), weights)
    _, loaded = classifier(torch, tmp_path, weights)
    assert not loaded.training and next(loaded.parameters()).device.type == "cpu"


def test_ensemble_averages_five_margins_on_one_thread():
    class Booster:
        def __init__(self, amount):
            self.amount = amount

        def predict(self, inputs, *, num_threads):
            assert num_threads == 1
            return inputs[:, 0] * self.amount

    x = np.arange(12).reshape(2, 3, 2)
    np.testing.assert_array_equal(mean_tree_scores([Booster(i) for i in range(1, 6)], x), x[..., 0] * 3)
    linear = [{"intercept": i, "coefficients": [i, 0]} for i in range(1, 6)]
    np.testing.assert_array_equal(linear_scores(linear, x), x[..., 0] * 3 + 3)


def test_gpu_stage_releases_after_scoring_without_cuda():
    from types import SimpleNamespace

    calls = []
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: calls.append("empty")))
    clock = Run(float("inf"))

    def score(_torch, state, check):
        check()
        calls.append(state)
        return "scores"

    assert gpu_stage(clock, torch, "fixture", score, "model") == "scores"
    assert calls == ["model", "empty"]
