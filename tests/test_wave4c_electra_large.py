import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval.wave4b_train import amp_scaler, save_checkpoint
from retrieval.wave4c_eval import ROUTES, build_routes, evaluate, export_logits, masked_columns, requests, runtime
from retrieval.wave4c_text import DIFF_TOKENS, DiffPacker, MAX_TOKENS, attributes, diff_parts
from retrieval.wave4c_train import REVISION, SHA256, listwise, load_backbone, provenance, restore, update, verified_weights


class Tokenizer:
    cls_token_id, sep_token_id, pad_token_id = 2, 3, 0

    def encode(self, text, add_special_tokens=False, truncation=True, max_length=None):
        return [5 + ord(c) % 40 for c in text][:max_length]


def item(title, specs=""):
    return dict(title=title, store="s" * 80, features=specs, description="d" * 80)


def review(text):
    return {"reviews": [{"text": text}] * 5}


def test_provenance_pin_and_hash_gate(tmp_path, monkeypatch):
    audit = provenance()
    assert audit["revision"] == REVISION and len(REVISION) == 40
    assert audit["published_weights_sha256"] == SHA256 and len(SHA256) == 64
    assert audit["documented_external_ranking_supervision"] == []
    assert len(audit["documented_pretraining_corpora"]) == 5
    (tmp_path / "pytorch_model.bin").write_bytes(b"mock")
    with pytest.raises(ValueError, match="checksum"):
        verified_weights(tmp_path)
    monkeypatch.setattr("retrieval.wave4c_train.file_hash", lambda _: SHA256)
    assert verified_weights(tmp_path).name == "pytorch_model.bin"
    scaler = object()
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda: scaler)
    assert amp_scaler(torch) is scaler


def test_extract_and_pack_order_invariance_and_caps():
    catalog = [item("Drink 12 oz black AB123", "pack of 4"), item("Drink 16 oz white AB456", "pack of 4"),
               item("Drink 12 oz black AB123", "pack of 2")]
    profile = [attributes(row) for row in catalog]
    assert set(diff_parts(profile[0], profile)) == {"12 oz", "black", "ab123", "pack of 4"}
    assert set(diff_parts(profile[1], profile)) == {"16 oz", "white", "ab456", "pack of 4"}
    assert diff_parts(profile[0], [profile[0]]) == ()
    assert diff_parts(profile[0], profile[:2]) == ("12 oz", "black", "ab123")
    packer = DiffPacker(Tokenizer(), catalog)
    normal = packer.headers([0, 1, 2], [0, 1, 2])
    reverse = packer.headers([2, 0, 1], [2, 1, 0])
    assert reverse == [normal[2], normal[0], normal[1]]
    assert all(len(h) <= DIFF_TOKENS for h in normal)
    packed, idx, valid = packer.training([review("q" * 120)], [(0, [0, 1, -1, 2])])
    assert idx.tolist() == [0, 1, 3] and valid.tolist() == [[True, True, False, True, False, False, False, False]]
    assert (packed.lengths <= MAX_TOKENS).all() and (packed.query_ends == 166).all()
    cursor = packed.query_ends[0]
    assert tuple(packed.ids[0, cursor:cursor + len(normal[0])]) == normal[0]


def test_transformers_electra_discriminator_backbone_transfer():
    from transformers import ElectraConfig, ElectraForPreTraining, ElectraForSequenceClassification

    config = ElectraConfig(vocab_size=50, embedding_size=16, hidden_size=16, num_hidden_layers=1,
                           num_attention_heads=2, intermediate_size=32, num_labels=1)
    base = ElectraForPreTraining(config)
    candidate = ElectraForSequenceClassification(config)
    ranking_head = copy.deepcopy(candidate.classifier.state_dict())
    children = base.state_dict()
    children["electra.embeddings_project.weight"] = torch.rand(16, 16)
    children["electra.embeddings_project.bias"] = torch.rand(16)
    discarded, unused = load_backbone(candidate, children)
    assert discarded and all(key.startswith("discriminator_predictions.") for key in discarded)
    assert unused == ["embeddings_project.bias", "embeddings_project.weight"]
    for key, weight in candidate.electra.state_dict().items():
        torch.testing.assert_close(weight, children[f"electra.{key}"], rtol=0, atol=0)
    for key, weight in candidate.classifier.state_dict().items():
        torch.testing.assert_close(weight, ranking_head[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="backbone"):
        load_backbone(candidate, {k: v for k, v in children.items() if k != "electra.embeddings.word_embeddings.weight"})
    with pytest.raises(ValueError, match="Legacy ELECTRA embedding projection"):
        load_backbone(candidate, {**children, "electra.embeddings_project.weight": torch.rand(16, 8)})
    with pytest.raises(ValueError, match="unknown.weight"):
        load_backbone(candidate, {**children, "electra.unknown.weight": torch.rand(16)})


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.Embedding(50, 1)
        self.drop = torch.nn.Dropout(.2)

    def forward(self, input_ids, attention_mask, token_type_ids):
        z = self.drop(self.weights(input_ids)).squeeze(-1)
        return SimpleNamespace(logits=(z * attention_mask * token_type_ids).sum(1, keepdim=True) / 16)


def test_effective_batch_and_checkpoint_parity(tmp_path):
    valid = np.asarray([[True, True, False], [True, False, True]])
    v = torch.tensor([3., 1., 2., 0.], requires_grad=True)
    value = listwise(torch, v, np.array([0, 1, 3, 5]), valid)
    torch.testing.assert_close(value, torch.nn.functional.softplus(torch.tensor(-2.)))
    value.backward()
    assert (v.grad != 0).all()

    packer = DiffPacker(Tokenizer(), [item("pack of 4"), item("pack of 6")])
    packed, idx, mask = packer.training([review("test"), review("example")], [(0, [0, 1]), (1, [1, 0])])
    recipe = {"updates": 3}
    path = tmp_path / "drive" / "checkpoint.pt"
    device = torch.device("cpu")

    def make():
        model = TinyModel()
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda j: 1 - .1 * j)
        return model, opt, scaler, scheduler

    torch.manual_seed(42)
    original = make()
    frozen = copy.deepcopy(original[0].state_dict())
    assert update(torch, *original, packed, idx, mask, 1)[0]
    assert not torch.equal(frozen["weights.weight"], original[0].weights.weight)
    progress = {"step": 1, "microbatch": 1}
    save_checkpoint(torch, path, *original, progress, recipe, device)
    assert update(torch, *original, packed, idx, mask, 1)[0]
    resumed = make()
    assert restore(torch, path, *resumed, recipe, device) == progress
    assert update(torch, *resumed, packed, idx, mask, 1)[0]
    torch.testing.assert_close(original[0].weights.weight, resumed[0].weights.weight, rtol=0, atol=0)
    assert original[2].state_dict() == resumed[2].state_dict()
    assert original[3].state_dict() == resumed[3].state_dict()
    with pytest.raises(ValueError, match="recipe"):
        restore(torch, path, *resumed, {"updates": 5}, device)


def test_nested_cascade_masks_and_distillation_output(tmp_path):
    n, width = 30, 28
    slots = np.tile(np.arange(width, dtype=np.int32), (n, 1))
    gold = np.zeros(n, np.int32)
    ctx = SimpleNamespace(gold=gold, pilot=np.arange(15), confirmation=np.arange(15, 30))
    x = np.broadcast_to(np.arange(n)[:, None, None], (*slots.shape, 1))
    db = np.zeros(slots.shape)

    def model(feature, labels, train, held):
        assert not (set(feature[train, 0, 0]) & set(feature[held, 0, 0]))
        return np.broadcast_to(-np.arange(labels.shape[1]), (len(held), labels.shape[1]))

    routes = build_routes(ctx, x, slots, fit=model)
    packer = DiffPacker(Tokenizer(), [item(f"Size {i} oz") for i in range(width)])
    queries, unique, mappings = requests(packer, [review("query")] * n, slots, routes)
    assert len(queries) == n and len(unique) == n * 25 and len(mappings) == 11
    values = np.asarray([-float(p) for _, p, _ in unique], np.float32)
    scores = [values[m] for m in mappings]
    result = evaluate(ctx, x, slots, db, routes, scores, fit=model)
    assert set(result) == set(ROUTES) and all(v["all_dev_5fold_cv"]["hits"] == n for v in result.values())
    masked = masked_columns(np.array([[6., 5., 1e9]]), 2, 3)
    assert np.isnan(masked[0, 2, :-1]).all() and masked[0, 2, -1] == 0
    out = tmp_path / "electra-dev-logits-at25.npz"
    assert len(export_logits(out, list(map(str, range(n))), slots, routes, scores, "weights")) == 64
    with np.load(out, allow_pickle=False) as z:
        assert z["logits"].shape == (n, 25)
        np.testing.assert_array_equal(z["logits"], -z["candidates"])
    projection = runtime({"pairs": 1000, "packing_seconds": 20, "scoring_seconds": 10}, 60, 5, 1000)
    assert projection["electra20"]["projected_minutes"] < projection["electra25"]["projected_minutes"]
