import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retrieval.wave3a import Native, weighted_rrf
from retrieval.wave3b import NAMES, WEIGHTS
from retrieval.wave4b_colab import projected
from retrieval.wave4b_data import ALPHAS, MODEL_SHA, REVISION, choose_b1, choose_fusion, padded, provenance, rank_reviews, ship_gate
from retrieval.wave4b_train import amp_scaler, backward, encode, load_checkpoint, loss, optimizer_step, save_checkpoint, snapshot


def test_provenance_and_amp(monkeypatch):
    audit = provenance()
    assert audit["revision"] == REVISION and len(REVISION) == 40
    assert audit["safetensors_sha256"] == MODEL_SHA and len(MODEL_SHA) == 64
    assert audit["documented_supervised_retrieval_data"] == []
    assert "English Wikipedia" in audit["documented_pretraining"]
    sentinel = object()
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda: sentinel)
    assert amp_scaler(torch) is sentinel


def test_snapshot_rejects_corrupt_public_weights(tmp_path, monkeypatch):
    import huggingface_hub

    source = tmp_path / "model.safetensors"
    source.write_bytes(b"bad weights")
    def download(model, *, revision, token, local_files_only, allow_patterns):
        assert (model, revision, token, local_files_only) == ("FacebookAI/roberta-large", REVISION, False, True)
        assert source.name in allow_patterns
        return tmp_path
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    with pytest.raises(ValueError, match="safetensors SHA-256 mismatch"):
        snapshot(torch, torch.device("cpu"), True)


def test_blockwise_mean_max_and_stable_ties(monkeypatch):
    monkeypatch.setattr("retrieval.wave4b_data.BLOCK", 2)
    docs = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    q = torch.tensor([[[1., 0.], [1., 0.], [0., 1.], [0., 1.], [0., 1.]]])
    results, timing = rank_reviews(torch, q, docs, ALPHAS, depth=5, return_timing=True)
    raw = (q @ docs.T).numpy()
    for a, result in results.items():
        values = raw.mean(1) + a * raw.max(1)
        wanted = np.argsort(-values, axis=1, kind="stable")
        np.testing.assert_array_equal(result.ranks, wanted)
        np.testing.assert_allclose(result.scores, np.take_along_axis(values, wanted, 1))
    assert timing["dot_seconds"] >= 0
    assert list(padded([1, 2, 3], 2)) == [([1, 2], 2), ([3, 3], 1)]


def test_five_way_selection_is_blind_to_confirmation():
    fixed = np.tile(np.arange(200, dtype=np.int32), (4, 1))
    discovered = np.tile(np.r_[999, np.arange(199)].astype(np.int32), (4, 1))
    incumbent = Native(fixed, np.zeros_like(fixed, dtype=np.float32))
    improved = Native(discovered, np.zeros_like(discovered, dtype=np.float32))
    sources = {name: Native(fixed + i * 200, incumbent.scores) for i, name in enumerate(NAMES)}
    baseline = weighted_rrf(tuple(v.ranks for v in sources.values()), WEIGHTS)
    ctx = SimpleNamespace(gold=np.array([999, 999, 0, 1]), pilot=np.array([0, 1]), confirmation=np.array([2, 3]))
    assert choose_b1(ctx, sources, baseline, {0.: improved})[0] == "0.0"
    trials = {0.: incumbent, 1.: improved}
    alpha, weights, fused = choose_fusion(ctx, sources, trials)
    assert alpha == 1. and weights[-1] > 0. and (fused[:2, :50] == 999).any(1).all()
    ctx.gold[2:] = [298, 297]
    confirmation_changed = choose_fusion(ctx, sources, trials)
    assert confirmation_changed[:2] == (alpha, weights)
    np.testing.assert_array_equal(confirmation_changed[2], fused)
    assert ship_gate(SimpleNamespace(gold=np.zeros(2000)), np.zeros((2000, 50)), 480.)["verdict"] == "PASS"
    assert ship_gate(SimpleNamespace(gold=np.zeros(2000)), np.zeros((2000, 50)), 480.1)["verdict"] == "FAIL"
    timing = dict(catalog_encode_seconds=100., review_encode_seconds=2., review_dot_seconds=3.,
                  rank_seconds_per_alpha=4., centroid_scoring_seconds=6.)
    assert projected(timing, 19858)["cold_test_retrieval_seconds"] == 109.
    assert projected(timing, 19858)["test_overhead_vs_centroid_seconds"] == 1.


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(40, 10)
        self.dropout = torch.nn.Dropout(.25)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


def make_parts():
    def batch(count, offset):
        ids = torch.arange(offset, offset + count * 2).reshape(count, 2) % 40
        return ids, torch.ones_like(ids)
    return [[batch(5, 0), batch(5, 10)], [batch(2, 20), batch(3, 24)]]


def test_embedding_gradient_replay_matches_full_graph():
    model = TinyEncoder()
    reference = copy.deepcopy(model)
    parts = make_parts()
    torch.manual_seed(42)
    expected = loss(torch, *[torch.cat([encode(torch, reference, *batch) for batch in tower]) for tower in parts],
                    torch.tensor([0, 3]))
    expected.backward()
    next_rng = torch.get_rng_state()
    torch.manual_seed(42)
    actual = backward(torch, model, torch.amp.GradScaler("cpu", enabled=False), parts, [0, 3])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(model.embedding.weight.grad, reference.embedding.weight.grad)
    assert torch.equal(next_rng, torch.get_rng_state())


def test_atomic_drive_checkpoint_resume_parity(tmp_path):
    runtime = torch.device("cpu")
    recipe = {"windows": 4}
    drive = tmp_path / "drive" / "checkpoint.pt"

    def setup():
        model = TinyEncoder()
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cpu", init_scale=16, growth_interval=1)
        return model, opt, scaler, torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 - 0.1 * i)

    def update(model, opt, scaler, scheduler):
        opt.zero_grad(set_to_none=True)
        backward(torch, model, scaler, make_parts(), [0, 3])
        assert optimizer_step(torch, model, opt, scaler)
        scheduler.step()

    torch.manual_seed(31)
    original = setup()
    update(*original)
    progress = {"windows": 1, "updates": 1, "microbatch": 6}
    save_checkpoint(torch, drive, *original, progress, recipe, runtime)
    update(*original)
    other = setup()
    assert load_checkpoint(torch, drive, *other, recipe, runtime) == progress
    assert other[2].get_scale() == 32
    update(*other)
    assert other[2].get_scale() == original[2].get_scale() == 64
    assert other[3].state_dict() == original[3].state_dict()
    torch.testing.assert_close(other[0].embedding.weight, original[0].embedding.weight, rtol=0, atol=0)
    with pytest.raises(ValueError, match="locked recipe"):
        load_checkpoint(torch, drive, *other, {"windows": 2}, runtime)
    assert [p.name for p in drive.parent.iterdir()] == ["checkpoint.pt"]
