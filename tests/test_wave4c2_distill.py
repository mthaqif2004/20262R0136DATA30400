import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import softmax

from retrieval.wave4b_train import optimizer_step, save_checkpoint
from retrieval.wave4c_train import restore
from retrieval.wave4c2_distill import report_dev, score_shards, shipping
from retrieval.wave4c2_train import TEMPERATURE, active_slots, backward, blended_targets, loss


def test_teacher_normalization_and_mask():
    valid = active_slots(np.array([[10, 20, 30, -1, 10], [11, 21, -1, -1, 11]]))
    one = np.array([[7, 8, 12, np.nan, np.inf], [2, 2, np.nan, np.inf, 100.]])
    two = np.array([[40, 15, 50, np.inf, np.nan], [6, 6, np.inf, np.nan, 100.]])
    first = one[0, :3]
    second = two[0, :3]
    expected = softmax(((first - first.mean()) / first.std() + (second - second.mean()) / second.std()) / 4)
    probs = blended_targets(one, two, valid)
    np.testing.assert_allclose(probs[0, :3], expected)
    np.testing.assert_allclose(probs[1, :2], [.5, .5])
    np.testing.assert_array_equal(probs[~valid], 0)
    np.testing.assert_allclose(probs.sum(1), 1.)


def test_masked_kl_ce_math_and_gradients():
    valid = torch.tensor([[True, True, False], [True, False, True]])
    raw = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5).requires_grad_()
    p = torch.tensor([[.6, .4, 0.], [.7, 0., .3]])
    expected = []
    for logits, target, mask in zip(raw, p, valid, strict=True):
        pooled = logits[mask].logsumexp(-1)
        target = target[mask]
        ce = -pooled.log_softmax(-1)[0]
        kl = (target * (target.log() - (pooled / TEMPERATURE).log_softmax(-1))).sum()
        expected.append(.5 * ce + .5 * TEMPERATURE ** 2 * kl)
    actual = loss(torch, raw, p, valid)
    torch.testing.assert_close(actual, torch.stack(expected).mean())
    actual.backward()
    assert torch.isfinite(raw.grad).all()
    assert (raw.grad[~valid] == 0).all()
    assert (raw.grad[valid] != 0).any()


def test_distillation_resume_parity_and_padding_excluded(tmp_path):
    device = torch.device("cpu")
    valid = np.ones((2, 8), dtype=bool)
    valid[0, 3] = False
    p = np.where(valid, 1. / valid.sum(1, keepdims=True), 0.).astype(np.float32)
    calls = []

    class Packed:
        def forward(self, torch_module, model, device, dtype, slots, segments):
            assert segments and dtype == torch.float32
            calls.extend(slots.tolist())
            return model(torch.as_tensor(slots % 8, device=device)).flatten()

    def make():
        model = torch.nn.Sequential(torch.nn.Embedding(8, 1), torch.nn.Dropout(.2))
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        scaler = torch.amp.GradScaler("cpu", init_scale=8, growth_interval=1)
        return model, opt, scaler, torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 1 - .1 * i)

    def update(state):
        model, opt, scaler, schedule = state
        opt.zero_grad(set_to_none=True)
        value = backward(torch, model, device, Packed(), 0, 2, 1, p, valid, scaler)
        assert torch.isfinite(value) and optimizer_step(torch, model, opt, scaler)
        schedule.step()

    torch.manual_seed(42)
    original = make()
    update(original)
    assert len(calls) == 75 and not set(range(15, 20)) & set(calls)
    progress, recipe = {"step": 1, "microbatch": 1}, {"updates": 2}
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(torch, path, *original, progress, recipe, device)
    update(original)
    state = copy.deepcopy(original[0].state_dict())
    resumed = make()
    assert restore(torch, path, *resumed, recipe, device) == progress
    update(resumed)
    torch.testing.assert_close(resumed[0].state_dict(), state, rtol=0, atol=0)
    assert resumed[2].state_dict() == original[2].state_dict()


def test_teacher_shards_resume_without_rescoring(tmp_path, monkeypatch):
    monkeypatch.setattr("retrieval.wave4c2_distill.SHARD_ROWS", 2)
    calls = []

    def run(start, end):
        calls.append(start)
        if start == 2 and len(calls) == 2:
            raise RuntimeError("disconnect")
        return np.full((end - start, 8), start, dtype=np.float32), 1., 2.

    with pytest.raises(RuntimeError, match="disconnect"):
        score_shards(tmp_path, "teacher", {"hash": "verified"}, (5, 8), {}, run, True)
    values, saved = score_shards(tmp_path, "teacher", {"hash": "verified"}, (5, 8), {}, run, True)
    replay, info = score_shards(tmp_path, "teacher", {"hash": "verified"}, (5, 8), {}, run, True)
    assert calls == [0, 2, 2, 4] and info["reused"] and info["sha256"] == saved["sha256"]
    np.testing.assert_array_equal(values, replay)
    np.testing.assert_array_equal(values[:, 0], [0, 0, 2, 2, 4])
    with pytest.raises(ValueError, match="frozen inputs"):
        score_shards(tmp_path, "teacher", {"hash": "different"}, (5, 8), {}, run, True)


def test_synthetic_nested_wave4b_replay(monkeypatch):
    n, width = 50, 50
    slots = np.tile(np.arange(width), (n, 1))
    ctx = SimpleNamespace(pilot=np.arange(25), confirmation=np.arange(25, n), gold=np.zeros(n))
    identity = np.broadcast_to(np.arange(n)[:, None, None], (*slots.shape, 1))
    monkeypatch.setattr("retrieval.wave4c2_distill.cpu_features", lambda *args: (identity, (), {}))
    mini = np.broadcast_to(-slots[..., None], (*slots.shape, 5)).copy()
    db = -slots.copy()

    def fit(x, y, train, held):
        assert not set(x[train, 0, 0]) & set(x[held, 0, 0])
        return np.broadcast_to(-np.arange(y.shape[1]), (len(held), y.shape[1]))

    scores, cascade, _, pilot, cv = report_dev(SimpleNamespace(ctx=ctx), slots, mini, mini + 1., db, fit_rank=fit)
    assert scores["original"] == scores["distilled"] and cascade["all_dev_5fold_cv"]["hits"] == n
    assert pilot.shape == cv.shape == (n, 10)
    assert shipping({"pilot_oof": {"hits": 379}, "all_dev_5fold_cv": {"hits": 1485}})["verdict"] == "SHIP"
    assert shipping({"pilot_oof": {"hits": 378}, "all_dev_5fold_cv": {"hits": 1500}})["verdict"] == "DROP"
