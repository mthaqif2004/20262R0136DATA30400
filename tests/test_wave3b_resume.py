import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from candidate_audit import ranking_hash
from retrieval.data import digest
from retrieval import wave3b
from retrieval.wave3a import BudgetReached
from retrieval.wave3b_cache import (TRAIN_RANK_NAMES, matching_ranks, mining_identity, read_folds,
                                    restore_baseline, restore_groups, save_mining, write_folds)
from retrieval.wave3b_checkpoint import Wave3BSprint, load_checkpoint, save_checkpoint


def test_optimizer_checkpoint_matches_an_uninterrupted_cpu_run(tmp_path):
    def fresh():
        model = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.Dropout(0.3), torch.nn.Linear(4, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (4 - step) / 4)
        return model, optimizer, scheduler

    def advance(model, optimizer, scheduler):
        x = torch.randn(3, 5) + random.random() + np.random.rand()
        optimizer.zero_grad(set_to_none=True)
        model(x).square().mean().backward()
        optimizer.step()
        scheduler.step()

    random.seed(21)
    np.random.seed(21)
    torch.manual_seed(21)
    device = torch.device("cpu")
    model, optimizer, scheduler = fresh()
    for _ in range(2):
        advance(model, optimizer, scheduler)
    recipe = {"updates": 4, "token_budget": wave3b.NEW_BUDGET}
    progress = {"step": 2, "groups_per_batch": 4, "gradient_checkpointing": False}
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(torch, path, model, optimizer, scheduler, recipe, progress, device)
    for _ in range(2):
        advance(model, optimizer, scheduler)
    resumed, optim, schedule = fresh()
    assert load_checkpoint(torch, path, resumed, optim, schedule, recipe, device) == progress
    for _ in range(2):
        advance(resumed, optim, schedule)
    for expected, actual in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert schedule.state_dict() == scheduler.state_dict()
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(torch, path, resumed, optim, schedule, {**recipe, "updates": 9}, device)


def test_budget_check_is_wave3b_and_cooperative(tmp_path, monkeypatch):
    import retrieval.wave3b_checkpoint as module

    now = 3000
    monkeypatch.setattr(module, "perf_counter", lambda: now)
    callbacks = {}
    monkeypatch.setattr(module.signal, "signal", lambda sig, handler: callbacks.setdefault(sig, handler))
    sprint = Wave3BSprint(tmp_path, 300, 0, "test")
    with sprint.stop_signals():
        sprint.check()
        callbacks[module.signal.SIGTERM](module.signal.SIGTERM, None)
        with pytest.raises(BudgetReached, match="Wave 3B received SIGTERM"):
            sprint.check()
    sprint.stop_reason = None
    now = 17945
    with pytest.raises(BudgetReached, match="Wave 3B budget boundary"):
        sprint.check()


def test_vram_probe_tries_4x1_first_with_gradient_checkpointing_off(monkeypatch):
    class OOM(RuntimeError):
        pass

    model = SimpleNamespace(is_gradient_checkpointing=True, supports_gradient_checkpointing=True)
    model.parameters = lambda: ()
    model.gradient_checkpointing_disable = lambda: setattr(model, "is_gradient_checkpointing", False)
    model.gradient_checkpointing_enable = Mock()
    cuda = SimpleNamespace(
        OutOfMemoryError=OOM, empty_cache=Mock(), reset_peak_memory_stats=Mock(), synchronize=Mock(),
        get_device_properties=lambda _: SimpleNamespace(total_memory=22 * 2**30),
        max_memory_reserved=lambda _: 11 * 2**30, max_memory_allocated=lambda _: 9 * 2**30,
    )
    backend = SimpleNamespace(cuda=cuda, nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=Mock())))
    state = SimpleNamespace(unk_token_id=10, cls_token_id=1, sep_token_id=2), model, "cuda", "bf16"
    optimizer = SimpleNamespace(zero_grad=Mock(), state={}, step=Mock())
    batches = []
    now = 0.

    def forward(_, tokenizer, device, dtype, texts):
        nonlocal now
        assert not model.is_gradient_checkpointing and all(len(text) == 384 for text in texts)
        batches.append(len(texts))
        if len(texts) == 32:
            raise OOM("4x1 does not fit")
        now += 1.

    loss = Mock()
    class WeightedLoss:
        def __mul__(self, fraction):
            assert fraction in (0.5, 0.25)
            return loss

    monkeypatch.setattr(wave3b, "logits", forward)
    monkeypatch.setattr(wave3b, "grouped_loss", lambda *args: (WeightedLoss(), None))
    monkeypatch.setattr(wave3b, "perf_counter", lambda: now)
    report = wave3b.probe_training(backend, state, optimizer, lambda: None)
    assert list(dict.fromkeys(batches)) == [32, 16, 8]
    assert (report["groups_per_batch"], report["accumulation_steps"]) == (2, 2)
    assert report["initial_gradient_checkpointing"] and not report["gradient_checkpointing"]
    assert [case["status"] for case in report["candidates"]] == ["oom", "fit", "fit"]
    model.gradient_checkpointing_enable.assert_not_called()


def test_rank_cache_and_mined_pairs_match_only_the_frozen_train_recipe(tmp_path):
    names = [f"train-{i}" for i in range(3)]
    train = [{"query_id": q, "item_id": i} for i, q in enumerate(names)]
    data = SimpleNamespace(out=tmp_path, split_id="s1", catalog=list(range(8)), items={i: i for i in range(3)})
    ctx = SimpleNamespace(train=train, project=data)
    ranking = np.array([list(range(8)) for _ in train])
    folder = tmp_path / "retrieval-upgrade-v1"
    folder.mkdir()
    path = folder / f"{TRAIN_RANK_NAMES[0]}-receipt.npz"
    fingerprint = ranking_hash(ranking)
    np.savez(path, ids=names, ranking=ranking, sha256=fingerprint)
    np.testing.assert_array_equal(matching_ranks(data, TRAIN_RANK_NAMES[0], names, fingerprint), ranking)
    assert matching_ranks(data, TRAIN_RANK_NAMES[0], names[::-1], fingerprint) is None
    assert matching_ranks(data, TRAIN_RANK_NAMES[1], names, fingerprint) is None

    groups = [(i, [i] + [j for j in range(8) if j != i])
              for i in random.Random(42).sample(range(3), 3)]
    identity = mining_identity(ctx, wave3b.WEIGHTS, wave3b.NEGATIVES, wave3b.VARIANTS)
    receipt = {**identity, "pairs_sha256": digest(groups)}
    assert restore_groups(tmp_path, receipt, ctx, identity) is None
    save_mining(tmp_path, groups, receipt)
    assert restore_groups(tmp_path, receipt, ctx, identity) == groups
    with pytest.raises(ValueError, match="pair fingerprint"):
        restore_groups(tmp_path, {**receipt, "pairs_sha256": "changed"}, ctx, identity)


def test_prior_baseline_and_nested_folds_are_restored_without_scorers(tmp_path):
    from retrieval.data import file_hash
    from retrieval.wave3b_cache import fold_indices

    source, destination = tmp_path / "source", tmp_path / "target"
    (source / "baseline").mkdir(parents=True)
    frozen_model = tmp_path / "base.txt"
    frozen_model.write_text("frozen")
    ctx = SimpleNamespace(dev=[{"query_id": f"dev-{i}"} for i in range(6)], gold=np.zeros(6, dtype=int),
                          pilot=np.array([0, 2, 3, 4]), confirmation=np.array([1, 5]))
    candidates = np.tile([0, 1], (6, 1))
    scores = np.tile([1., 0.], (6, 1))
    metric = lambda values: wave3b.metrics(candidates, values, ctx.gold, ctx.pilot, ctx.confirmation)
    score_map = {name: scores for name in ("lightgbm", "deberta", *wave3b.META_NAMES)}
    np.savez(source / "baseline/dev-scores.npz", ids=[d["query_id"] for d in ctx.dev],
             candidates=candidates, **score_map)
    stored = {"weights_sha256": "deberta", "scoring": {}, "metrics": {k: metric(v) for k, v in score_map.items()}}
    report = {"baseline": stored, "lightgbm_checkpoint_sha256": file_hash(frozen_model)}
    baseline, restored = restore_baseline(source, destination, report, ctx, candidates, frozen_model, "deberta", metric)
    assert baseline == stored
    assert (destination / "dev-scores.npz").is_file()
    np.testing.assert_array_equal(restored, scores)
    fold_file = destination / "nested-base.npz"
    folds = [(fit, held, scores) for fit, held in fold_indices(ctx.pilot, 2)]
    write_folds(fold_file, restored, folds, ctx.pilot)
    got, rebuilt = read_folds(fold_file, scores, ctx.pilot, 2)
    np.testing.assert_array_equal(got, scores)
    for (fit, held, _), (fit2, held2, margins) in zip(folds, rebuilt, strict=True):
        np.testing.assert_array_equal(fit, fit2)
        np.testing.assert_array_equal(held, held2)
        np.testing.assert_array_equal(margins[ctx.pilot], scores[ctx.pilot])
        assert np.isnan(margins[ctx.confirmation]).all()



def test_budget_exit_checkpoints_the_last_completed_update_and_resume(tmp_path, monkeypatch):
    from contextlib import nullcontext

    device = torch.device("cpu")
    fake_memory = {"gradient_checkpointing": False, "groups_per_batch": 1}
    monkeypatch.setattr(wave3b, "UPDATES", 4)
    monkeypatch.setattr(wave3b, "WARMUP_STEPS", 1)
    monkeypatch.setattr(wave3b, "CHECKPOINT_INTERVAL", 2)
    monkeypatch.setattr(wave3b, "probe_training", lambda *args: fake_memory)
    monkeypatch.setattr(wave3b, "pretokenize", lambda *args: {})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "CPU fixture")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda _: 0)

    def load(_, directory):
        directory.mkdir(parents=True, exist_ok=True)
        model = torch.nn.Sequential(torch.nn.Linear(2, 1), torch.nn.Dropout(0.3))
        model.is_gradient_checkpointing = False
        return (None, model, device, torch.bfloat16), {"weights_sha256": "starting"}

    count = 0

    def update(state, model, cache, window, group_count):
        nonlocal count
        count += 1
        loss = model(torch.rand(4, 2)).square().mean()
        loss.backward()
        return torch.tensor([float(loss.detach()) * 4, 0.], dtype=torch.float64)

    class FakeSprint:
        def __init__(self, boundary=None):
            self.report = {"wave3a_report_sha256": "source"}
            self.boundary = boundary

        def stage(self, name):
            return nullcontext()

        def check(self):
            if count == self.boundary:
                raise BudgetReached("Reached the Wave 3B budget boundary")

        def save(self):
            pass

    monkeypatch.setattr(wave3b, "load_checked", load)
    monkeypatch.setattr(wave3b, "training_step", update)
    ctx = SimpleNamespace(train=[], project=SimpleNamespace(catalog=[], split_id="train-only"))
    groups = list(range(16))
    mining = {"pairs_sha256": digest(groups)}
    stopped = FakeSprint(boundary=3)
    with pytest.raises(BudgetReached):
        wave3b.train_deberta(ctx, stopped, tmp_path / "interrupted", groups, mining)
    checkpoint = tmp_path / "interrupted/checkpoint.pt"
    assert stopped.report["checkpoint"] == {"path": str(checkpoint), "step": 3, "reason": "stopped"}
    assert torch.load(checkpoint, weights_only=True)["progress"]["step"] == 3
    resumed, _ = wave3b.train_deberta(ctx, FakeSprint(), tmp_path / "resumed", groups, mining, checkpoint)
    uninterrupted, _ = wave3b.train_deberta(ctx, FakeSprint(), tmp_path / "uninterrupted", groups, mining)
    for a, b in zip(resumed[1].parameters(), uninterrupted[1].parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
