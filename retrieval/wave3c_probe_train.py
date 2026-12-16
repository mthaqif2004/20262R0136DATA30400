"""Pinned MiniLM loading, training-only sampling, batch probes and resumable updates."""

import gc
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import SEED, atomic_write, file_hash, write_json
from .deberta_recovery import check_loading_info, grouped_loss
from .product_clues import overlap, title_words
from .wave3a import BudgetReached, require
from .wave3b_checkpoint import capture_rng, load_checkpoint, restore_rng, save_checkpoint
from .wave3c_probe_pack import PackedPairs


MINILM = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
SHA = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
HEAD = ("classifier.weight", "classifier.bias", "bert.pooler.dense.weight", "bert.pooler.dense.bias")
WIDTH = 8
SAVE_EVERY = 500
LR = 2e-5
MAX_GRAD_NORM = 1.0
TRAIN_CHOICES = ((16, 16), (16, 8), (8, 8), (16, 4), (8, 4), (8, 2), (8, 1))


def initialize_minilm(torch, device, output, *, offline):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = Path(snapshot_download(MINILM, revision=REVISION, token=False, local_files_only=offline,
                    allow_patterns=["config.json", "tokenizer*.json", "special_tokens_map.json", "vocab.txt", "model.safetensors"]))
    weights = path / "model.safetensors"
    require(file_hash(weights) == SHA, "Pinned MiniLM safetensors hash mismatch")
    model, raw = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32, use_safetensors=True,
                        local_files_only=True, trust_remote_code=False, output_loading_info=True)
    report = {key: sorted(map(str, raw.get(key) or ())) for key in
              ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    accepted = []
    params = dict(model.named_parameters())
    with safe_open(weights, framework="pt", device="cpu") as saved:
        for name in report["unexpected_keys"]:
            if name in ("bert.embeddings.position_ids", "bert.embeddings.token_type_ids"):
                value = saved.get_tensor(name)
                expected = torch.arange(value.shape[-1], dtype=value.dtype) if "position_ids" in name else torch.zeros_like(value)
                if torch.equal(value.flatten(), expected.flatten()):
                    accepted.append(name)
        check_loading_info({**report, "unexpected_keys": sorted(set(report["unexpected_keys"]) - set(accepted))})
        require(model.config.num_labels == 1 and set(HEAD) <= params.keys(), "MiniLM relevance head differs from the audited architecture")
        for name in HEAD:
            original = saved.get_tensor(name)
            require(torch.isfinite(original).all() and torch.equal(params[name].detach(), original), f"Untied or damaged MiniLM head tensor {name}")
    report.update(model=MINILM, revision=REVISION, weights_sha256=SHA, accepted_static_buffers=accepted,
                  verified_head_tensors=list(HEAD), num_labels=1, parameter_dtype=str(params[HEAD[0]].dtype),
                  score_direction="higher_is_more_relevant", supervised_data="MS MARCO Passage Ranking",
                  weight_source=f"https://huggingface.co/{MINILM}/tree/{REVISION}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model.to(device).eval()
    write_json(output, report)
    print("MiniLM checkpoint load", json.dumps(report), flush=True)
    return tokenizer, model, report


def sample_negatives(ranking, gold, is_variant, rng):
    pairs = [(rank, int(pid)) for rank, pid in enumerate(ranking[:150], 1) if pid != gold]
    require(len({pid for _, pid in pairs}) == len(pairs), "Duplicate candidate in a training rank row")
    classified = [(rank, pid, is_variant(pid)) for rank, pid in pairs]
    deep = [[pid for rank, pid, variant in classified if lo <= rank <= hi and not variant]
            for lo, hi in ((51, 100), (101, 150))]
    if all(deep):
        selected = [rng.choice(bucket) for bucket in deep]
    else:
        pool = deep[0] + deep[1]
        require(len(pool) >= 2, "At least two non-variant negatives are required in ranks 51–150")
        selected = rng.sample(pool, 2)
    variants = [pid for _, pid, variant in classified if variant][:2]
    keep = set(selected + variants)
    hard = [pid for _, pid, variant in classified if not variant and pid not in keep]
    negatives = variants + hard[:5 - len(variants)] + selected
    require(len(negatives) == 7 and len(set(negatives)) == 7, "Too few valid distinct listwise negatives")
    chosen = set(negatives)
    return negatives, len(variants), sum(rank >= 51 and pid in chosen for rank, pid in pairs)


def build_training_groups(ctx, fused, check, *, sampler=sample_negatives, deep_ranks=(51, 150)):
    from .wave3c_promotion import attrs

    @lru_cache(maxsize=None)
    def title(pid):
        item = ctx.project.catalog[pid]
        return title_words(item["title"]), attrs(f'{item["title"]} {item["features"]}')

    rng = random.Random(SEED)
    group_rows = rng.sample(range(len(ctx.train)), len(ctx.train))
    variants, deep = Counter(), Counter()
    products = []
    for i in group_rows:
        check()
        gold = ctx.project.items[ctx.train[i]["item_id"]]
        words, identifiers = title(gold)

        def variant(pid):
            other, attrs = title(pid)
            shared = len(words & other)
            return shared >= 2 and 2 * shared >= min(len(words), len(other)) and overlap(identifiers, attrs)[1] > 0

        wrong, v, d = sampler(fused[i], gold, variant, rng)
        products.append([gold, *wrong])
        variants[v] += 1
        deep[d] += 1
    return np.asarray(group_rows, dtype=np.int32), np.asarray(products, dtype=np.int32), {
        "groups": len(group_rows), "variant_count_histogram": dict(variants), "deep_count_histogram": dict(deep),
        "deep_source_ranks": list(deep_ranks), "maximum_variant_negatives": 2, "negatives_per_group": 7}


def accumulate(torch, model, device, dtype, packed, start, count, micro):
    total = torch.zeros((), device=device)
    wins = torch.zeros((), device=device)
    for offset in range(start, start + count, micro):
        n = min(micro, start + count - offset)
        indices = np.arange(offset * WIDTH, (offset + n) * WIDTH)
        raw = packed.forward(torch, model, device, dtype, indices, True)
        loss, ranked = grouped_loss(raw, n, WIDTH)
        (loss * (n / count)).backward()
        total += loss.detach() * n
        wins += (ranked[:, 0].detach() > ranked[:, 1:].detach().amax(1)).sum()
    return total, wins


def training_probe(torch, model, device, dtype, tokenizer, check):
    model.train()
    filler = tokenizer.unk_token_id
    points = np.full((16 * WIDTH, 384), filler, dtype=np.int32)
    points[:, 0], points[:, -1] = tokenizer.cls_token_id, tokenizer.sep_token_id
    full = PackedPairs(points, np.full(len(points), 384, dtype=np.int16), np.full(len(points), 166, dtype=np.int16))
    capacity = torch.cuda.get_device_properties(device).total_memory / 2**30
    cap = min(18.0, capacity - 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0, foreach=False)
    trials = []
    for effective, micro in TRAIN_CHOICES:
        check()
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        entry = {"effective_groups": effective, "groups_per_batch": micro, "accumulation_steps": effective // micro}
        try:
            timings = []
            for _ in range(3):
                check()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                start = perf_counter()
                accumulate(torch, model, device, dtype, full, 0, effective, micro)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize(device)
                timings.append(perf_counter() - start)
            peak = torch.cuda.max_memory_reserved(device) / 2**30
            seconds = float(np.median(timings[1:]))
            entry.update(status="fit" if peak <= cap else "above_reserved_limit", peak_reserved_gib=peak,
                         peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                         seconds_per_update=seconds, groups_per_second=effective / seconds)
        except torch.cuda.OutOfMemoryError:
            entry["status"] = "oom"
            gc.collect()
        trials.append(entry)
        print("MiniLM train probe", json.dumps(entry), flush=True)
    del optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    fits = [item for item in trials if item["status"] == "fit"]
    require(bool(fits), f"No MiniLM training configuration fit below {cap:.2f} GiB reserved")
    return {"selected": max(fits, key=lambda x: x["groups_per_second"]), "trials": trials,
            "sequence_tokens": 384, "reserved_limit_gib": cap}


def fit_updates(torch, model, device, dtype, packed, optimizer, scheduler, recipe, micro, sprint, checkpoint,
                *, resume=None, every=SAVE_EVERY, accumulate_fn=accumulate, gradient_checkpointing=False):
    progress = {"step": 0, "groups_per_batch": micro, "gradient_checkpointing": gradient_checkpointing}
    if resume is not None:
        progress = load_checkpoint(torch, resume, model, optimizer, scheduler, recipe, device,
                                   valid_groups=(1, 2, 4, 8, 16), run_name=getattr(sprint, "run_name", "Wave 3C-Probe"))
    initial = progress["step"]
    effective = recipe["effective_groups"]
    label = getattr(sprint, "training_log_label", "MiniLM")
    require(effective % progress["groups_per_batch"] == 0, "Invalid checkpoint microbatch size")
    model.train()
    last_saved = None

    def save(reason):
        nonlocal last_saved
        if last_saved != progress["step"]:
            save_checkpoint(torch, checkpoint, model, optimizer, scheduler, recipe, progress, device)
            last_saved = progress["step"]
        sprint.report["checkpoint"] = {"path": str(checkpoint), "step": last_saved, "reason": reason}
        sprint.save()
        print(f"{label} checkpoint", json.dumps(sprint.report["checkpoint"]), flush=True)

    start = perf_counter()
    try:
        for step in range(initial + 1, recipe["updates"] + 1):
            sprint.check()
            # A stop is cooperative. A discarded OOM window restores its start RNG state.
            rng = capture_rng(torch, device)
            while True:
                optimizer.zero_grad(set_to_none=True)
                micro = progress["groups_per_batch"]
                try:
                    loss, wins = accumulate_fn(torch, model, device, dtype, packed, (step - 1) * effective, effective, micro)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                restore_rng(torch, device, rng)
                progress["groups_per_batch"] //= 2
                sprint.check()
                print(f"{label} reduced microbatch", progress["groups_per_batch"], flush=True)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            progress["step"] = step
            if step == 1 or step % 50 == 0 or step == recipe["updates"]:
                print(f"{label} listwise", json.dumps({"step": step, "total_steps": recipe["updates"],
                    "groups_per_batch": micro, "effective_groups": effective, "loss": float(loss) / effective,
                    "positive_top1": float(wins) / effective, "grad_norm": float(norm),
                    "next_lr": scheduler.get_last_lr()[0], "seconds_per_update": (perf_counter() - start) / (step - initial)}), flush=True)
            if step % every == 0:
                save("scheduled")
        sprint.check()
    except BudgetReached:
        optimizer.zero_grad(set_to_none=True)
        save("stopped")
        raise
    save("complete")
    model.eval()
    return {**progress, "resumed_from_step": initial, "training_seconds_this_attempt": perf_counter() - start}


def publish_weights(torch, model, tokenizer, directory):
    destination = directory / "weights.pt"
    atomic_write(destination, lambda stream: torch.save(model.state_dict(), stream))
    model.config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    return {"path": str(destination), "sha256": file_hash(destination)}
