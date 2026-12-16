"""Verify the published head and test query-grouped DeBERTa ranking."""

import json
import math
import random
from pathlib import Path

import numpy as np

from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .deberta_benchmark import MAX_LENGTH, MODEL, REVISION, pair_ids, pin_model, token_budget_config
from .fusion import fuse


WEIGHTS_SHA256 = "3d09b31b091699c0468f804889c1f086823293135a7bde9bd2550363840ee7f8"
HEAD = ("classifier.weight", "classifier.bias", "pooler.dense.weight", "pooler.dense.bias")
BLENDS = {"lightgbm": None, "rrf_4_1": (4, 1), "rrf_2_1": (2, 1), "rrf_1_1": (1, 1), "deberta": None}
MAX_GRAD_NORM = 1.0


def check_loading_info(info):
    report = {key: sorted(map(str, info.get(key) or ())) for key in
              ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    if any(report.values()):
        raise ValueError(f"Pinned DeBERTa loading issues: {json.dumps(report)}")
    return report


def load_checked(device, directory, *, local_files_only=False):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    record = pin_model(directory)
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=local_files_only,
                    allow_patterns=["config.json", "tokenizer*.json", "model.safetensors"]))
    weights = snapshot / "model.safetensors"
    if file_hash(weights) != WEIGHTS_SHA256:
        raise ValueError("DeBERTa weights differ from the audited SHA-256")
    options = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        snapshot, dtype=torch.float32, output_loading_info=True, use_safetensors=True, **options)
    report = check_loading_info(info)
    parameters = dict(model.named_parameters())
    if any(name not in parameters for name in HEAD) or model.config.num_labels != 1:
        raise ValueError("Expected a single DeBERTa relevance logit")
    with safe_open(weights, framework="pt", device="cpu") as published:
        for name in HEAD:
            expected = published.get_tensor(name)
            if not torch.isfinite(expected).all() or not torch.equal(parameters[name].detach(), expected):
                raise ValueError(f"DeBERTa did not load the audited {name} tensor exactly")
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32
    report.update(model=record, weights_sha256=WEIGHTS_SHA256, verified_head_tensors=list(HEAD),
                  num_labels=1, parameter_dtype=str(parameters["classifier.weight"].dtype),
                  autocast_dtype=str(dtype), score_direction="higher_is_more_relevant")
    write_json(directory / "loading.json", report)
    print("DeBERTa checkpoint load:", json.dumps(report), flush=True)
    return (tokenizer, model.to(device).eval(), device, dtype), report


def logits(model, tokenizer, device, dtype, texts):
    import torch

    features = tokenizer.pad({"input_ids": texts}, padding=True, pad_to_multiple_of=8,
                             return_attention_mask=True, return_tensors="pt").to(device)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
        output = model(**features).logits
    if output.shape != (len(texts), 1):
        raise ValueError("Expected one DeBERTa relevance logit per pair")
    return output[:, 0].float()


def grouped_pairs(project, rows, candidates, groups, negatives):
    selected = random.Random(SEED).sample(range(len(rows)), min(groups, len(rows)))
    result = []
    for i in selected:
        gold = project.items[rows[i]["item_id"]]
        pool = dict.fromkeys(int(pid) for pid in candidates[i] if pid != gold)
        hard = list(pool)[:negatives]
        if len(hard) != negatives:
            raise ValueError(f"Expected {negatives} distinct shortlist negatives per training query")
        result.append((i, [gold, *hard]))
    return result


def grouped_loss(scores, groups, width):
    import torch
    import torch.nn.functional as F

    rows = scores.reshape(groups, width)
    goals = torch.zeros(groups, dtype=torch.long, device=rows.device)
    return F.cross_entropy(rows, goals), rows


def microbatches(window, groups_per_batch):
    for start in range(0, len(window), groups_per_batch):
        batch = window[start:start + groups_per_batch]
        yield batch, len(batch) / len(window)


def train_listwise(project, rows, groups, layout, directory, groups_per_batch, learning_rate,
                   accumulation_steps=1, *, max_length=MAX_LENGTH, epochs=1):
    import torch
    from itertools import chain
    from transformers import get_linear_schedule_with_warmup
    from .neural import batches, seed_all

    seed_all(SEED)
    state, report = load_checked(torch.device("cuda"), directory)
    tokenizer, model, device, dtype = state
    width = len(groups[0][1])
    effective_groups = groups_per_batch * accumulation_steps
    steps = epochs * math.ceil(len(groups) / effective_groups)
    warmup = min(steps - 1, math.ceil(steps * 0.05))
    settings = {"revision": REVISION, "seed": SEED, "layout": layout, "objective": "query_group_cross_entropy",
                "train_groups": len(groups), "training_pairs": digest(groups), "hard_negatives": width - 1,
                "groups_per_batch": groups_per_batch, "optimizer": "AdamW", "peak_lr": learning_rate,
                "weight_decay": 0.01, "warmup_steps": warmup, "total_steps": steps, "epochs": epochs,
                "schedule": "linear warmup and decay", "parameter_dtype": report["parameter_dtype"],
                "autocast_dtype": report["autocast_dtype"], "uniform_loss": math.log(width)}
    if accumulation_steps != 1:
        settings.update(accumulation_steps=accumulation_steps, effective_groups_per_update=effective_groups,
                        max_grad_norm=MAX_GRAD_NORM)
    if max_length != MAX_LENGTH:
        settings.update(max_length=max_length, token_budget=token_budget_config(max_length))
    weights = directory / "weights.pt"
    manifest = directory / "training.json"
    if manifest.exists():
        previous = read_json(manifest)
        if previous["settings"] != settings or previous["weights_sha256"] != file_hash(weights):
            raise ValueError("Saved listwise checkpoint does not match this pilot")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return state, report, previous
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model.train()
    history = []
    loss_total = gap_total = win_total = groups_seen = skipped_updates = 0
    print("DeBERTa listwise settings:", json.dumps(settings), flush=True)
    def epoch_groups(epoch):
        if epoch == 0:
            return groups
        return random.Random(SEED + epoch).sample(groups, len(groups))

    windows = chain.from_iterable(batches(epoch_groups(epoch), effective_groups) for epoch in range(epochs))
    for step, window in enumerate(windows, 1):
        optimizer.zero_grad(set_to_none=True)
        for batch, fraction in microbatches(window, groups_per_batch):
            texts = [pair_ids(tokenizer, rows[i], project.catalog[pid], layout, max_length=max_length)
                     for i, pids in batch for pid in pids]
            outputs = logits(model, tokenizer, device, dtype, texts)
            loss, grouped = grouped_loss(outputs, len(batch), width)
            scaler.scale(loss * fraction).backward()
            ranked = grouped.detach()
            loss_total += loss.detach().item() * len(batch)
            gap_total += (ranked[:, 0] - ranked[:, 1:].mean(1)).sum().item()
            win_total += (ranked[:, 0] > ranked[:, 1:].amax(1)).sum().item()
            groups_seen += len(batch)
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            schedule.step()
        else:
            skipped_updates += 1
        if step == 1 or step % 50 == 0 or step == steps:
            norm = grad_norm.item()
            point = {"step": step, "groups_in_window": groups_seen, "loss": loss_total / groups_seen,
                     "positive_minus_mean_negative": gap_total / groups_seen, "positive_top1": win_total / groups_seen,
                     "gradient_norm": norm if math.isfinite(norm) else None,
                     "gradient_norm_before_clip": norm if math.isfinite(norm) else None,
                     "max_grad_norm": MAX_GRAD_NORM,
                     "next_lr": schedule.get_last_lr()[0], "skipped_updates": skipped_updates}
            history.append(point)
            print("DeBERTa listwise training:", json.dumps(point), flush=True)
            loss_total = gap_total = win_total = groups_seen = 0
    atomic_write(weights, lambda f: torch.save(model.state_dict(), f))
    result = {"settings": settings, "weights_sha256": file_hash(weights), "training": history}
    write_json(manifest, result)
    model.eval()
    return state, report, result


def separation(candidates, scores, gold):
    if scores.shape != candidates.shape or len(gold) != len(candidates) or not np.isfinite(scores).all():
        raise ValueError("Score diagnostics require finite logits aligned to the shortlist")
    labels = candidates == gold[:, None]
    found = labels.any(1)
    result = {"queries_with_gold_in_pool": int(found.sum()), "logit_mean": float(scores.mean()),
              "mean_within_query_logit_std": float(scores.std(1).mean()),
              "constant_logit_queries": int((scores.max(1) == scores.min(1)).sum())}
    if found.any():
        truth = scores[found][labels[found]]
        wrong = scores[found][~labels[found]].reshape(len(truth), -1)
        margin = truth[:, None] - wrong
        result.update(mean_positive_logit=float(truth.mean()), mean_negative_logit=float(wrong.mean()),
                      positive_pairwise_win_rate=float(((margin > 0) + 0.5 * (margin == 0)).mean()))
    return result


def blended_orders(lightgbm, neural):
    if lightgbm.shape != neural.shape or not np.array_equal(np.sort(lightgbm, axis=1), np.sort(neural, axis=1)):
        raise ValueError("LightGBM and DeBERTa must score the same candidates")
    return {name: (np.asarray([fuse(a, b, k=lightgbm.shape[1], weights=weights)
                               for a, b in zip(lightgbm, neural, strict=True)], dtype=np.int32)
                   if weights else lightgbm if name == "lightgbm" else neural)
            for name, weights in BLENDS.items()}
