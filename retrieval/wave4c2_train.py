"""Masked offline distillation for the locked five-review MiniLM."""

import gc
import json
from time import perf_counter

import numpy as np
from scipy.special import softmax

from .data import file_hash, write_json
from .wave3a import require
from .wave3c_perreview_train import PAIRS_PER_GROUP, LR, pretokenize
from .wave3c_probe_pack import PackedPairs
from .wave3c_probe_train import REVISION, SHA, publish_weights
from .wave4b_train import amp_scaler, optimizer_step, put_stochastic_state, save_checkpoint, stochastic_state
from .wave4c_train import GROUPS, SAVE_EVERY, SAVE_SECONDS, restore


TEMPERATURE = 2.


def active_slots(products):
    mask = (products >= 0) & (products != products[:, :1])
    mask[:, 0] = products[:, 0] >= 0
    require(mask[:, 0].all() and (mask.sum(1) >= 2).all(), "Every training group needs a gold and a valid negative")
    return mask


def teacher_zscores(raw, valid):
    require(raw.shape == valid.shape and np.isfinite(raw[valid]).all(), "Teacher logits are missing or misaligned")
    count = valid.sum(axis=1, keepdims=True)
    require((count > 0).all(), "Teacher group has no active candidates")
    centered = np.where(valid, raw, 0).astype(np.float64)
    mean = centered.sum(1, keepdims=True) / count
    centered = np.where(valid, centered - mean, 0.)
    std = np.sqrt((centered ** 2).sum(1, keepdims=True) / count)
    return centered / np.maximum(std, 1e-12)


def teacher_distribution(scores, valid):
    return softmax(np.where(valid, scores / TEMPERATURE, -np.inf), axis=1).astype(np.float32)


def blended_targets(deberta, electra, valid):
    blend = (teacher_zscores(deberta, valid) + teacher_zscores(electra, valid)) * .5
    return teacher_distribution(blend, valid)


def loss(torch, raw, teacher, valid):
    candidate = torch.logsumexp(raw.float(), dim=-1).masked_fill(~valid, -torch.inf)
    targets = torch.zeros(len(candidate), dtype=torch.long, device=raw.device)
    ce = torch.nn.functional.cross_entropy(candidate, targets)
    log_student = torch.nn.functional.log_softmax(candidate / TEMPERATURE, dim=-1)
    # Replace padded -inf before multiplication. KL at p=0 is zero.
    kl = (torch.special.xlogy(teacher, teacher) - teacher * log_student.masked_fill(~valid, 0.)).sum(1).mean()
    return .5 * ce + .5 * TEMPERATURE ** 2 * kl


def backward(torch, model, device, packed, start, count, micro, teacher, valid, scaler):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    total = torch.zeros((), device=device)
    for offset in range(start, start + count, micro):
        end = min(start + count, offset + micro)
        mask = valid[offset:end]
        slots = np.arange(offset * PAIRS_PER_GROUP, end * PAIRS_PER_GROUP).reshape(end - offset, 8, 5)
        active = packed.forward(torch, model, device, dtype, slots[mask].reshape(-1), True).reshape(-1, 5)
        mask = torch.as_tensor(mask, device=device)
        raw = active.new_zeros((end - offset, 8, 5))
        raw[mask] = active
        target = torch.as_tensor(teacher[offset:end], device=device)
        value = loss(torch, raw, target, mask) * ((end - offset) / count)
        scaler.scale(value).backward()
        total += value.detach()
    return total


def probe(torch, model, optimizer, scaler, tokenizer, device):
    stable_rng = stochastic_state(torch, device)
    viable = []
    for micro in (1, 2):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        shape = (micro * PAIRS_PER_GROUP, 384)
        inputs = np.full(shape, tokenizer.unk_token_id, np.int32)
        packed = PackedPairs(inputs, np.full(len(inputs), 384), np.full(len(inputs), 162))
        try:
            torch.cuda.synchronize(device)
            start = perf_counter()
            backward(torch, model, device, packed, 0, micro, micro, np.full((micro, 8), 1. / 8, np.float32),
                     np.ones((micro, 8), bool), scaler)
            torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            reserved = torch.cuda.max_memory_reserved(device) / 2**30
            projected = reserved + sum(p.numel() * 8 for p in model.parameters()) / 2**30 + .35
            print("MINILM_T4_PROBE", json.dumps({"microbatch": micro, "seconds": seconds, "peak_reserved_gib": reserved,
                                                 "projected_with_optimizer_gib": projected}), flush=True)
            if projected <= 13.5:
                viable.append((seconds / micro, micro))
        except torch.cuda.OutOfMemoryError:
            print(f"MiniLM probe OOM for {micro} groups", flush=True)
        finally:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            put_stochastic_state(torch, device, stable_rng)
    require(viable, "No MiniLM microbatch fits the 13.5 GiB planning limit")
    return min(viable)[1]


def fit(torch, model, tokenizer, ctx, rows, products, valid, teacher, output, identity, resume):
    from transformers import __version__ as version, get_linear_schedule_with_warmup

    device = next(model.parameters()).device
    updates = len(rows) // GROUPS
    require(len(rows) == 16000 and updates == 1000, "Expected 16,000 training groups")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    schedule = get_linear_schedule_with_warmup(optimizer, 50, updates)
    scaler = amp_scaler(torch)
    recipe = {"revision": REVISION, "initial_weights_sha256": SHA, "inputs": identity, "updates": updates,
              "effective_groups": GROUPS, "warmup_steps": 50, "lr": LR, "weight_decay": .01, "grad_clip": 1.,
              "objective": "0.5*CE + 0.5*T^2*KL(teacher||student)", "temperature": TEMPERATURE,
              "precision": "FP16", "torch": str(torch.__version__), "transformers": version, "format": 1}
    checkpoint = output / "checkpoint.pt"
    if resume and checkpoint.is_file():
        progress = restore(torch, checkpoint, model, optimizer, scaler, schedule, recipe, device)
        print("RESUMED_CHECKPOINT", json.dumps(progress), flush=True)
    else:
        progress = {"step": 0, "microbatch": probe(torch, model, optimizer, scaler, tokenizer, device)}
    first = progress["step"]
    if first < updates:
        # The placeholder is only used to build the token table. Padded forward slots are skipped.
        candidate_rows = np.where(valid, products, products[:, :1])
        packed, info = pretokenize(tokenizer, [ctx.train[i] for i in rows], ctx.catalog, candidate_rows, lambda: None)
        print("MINILM_TRAIN_PACKED", json.dumps(info), flush=True)
    since = begin = perf_counter()
    for i in range(first, updates):
        rng = stochastic_state(torch, device)
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            try:
                value = backward(torch, model, device, packed, i * GROUPS, GROUPS, progress["microbatch"], teacher, valid, scaler)
            except torch.cuda.OutOfMemoryError:
                if progress["microbatch"] == 1:
                    raise
                progress["microbatch"] = 1
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            else:
                if optimizer_step(torch, model, optimizer, scaler):
                    break
            put_stochastic_state(torch, device, rng)
        else:
            raise ValueError(f"FP16 update {i + 1} did not complete at scale {scaler.get_scale():g}")
        schedule.step()
        progress["step"] = i + 1
        if i == first or (i + 1) % 25 == 0:
            average = (perf_counter() - begin) / (i + 1 - first)
            print(f"MiniLM update {i+1}/{updates} loss={float(value):.4f} avg={average:.2f}s/update "
                  f"eta={(updates-i-1)*average/60:.1f}min", flush=True)
        if (i + 1) % SAVE_EVERY == 0 or perf_counter() - since >= SAVE_SECONDS:
            save_checkpoint(torch, checkpoint, model, optimizer, scaler, schedule, progress, recipe, device)
            print("DRIVE_CHECKPOINT_SAVED", json.dumps(progress), flush=True)
            since = perf_counter()
    publish_weights(torch, model, tokenizer, output)
    receipt = {"weights_sha256": file_hash(output / "weights.pt"), "progress": progress, "recipe": recipe}
    write_json(output / "training.json", receipt)
    return receipt
