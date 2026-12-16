"""FP16 contrastive steps and resumable Drive checkpointing for Wave 4B."""

import gc
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import SEED, atomic_write, file_hash
from .wave3a import require
from .wave3b_checkpoint import capture_rng, restore_rng
from .wave4b_data import MODEL, MODEL_SHA, REVISION


GROUPS, LR, TEMPERATURE = 16, 1.5e-5, .05
SAVE_INTERVAL, SAVE_SECONDS = 250, 480


def amp_scaler(torch):
    return torch.cuda.amp.GradScaler()


def snapshot(torch, device, offline):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, RobertaModel

    path = Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=offline,
        allow_patterns=["config.json", "model.safetensors", "tokenizer*.json", "vocab.json", "merges.txt", "special_tokens_map.json"]))
    require(file_hash(path / "model.safetensors") == MODEL_SHA, "RoBERTa safetensors SHA-256 mismatch")
    model, report = RobertaModel.from_pretrained(path, dtype=torch.float32, add_pooling_layer=False, use_safetensors=True,
                                               local_files_only=True, output_loading_info=True)
    static = {"roberta.embeddings.position_ids", "roberta.embeddings.token_type_ids", "embeddings.position_ids", "embeddings.token_type_ids"}
    unexpected = set(report.get("unexpected_keys") or ())
    require(not (unexpected - static - {k for k in unexpected if k.startswith("lm_head.")})
            and not any(report.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors"))
            and model.config.hidden_size == 1024 and model.config.num_hidden_layers == 24,
            "RoBERTa backbone loading mismatch")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    require(model.is_gradient_checkpointing, "Gradient checkpointing was not enabled")
    print(f"Verified RoBERTa backbone: {model.config.num_hidden_layers} layers, {model.config.hidden_size} hidden units. "
          f"Discarded pretrained head/buffer keys: {sorted(unexpected)}", flush=True)
    return model.to(device), AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def listing(item, sep):
    return f" {sep} ".join(item[name].strip() for name in ("title", "store", "features", "description") if item[name].strip())


def pack(tokenizer, texts, cap, *, fixed=False):
    output = tokenizer(texts, padding="max_length" if fixed else True, truncation=True,
                       max_length=cap, return_tensors="pt", return_token_type_ids=False)
    return output["input_ids"], output["attention_mask"]


def encode(torch, model, ids, mask, *, dtype=None):
    import torch.nn.functional as F

    device = next(model.parameters()).device
    ids, mask = ids.to(device), mask.to(device)
    with torch.autocast(device.type, dtype=dtype or torch.float16, enabled=device.type == "cuda"):
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    # Reduce in float32 without materializing a full B x L x H float32 copy.
    pooled = (hidden * mask[..., None]).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)
    return F.normalize(pooled, dim=-1)


def loss(torch, query, documents, positives):
    query = torch.nn.functional.normalize(query.reshape(-1, 5, query.shape[-1]).mean(1), dim=-1)
    return torch.nn.functional.cross_entropy(query @ documents.T / TEMPERATURE, positives)


def chunks(tokenizer, ctx, groups, micro, *, fixed=False):
    doc_ids = list(dict.fromkeys(pid for _, docs in groups for pid in docs))
    index = {pid: i for i, pid in enumerate(doc_ids)}
    positives = [index[docs[0]] for _, docs in groups]
    reviews = [review["text"] for i, _ in groups for review in ctx.train[i]["reviews"]]
    docs = [listing(ctx.catalog[i], tokenizer.sep_token) for i in doc_ids]
    batches = []
    for texts, cap, width in ((reviews, 96, micro * 5), (docs, 320, micro * 4)):
        batches.append([pack(tokenizer, texts[i:i + width], cap, fixed=fixed) for i in range(0, len(texts), width)])
    return batches, positives


def stochastic_state(torch, device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def put_stochastic_state(torch, device, state):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def backward(torch, model, scaler, parts, positives):
    """Cache embedding gradients across all 16 groups, then replay each microbatch with matching dropout."""
    device = next(model.parameters()).device
    cached, states, leaves = [], [], []
    with torch.no_grad():
        for batches in parts:
            vectors, replay = [], []
            for ids, mask in batches:
                replay.append(stochastic_state(torch, device))
                vectors.append(encode(torch, model, ids, mask))
            cached.append(vectors)
            states.append(replay)
            leaves.append(torch.cat(vectors).detach().requires_grad_())
    after = stochastic_state(torch, device)
    value = loss(torch, *leaves, torch.as_tensor(positives, device=device, dtype=torch.long))
    scaler.scale(value).backward()
    try:
        for batches, original, vectors, leaf in zip(parts, states, cached, leaves, strict=True):
            gradients = leaf.grad.split([len(v) for v in vectors])
            for (ids, mask), state, gradient in zip(batches, original, gradients, strict=True):
                put_stochastic_state(torch, device, state)
                encode(torch, model, ids, mask).backward(gradient)
    finally:
        put_stochastic_state(torch, device, after)
    return value.detach()


def optimizer_step(torch, model, opt, scaler):
    old = scaler.get_scale()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(opt)
    scaler.update()
    return scaler.get_scale() >= old


def probe(torch, model, tokenizer, ctx, opt, scaler):
    import json

    start = perf_counter()
    for micro in (8, 6, 4):
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            # A representative max-length microbatch for both towers. Optimizer state is
            # allocated separately to include it in the fit decision without updating weights.
            first, docs = ctx.groups[0]
            pseudo = [(first, docs)] * micro
            review = [r["text"] for r in ctx.train[first]["reviews"]] * micro
            doc = [listing(ctx.catalog[i], tokenizer.sep_token) for _, row in pseudo for i in row[:4]]
            for text, cap in ((review, 96), (doc, 320)):
                ids, mask = pack(tokenizer, text, cap, fixed=True)
                scaler.scale(encode(torch, model, ids, mask).square().mean()).backward()
            torch.cuda.synchronize()
            # Two FP32 AdamW moments per parameter. The reserve also covers fused-optimizer scratch space.
            reserved = torch.cuda.max_memory_reserved() / 2**30
            state_gib = sum(p.numel() * 8 for p in model.parameters()) / 2**30 if not opt.state else 0.
            projected = reserved + state_gib + .35
            print("T4_PROBE", json.dumps({"micro_groups": micro, "inner_slices_per_update": math.ceil(GROUPS / micro),
                        "reserved_gib": reserved, "with_adamw_gib": projected, "seconds": perf_counter() - start}), flush=True)
            if projected < 13.5:
                return micro
        except torch.cuda.OutOfMemoryError:
            print(f"T4_PROBE OOM at microbatch {micro}", flush=True)
        finally:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    raise ValueError("No T4 microbatch fits under the 13.5 GiB planning ceiling")


def save_checkpoint(torch, path, model, opt, scaler, schedule, progress, recipe, device):
    import os

    state = {"recipe": recipe, "model": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
             "scheduler": schedule.state_dict(), "progress": progress, "rng": capture_rng(torch, device)}
    def write(f):
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    atomic_write(path, write)


def load_checkpoint(torch, path, model, opt, scaler, schedule, recipe, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    progress = saved["progress"]
    require(saved["recipe"] == recipe and progress["updates"] == saved["scheduler"]["last_epoch"]
            and 0 <= progress["updates"] <= progress["windows"] <= recipe["windows"]
            and progress["microbatch"] in (8, 6, 4), "Checkpoint state differs from the locked recipe")
    model.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    schedule.load_state_dict(saved["scheduler"])
    restore_rng(torch, device, saved["rng"])
    return progress


def train(torch, model, tokenizer, ctx, output, resume):
    from transformers import __version__ as transformers_version, get_linear_schedule_with_warmup

    device = next(model.parameters()).device
    windows = len(ctx.groups) // GROUPS
    require(windows * GROUPS == len(ctx.groups), "Incomplete 16-group training window")
    recipe = {"revision": REVISION, "weights_sha256": MODEL_SHA, "input_hashes": ctx.input_hashes, "windows": windows,
              "effective_groups": GROUPS, "seed": SEED, "lr": LR, "temperature": TEMPERATURE,
              "fp16": True, "gradient_checkpointing": True, "torch": str(torch.__version__),
              "transformers": transformers_version}
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    schedule = get_linear_schedule_with_warmup(opt, int(windows * .05), windows)
    scaler = amp_scaler(torch)
    checkpoint = output / "checkpoint.pt"
    model.train()
    if resume and checkpoint.is_file():
        progress = load_checkpoint(torch, checkpoint, model, opt, scaler, schedule, recipe, device)
        print("Resumed checkpoint", progress, flush=True)
    else:
        micro = probe(torch, model, tokenizer, ctx, opt, scaler)
        progress = {"windows": 0, "updates": 0, "microbatch": micro}
    since = started = perf_counter()
    initial = progress["windows"]
    for i in range(progress["windows"], windows):
        part = ctx.groups[i * GROUPS:(i + 1) * GROUPS]
        state = stochastic_state(torch, device)
        overflows = 0
        while True:
            micro = progress["microbatch"]
            opt.zero_grad(set_to_none=True)
            try:
                parts, positive = chunks(tokenizer, ctx, part, micro)
                value = backward(torch, model, scaler, parts, positive)
            except torch.cuda.OutOfMemoryError:
                if micro == 4:
                    raise
                progress["microbatch"] = 6 if micro == 8 else 4
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                print("T4 reduced microbatch to", progress["microbatch"], flush=True)
            else:
                if optimizer_step(torch, model, opt, scaler):
                    break
                overflows += 1
                require(overflows < 12, f"FP16 overflow persisted at window {i + 1}")
                print(f"Retrying window {i + 1} at GradScaler scale {scaler.get_scale():g}", flush=True)
            put_stochastic_state(torch, device, state)
        progress["windows"] = i + 1
        schedule.step()
        progress["updates"] += 1
        if (i + 1) % 25 == 0 or i == 0:
            avg = (perf_counter() - started) / (i + 1 - initial)
            print(f"RoBERTa update {i+1}/{windows} loss={float(value):.4f} scale={scaler.get_scale():g} "
                  f"avg={avg:.2f}s/update eta={(windows-i-1)*avg/60:.1f}min "
                  f"peak_reserved={torch.cuda.max_memory_reserved()/2**30:.2f}GiB", flush=True)
        if progress["updates"] % SAVE_INTERVAL == 0 or perf_counter() - since >= SAVE_SECONDS or i + 1 == windows:
            save_checkpoint(torch, checkpoint, model, opt, scaler, schedule, progress, recipe, device)
            print("Drive checkpoint saved", progress, flush=True)
            since = perf_counter()
    model.eval()
    path = output / "weights.pt"
    atomic_write(path, lambda f: torch.save(model.state_dict(), f))
    return {"weights": str(path), "sha256": file_hash(path), "progress": progress, "recipe": recipe,
            "weights_dtype": "FP32", "checkpoint_interval_steps": SAVE_INTERVAL, "checkpoint_interval_seconds": SAVE_SECONDS}
