"""Pinned ELECTRA-large initialization and FP16 listwise training."""

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import SEED, atomic_write, file_hash
from .wave3a import require
from .wave3b_checkpoint import restore_rng
from .wave3c_probe_pack import PackedPairs
from .wave4b_train import amp_scaler, optimizer_step, put_stochastic_state, save_checkpoint, stochastic_state
from .wave4c_text import CONTEXT_DEPTH, DIFF_TOKENS, FIELDS, MAX_TOKENS, REVIEW_CAP


MODEL = "google/electra-large-discriminator"
REVISION = "c13c3df7efadc2162f42588bd28eb4e187d602a5"
SHA256 = "070894f07d07a499d73946378afa5548d64aca2418d17e67d398233692497e63"
GROUPS = 16
LR = 1.5e-5
SAVE_EVERY = 200
SAVE_SECONDS = 480


def provenance():
    return {"model": MODEL, "revision": REVISION, "published_weights_sha256": SHA256,
            "public_weights": f"https://huggingface.co/{MODEL}/blob/{REVISION}/pytorch_model.bin",
            "paper": "https://arxiv.org/abs/2003.10555",
            "pretraining": "Self-supervised replaced-token detection",
            "documented_pretraining_corpora": ["English Wikipedia", "BooksCorpus", "ClueWeb 2012-B", "Common Crawl", "Gigaword Giga5"],
            "documented_external_ranking_supervision": [],
            "scope": "Public corpus documentation does not establish page-level exclusion of incidental material.",
            "new_head": "Deterministically initialized one-logit ranking head; trained on the course training split only."}


def verified_weights(folder):
    path = folder / "pytorch_model.bin"
    require(file_hash(path) == SHA256, "Pinned ELECTRA-large weight checksum differs")
    return path


def load_backbone(model, raw):
    backbone = {k.removeprefix("electra."): v for k, v in raw.items() if k.startswith("electra.")}
    wanted = model.electra.state_dict()
    unused = set(backbone) - set(wanted)
    static = {"embeddings.position_ids", "embeddings.token_type_ids"}
    projection = {"embeddings_project.weight", "embeddings_project.bias"}
    dropped = unused & projection
    if dropped:
        # The official checkpoint includes this pair even though the pinned config
        # has equal embedding/hidden sizes and the ELECTRA forward omits projection.
        size = model.config.hidden_size
        require(dropped == projection and model.config.embedding_size == size
                and tuple(backbone["embeddings_project.weight"].shape) == (size, size)
                and tuple(backbone["embeddings_project.bias"].shape) == (size,),
                "Legacy ELECTRA embedding projection does not match the pinned configuration")
    missing, unexpected = sorted(set(wanted) - set(backbone)), sorted(unused - static - dropped)
    require(not missing and not unexpected,
            f"ELECTRA backbone tensors differ. Missing ({len(missing)}): {missing[:8]}; "
            f"unexpected ({len(unexpected)}): {unexpected[:8]}")
    head = sorted(k for k in raw if not k.startswith("electra."))
    require(head and all(k.startswith("discriminator_predictions.") for k in head), "Unexpected pretrained ELECTRA head")
    model.electra.load_state_dict({k: backbone[k] for k in wanted}, strict=True)
    return head, sorted(unused)


def load_model(torch, device, offline):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, ElectraConfig, ElectraForSequenceClassification

    folder = Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=offline,
                 allow_patterns=["config.json", "tokenizer*.json", "vocab.txt", "pytorch_model.bin", "special_tokens_map.json"]))
    weights = verified_weights(folder)
    config = ElectraConfig.from_pretrained(folder, num_labels=1, local_files_only=True)
    require(config.hidden_size == 1024 and config.num_hidden_layers == 24 and config.max_position_embeddings >= MAX_TOKENS
            and config.type_vocab_size >= 2, "Wrong ELECTRA-large architecture")
    model = ElectraForSequenceClassification(config)
    raw = torch.load(weights, map_location="cpu", weights_only=True)
    head, unused = load_backbone(model, raw)
    del raw
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    require(model.is_gradient_checkpointing, "Gradient checkpointing is required")
    audit = {"backbone_tensor_load": "strict", "discarded_pretraining_tensors": head,
             "unused_checkpoint_tensors": unused,
             "ranking_head": sorted(name for name, _ in model.classifier.named_parameters()),
             "num_labels": model.config.num_labels, "gradient_checkpointing": True,
             "precision": "FP16 autocast with FP32 parameters and GradScaler"}
    print("ELECTRA_LOAD", json.dumps(audit), flush=True)
    return model.to(device), AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False), audit


def listwise(torch, values, indices, valid):
    layout = torch.as_tensor(valid, device=values.device)
    indices = torch.as_tensor(indices, device=values.device)
    full = values.float().new_full((layout.numel(),), float("-inf")).scatter(0, indices, values.float())
    scores = full.reshape(layout.shape).masked_fill(~layout, float("-inf"))
    targets = torch.zeros(len(layout), dtype=torch.long, device=values.device)
    return torch.nn.functional.cross_entropy(scores, targets)


def update(torch, model, optimizer, scaler, schedule, packed, indices, valid, micro):
    device = next(model.parameters()).device
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    optimizer.zero_grad(set_to_none=True)
    loss = torch.zeros((), device=device)
    for start in range(0, len(valid), micro):
        end = min(start + micro, len(valid))
        pairs = np.flatnonzero((indices >= start * 8) & (indices < end * 8))
        raw = packed.forward(torch, model, device, dtype, pairs, segments=True)
        loss_part = listwise(torch, raw, indices[pairs] - start * 8, valid[start:end]) * ((end - start) / len(valid))
        scaler.scale(loss_part).backward()
        loss += loss_part.detach()
    moved = optimizer_step(torch, model, optimizer, scaler)
    if moved:
        schedule.step()
    return moved, float(loss)


def probe(torch, model, optimizer, scaler, tokenizer):
    device = next(model.parameters()).device
    viable = []
    state = stochastic_state(torch, device)
    for micro in (1, 2):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        shape = np.full((micro * 8, MAX_TOKENS), tokenizer.unk_token_id, dtype=np.int32)
        packed = PackedPairs(shape, np.full(len(shape), MAX_TOKENS), np.full(len(shape), 165))
        try:
            torch.cuda.synchronize(device)
            started = perf_counter()
            raw = packed.forward(torch, model, device, torch.float16, np.arange(len(shape)), segments=True)
            loss = listwise(torch, raw, np.arange(len(shape)), np.ones((micro, 8), bool))
            scaler.scale(loss).backward()
            torch.cuda.synchronize(device)
            elapsed = perf_counter() - started
            reserved = torch.cuda.max_memory_reserved(device) / 2**30
            projected = reserved + sum(p.numel() * 8 for p in model.parameters()) / 2**30 + .35
            print("T4_PROBE", json.dumps({"groups_per_batch": micro, "seconds": elapsed, "reserved_gib": reserved,
                                         "projected_with_optimizer_gib": projected}), flush=True)
            if projected <= 13.5:
                viable.append((elapsed / micro, micro))
        except torch.cuda.OutOfMemoryError:
            print(f"T4_PROBE OOM at {micro} groups", flush=True)
        finally:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            put_stochastic_state(torch, device, state)
    require(viable, "Neither ELECTRA microbatch met the 13.5 GiB VRAM ceiling")
    return min(viable)[1]


def restore(torch, path, model, opt, scaler, schedule, recipe, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    progress = saved["progress"]
    require(saved["recipe"] == recipe and progress["step"] == saved["scheduler"]["last_epoch"]
            and 0 <= progress["step"] <= recipe["updates"] and progress["microbatch"] in (1, 2),
            "Checkpoint recipe, optimizer step or microbatch differs")
    model.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    schedule.load_state_dict(saved["scheduler"])
    restore_rng(torch, device, saved["rng"])
    return progress


def fit(torch, model, packer, ctx, groups, output, mining_hash, resume):
    from transformers import __version__ as transformers_version, get_linear_schedule_with_warmup

    model.train()
    device = next(model.parameters()).device
    total = len(groups) // GROUPS
    require(total == 1000 and len(groups) == 16000, "Expected the 16,000 archived training groups")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01, fused=True)
    schedule = get_linear_schedule_with_warmup(opt, 50, total)
    scaler = amp_scaler(torch)
    checkpoint = output / "checkpoint.pt"
    recipe = {"revision": REVISION, "starting_sha256": SHA256, "mining_sha256": mining_hash, "seed": SEED,
              "updates": total, "effective_groups": GROUPS, "lr": LR, "weight_decay": .01, "grad_clip": 1.,
              "warmup_updates": 50, "fp16": True, "gradient_checkpointing": True,
              "packing": {"fields": [list(v) for v in FIELDS], "review_cap": REVIEW_CAP, "diff_tokens": DIFF_TOKENS,
                          "max_tokens": MAX_TOKENS, "dev_context_depth": CONTEXT_DEPTH, "format": 1},
              "torch": str(torch.__version__), "transformers": transformers_version}
    if resume and checkpoint.is_file():
        progress = restore(torch, checkpoint, model, opt, scaler, schedule, recipe, device)
        print("RESUMED_CHECKPOINT", json.dumps(progress), flush=True)
    else:
        progress = {"step": 0, "microbatch": probe(torch, model, opt, scaler, packer.tokenizer)}
    first = progress["step"]
    since = started = perf_counter()
    for i in range(first, total):
        packed, indices, valid = packer.training(ctx.train, groups[i * GROUPS:(i + 1) * GROUPS])
        rng = stochastic_state(torch, device)
        for attempt in range(12):
            try:
                moved, loss = update(torch, model, opt, scaler, schedule, packed, indices, valid, progress["microbatch"])
            except torch.cuda.OutOfMemoryError:
                if progress["microbatch"] == 1:
                    raise
                progress["microbatch"] = 1
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
            else:
                if moved:
                    break
            put_stochastic_state(torch, device, rng)
        else:
            raise ValueError(f"FP16 step {i + 1} did not complete at GradScaler scale {scaler.get_scale():g}")
        progress["step"] = i + 1
        if i == first or (i + 1) % 25 == 0:
            elapsed = (perf_counter() - started) / (i + 1 - first)
            print(f"ELECTRA update {i+1}/{total} loss={loss:.4f} avg={elapsed:.2f}s/update "
                  f"eta={(total-i-1)*elapsed/60:.1f}min reserved={torch.cuda.max_memory_reserved(device)/2**30:.2f}GiB",
                  flush=True)
        if progress["step"] % SAVE_EVERY == 0 or perf_counter() - since >= SAVE_SECONDS:
            save_checkpoint(torch, checkpoint, model, opt, scaler, schedule, progress, recipe, device)
            print("DRIVE_CHECKPOINT_SAVED", json.dumps(progress), flush=True)
            since = perf_counter()
    path = output / "weights.pt"
    atomic_write(path, lambda file: torch.save(model.state_dict(), file))
    model.config.save_pretrained(output / "encoder")
    packer.tokenizer.save_pretrained(output / "encoder")
    return {"weights_path": str(path), "weights_sha256": file_hash(path), "progress": progress, "recipe": recipe}
