"""Pinned ELECTRA relevance head and budgeted per-review training."""

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import file_hash, write_json
from .deberta_recovery import check_loading_info
from .wave3a import BudgetReached, require
from .wave3c_perreview_train import PAIRS_PER_GROUP, accumulate
from .wave3c_probe_pack import PackedPairs


MODEL = "cross-encoder/ms-marco-electra-base"
REVISION = "f876dccd180e7bb441073e835feb4dc782a2c7de"
SHA = "d13cb549da5498feba1295402742e50f7e4452f043dffdc38066fdb8fb499a6b"
HEAD = ("classifier.dense.weight", "classifier.dense.bias", "classifier.out_proj.weight", "classifier.out_proj.bias")
EFFECTIVE_GROUPS = 16
CHECKPOINT_EVERY = 200
PEAK_LR = 2e-5


class TrainingDeadline(BudgetReached):
    """Stop at a completed update and carry the saved weights into evaluation."""


def load_local(torch, folder, expected_sha):
    from safetensors import safe_open
    from transformers import AutoModelForSequenceClassification

    path = folder / "model.safetensors"
    actual = file_hash(path)
    require(actual == expected_sha, "Pinned ELECTRA safetensors SHA-256 mismatch")
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        folder, dtype=torch.float32, use_safetensors=True, trust_remote_code=False,
        local_files_only=True, output_loading_info=True)
    report = {k: sorted(map(str, loading.get(k) or ())) for k in
              ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors")}
    require(model.config.model_type == "electra" and model.config.num_labels == 1
            and model.config.max_position_embeddings >= 384 and model.config.type_vocab_size >= 2,
            "The pinned model is not a single-logit ELECTRA pair classifier")
    params = dict(model.named_parameters())
    accepted = []
    with safe_open(path, framework="pt", device="cpu") as weights:
        for key in report["unexpected_keys"]:
            if key in ("electra.embeddings.position_ids", "electra.embeddings.token_type_ids") and key in weights.keys():
                value = weights.get_tensor(key).flatten()
                expected = torch.arange(model.config.max_position_embeddings, dtype=torch.long) if key.endswith("position_ids") else torch.zeros_like(value)
                if torch.equal(value, expected):
                    accepted.append(key)
        check_loading_info({**report, "unexpected_keys": sorted(set(report["unexpected_keys"]) - set(accepted))})
        require(set(HEAD) <= params.keys() and set(HEAD) <= set(weights.keys()), "Missing ELECTRA relevance head tensors")
        for key in HEAD:
            saved = weights.get_tensor(key)
            require(torch.isfinite(saved).all() and torch.equal(saved, params[key].detach()), f"ELECTRA head mismatch: {key}")
    report.update(weights_sha256=actual, accepted_static_buffers=accepted, verified_head_tensors=list(HEAD),
                  num_labels=1, score_direction="higher_is_more_relevant", dtype="torch.float32")
    return model, report


def initialize(torch, device, path, *, offline):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    folder = Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=offline,
                    allow_patterns=["config.json", "tokenizer*.json", "special_tokens_map.json", "vocab.txt", "model.safetensors"]))
    model, report = load_local(torch, folder, SHA)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    require(all(v is not None for v in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id)),
            "The ELECTRA tokenizer lacks required special tokens")
    report.update(model=MODEL, revision=REVISION, documented_supervision="MS MARCO Passage Ranking",
                  source=f"https://huggingface.co/{MODEL}/tree/{REVISION}")
    write_json(path, report)
    print("ELECTRA checkpoint load", json.dumps(report), flush=True)
    return tokenizer, model.to(device).eval(), report


def set_checkpointing(model, enabled):
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()


def probe_train(torch, model, tokenizer, device, check):
    size = EFFECTIVE_GROUPS * PAIRS_PER_GROUP
    tokens = np.full((size, 384), tokenizer.unk_token_id, dtype=np.int32)
    tokens[:, 0], tokens[:, -1] = tokenizer.cls_token_id, tokenizer.sep_token_id
    packed = PackedPairs(tokens, np.full(size, 384, np.int16), np.full(size, 162, np.int16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0, foreach=False)
    cap = min(18.0, torch.cuda.get_device_properties(device).total_memory / 2**30 - 2)
    trials = []
    model.train()
    for enabled in (False, True):
        set_checkpointing(model, enabled)
        for micro in (1, 2, 4):
            check()
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            trial = {"groups_per_batch": micro, "effective_groups": EFFECTIVE_GROUPS,
                     "accumulation_steps": EFFECTIVE_GROUPS // micro, "gradient_checkpointing": enabled}
            try:
                durations = []
                # Two short windows avoid spending a material part of the budget in the probe.
                for _ in range(2):
                    check()
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    start = perf_counter()
                    accumulate(torch, model, device, torch.bfloat16, packed, 0, 4, micro)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                    optimizer.step()
                    torch.cuda.synchronize(device)
                    durations.append(perf_counter() - start)
                reserved = torch.cuda.max_memory_reserved(device) / 2**30
                trial.update(status="fit" if reserved < cap else "above_reserved_limit", peak_reserved_gib=reserved,
                             groups_per_second=4 / durations[-1], projected_update_seconds=durations[-1] * 4)
            except torch.cuda.OutOfMemoryError:
                trial["status"] = "oom"
                gc.collect()
            print("ELECTRA train probe", json.dumps(trial), flush=True)
            trials.append(trial)
    del optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    fits = [item for item in trials if item["status"] == "fit"]
    require(fits, "No ELECTRA BF16 training configuration fit under the VRAM limit")
    return {"trials": trials, "selected": max(fits, key=lambda item: item["groups_per_second"]),
            "reserved_limit_gib": cap, "tokens_per_pair": 384}


def train_and_publish(fit, publish, sprint):
    try:
        record = fit()
        stop = "full_epoch"
    except TrainingDeadline as err:
        checkpoint = sprint.report["checkpoint"]
        record = {"step": checkpoint["step"], "deadline_reason": str(err)}
        stop = "training_timebox"
    require(record["step"] > 0, "No ELECTRA training update completed before the training cutoff")
    return {"record": record, "stop": stop, "weights": publish()}
