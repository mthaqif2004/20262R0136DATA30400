"""Resume offline teacher scoring and distill the locked Wave 4B MiniLM."""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from candidate_audit import ranking_hash
from reranking_upgrade import order
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .deberta_benchmark import MODEL as DB_MODEL, REVISION as DB_REV
from .deberta_recovery import logits as deberta_logits
from .stage4_assets import LOCKED_FILES, checked_files
from .wave3a import require
from .wave3b import NEW_BUDGET, PrefixTokens, SCORE_BATCH
from .wave3c_perreview_train import pretokenize
from .wave3c_probe import count_hits
from .wave3c_probe_train import MINILM, REVISION, SHA, initialize_minilm
from .wave3c_shipping_audit import neural_features
from .wave4b_cascade_eval import cpu_features, evaluate
from .wave4b_colab import now, stage
from .wave4c_electra_large import completed_model, prepare, require_t4
from .wave4c_eval import REFERENCE
from .wave4c_text import DiffPacker, DIFF_TOKENS, FIELDS, MAX_TOKENS, REVIEW_CAP
from .wave4c_train import REVISION as ELECTRA_REV
from .wave4c2_train import TEMPERATURE, active_slots, blended_targets, fit


DB_FILE = "wave3b-deberta.pt"
ELECTRA_SHA = "efe8b5c324e08bf92e34852f91ac64616687dbe72f0175e9665ae0d62fc2e5d3"
SHARD_ROWS = 256
MINI_BATCH = 64
VERIFY_ELECTRA_PACKING = {"fields": [list(v) for v in FIELDS], "review_cap": REVIEW_CAP, "diff_tokens": DIFF_TOKENS,
                          "max_tokens": MAX_TOKENS, "dev_context_depth": 20, "format": 1}


def verify_teachers(root):
    electra = root / "wave4c_electra_large"
    checked_files(root, {DB_FILE: LOCKED_FILES[DB_FILE], "wave4c_electra_large/weights.pt": ELECTRA_SHA})
    receipt = read_json(electra / "training.json")
    require(receipt["weights_sha256"] == ELECTRA_SHA and receipt["progress"]["step"] == 1000
            and receipt["recipe"]["revision"] == ELECTRA_REV and receipt["recipe"]["packing"] == VERIFY_ELECTRA_PACKING,
            "Expected the frozen Stage 4C-1 teacher and its recorded training packer")
    return receipt


def load_deberta(torch, device, root, offline):
    from huggingface_hub import snapshot_download
    from .stage4_gpu import classifier

    path = Path(snapshot_download(DB_MODEL, revision=DB_REV, token=False, local_files_only=offline,
        allow_patterns=["config.json", "*token*", "vocab.txt", "spm.model", "sentencepiece.bpe.model"]))
    tokenizer, model = classifier(torch, path, root / DB_FILE)
    return tokenizer, model.to(device)


def sorted_batches(torch, model, lengths, width, predict):
    device = next(model.parameters()).device
    sequence = np.argsort(lengths, kind="stable")
    result = np.empty(len(sequence), np.float32)
    torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        for offset in range(0, len(sequence), width):
            batch = sequence[offset:offset + width]
            result[batch] = predict(batch).cpu().numpy()
    torch.cuda.synchronize(device)
    require(np.isfinite(result).all(), "Non-finite FP16 scores")
    return result, perf_counter() - start


def teacher_block(torch, model, tokenizer, packer, train_rows, rows, products, valid, start, end, teacher):
    device = next(model.parameters()).device
    before = perf_counter()
    result = np.zeros((end - start, products.shape[1]), np.float32)
    group, col = np.nonzero(valid[start:end])
    if teacher == "deberta":
        examples = [(int(rows[start + i]), int(products[start + i, j])) for i, j in zip(group, col, strict=True)]
        lengths = [len(packer.review(q)) + len(packer.listing(pid)) for q, pid in examples]

        def predict(batch):
            tokens = [packer.pair(*examples[i]) for i in batch]
            return deberta_logits(model, tokenizer, device, torch.float16, tokens)
    else:
        groups = [(int(rows[i]), np.where(valid[i], products[i], -1)) for i in range(start, end)]
        packed, flat, mask = packer.training(train_rows, groups)
        require(np.array_equal(mask, valid[start:end]) and np.array_equal(flat, group * 8 + col), "ELECTRA packing changed slot order")
        lengths = packed.lengths

        def predict(batch):
            return packed.forward(torch, model, device, torch.float16, batch, True)
    packing = perf_counter() - before
    result[group, col], scoring = sorted_batches(torch, model, lengths, SCORE_BATCH, predict)
    return result, packing, scoring


def read_logits(path, token, shape):
    with np.load(path, allow_pickle=False) as pack:
        values = pack["logits"]
        require(str(pack["identity"]) == token and values.shape == shape and np.isfinite(values).all(),
                f"Scores do not match the frozen inputs: {path}")
        timing = {name: float(pack[name]) for name in ("packing_seconds", "scoring_seconds")}
    return values, timing


def write_logits(path, token, values, timing, **metadata):
    atomic_write(path, lambda f: np.savez_compressed(f, identity=token, logits=values, **timing, **metadata))


def score_shards(output, label, identity, shape, metadata, run_block, resume):
    """Commit each completed shard, then atomically publish the assembled score file."""
    path = output / (label + ".npz")
    token = digest(identity)
    if resume and path.is_file():
        values, timing = read_logits(path, token, shape)
        print(f"Reused completed {label}", flush=True)
        return values, {**timing, "path": str(path), "sha256": file_hash(path), "reused": True}
    values = np.empty(shape, np.float32)
    timing = {"packing_seconds": 0., "scoring_seconds": 0.}
    for start in range(0, shape[0], SHARD_ROWS):
        end = min(start + SHARD_ROWS, shape[0])
        part = output / "score_shards" / label / f"{start:05d}.npz"
        if resume and part.is_file():
            block, measured = read_logits(part, token, (end - start, *shape[1:]))
        else:
            block, packing, scoring = run_block(start, end)
            require(block.shape == (end - start, *shape[1:]) and np.isfinite(block).all(), "Invalid score shard")
            measured = {"packing_seconds": packing, "scoring_seconds": scoring}
            write_logits(part, token, block, measured)
        values[start:end] = block
        for name in timing:
            timing[name] += measured[name]
        print(f"{label} {end:,}/{shape[0]:,} groups", flush=True)
    write_logits(path, token, values, timing, **metadata)
    return values, {**timing, "path": str(path), "sha256": file_hash(path), "reused": False}


def train_logits(torch, device, args, output, ctx, rows, products, valid, receipt, identity, runtime, teacher):
    # Keep model loading lazy so completed stages and saved shards cost no inference.
    model = tokenizer = packer = None
    sha = LOCKED_FILES[DB_FILE] if teacher == "deberta" else ELECTRA_SHA
    token = {"groups": identity["groups"], "dataset": identity["wave4b-dev-train.zip"], "weights": sha,
             "pack": "wave3b-prefix" if teacher == "deberta" else "wave4c1-diff-training",
             "precision": "FP16", "runtime": runtime, "batch": SCORE_BATCH}

    def run(start, end):
        nonlocal model, tokenizer, packer
        if model is None:
            if teacher == "deberta":
                tokenizer, model = load_deberta(torch, device, args.root, args.offline)
                packer = PrefixTokens(tokenizer, ctx.train, ctx.catalog, NEW_BUDGET)
            else:
                model, tokenizer = completed_model(torch, args.root / "wave4c_electra_large", receipt, device)
                packer = DiffPacker(tokenizer, ctx.catalog)
            model.eval()
        return teacher_block(torch, model, tokenizer, packer, ctx.train, rows, products, valid, start, end, teacher)

    metadata = {"query_ids": [ctx.train[i]["query_id"] for i in rows], "products": products, "active": valid,
                "weights_sha256": sha}
    result, info = score_shards(output, f"teacher-{teacher}-train", token, products.shape, metadata, run, args.resume)
    info["scored_pairs"] = int(valid.sum())
    info["train_top1_hits"] = int((np.where(valid, result, -np.inf).argmax(1) == 0).sum())
    info["train_top1_accuracy"] = info["train_top1_hits"] / len(rows)
    print("TEACHER_RESULT", teacher, json.dumps(info), flush=True)
    del model, tokenizer, packer
    gc.collect()
    torch.cuda.empty_cache()
    return result, info


def completed_student(torch, device, output, receipt, expected):
    from .stage4_gpu import classifier

    require(receipt["progress"]["step"] == 1000 and receipt["recipe"]["inputs"] == expected
            and receipt["recipe"]["initial_weights_sha256"] == SHA
            and receipt["weights_sha256"] == file_hash(output / "weights.pt"), "Saved MiniLM training receipt differs")
    tokenizer, model = classifier(torch, output, output / "weights.pt")
    return tokenizer, model.to(device)


def dev_logits(torch, model, tokenizer, data, slots, output, identity, weights_sha, resume):
    packed = None
    model.eval()
    model_device = next(model.parameters()).device
    pairs_per_query = slots.shape[1] * 5

    def run(start, end):
        nonlocal packed
        before = perf_counter()
        if packed is None:
            packed, facts = pretokenize(tokenizer, data.ctx.dev, data.ctx.catalog, slots, lambda: None)
            print("MINILM_DEV_PACKED", json.dumps(facts), flush=True)
        offsets = start * pairs_per_query
        lengths = packed.lengths[offsets:end * pairs_per_query]
        packing = perf_counter() - before
        raw, elapsed = sorted_batches(torch, model, lengths, MINI_BATCH,
            lambda batch: packed.forward(torch, model, model_device, torch.float16, batch + offsets, True))
        return raw.reshape(end - start, slots.shape[1], 5), packing, elapsed

    metadata = {"ids": data.ids, "candidates": slots, "candidates_sha256": ranking_hash(slots), "weights_sha256": weights_sha}
    return score_shards(output, "minilm-distilled-dev-scores-at50", identity, (*slots.shape, 5), metadata, run, resume)


def report_dev(data, slots, old, student, db, *, fit_rank=None, depth=30):
    ctx = data.ctx
    splits = (("pilot", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None)))
    standalone = {}
    for name, logits in (("original", old), ("distilled", student)):
        ranks = order(slots, logsumexp(logits, axis=-1))
        standalone[name] = {key: count_hits(ranks[ix], ctx.gold[ix], (10, 20, 30)) for key, ix in splits}
    static, _, timing = cpu_features(data, slots)
    features = np.concatenate((static, neural_features(student)), axis=-1)
    kwargs = {} if fit_rank is None else {"fit": fit_rank}
    metrics, pilot_conf, cv = evaluate(ctx, features, slots, db, depth=depth, **kwargs)
    for name, result in metrics.items():
        b, locked = REFERENCE[name]
        result.update(delta_hits_vs_wave4b=result["hits"] - b, delta_hits_vs_locked=result["hits"] - locked)
    return standalone, metrics, timing, pilot_conf, cv


def shipping(metrics):
    pilot = metrics["pilot_oof"]["hits"]
    cv = metrics["all_dev_5fold_cv"]["hits"]
    return {"verdict": "SHIP" if pilot >= 379 and cv >= 1485 else "DROP", "pilot_hits": pilot,
            "minimum_pilot_hits": 379, "all_dev_cv_hits": cv, "minimum_all_dev_cv_hits": 1485}


def run_student(torch, device, args, output, data, slots, old, db, rows, products, valid, probs,
                identity, student_identity, runtime, report):
    from .neural import seed_all

    with stage(report, "student_train"):
        training = output / "training.json"
        if args.resume and training.is_file():
            report["training"] = read_json(training)
            tokenizer, model = completed_student(torch, device, output, report["training"], student_identity)
            print("Reused trained student", flush=True)
        else:
            seed_all(SEED)
            tokenizer, model, _ = initialize_minilm(torch, device, output / "student-init.json", offline=args.offline)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            report["training"] = fit(torch, model, tokenizer, data.ctx, rows, products, valid, probs, output,
                                     student_identity, args.resume)
    with stage(report, "student_dev_scoring"):
        trained_sha = report["training"]["weights_sha256"]
        score_identity = {**identity, "weights_sha256": trained_sha, "pack": "locked-per-review-minilm",
                          "precision": "FP16", "runtime": runtime, "batch": MINI_BATCH}
        student, report["dev_logits"] = dev_logits(torch, model, tokenizer, data, slots, output, score_identity,
                                                  trained_sha, args.resume)
        report["dev_logits"]["model_inputs"] = student.size
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    with stage(report, "cpu_nested_cv"):
        standalone, metrics, timing, pilot_conf, cv = report_dev(data, slots, old, student, db)
        report.update(standalone=standalone, recall_at10=metrics, feature_timing=timing, shipping=shipping(metrics))
        atomic_write(output / "cascade-dev-top10.npz", lambda f: np.savez_compressed(
            f, ids=data.ids, pilot_confirmation=pilot_conf, all_dev_cv=cv))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Verify all input identities on CPU")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    output = args.out or args.root / "wave4c2_distill"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    report = {"status": "running", "start_utc": now(), "holdout_records_decoded": 0, "stages": {},
              "provenance": {"student": MINILM, "revision": REVISION, "initial_weights_sha256": SHA,
                             "teacher_deberta_sha256": LOCKED_FILES[DB_FILE], "teacher_electra_sha256": ELECTRA_SHA},
              "selection": "Fixed training recipe and depth. Confirmation, pooled and all-dev CV evaluate only. "
                           "The fixed shipping gate uses Pilot OOF and all-dev CV.",
              "stage4_added_l4_minutes": 0.,
              "latency_basis": "Same MiniLM architecture, inputs, review pooling, and forward count. L4 latency is unmeasured."}
    print("PROVENANCE", json.dumps(report["provenance"]), flush=True)
    started = perf_counter()
    try:
        with stage(report, "cpu_preflight"):
            data, slots, (old, db), groups, identity, report["five_way_retrieval"] = prepare(args.root)
            receipt = verify_teachers(args.root)
            require(receipt["recipe"]["mining_sha256"] == identity["groups"], "ELECTRA teacher used different training groups")
            ordered = np.asarray([[q, *items] for q, items in groups], np.int32)
            rows, products = ordered[:, 0], ordered[:, 1:]
            valid = active_slots(products)
            report["input_identity"] = identity
        if args.verify:
            print("CPU_VERIFY", json.dumps({"training_groups": len(rows), "training_pairs": int(valid.sum()),
                                          "dev_queries": len(slots), "holdout_records_decoded": 0}), flush=True)
            return 0
        import torch
        import transformers
        import lightgbm
        from .neural import seed_all

        device = require_t4(torch)
        seed_all(SEED)
        output.mkdir(parents=True, exist_ok=True)
        require(args.resume or not (output / "checkpoint.pt").exists(), "Use --resume for the existing Drive run")
        runtime = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "transformers": transformers.__version__}
        report["runtime"] = {**runtime, "lightgbm": lightgbm.__version__}
        teachers, report["teachers"] = [], {}
        for name in ("deberta", "electra"):
            with stage(report, f"teacher_{name}"):
                raw, report["teachers"][name] = train_logits(torch, device, args, output, data.ctx, rows, products,
                                                             valid, receipt, identity, runtime, name)
                teachers.append(raw)
        probs = blended_targets(*teachers, valid)
        report["teacher_blend"] = {"temperature": TEMPERATURE, "weights": [.5, .5], "normalization": "Active-slot group z-score",
                                   "train_top1_hits": int((probs.argmax(1) == 0).sum()),
                                   "train_top1_accuracy": float((probs.argmax(1) == 0).mean())}
        student_identity = {"dataset": identity["wave4b-dev-train.zip"], "groups": identity["groups"],
                            **{name: v["sha256"] for name, v in report["teachers"].items()}}
        run_student(torch, device, args, output, data, slots, old, db, rows, products, valid, probs,
                    identity, student_identity, runtime, report)
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if not args.verify:
            report.update(end_utc=now(), elapsed_seconds=perf_counter() - started)
            write_json(output / "report.json", report)
    print("WAVE4C2_RESULT", json.dumps({key: report[key] for key in (
        "standalone", "recall_at10", "shipping", "elapsed_seconds", "holdout_records_decoded")}), flush=True)
    print(f"Report {output / 'report.json'}", flush=True)
    return 0
