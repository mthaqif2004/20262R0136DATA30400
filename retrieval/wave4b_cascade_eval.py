"""Replay the locked cascade on the frozen Wave 4B five-way dev shortlist."""

import argparse
import gc
import io
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import order
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .stage4_assets import FEATURE_TOKENIZER, LOCKED_FILES, checked_files
from .stage4_cpu import head_features
from .wave3a import Native, require, weighted_rrf
from .wave3b import NAMES, NEW_BUDGET, PrefixTokens
from .wave3b_cache import fold_indices
from .wave3c_audit import B, arrays
from .wave3c_probe import count_hits
from .wave3c_promotion import build_features
from .wave3c_shipping_audit import fit_rank, neural_features
from .wave4b_colab import EXPECTED, now, stage
from .wave4b_data import load_inputs


MINI = "perreview-minilm.pt"
DEBERTA = "wave3b-deberta.pt"
INPUT_ZIP = "wave4b-cascade-inputs.zip"
MINI_INPUT = "dev-per-review-scores-at100.npz"
MINI_INPUT_SHA = "417bdc1702970e0b5c3ac0500b702d0e5577f882f7d40726076f32ed1f889509"
STATIC_SCHEMA_SHA = "0e53c9bc76776314fe55b1a54e16df735411c633f2dee8cbf19c4af826732746"
WEIGHTS = (1.5, 2., 1.5, 2., 1.5)
NEW = "roberta-large"
REFERENCE = {"pilot_oof": 379, "confirmation": 1062, "pooled_dev": 1441, "all_dev_5fold_cv": 1453}
EXTRA = tuple(f"{NEW}_{feature}" for feature in ("native_score", "rrf_reciprocal_rank_k60", "score_zscore", "gap_to_rank1"))


def pair_lookup(target, cached, logits):
    """Align by catalog row within each validated query row. -1 denotes a miss."""
    require(target.ndim == cached.ndim == 2 and len(target) == len(cached)
            and logits.shape[:2] == cached.shape and np.isfinite(logits).all(),
            "Invalid cache alignment or logits")
    index = np.full(target.shape, -1, np.int32)
    for i, (wanted, source) in enumerate(zip(target, cached, strict=True)):
        mapping = {int(pid): j for j, pid in enumerate(source)}
        require(len(mapping) == len(source), "Duplicate product in score cache")
        index[i] = [mapping.get(int(pid), -1) for pid in wanted]
    values = np.full((*target.shape, *logits.shape[2:]), np.nan, dtype=np.float32)
    rows, cols = np.nonzero(index >= 0)
    values[rows, cols] = logits[rows, index[rows, cols]]
    return values, index < 0


def extra_features(slots, native):
    aligned = np.zeros((*slots.shape, len(EXTRA)), dtype=np.float32)
    aligned[..., (0, 2, 3)] = np.nan
    for i, (rank, raw) in enumerate(zip(native.ranks, native.scores, strict=True)):
        positions = {int(pid): j for j, pid in enumerate(rank)}
        selected = np.asarray([positions.get(int(pid), -1) for pid in slots[i]])
        present = selected >= 0
        selected = selected[present]
        scores = raw.astype(np.float64)
        value = scores[selected]
        aligned[i, present] = np.column_stack((value, 1. / (61 + selected),
                                              (value - scores.mean()) / max(scores.std(), 1e-12),
                                              scores[0] - value))
    return aligned


def ready_dev(root):
    ctx, sources, locked = load_inputs(root, EXPECTED, data_only=True)
    ids = [row["query_id"] for row in ctx.dev]
    with ZipFile(root / INPUT_ZIP) as pack:
        require(len(pack.namelist()) == 2 and set(pack.namelist()) == {MINI_INPUT, FEATURE_TOKENIZER}, "Wrong cascade input zip")
        tok, raw = pack.read(FEATURE_TOKENIZER), pack.read(MINI_INPUT)
    from hashlib import sha256
    require(sha256(tok).hexdigest() == LOCKED_FILES[FEATURE_TOKENIZER] and sha256(raw).hexdigest() == MINI_INPUT_SHA,
            "Locked CPU feature tokenizer or MiniLM dev cache checksum differs")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        mini_candidates, mini_raw = z["candidates"], z["logits"]
        require(z["ids"].tolist() == ids and str(z["weights_sha256"]) == LOCKED_FILES[MINI]
                and np.array_equal(mini_candidates[:, :50], locked[:, :50])
                and str(z["candidates_sha256"]) == ranking_hash(mini_candidates)
                and mini_raw.shape == (len(ids), 100, 5), "Wrong MiniLM cache")
        check_ranking(mini_candidates, len(ids), 100, len(ctx.catalog))
    with ZipFile(root / "data304-dev-audit-inputs.zip") as pack:
        archived = json.loads(pack.read(f"{B}/report.json"))
        db = arrays(pack, f"{B}/wave3b/dev-scores.npz")
    require(archived["training"]["weights_sha256"] == LOCKED_FILES[DEBERTA] and db["ids"].tolist() == ids
            and np.array_equal(locked[:, :50], db["candidates"]) and db["deberta"].shape == (len(ids), 50),
            "Wrong Wave 3B DeBERTa cache")
    return SimpleNamespace(ctx=ctx, sources=sources, locked=locked, ids=ids, tokenizer=tok,
                           archive={"minilm": (mini_candidates, mini_raw), "deberta": (db["candidates"], db["deberta"])})


def frozen_b3(folder, data):
    report = read_json(folder / "report.json")
    b1, b3 = report["b1"], report["b3"]
    require(report["status"] == "complete" and report["holdout_records_decoded"] == 0
            and b1["selected"] == "0.25" and b3["selected_alpha"] == .25 and b3["rrf_k"] == 60
            and b3["rrf_sources"] == [*NAMES, NEW] and tuple(b3["rrf_weights"]) == WEIGHTS,
            "Expected the locked Wave 4B B3 result")
    for key, hash_value in data.ctx.input_hashes.items():
        require(report["input_sha256"][key] == hash_value == b1["input_hashes"][key], "Wave 4B input identity differs")
    paths = {"b1-selected.npz": b1["selected_file_sha256"], "roberta-dev-ranks.npz": b3["rank_artifact_sha256"]}
    checked_files(folder, paths)
    native = []
    for name in paths:
        with np.load(folder / name, allow_pickle=False) as pack:
            rank, scores = pack["ranking"], pack["native_scores"]
            check_ranking(rank, len(data.ids), 200, len(data.ctx.catalog))
            require(pack["ids"].tolist() == data.ids and str(pack["sha256"]) == ranking_hash(rank)
                    and scores.shape == rank.shape and np.isfinite(scores).all(), f"Misaligned {name}")
            native.append(Native(rank, scores))
            if name == "roberta-dev-ranks.npz":
                require(float(pack["alpha"]) == .25 and tuple(pack["rrf_weights"]) == WEIGHTS, "Wrong RoBERTa rank settings")
                fused = pack["fused"]
    data.sources[NAMES[1]], data.sources[NEW] = native
    check_ranking(fused, len(data.ids), 200, len(data.ctx.catalog))
    require(np.array_equal(weighted_rrf(tuple(v.ranks for v in data.sources.values()), WEIGHTS, depth=200), fused),
            "Five-way fusion differs from the frozen candidate order")
    ctx = data.ctx
    for split, ix in (("pilot", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None))):
        require(count_hits(fused[ix], ctx.gold[ix], (10, 50, 100)) == b3["fused"][split], "Frozen B3 recall differs")
    require(b3["fused"]["pooled_dev"]["50"]["hits"] == 1799, "Expected 1799/2000 retrieval hits")
    return fused[:, :50].copy(), b3["fused"], {**paths, "report.json": file_hash(folder / "report.json")}


def cpu_features(data, slots):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(data.tokenizer.decode("utf-8"))
    tokenizer.no_truncation()
    static, _, columns, timing = build_features(data.ctx.dev, slots, data.sources, data.ctx.catalog, tokenizer,
                                                 allow_outside_union=True)
    require(digest(columns) == STATIC_SCHEMA_SHA, "Locked Stage 4 feature column order differs")
    return np.concatenate((static, extra_features(slots, data.sources[NEW])), axis=-1), (*columns, *EXTRA), timing


def evaluate(ctx, features, slots, db, *, fit=fit_rank, depth=30, export_fit=None):
    """Same locked LambdaRank heads with inner OOF Stage 1 margins for Stage 2 training."""
    require(features.shape[:2] == slots.shape == db.shape and 2 <= depth <= slots.shape[1]
            and np.array_equal(np.sort(np.r_[ctx.pilot, ctx.confirmation]), np.arange(len(slots))),
            "Invalid cascade shapes or development split")
    target = slots == ctx.gold[:, None]
    order_pilot = np.empty((len(slots), min(10, depth)), dtype=np.int32)
    order_cv = np.empty_like(order_pilot)
    standard_depth_fits = []
    fallback_cv = np.empty_like(order_cv) if export_fit else None

    def model(x, y, train, held):
        require(len(train) and len(held) and not np.intersect1d(train, held).size, "Query fold overlap")
        return fit(x, y, train, held)

    def finish(train, held, fitted, predicted, destination, *, width=depth, file=None):
        group = np.r_[train, held]
        margins = np.concatenate((fitted, predicted))
        chosen = np.argsort(-margins, axis=1, kind="stable")[:, :width]
        ids = slots[group[:, None], chosen]
        x = head_features(features[group[:, None], chosen], np.take_along_axis(margins, chosen, axis=1),
                          db[group[:, None], chosen])
        y = ids == ctx.gold[group, None]
        # Stage 2 uses local indices over the disjoint query groups above.
        split = len(train)
        train_ix, held_ix = np.arange(split), np.arange(split, len(group))
        result = export_fit(x, y, train_ix, held_ix, file) if file else model(x, y, train_ix, held_ix)
        destination[held] = order(ids[split:], result)[:, :destination.shape[1]]

    for mode, rows, result in (("pilot", ctx.pilot, order_pilot), ("all_dev", np.arange(len(slots)), order_cv)):
        for number, (train, held) in enumerate(fold_indices(rows, 5), 1):
            fitted = np.empty(target.shape, dtype=np.float64)
            for inner_train, inner_held in fold_indices(train, 5):
                require(not np.intersect1d(np.r_[inner_train, inner_held], held).size, "Outer fold in inner Stage 1 routing")
                fitted[inner_held] = model(features, target, inner_train, inner_held)
            tag = f"fold-{number}" if mode == "all_dev" and export_fit else None
            prediction = export_fit(features, target, train, held, f"{tag}-stage1.txt") if tag else model(features, target, train, held)
            finish(train, held, fitted[train], prediction, result, file=f"{tag}-at30.txt" if tag else None)
            if tag:
                finish(train, held, fitted[train], prediction, fallback_cv, width=20, file=f"{tag}-at20.txt")
            if mode == "pilot":
                standard_depth_fits.append((held, prediction))
            print(f"Completed {mode} fold {number}/5", flush=True)

    pilot_oof = np.empty(target.shape, dtype=np.float64)
    for held, margins in standard_depth_fits:
        pilot_oof[held] = margins
    finish(ctx.pilot, ctx.confirmation, pilot_oof[ctx.pilot],
           model(features, target, ctx.pilot, ctx.confirmation), order_pilot)
    splits = (("pilot_oof", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None)))
    stats = {name: count_hits(order_pilot[ix], ctx.gold[ix], (10,))["10"] for name, ix in splits}
    stats["all_dev_5fold_cv"] = count_hits(order_cv, ctx.gold, (10,))["10"]
    if export_fit:
        stats["fallback_all_dev_5fold_cv"] = count_hits(fallback_cv, ctx.gold, (10,))["10"]
    return stats, order_pilot, order_cv


def sparse_score(model_name, asset, ctx, rows, products, offline):
    import torch
    from huggingface_hub import snapshot_download
    from .neural import seed_all
    from .stage4_gpu import classifier, MINILM_BATCH
    from .deberta_benchmark import MODEL as DB_MODEL, REVISION as DB_REV
    from .deberta_recovery import logits
    from .wave3b import SCORE_BATCH
    from .wave3c_perreview_train import pretokenize
    from .wave3c_probe_train import MINILM, REVISION as MINI_REV

    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
            and torch.cuda.get_device_capability(0) == (7, 5), "Select a Colab NVIDIA T4 runtime")
    require(os.environ.get("PYTHONHASHSEED") == str(SEED), "Set PYTHONHASHSEED=42 in the launch cell")
    seed_all(SEED)
    mini = model_name == "minilm"
    repo, rev = (MINILM, MINI_REV) if mini else (DB_MODEL, DB_REV)
    path = Path(snapshot_download(repo, revision=rev, token=False, local_files_only=offline,
        allow_patterns=["config.json", "*token*", "vocab.txt", "spm.model", "sentencepiece.bpe.model"]))
    tokenizer, model = classifier(torch, path, asset)
    device, dtype = torch.device("cuda:0"), torch.float16
    model.to(device)
    packing_start = perf_counter()
    if mini:
        packed, _ = pretokenize(tokenizer, [ctx.dev[i] for i in rows], ctx.catalog, products[:, None], lambda: None)
        lengths, width = packed.lengths, MINILM_BATCH

        def predict(batch):
            return packed.forward(torch, model, device, dtype, batch, segments=True)
    else:
        prefix = PrefixTokens(tokenizer, ctx.dev, ctx.catalog, NEW_BUDGET)
        lengths = np.fromiter((len(prefix.review(int(i))) + len(prefix.listing(int(p)))
                               for i, p in zip(rows, products, strict=True)), dtype=np.int16, count=len(rows))
        width = SCORE_BATCH

        def predict(batch):
            texts = [prefix.pair(int(rows[j]), int(products[j])) for j in batch]
            return logits(model, tokenizer, device, dtype, texts)

    sorted_indices = np.argsort(lengths, kind="stable")
    result = np.empty(len(lengths), dtype=np.float32)
    packing = perf_counter() - packing_start
    torch.cuda.synchronize(device)
    started = perf_counter()
    last = -1
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype):
        for offset in range(0, len(result), width):
            batch = sorted_indices[offset:offset + width]
            result[batch] = predict(batch).cpu().numpy()
            done = offset + len(batch)
            fraction = 10 * done // len(result)
            if fraction != last:
                print(f"{model_name} scored {done:,}/{len(result):,} missing-pair inputs", flush=True)
                last = fraction
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    del model
    gc.collect()
    torch.cuda.empty_cache()
    require(np.isfinite(result).all(), f"Non-finite FP16 {model_name} scores")
    timing = {"model": repo, "revision": rev, "precision": "FP16", "batch_size": width, "model_inputs": len(result),
              "global_length_sort": True, "packing_seconds": packing, "scoring_seconds": elapsed,
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__)}
    return (result.reshape(-1, 5) if mini else result), timing


def aligned_cache(data, slots, missing, values, args, model_name, asset, fingerprints, reuse):
    path = args.out / f"{model_name}-dev-scores-at50.npz"
    sha = LOCKED_FILES[asset]
    identity = json.dumps(fingerprints, sort_keys=True)
    if reuse:
        with np.load(path, allow_pickle=False) as cached:
            db = cached["logits"]
            require(cached["ids"].tolist() == data.ids and np.array_equal(cached["candidates"], slots)
                    and str(cached["weights_sha256"]) == sha and str(cached["input_fingerprints"]) == identity
                    and np.array_equal(cached["fp16_rescored"], missing) and db.shape == values.shape
                    and np.isfinite(db).all() and np.array_equal(db[~missing], values[~missing]),
                    f"Existing {model_name} output differs. Use a fresh --out directory.")
        print(f"Reused completed {model_name} merged score cache", flush=True)
        return db, {"reused_merged_cache": True, "logit_file_sha256": file_hash(path), "path": str(path)}

    timing = {"model_inputs": 0, "scoring_seconds": 0.}
    if missing.any():
        rows, cols = np.nonzero(missing)
        result, timing = sparse_score(model_name, args.assets / asset, data.ctx, rows, slots[rows, cols], args.offline)
        values[rows, cols] = result
    require(np.isfinite(values).all(), f"Incomplete {model_name} dev score array")
    atomic_write(path, lambda f: np.savez_compressed(f, ids=data.ids, candidates=slots, logits=values,
                  fp16_rescored=missing, candidates_sha256=ranking_hash(slots), weights_sha256=sha,
                  input_fingerprints=identity))
    return values, {**timing, "logit_file_sha256": file_hash(path), "path": str(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Drive folder with train/dev archive and cascade input zip")
    parser.add_argument("--wave4b", type=Path, help="Completed Wave 4B B1/B3 ranking folder. Defaults to ROOT/run")
    parser.add_argument("--assets", type=Path, help="Local or Drive directory for the locked checkpoint files. Defaults to ROOT")
    parser.add_argument("--out", type=Path, help="Write merged dev logits and the report here. Defaults to ROOT/cascade_eval")
    parser.add_argument("--preflight", action="store_true", help="Verify inputs and print missing pair counts on CPU, then exit")
    parser.add_argument("--offline", action="store_true", help="Use cached public model config and tokenizer files")
    args = parser.parse_args(argv)
    args.assets = args.assets or args.root
    args.wave4b = args.wave4b or args.root / "run"
    args.out = args.out or args.root / "cascade_eval"
    require(args.out.resolve() != args.wave4b.resolve(), "Choose an output directory separate from the Wave 4B run")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    report = {"status": "running", "start_utc": now(), "holdout_records_decoded": 0, "stages": {},
              "selection": "Frozen B1/B3 shortlisted by pilot only. Fixed depth and ranker parameters. "
                           "Pilot-fitted confirmation; independent nested all-dev CV for evaluation only.",
              "gpu_inference": "Archived BF16 logits retained exactly. New cache misses scored in FP16."}
    started = perf_counter()
    try:
        with stage(report, "cpu_preflight"):
            data = ready_dev(args.root)
            slots, report["five_way_retrieval"], source = frozen_b3(args.wave4b, data)
            fingerprints = {**data.ctx.input_hashes, **source, MINI_INPUT: MINI_INPUT_SHA,
                            "candidates": ranking_hash(slots)}
            report["input_fingerprints"] = fingerprints
            caches, needed = {}, {}
            for tag, name in (("minilm", MINI), ("deberta", DEBERTA)):
                values, missing = pair_lookup(slots, *data.archive[tag])
                exists = (args.out / f"{tag}-dev-scores-at50.npz").is_file()
                caches[tag] = (missing, values, name, exists)
                report.setdefault("pair_counts", {})[tag] = {"cached": int((~missing).sum()), "missing": int(missing.sum()),
                    "missing_model_inputs": int(missing.sum()) * (5 if tag == "minilm" else 1)}
                if missing.any() and not exists:
                    needed[name] = LOCKED_FILES[name]
            print("CACHE_COUNTS", json.dumps(report["pair_counts"]), flush=True)
            if needed:
                checked_files(args.assets, needed)
        if args.preflight:
            print("CPU_PREFLIGHT PASS", flush=True)
            return 0
        args.out.mkdir(parents=True, exist_ok=True)
        cached_logits = {}
        for tag, (missing, values, name, exists) in caches.items():
            with stage(report, f"{tag}_merge"):
                cached_logits[tag], report.setdefault("score_caches", {})[tag] = aligned_cache(
                    data, slots, missing, values, args, tag, name, fingerprints, exists)
        with stage(report, "cpu_features"):
            static, columns, report["feature_timing"] = cpu_features(data, slots)
            report["retrieval_feature_columns"] = columns
            features = np.concatenate((static, neural_features(cached_logits["minilm"])), axis=-1)
        with stage(report, "cpu_nested_cv"):
            results, pilot_conf, cv = evaluate(data.ctx, features, slots, cached_logits["deberta"])
            report["recall_at10"] = results
            report["locked_reference_at10"] = REFERENCE
            report["delta_hits"] = {key: v["hits"] - REFERENCE[key] for key, v in results.items()}
            report["delta_percentage_points"] = {key: 100 * report["delta_hits"][key] / v["n"] for key, v in results.items()}
            atomic_write(args.out / "cascade-dev-top10.npz", lambda f: np.savez_compressed(
                f, ids=data.ids, pilot_confirmation=pilot_conf, all_dev_cv=cv))
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if not args.preflight:
            report.update(end_utc=now(), elapsed_seconds=perf_counter() - started)
            write_json(args.out / "report.json", report)
    print("CASCADE_RESULT", json.dumps({key: report[key] for key in (
        "recall_at10", "delta_hits", "delta_percentage_points", "pair_counts", "elapsed_seconds", "holdout_records_decoded")}), flush=True)
    print(f"Report {args.out / 'report.json'}", flush=True)
    return 0
