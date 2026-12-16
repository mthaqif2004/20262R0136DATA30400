"""Wave 3B on the frozen Wave 3A shortlist. Only train and development queries are used."""

import argparse
import gc
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import lightgbm_rank, order
from retrieval_upgrade import BM25_RUN, COLBERT, VARIANT, cached_rank

from .candidate_promotion import feature_columns
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .deberta_benchmark import (COMPACT_LENGTH, REVISION, TEST_QUERIES, join_pair, listing_ids,
                                review_ids, token_budget_config)
from .deberta_recovery import grouped_loss, load_checked, logits, microbatches
from .product_clues import clues, overlap, title_words
from .score_blend import fit_logistic, query_zscore
from .variant_reranking import BASE_PARAMS, BASE_ROUNDS, FOLDS, META_PARAMS, META_ROUNDS
from .wave3a import (CONTRIEVER_V3, DEPTH, REVIEW_FEATURES, BudgetReached, Native, baseline_native,
                     contriever_matrix, gpu_classes, inputs, load_colbert, load_contriever,
                     ranker_features, require, utc_now, weighted_rrf)


from .wave3b_cache import (PAIRS_FILE, TRAIN_RANK_NAMES, fold_indices, matching_ranks, mining_identity,
                           previous_report, ranks_on_disk, read_folds, restore_baseline, restore_groups,
                           save_mining, write_folds)
from .wave3b_checkpoint import CHECKPOINT_INTERVAL, Wave3BSprint, load_checkpoint, save_checkpoint


WAVE3A_ROOT = Path("runs/wave3a-v1")
BASELINE = Path("runs/variant-reranking-v1/725e871de720fb348fc8/deberta-variant-2ac9675cd5bfe7e54a2d")
NAMES = (BM25_RUN, CONTRIEVER_V3, COLBERT, VARIANT)
WEIGHTS = (1.5, 2, 1.5, 2)
SLOTS = 50
OLD_BUDGET = token_budget_config(COMPACT_LENGTH)
NEW_BUDGET = {"each_review": 32, "listing_fields": {"title": 64, "store": 16, "features": 95,
              "description": 39}, "special_tokens": 10}
NEGATIVES, VARIANTS = 7, 2
EFFECTIVE_GROUPS, UPDATES, WARMUP_STEPS = 4, 4000, 200
LR, GRAD_NORM = 1.5e-5, 1.0
SCORE_BATCH = 16
META_NAMES = ("logistic", "stacker_compact", "stacker_full")
COMPACT_FEATURES = ("fused_rank", "source_count", "source_top10_count", "measurement_matches",
                    "measurement_conflicts", "pack_conflict", "model_conflict", "max_review_sim")


def wave3a_report(directory):
    report = read_json(directory / "report.json")
    require(report["status"] == "complete", "Wave 3A folder must contain a completed report")
    a3 = report["arms"]["A3"]
    fusion = a3["fusion"]
    require(tuple(fusion["selected_sources"]) == NAMES and tuple(fusion["weights"]) == WEIGHTS
            and fusion["rrf_k"] == 60 and report["arms"]["A2"]["selected_updates"] == 4000
            and a3["lightgbm_selected_on_pilot"] == "native_plus_reviews",
            "Wave 3A report does not describe the frozen four-way reranker")
    return report


def wave3a_directory(requested, expected_hash=None):
    if requested is not None:
        require(expected_hash is None or file_hash(requested / "report.json") == expected_hash,
                "The requested Wave 3A run differs from the reuse receipt")
        return requested, wave3a_report(requested)
    for path in sorted(WAVE3A_ROOT.glob("*/report.json"), reverse=True):
        if expected_hash is not None and file_hash(path) != expected_hash:
            continue
        try:
            return path.parent, wave3a_report(path.parent)
        except (ValueError, KeyError):
            continue
    raise ValueError("No completed Wave 3A report with the expected recipe was found. Use --wave3a.")


def read_native(directory, filename, ids, ctx):
    with np.load(directory / filename, allow_pickle=False) as saved:
        ranks, scores = saved["ranking"], saved["native_scores"]
        check_ranking(ranks, len(ids), DEPTH, len(ctx.project.catalog))
        require(saved["ids"].tolist() == ids and str(saved["sha256"]) == ranking_hash(ranks)
                and scores.shape == ranks.shape and np.isfinite(scores).all(), f"Misaligned {filename}")
        return Native(ranks, scores), json.loads(str(saved["config"]))


def dev_inputs(ctx, sprint, directory, report, contriever_class):
    ids = [row["query_id"] for row in ctx.dev]
    with np.load(directory / "a3-fused-dev.npz", allow_pickle=False) as saved:
        ranked = saved["ranking"]
        check_ranking(ranked, len(ids), DEPTH, len(ctx.project.catalog))
        require(saved["ids"].tolist() == ids and str(saved["sha256"]) == ranking_hash(ranked)
                and str(saved["split"]) == ctx.project.split_id and tuple(saved["sources"]) == NAMES
                and tuple(saved["weights"]) == WEIGHTS and int(saved["rrf_k"]) == 60,
                "Four-way shortlist failed its alignment or fingerprint check")
    a1, c1 = read_native(directory, "a1-contriever-v3-dev.npz", ids, ctx)
    a2, c2 = read_native(directory, "a2-selected-colbert-dev.npz", ids, ctx)
    arms = report["arms"]
    require(c1["weights_sha256"] == arms["A1"]["full_checkpoint_sha256"] and c1["split_id"] == ctx.project.split_id
            and c1["encoding"]["product_tokens"] == 320 and c2["split"] == ctx.project.split_id
            and c2["weights_sha256"] == arms["A2"]["snapshot_sha256"]["4000"] and c2["updates"] == 4000,
            "Wave 3A native scores are for a different checkpoint")
    baseline = {}
    for name in (BM25_RUN, VARIANT):
        filename = f"a3-{name}-dev.npz"
        if (directory / filename).is_file():
            result, config = read_native(directory, filename, ids, ctx)
            require(config["split"] == ctx.project.split_id and np.array_equal(result.ranks, ctx.dev_sources[name]),
                    f"Wave 3A fallback native cache differs for {name}")
            baseline[name] = result
    if len(baseline) < 2:
        # Prefer the aligned native-score caches that Wave 3A itself reused.
        baseline = {**baseline_native(ctx, sprint, contriever_class, True), **baseline}
    native = {**baseline, CONTRIEVER_V3: a1, COLBERT: a2}
    require(np.array_equal(weighted_rrf(tuple(native[name].ranks for name in NAMES), WEIGHTS), ranked),
            "Four-way shortlist does not reproduce from its four source ranks")
    with np.load(directory / "a3-review-features.npz", allow_pickle=False) as saved:
        reviews = saved["features"]
        require(saved["ids"].tolist() == ids and np.array_equal(saved["ranking"], ranked)
                and str(saved["sha256"]) == ranking_hash(ranked) and tuple(saved["feature_columns"]) == REVIEW_FEATURES
                and str(saved["weights_sha256"]) == c1["weights_sha256"]
                and reviews.shape == (*ranked.shape, len(REVIEW_FEATURES)) and np.isfinite(reviews).all(),
                "Review similarities do not match the frozen shortlist")
    features = np.concatenate((ranker_features(ctx, ranked, native, NAMES, sprint), reviews[:, :SLOTS]), axis=2)
    native_columns = tuple(f"{name}_{suffix}" for name in NAMES for suffix in ("native", "native_z", "gap_to_top1"))
    control = ("fused_rank", *feature_columns(NAMES), *native_columns)
    columns = (*control, *REVIEW_FEATURES)
    require(control == tuple(arms["A3"]["lightgbm_control_columns"])
            and features.shape[2] == len(columns) and set(COMPACT_FEATURES) <= set(columns),
            "Wave 3A features differ from the recorded columns")
    return ranked[:, :SLOTS], features, columns


def fold_score(options, meta_x, z_scores, targets, fit, score, destination=None):
    result = {}
    for name in options:
        if name == "logistic":
            weights = fit_logistic(z_scores[fit], targets[fit])
            result[name] = weights[0] + z_scores[score] @ weights[1:]
            if destination is not None:
                write_json(destination / "logistic.json", {"coefficients": weights.tolist()})
        else:
            x = meta_x[name]
            path = destination / f"{name}.txt" if destination is not None else None
            (result[name],), _ = lightgbm_rank(x[fit], targets[fit], (x[score],), path,
                                               overrides=META_PARAMS, rounds=META_ROUNDS)
    return result


def metrics(candidates, scores, gold, pilot, confirmation):
    hits = (order(candidates, scores)[:, :10] == gold[:, None]).any(axis=1)
    result = {}
    for name, mask in (("pilot", pilot), ("confirmation", confirmation), ("pooled_dev", slice(None))):
        count = int(hits[mask].sum())
        n = len(hits[mask])
        result[name] = {"hits": count, "n": n, "recall": count / n}
    result["pooled_delta_hits_vs_71_10"] = result["pooled_dev"]["hits"] - 1422
    return result


def predict_base(x, fit, score, targets):
    (predictions,), _ = lightgbm_rank(x[fit], targets[fit], (x[score],), None,
                                      overrides=BASE_PARAMS, rounds=BASE_ROUNDS)
    return predictions


def base_scores(x, targets, pilot, confirmation, model_path, check):
    import lightgbm

    standard = np.empty(targets.shape, dtype=np.float64)
    nested = []
    for train, held in fold_indices(pilot, FOLDS):
        check()
        values = np.full(targets.shape, np.nan, dtype=np.float64)
        values[held] = standard[held] = predict_base(x, train, held, targets)
        # The held outer fold cannot influence any base margin used to fit its stacker.
        for inner in np.array_split(train, FOLDS):
            check()
            keep = np.setdiff1d(train, inner, assume_unique=True)
            values[inner] = predict_base(x, keep, inner, targets)
        nested.append((train, held, values))
    booster = lightgbm.Booster(model_file=str(model_path))
    require(booster.num_feature() == x.shape[-1], "Frozen LightGBM does not match the full Wave 3A feature set")
    standard[confirmation] = booster.predict(x[confirmation].reshape(-1, x.shape[-1]), num_threads=4).reshape(
        targets[confirmation].shape)
    require(np.isfinite(standard).all(), "Incomplete or non-finite LightGBM scores")
    return standard, nested


def meta_features(x, compact, base, neural):
    z = np.stack((query_zscore(base), query_zscore(neural)), axis=-1)
    raw = np.stack((base, neural, z[:, :, 0], z[:, :, 1]), axis=-1).astype(np.float32)
    return {"stacker_compact": np.concatenate((x[:, :, compact], raw), axis=2),
            "stacker_full": np.concatenate((x, raw), axis=2)}, z


def evaluate(ctx, sprint, directory, candidates, features, columns, base, folds, neural):
    targets = candidates == ctx.gold[:, None]
    compact = [columns.index(name) for name in COMPACT_FEATURES]
    scores = {name: np.empty(candidates.shape, dtype=np.float64) for name in META_NAMES}
    p, c = ctx.pilot, ctx.confirmation
    for train, held, fold_base in folds:
        sprint.check()
        x, z = meta_features(features, compact, fold_base, neural)
        for name, prediction in fold_score(META_NAMES, x, z, targets, train, held).items():
            scores[name][held] = prediction
    pilot_hits = {name: int((order(candidates[p], value[p])[:, :10] == ctx.gold[p, None]).any(1).sum())
                  for name, value in scores.items()}
    selected = max(META_NAMES, key=pilot_hits.__getitem__)
    selected_stacker = max(META_NAMES[1:], key=pilot_hits.__getitem__)
    x, z = meta_features(features, compact, base, neural)
    for name, prediction in fold_score(META_NAMES, x, z, targets, p, c, directory).items():
        scores[name][c] = prediction
    scores.update(lightgbm=base, deberta=neural)
    require(all(np.isfinite(value).all() for value in scores.values()), "Incomplete or non-finite dev scores")
    atomic_write(directory / "dev-scores.npz", lambda stream: np.savez_compressed(
        stream, ids=[row["query_id"] for row in ctx.dev], candidates=candidates, **scores))
    return {"pilot_queries_with_gold_in_pool": int(targets[p].any(1).sum()), "pilot_selected_blend": selected,
            "pilot_selected_stacker": selected_stacker, "compact_features": COMPACT_FEATURES,
            "meta_params": META_PARAMS, "meta_rounds": META_ROUNDS,
            "metrics": {name: metrics(candidates, value, ctx.gold, p, c) for name, value in scores.items()}}


class PrefixTokens:
    def __init__(self, tokenizer, rows, catalog, budget):
        self.tokenizer = tokenizer
        self.rows = rows
        self.catalog = catalog
        self.budget = budget
        require(5 * budget["each_review"] + sum(budget["listing_fields"].values()) + budget["special_tokens"]
                == COMPACT_LENGTH, "Invalid fixed token budget")
        self.review = lru_cache(maxsize=None)(self.review)
        self.listing = lru_cache(maxsize=None)(self.listing)

    def review(self, index):
        return review_ids(self.tokenizer, self.rows[index], limit=self.budget["each_review"])

    def listing(self, index):
        return listing_ids(self.tokenizer, self.catalog[index], field_limits=self.budget["listing_fields"])

    def pair(self, index, listing):
        return join_pair(self.review(index), self.listing(listing), max_length=COMPACT_LENGTH)


def packed_order(cache, candidates):
    width = candidates.shape[1]
    listing_lengths = {int(i): len(cache.listing(int(i))) for i in np.unique(candidates)}
    lengths = np.asarray([len(cache.review(i)) + listing_lengths[int(pid)]
                          for i, products in enumerate(candidates) for pid in products], dtype=np.int16)
    return np.argsort(lengths, kind="stable"), lengths


def score_sorted(state, rows, catalog, candidates, budget, check):
    import torch

    tokenizer, model, device, dtype = state
    model.eval()
    started = perf_counter()
    cache = PrefixTokens(tokenizer, rows, catalog, budget)
    slots, lengths = packed_order(cache, candidates)
    check()
    packing = perf_counter() - started
    width = candidates.shape[1]
    raw = np.empty(candidates.size, dtype=np.float32)
    padded = 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    scoring_start = perf_counter()
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype):
        for start in range(0, len(slots), SCORE_BATCH):
            check()
            batch = slots[start:start + SCORE_BATCH]
            texts = [cache.pair(int(i) // width, int(candidates.flat[i])) for i in batch]
            raw[batch] = logits(model, tokenizer, device, dtype, texts).cpu().numpy()
            padded += len(batch) * ((int(lengths[batch[-1]]) + 7) // 8 * 8)
            if start and start % 25008 == 0:
                print("DeBERTa scored", start, "/", len(slots), flush=True)
    torch.cuda.synchronize(device)
    scoring = perf_counter() - scoring_start
    projected = (packing + scoring) * TEST_QUERIES * SLOTS / len(slots)
    require(np.isfinite(raw).all(), "DeBERTa emitted non-finite logits")
    return raw.reshape(candidates.shape), {"pairs": len(slots), "precision": str(dtype), "batch_size": SCORE_BATCH,
            "global_sort": True, "packing_seconds": round(packing, 3), "scoring_seconds": round(scoring, 3),
            "cold_seconds": round(packing + scoring, 3), "mean_padded_tokens": padded / len(slots),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "projected_test_at50_seconds": round(projected, 3), "target_at50_seconds": 6600,
            "meets_projection_target": projected <= 6600}


def old_checkpoint(state, ctx, path):
    import torch

    training = read_json(path / "training.json")
    comparison = read_json(path / "comparison.json")
    weights = path / "weights.pt"
    settings = training["settings"]
    require(settings["revision"] == REVISION and settings["layout"] == "prefix" and settings["epochs"] == 2
            and settings["train_groups"] == 16000 and settings["token_budget"] == OLD_BUDGET
            and comparison["shortlist"]["split"] == ctx.project.split_id
            and comparison["weights_sha256"] == training["weights_sha256"] == file_hash(weights),
            "Baseline DeBERTa checkpoint failed its settings or SHA-256 check")
    model = state[1]
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return training["weights_sha256"]


def make_training_pool(ctx, sprint, directory, report, contriever_class, colbert_class, *, previous_hashes):
    from . import late_interaction, neural

    arms = report["arms"]
    dense_path = directory / "a1-contriever-v3-320"
    colbert_path = directory / "a2-colbert-schedule/updates-4000.pt"
    dense_record = read_json(dense_path / "model.json")
    dense_sha = dense_record["weights_sha256"]
    colbert_sha = arms["A2"]["snapshot_sha256"]["4000"]
    require(dense_sha == arms["A1"]["full_checkpoint_sha256"]
            and file_hash(dense_path / "weights.pt") == dense_sha and file_hash(colbert_path) == colbert_sha
            and dense_record["encoding"]["product_tokens"] == 320, "Training ranker checkpoints do not match Wave 3A")
    project, rows = ctx.project, ctx.train

    def dense_scores(depth):
        encoder, record = load_contriever(ctx, contriever_class, dense_path)
        products = contriever_matrix(ctx, encoder, record)
        return neural.rank_queries(rows, encoder, products, 48, depth)

    def colbert_scores(depth):
        ranker = load_colbert(colbert_class, colbert_path, colbert_sha)
        return ranker.rank_encoded(ranker.encode_catalog(project.catalog), rows, depth, query_batch=8, doc_block=128)

    device = neural.torch.device("cuda")
    runtime = {"torch": str(neural.torch.__version__), "transformers": neural.transformers.__version__,
               "numpy": np.__version__, "gpu": neural.torch.cuda.get_device_name(device)}
    ids = [row["query_id"] for row in rows]

    def rank(stage, name, short_name, settings, score):
        with sprint.stage(stage):
            result = matching_ranks(project, name, ids, previous_hashes.get(short_name))
            cached = True
            if result is None:
                def calculate(depth):
                    nonlocal cached
                    cached = False
                    return score(depth)

                result = cached_rank(project, name, rows, settings, calculate)
            sprint.report["stages"][stage]["cache_hit"] = cached
            neural.torch.cuda.empty_cache()
            return result

    neural.seed_all(SEED)
    dense = rank("training_ranks.contriever_v3", TRAIN_RANK_NAMES[0], CONTRIEVER_V3,
                 {**dense_record["encoding"], **runtime, "weights": dense_sha, "batch_size": 48}, dense_scores)
    fixed = {"model": late_interaction.MODEL, "revision": late_interaction.REVISION, "weights": colbert_sha,
             "precision": "fp16", "catalog_batch": 64, "query_batch": 8, "doc_block": 128,
             "doc_tokens": 180, "review_tokens": 32, "runtime": runtime}
    colbert = rank("training_ranks.colbert_4k", TRAIN_RANK_NAMES[1], COLBERT, fixed, colbert_scores)
    source = (ctx.train_sources[BM25_RUN], dense, colbert, ctx.train_sources[VARIANT])
    pool = weighted_rrf(source, WEIGHTS)
    return pool, {name: ranking_hash(value) for name, value in zip(NAMES, source, strict=True)}


def choose_negatives(ranks, gold, is_variant):
    variants, mistakes = [], []
    seen = {gold}
    for pid in ranks:
        pid = int(pid)
        if pid in seen:
            continue
        seen.add(pid)
        if is_variant(pid):
            if len(variants) < VARIANTS:
                variants.append(pid)
        else:
            mistakes.append(pid)
        if len(variants) == VARIANTS and len(mistakes) >= NEGATIVES - VARIANTS:
            break
    negatives = variants + mistakes[:NEGATIVES - len(variants)]
    require(len(negatives) == NEGATIVES, "Too few non-variant retrieval mistakes in a training shortlist")
    return negatives, len(variants)


def mine_pairs(project, rows, pool, check):
    @lru_cache(maxsize=None)
    def terms(pid):
        item = project.catalog[pid]
        return title_words(item["title"]), clues(f'{item["title"]} {item["features"]}')

    groups, counts = [], Counter()
    for index in random.Random(SEED).sample(range(len(rows)), len(rows)):
        check()
        gold = project.items[rows[index]["item_id"]]
        title, identifiers = terms(gold)

        def variant(pid):
            wrong_title, wrong_ids = terms(pid)
            shared = len(title & wrong_title)
            return shared >= 2 and 2 * shared >= min(len(title), len(wrong_title)) and overlap(identifiers, wrong_ids)[1]

        negatives, count = choose_negatives(pool[index], gold, variant)
        counts[count] += 1
        groups.append((index, [gold, *negatives]))
    return groups, dict(counts)


def try_accumulate(torch, optimizer, attempt, group_count, retry, check):
    """Retry the same optimizer window with fewer groups before updating parameters."""
    while True:
        try:
            return attempt(group_count), group_count
        except torch.cuda.OutOfMemoryError:
            if group_count == 1:
                raise
        # The exception and its tensors are no longer retained here.
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        retry()
        check()
        group_count //= 2


def training_step(state, model, cache, window, group_count):
    import torch

    tokenizer, _, device, dtype = state
    stats = torch.zeros(2, device=device, dtype=torch.float64)
    for batch, fraction in microbatches(window, group_count):
        texts = [cache.pair(index, pid) for index, products in batch for pid in products]
        values = logits(model, tokenizer, device, dtype, texts)
        loss, grouped = grouped_loss(values, len(batch), NEGATIVES + 1)
        (loss * fraction).backward()
        ranked = grouped.detach()
        stats[0] += loss.detach() * len(batch)
        stats[1] += (ranked[:, 0] > ranked[:, 1:].amax(1)).sum()
    return stats


def pretokenize(cache, groups, check):
    for count, (index, _) in enumerate(groups):
        if count % 256 == 0:
            check()
        cache.review(index)
    products = sorted({pid for _, ids in groups for pid in ids})
    for count, pid in enumerate(products):
        if count % 256 == 0:
            check()
        cache.listing(pid)
    return {"queries": len(groups), "products": len(products), "padding": "dynamic multiple of 8"}


def set_gradient_checkpointing(model, enabled):
    if bool(model.is_gradient_checkpointing) == enabled:
        return
    if enabled:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    require(bool(model.is_gradient_checkpointing) == enabled, "Could not set DeBERTa gradient checkpointing")


def probe_training(torch, state, optimizer, check):
    tokenizer, model, device, dtype = state
    initially_enabled = bool(model.is_gradient_checkpointing)
    device_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
    limit = min(19, device_gib - 2)
    filler = tokenizer.unk_token_id
    require(filler is not None, "Expected an ordinary token ID for the memory probe")
    text = [tokenizer.cls_token_id] + [filler] * (COMPACT_LENGTH - 2) + [tokenizer.sep_token_id]
    candidates = []
    for enabled in (False, True):
        if enabled and not model.supports_gradient_checkpointing:
            break
        set_gradient_checkpointing(model, enabled)
        safe = []
        for groups_per_batch in (4, 2, 1):
            check()
            row = {"gradient_checkpointing": enabled, "groups_per_batch": groups_per_batch,
                   "accumulation_steps": EFFECTIVE_GROUPS // groups_per_batch}
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                elapsed = []
                for _ in range(3):  # One warmup, then two measured optimizer updates.
                    check()
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    started = perf_counter()
                    for _ in range(EFFECTIVE_GROUPS // groups_per_batch):
                        values = logits(model, tokenizer, device, dtype, [text] * (groups_per_batch * (NEGATIVES + 1)))
                        loss, _ = grouped_loss(values, groups_per_batch, NEGATIVES + 1)
                        (loss * (groups_per_batch / EFFECTIVE_GROUPS)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM, error_if_nonfinite=True)
                    optimizer.step()  # LR is zero during the probe.
                    torch.cuda.synchronize(device)
                    elapsed.append(perf_counter() - started)
                reserved = torch.cuda.max_memory_reserved(device) / 2**30
                row.update(status="fit" if reserved <= limit else "above_memory_limit",
                           peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                           peak_reserved_gib=reserved, device_total_gib=device_gib,
                           margin_to_device_total_gib=device_gib - reserved,
                           seconds_per_update=float(np.median(elapsed[1:])))
                if reserved <= limit:
                    safe.append(row)
            except torch.cuda.OutOfMemoryError:
                row["status"] = "oom"
            candidates.append(row)
            print("Wave 3B probe", json.dumps(row), flush=True)
        if safe:
            chosen = min(safe, key=lambda row: row["seconds_per_update"])
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            torch.cuda.empty_cache()
            return {**chosen, "initial_gradient_checkpointing": initially_enabled, "sequence_tokens": COMPACT_LENGTH,
                    "reserved_limit_gib": limit, "candidates": candidates,
                    "projected_training_minutes": chosen["seconds_per_update"] * UPDATES / 60}
        gc.collect()
    raise ValueError(f"No Wave 3B training configuration fits the {limit:.2f} GiB reserved-memory target")


def train_deberta(ctx, sprint, directory, groups, mining, resume_checkpoint=None):
    import torch
    from transformers import __version__ as transformers_version, get_linear_schedule_with_warmup
    from .neural import seed_all

    require(len(groups) == UPDATES * EFFECTIVE_GROUPS, "Wave 3B requires 16,000 groups and exactly 4,000 updates")
    device = torch.device("cuda")
    seed_all(SEED)
    state, loading = load_checked(device, directory)
    tokenizer, model, device, dtype = state
    require(dtype == torch.bfloat16, "Wave 3B training requires BF16")
    model.train()
    recipe = {"updates": UPDATES, "warmup": WARMUP_STEPS, "lr": LR, "grad_norm": GRAD_NORM, "seed": SEED,
              "weight_decay": 0.01, "effective_groups": EFFECTIVE_GROUPS, "max_length": COMPACT_LENGTH,
              "token_budget": NEW_BUDGET, "precision": str(dtype), "revision": REVISION,
              "starting_weights_sha256": loading["weights_sha256"], "pairs_sha256": mining["pairs_sha256"],
              "wave3a_report_sha256": sprint.report["wave3a_report_sha256"], "split": ctx.project.split_id,
              "torch": str(torch.__version__), "transformers": transformers_version,
              "gpu": torch.cuda.get_device_name(device)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0, weight_decay=0.01, foreach=False)
    if resume_checkpoint is None:
        with sprint.stage("training.vram_probe_384"):
            memory = probe_training(torch, state, optimizer, sprint.check)
            sprint.report["training_probe"] = memory
        seed_all(SEED)
    optimizer.param_groups[0]["lr"] = LR
    schedule = get_linear_schedule_with_warmup(optimizer, WARMUP_STEPS, UPDATES)
    if resume_checkpoint is not None:
        progress = load_checkpoint(torch, resume_checkpoint, model, optimizer, schedule, recipe, device)
        memory = progress["probe"]
        sprint.report.update(training_probe=memory, resumed_from={"path": str(resume_checkpoint), "step": progress["step"]})
        set_gradient_checkpointing(model, progress["gradient_checkpointing"])
    else:
        progress = {"step": 0, "groups_per_batch": memory["groups_per_batch"],
                    "gradient_checkpointing": memory["gradient_checkpointing"], "probe": memory,
                    "history": [], "fallbacks": [], "window_stats": [0., 0.], "window_groups": 0,
                    "update_seconds": 0.}
    micro = progress["groups_per_batch"]
    stats_window = torch.tensor(progress["window_stats"], device=device, dtype=torch.float64)
    checkpoint = directory / "checkpoint.pt"
    last_saved = None
    update_interval_started = None

    def settle_update_timing():
        nonlocal update_interval_started
        if update_interval_started is not None:
            torch.cuda.synchronize(device)
            progress["update_seconds"] += perf_counter() - update_interval_started
            update_interval_started = None

    def save(reason):
        nonlocal last_saved
        settle_update_timing()
        if last_saved != progress["step"]:
            progress["window_stats"] = stats_window.tolist()
            save_checkpoint(torch, checkpoint, model, optimizer, schedule, recipe, progress, device)
            last_saved = progress["step"]
        sprint.report["checkpoint"] = {"path": str(checkpoint), "step": last_saved, "reason": reason}
        sprint.save()
        print("Wave 3B checkpoint", json.dumps(sprint.report["checkpoint"]), flush=True)

    try:
        cache = PrefixTokens(tokenizer, ctx.train, ctx.project.catalog, NEW_BUDGET)
        if progress["step"] < UPDATES:
            with sprint.stage("training.pretokenize"):
                sprint.report["training_tokens"] = pretokenize(cache, groups, sprint.check)
        torch.cuda.reset_peak_memory_stats(device)
        for step in range(progress["step"] + 1, UPDATES + 1):
            sprint.check()
            if update_interval_started is None:
                update_interval_started = perf_counter()
            first = (step - 1) * EFFECTIVE_GROUPS
            window = groups[first:first + EFFECTIVE_GROUPS]
            optimizer.zero_grad(set_to_none=True)
            if micro > 1:
                cpu_state, device_state = torch.get_rng_state(), torch.cuda.get_rng_state(device)

            def restore_update_rng():
                torch.set_rng_state(cpu_state)
                torch.cuda.set_rng_state(device_state, device)

            stats, actual_micro = try_accumulate(
                torch, optimizer, lambda size: training_step(state, model, cache, window, size),
                micro, restore_update_rng, sprint.check)
            if micro != actual_micro:
                micro = actual_micro
                progress["fallbacks"].append(step)
                print("Training OOM fallback at update", step, "using", micro, "x", EFFECTIVE_GROUPS // micro,
                      flush=True)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_NORM, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            stats_window += stats
            progress.update(step=step, groups_per_batch=micro,
                            window_groups=progress["window_groups"] + EFFECTIVE_GROUPS)
            if step == 1 or step % 50 == 0 or step == UPDATES:
                settle_update_timing()
                loss, wins = stats_window.tolist()
                elapsed = progress["update_seconds"]
                n = progress["window_groups"]
                item = {"step": step, "mean_loss": loss / n, "positive_top1": wins / n,
                        "gradient_norm_before_clip": float(norm), "next_lr": schedule.get_last_lr()[0],
                        "mean_seconds_per_update": elapsed / step,
                        "projected_training_minutes": elapsed / step * UPDATES / 60}
                print("Wave 3B listwise", json.dumps(item), flush=True)
                progress["history"].append(item)
                stats_window.zero_()
                progress["window_groups"] = 0
            if step % CHECKPOINT_INTERVAL == 0:
                save("scheduled")
        sprint.check()
    except BudgetReached:
        optimizer.zero_grad(set_to_none=True)
        save("stopped")
        raise
    torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device) / 2**30
    reserved = torch.cuda.max_memory_reserved(device) / 2**30
    del optimizer, schedule, cache
    model.eval()
    weights = directory / "weights.pt"
    atomic_write(weights, lambda stream: torch.save(model.state_dict(), stream))
    record = {"starting_revision": REVISION, "starting_weights_sha256": loading["weights_sha256"],
              "weights_sha256": file_hash(weights), "epochs": 1, "updates": UPDATES, "seed": SEED,
              "max_length": COMPACT_LENGTH, "layout": "prefix", "token_budget": NEW_BUDGET,
              "precision": str(dtype), "peak_lr": LR, "warmup_steps": WARMUP_STEPS,
              "schedule": "linear", "max_grad_norm": GRAD_NORM, "adamw_weight_decay": 0.01,
              "effective_groups_per_update": EFFECTIVE_GROUPS, "initial_groups_per_batch": memory["groups_per_batch"],
              "final_groups_per_batch": micro, "final_accumulation_steps": EFFECTIVE_GROUPS // micro,
              "gradient_checkpointing": progress["gradient_checkpointing"],
              "oom_fallback_updates": progress["fallbacks"], "vram_probe": memory, "peak_allocated_gib": allocated,
              "peak_reserved_gib": reserved, "mining": mining, "history": progress["history"],
              "mean_seconds_per_update": progress["update_seconds"] / UPDATES}
    write_json(directory / "training.json", record)
    return state, record


def dry_run(reuse_from, resume_checkpoint, budget_minutes):
    from types import SimpleNamespace
    project = SimpleNamespace(out=Path("runs"))
    paths = {name: [str(path) for path in ranks_on_disk(project, name)] for name in TRAIN_RANK_NAMES}
    reused = None
    if reuse_from is not None:
        reused = {"directory": str(reuse_from), "directory_present": reuse_from.is_dir(),
                  "report_present": (reuse_from / "report.json").is_file(),
                  "baseline_scores_present": (reuse_from / "baseline/dev-scores.npz").is_file(),
                  "mining_receipt_present": (reuse_from / "mining.json").is_file(),
                  "mined_pairs_present": (reuse_from / PAIRS_FILE).is_file(),
                  "training_checkpoint_present": (reuse_from / "wave3b/checkpoint.pt").is_file()}
    print(json.dumps({"cpu_dry_run": True, "budget_minutes": budget_minutes, "updates": UPDATES,
                      "effective_groups": EFFECTIVE_GROUPS,
                      "pairs_per_update": EFFECTIVE_GROUPS * (NEGATIVES + 1), "max_length": COMPACT_LENGTH,
                      "token_budget": NEW_BUDGET, "checkpoint_interval": CHECKPOINT_INTERVAL,
                      "rank_cache_candidates": paths, "reuse": reused,
                      "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None}, indent=2))
    return 0


def run_wave3b(args, sprint):
    import torch

    with sprint.stage("preflight"):
        require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),
                "Expected a SageMaker NVIDIA L4 with BF16")
        import lightgbm
        import scipy
        from .neural import seed_all

        expected_wave3a = (read_json(args.reuse_from / "report.json")["wave3a_report_sha256"]
                           if args.reuse_from else None)
        directory, a3 = wave3a_directory(args.wave3a, expected_wave3a)
        ctx = inputs()
        contriever_class, colbert_class = gpu_classes(sprint)
        seed_all(SEED)
        sprint.report.update(wave3a_path=str(directory), baseline_path=str(BASELINE),
                             wave3a_report_sha256=file_hash(directory / "report.json"),
                             runtime={"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                                      "lightgbm": lightgbm.__version__, "scipy": scipy.__version__})
    with sprint.stage("baseline.restore_wave3a_features"):
        candidates, x, columns = dev_inputs(ctx, sprint, directory, a3, contriever_class)
        sprint.report["shortlist_sha256"] = ranking_hash(candidates)
    prior = previous_report(args.reuse_from, sprint.report) if args.reuse_from else None
    baseline_folder = args.out / "baseline"
    frozen_model = directory / "a3-native_plus_reviews.txt"
    targets = candidates == ctx.gold[:, None]
    folds_file = baseline_folder / "nested-base.npz"
    sprint.report["lightgbm_checkpoint_sha256"] = file_hash(frozen_model)
    if prior is not None and "metrics" in prior.get("baseline", {}):
        with sprint.stage("baseline.reuse"):
            weights = read_json(BASELINE / "training.json")["weights_sha256"]
            baseline, saved_base = restore_baseline(
                args.reuse_from, baseline_folder, prior, ctx, candidates, frozen_model, weights,
                lambda values: metrics(candidates, values, ctx.gold, ctx.pilot, ctx.confirmation))
            sprint.report["baseline"] = baseline
            sprint.report["baseline_reused_from"] = str(args.reuse_from)
        with sprint.stage("baseline.restore_lightgbm_folds"):
            old_folds = args.reuse_from / "baseline" / folds_file.name
            if old_folds.is_file():
                base, folds = read_folds(old_folds, saved_base, ctx.pilot, FOLDS)
            else:
                # Older runs saved the scores, but not the inner-fold margins
                # needed to fit the new neural model's blends without leakage.
                base, folds = base_scores(x, targets, ctx.pilot, ctx.confirmation, frozen_model, sprint.check)
                require(np.array_equal(base, saved_base), "Recreated LightGBM scores differ from the reused baseline")
            write_folds(folds_file, base, folds, ctx.pilot)
    else:
        with sprint.stage("baseline.deberta_score"):
            state, _ = load_checked(torch.device("cuda"), baseline_folder)
            weights = old_checkpoint(state, ctx, BASELINE)
            raw, timing = score_sorted(state, ctx.dev, ctx.project.catalog, candidates, OLD_BUDGET, sprint.check)
            sprint.report["baseline"] = {"weights_sha256": weights, "scoring": timing}
            del state
            torch.cuda.empty_cache()
        with sprint.stage("baseline.nested_cpu_blends"):
            base, folds = base_scores(x, targets, ctx.pilot, ctx.confirmation, frozen_model, sprint.check)
            reference = metrics(candidates, base, ctx.gold, ctx.pilot, ctx.confirmation)
            expected = a3["arms"]["A3"]["lightgbm"]["native_plus_reviews"]
            require(reference["pilot"]["hits"] == expected["pilot"]["10"]["hits"],
                    "Pilot LightGBM OOF differs from Wave 3A. Verify the frozen features and runtime before training.")
            write_folds(folds_file, base, folds, ctx.pilot)
            sprint.report["baseline"].update(evaluate(ctx, sprint, baseline_folder, candidates, x, columns, base, folds, raw))
            del raw
    recorded = prior.get("mining") if prior is not None else None
    identity = mining_identity(ctx, WEIGHTS, NEGATIVES, VARIANTS)
    groups = None
    if recorded is not None:
        require(read_json(args.reuse_from / "mining.json") == recorded, "Saved mining metadata differs from its report")
        require(all(recorded.get(k, v) == v for k, v in identity.items()), "Reused mining recipe differs")
        with sprint.stage("training.restore_mined_groups"):
            groups = restore_groups(args.reuse_from, recorded, ctx, identity)
            if groups is not None:
                sprint.report["mining_reused_from"] = str(args.reuse_from)
                mining = recorded
    if groups is None:
        with sprint.stage("training_ranks"):
            historical = recorded["training_source_sha256"] if recorded is not None else {}
            pool, hashes = make_training_pool(ctx, sprint, directory, a3, contriever_class, colbert_class,
                                              previous_hashes=historical)
        with sprint.stage("training.mine_balanced_negatives"):
            groups, counts = mine_pairs(ctx.project, ctx.train, pool, sprint.check)
            mining = {**identity, "training_source_sha256": hashes, "training_pool_sha256": ranking_hash(pool),
                      "pairs_sha256": digest(groups), "groups_by_variant_count": counts}
            if recorded is not None:
                require(all(mining[k] == recorded[k] for k in
                            ("training_source_sha256", "training_pool_sha256", "pairs_sha256")),
                        "Recreated training ranks or groups differ from the reused mining receipt")
            del pool
    save_mining(args.out, groups, mining)
    sprint.report["mining"] = mining
    training_folder = args.out / "wave3b"
    with sprint.stage("training.deberta_4000_updates"):
        state, training = train_deberta(ctx, sprint, training_folder, groups, mining, args.resume_checkpoint)
        sprint.report["training"] = {key: value for key, value in training.items() if key != "history"}
    with sprint.stage("wave3b.deberta_score"):
        raw, timing = score_sorted(state, ctx.dev, ctx.project.catalog, candidates, NEW_BUDGET, sprint.check)
        sprint.report["wave3b"] = {"scoring": timing}
        del state
        torch.cuda.empty_cache()
    with sprint.stage("wave3b.nested_cpu_blends"):
        sprint.report["wave3b"].update(evaluate(ctx, sprint, training_folder, candidates, x, columns, base, folds, raw))


def main(started=None, started_at=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave3a", type=Path, help="Wave 3A folder with the completed four-way run")
    parser.add_argument("--out", type=Path, help="New directory for the Wave 3B report and checkpoint")
    parser.add_argument("--budget-minutes", "--minutes", type=float, default=300,
                        help="Wave 3B budget in minutes (default: 300)")
    parser.add_argument("--reuse-from", type=Path, help="Prior Wave 3B run with baseline results and mining artifacts")
    parser.add_argument("--resume-checkpoint", type=Path, help="Saved Wave 3B checkpoint.pt at an optimizer boundary")
    parser.add_argument("--dry-run", action="store_true", help="List training settings and candidate caches, CPU-only")
    args = parser.parse_args()
    if not np.isfinite(args.budget_minutes) or args.budget_minutes < 1:
        parser.error("Use a budget of at least one minute")
    if args.resume_checkpoint is not None:
        if not args.resume_checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {args.resume_checkpoint}")
        run = args.resume_checkpoint.parent.parent
        if args.reuse_from is None and (run / "report.json").is_file():
            args.reuse_from = run
    if args.dry_run:
        return dry_run(args.reuse_from, args.resume_checkpoint, args.budget_minutes)
    if args.out is None:
        parser.error("--out is required without --dry-run")
    if args.reuse_from is not None and not (args.reuse_from / "report.json").is_file():
        parser.error(f"No report.json in reuse directory: {args.reuse_from}")
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = Wave3BSprint(args.out, args.budget_minutes, started if started is not None else perf_counter(),
                          started_at or utc_now())
    sprint.save()
    print("L4_START", sprint.report["start_utc"], flush=True)
    with sprint.stop_signals():
        try:
            run_wave3b(args, sprint)
            sprint.report["status"] = "complete"
            return 0
        except (BudgetReached, KeyboardInterrupt) as error:
            sprint.report.update(status="stopped", reason=str(error) or "Interrupted")
            print("STOPPED", sprint.report["reason"], flush=True)
            return 2
        except Exception as error:
            sprint.report.update(status="failed", reason=f"{type(error).__name__}: {error}")
            raise
        finally:
            sprint.finish()


if __name__ == "__main__":
    raise SystemExit(main())
