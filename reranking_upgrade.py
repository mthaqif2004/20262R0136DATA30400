"""Pilot a depth-50 ranker, a LightGBM funnel, and paired DeBERTa layouts."""

import argparse
import hashlib
import json
import math
import os
import random
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from make_kaggle_submission import export_test_csv
from retrieval.data import SEED, Project, atomic_write, digest, file_hash, read_json, save_run, write_json
from retrieval.deberta_benchmark import (COMPACT_LENGTH, MAX_LENGTH, MODEL, REVISION, TEST_QUERIES,
                                         TOKEN_BUDGETS, join_pair, listing_ids, pair_ids, pin_model,
                                         review_ids, token_budget_config)
from retrieval.deberta_recovery import (blended_orders, grouped_pairs, load_checked, logits,
                                       separation, train_listwise)
from retrieval.product_clues import clues, overlap, title_words
from retrieval.score_blend import CALIBRATION_FOLDS, LOGISTIC_L2, Z_WEIGHTS, logistic_pilot_scores, query_zscore
from retrieval_upgrade import (FIXED_COLBERT_BLEND, MIXED, coverage, gpu_encoder, pilot_indices, pool,
                               sources_for)


LAYOUTS = ("prefix", "smart")
FIELDS = ("title", "features")
STUDY = "reranking-upgrade-v1"


def training_rows(project, train_count):
    train_all = project.rows("train")
    indices = sorted(random.Random(SEED).sample(range(len(train_all)), train_count))
    return [train_all[i] for i in indices]


def get_pools(project, train_count, selection):
    train = training_rows(project, train_count)
    dev = project.rows("dev")
    weights = (0, 0, 0)
    if selection:
        record = read_json(selection)
        if record["inputs"] != project.hashes or record["split"] != project.split_id:
            raise ValueError("Retrieval selection came from a different release or split")
        weights = tuple(record["selected_weights"])
    dev_sources = sources_for(project, dev, dev=True, weights=weights)
    dev_pool = pool(dev_sources, weights)[:, :100]
    if selection and ranking_hash(pool(dev_sources, weights)) != record["selected_dev_sha256"]:
        raise ValueError("Development shortlist does not match the frozen retrieval selection")
    train_sources = sources_for(project, train, dev=False, weights=weights)
    train_pool = pool(train_sources, weights)[:, :100]
    key = {"inputs": project.hashes, "split": project.split_id, "seed": SEED, "retrieval_weights": weights,
           "train_ids": digest([r["query_id"] for r in train]), "train_pool": ranking_hash(train_pool),
           "dev_pool": ranking_hash(dev_pool),
           "train_sources": {k: ranking_hash(v) for k, v in train_sources.items()},
           "dev_sources": {k: ranking_hash(v) for k, v in dev_sources.items()}}
    folder = project.out / STUDY / digest(key)[:20]
    write_json(folder / "candidates.json", key)
    return folder, (train, train_pool, train_sources), (dev, dev_pool, dev_sources)


def features(rows, candidates, sources, encoder, products, listing):
    from retrieval import neural

    output = []
    source_names = list(sources)
    for start in range(0, len(rows), 8):
        group = rows[start:start + 8]
        with neural.torch.inference_mode():
            vectors = encoder.review_vectors(group).cpu().numpy()
        for offset, (row, review_vectors) in enumerate(zip(group, vectors, strict=True)):
            index = start + offset
            ids = candidates[index]
            similarity = products[ids] @ review_vectors.T
            ranks = [{int(pid): 1 / (60 + rank) for rank, pid in enumerate(sources[name][index], 1)}
                     for name in source_names]
            reviews = [(clues(r["text"]), title_words(r["text"])) for r in row["reviews"]]
            for position, (pid, sim) in enumerate(zip(ids, similarity, strict=True), 1):
                item_clues, title = listing[pid]
                exact = [overlap(r_clues, item_clues) for r_clues, _ in reviews]
                model_matches = sum(len(r_clues.get("model", set()) & item_clues.get("model", set()))
                                    for r_clues, _ in reviews)
                title_overlap = [len(words & title) for _, words in reviews]
                output.append([1 / (60 + position), *[r.get(pid, 0.0) for r in ranks],
                               sim.max(), sim.mean(), sim.min(),
                               sum(a for a, _ in exact), sum(b for _, b in exact), model_matches,
                               max(title_overlap), sum(title_overlap)])
    return np.asarray(output, dtype=np.float32).reshape(len(rows), candidates.shape[1], -1)


def order(candidates, scores):
    if candidates.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate")
    return np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable"), axis=1)


def lightgbm_rank(train_x, train_y, arrays, destination, *, overrides=None, rounds=100):
    import lightgbm as lgb

    start = perf_counter()
    groups = train_y.any(axis=1)
    if not groups.any():
        raise ValueError("No correct candidate in the training shortlists")
    width = train_y.shape[1]
    dataset = lgb.Dataset(train_x[groups].reshape(-1, train_x.shape[-1]),
                          label=train_y[groups].astype(np.int8).ravel(), group=[width] * int(groups.sum()))
    params = {"objective": "lambdarank", "lambdarank_truncation_level": min(width, 53),
              "seed": SEED, "deterministic": True, "force_col_wise": True, "num_threads": 4,
              "verbosity": -1, "learning_rate": 0.05, **(overrides or {})}
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    if destination is not None:
        atomic_write(destination, lambda f: f.write(booster.model_to_string().encode("utf-8")))
    scores = [booster.predict(x.reshape(-1, x.shape[-1]), num_threads=params["num_threads"]).reshape(x.shape[:2]) for x in arrays]
    return scores, {"seconds": round(perf_counter() - start, 2), "training_groups": int(groups.sum())}


def ranker_inputs(project):
    from retrieval import neural

    encoder = gpu_encoder()
    manifest = neural.load_checkpoint(project, project.out / MIXED, "train", encoder)
    encoder.model.eval()
    cfg = {**neural.ENCODING, **neural.runtime(encoder), "batch_size": 48,
           "weights": manifest["weights_sha256"], "training_config_id": manifest["config_id"]}
    products = neural.catalog_embeddings(project, encoder, cfg)
    listing = [(clues(" ".join(item[field] for field in FIELDS)), title_words(item["title"]))
               for item in project.catalog]
    return encoder, products, listing, manifest["weights_sha256"]


def feature_pilot(project, folder, train, dev):
    start = perf_counter()
    encoder, products, listing, encoder_weights = ranker_inputs(project)
    train_rows, train_pool, train_sources = train
    dev_rows, dev_pool, dev_sources = dev
    if list(train_sources) != list(dev_sources):
        raise ValueError("Train and development sources have different feature ordering")
    train_x = features(*train, encoder, products, listing)
    dev_x = features(*dev, encoder, products, listing)
    train_gold = np.asarray([project.items[r["item_id"]] for r in train_rows])
    dev_gold = np.asarray([project.items[r["item_id"]] for r in dev_rows])
    pilot, confirmation = pilot_indices(project, dev_rows)
    stats = {"feature_seconds": round(perf_counter() - start, 2), "encoder_weights": encoder_weights,
             "source_order": list(dev_sources), "pilot_queries": len(pilot), "confirmation_queries": len(confirmation)}
    for label, width in (("direct50", 50), ("funnel100", 100)):
        checkpoint = folder / f"lightgbm-{label}.txt"
        scores, runtime = lightgbm_rank(train_x[:, :width], train_pool[:, :width] == train_gold[:, None],
                                      (train_x[:, :width], dev_x[:, :width]), checkpoint)
        ranked_train = order(train_pool[:, :width], scores[0])
        ranked_dev = order(dev_pool[:, :width], scores[1])
        if width == 100:
            atomic_write(folder / "funnel.npz", lambda f: np.savez_compressed(
                f, train=ranked_train, dev=ranked_dev, train_sha=ranking_hash(ranked_train),
                dev_sha=ranking_hash(ranked_dev), model_sha=file_hash(checkpoint)))
        stats[label] = {**runtime, "sha256": file_hash(checkpoint), "results": {}}
        for name, indices in (("pilot", pilot), ("confirmation", confirmation)):
            raw = dev_pool[indices]
            target = dev_gold[indices]
            raw100 = int((raw == target[:, None]).any(axis=1).sum())
            table = {}
            for k in ((50,) if width == 50 else (40, 50)):
                report = coverage(ranked_dev[indices, :k], target, raw[:, :50], depths=(10,))
                # The final comparison counts queries that can reach the neural reranker.
                shortlist = (ranked_dev[indices, :k] == target[:, None]).any(axis=1)
                raw50 = (raw[:, :50] == target[:, None]).any(axis=1)
                table[str(k)] = {"recall_at_10": report["10"], "shortlist_hits": int(shortlist.sum()),
                                 "shortlist_recall": float(shortlist.mean()), "raw_top100_hits": raw100,
                                 "retained_from_top100": float(shortlist.sum() / raw100) if raw100 else None,
                                 "gained_vs_raw50": int((shortlist & ~raw50).sum()),
                                 "lost_vs_raw50": int((raw50 & ~shortlist).sum())}
            stats[label]["results"][name] = table
    write_json(folder / "lightgbm.json", stats)
    print("LightGBM pilot:", json.dumps({"folder": str(folder), **stats}), flush=True)


def load_layout(device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    options = {"revision": REVISION, "token": False, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, use_safetensors=True, **options)
    return tokenizer, model.to(device), torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train_pairs(project, rows, candidates, groups):
    chosen = random.Random(SEED).sample(range(len(rows)), min(groups, len(rows)))
    pairs = []
    for i in chosen:
        gold = project.items[rows[i]["item_id"]]
        pairs.extend([(i, gold, 1), *[(i, int(j), 0) for j in candidates[i] if j != gold][:3]])
    random.Random(SEED).shuffle(pairs)
    return pairs


def train_layout(project, rows, pairs, layout, directory, batch_size):
    from retrieval import neural
    import torch
    import torch.nn.functional as F

    neural.seed_all(SEED)
    device = torch.device("cuda")
    tokenizer, model, dtype = load_layout(device)
    settings = {"model": pin_model(directory), "layout": layout, "seed": SEED, "pairs": digest(pairs),
                "train_batch_size": batch_size, "train_dtype": str(dtype), "learning_rate": 1e-5,
                "torch": str(torch.__version__), "transformers": neural.transformers.__version__}
    weights = directory / "weights.pt"
    manifest = directory / "model.json"
    if manifest.exists():
        if read_json(manifest) != {**settings, "weights_sha256": file_hash(weights)}:
            raise ValueError("The saved DeBERTa weights do not match this pilot configuration")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return tokenizer, model.eval(), device, dtype
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    model.train()
    for step, batch in enumerate(neural.batches(pairs, batch_size), 1):
        texts = [pair_ids(tokenizer, rows[i], project.catalog[j], layout) for i, j, _ in batch]
        expected = torch.tensor([y for _, _, y in batch], device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(logits(model, tokenizer, device, dtype, texts), expected)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        if step % 50 == 0:
            print(f"{layout} training batch {step}, loss {loss.detach().item():.4f}", flush=True)
    atomic_write(weights, lambda f: torch.save(model.state_dict(), f))
    write_json(manifest, {**settings, "weights_sha256": file_hash(weights)})
    return tokenizer, model.eval(), device, dtype


def score_logits(project, rows, candidates, indices, layout, state, batch_size, *, fast=False,
                 max_length=MAX_LENGTH, count_tokens=False):
    import torch
    from retrieval.neural import batches

    tokenizer, model, device, dtype = state
    start = perf_counter()
    output = []
    window = 64 if fast else 8
    review_limit, field_limits = TOKEN_BUDGETS[max_length]
    token_count = padded_tokens = 0

    @lru_cache(maxsize=8192)
    def product_tokens(pid):
        return listing_ids(tokenizer, project.catalog[pid], field_limits=field_limits)

    precision = (torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32)
                 if fast else nullcontext())
    with torch.inference_mode(), precision:
        for group in batches(indices, window):
            if fast and layout == "prefix":
                pairs = []
                for i in group:
                    query = review_ids(tokenizer, rows[i], limit=review_limit)
                    pairs.extend(join_pair(query, product_tokens(int(pid)), max_length=max_length)
                                 for pid in candidates[i])
            else:
                pairs = [pair_ids(tokenizer, rows[i], project.catalog[j], layout, max_length=max_length)
                         for i in group for j in candidates[i]]
            lengths = [len(pair) for pair in pairs]
            ordering = sorted(range(len(pairs)), key=lengths.__getitem__)
            if count_tokens:
                token_count += sum(lengths)
            scores = np.empty(len(pairs), dtype=np.float32)
            for batch in batches(ordering, batch_size):
                if count_tokens:
                    padded_tokens += len(batch) * (8 * math.ceil(lengths[batch[-1]] / 8))
                scores[batch] = logits(model, tokenizer, device, dtype, [pairs[i] for i in batch]).cpu().numpy()
            output.append(scores.reshape(len(group), candidates.shape[1]))
    scores = np.concatenate(output)
    runtime = {"seconds": round(perf_counter() - start, 2), "pairs": scores.size}
    if count_tokens:
        runtime.update(mean_input_tokens=token_count / scores.size, mean_padded_tokens=padded_tokens / scores.size,
                       padded_tokens=padded_tokens)
    return scores, runtime


def score_layout(project, rows, candidates, indices, layout, state, batch_size):
    scores, runtime = score_logits(project, rows, candidates, indices, layout, state, batch_size)
    return order(candidates[indices], scores), runtime


def layout_pilot(project, folder, train, dev, args):
    train_rows, train_pool, _ = train
    dev_rows, dev_pool, _ = dev
    width = 40 if args.shortlist == "funnel40" else 50
    if args.shortlist != "direct50":
        with np.load(folder / "funnel.npz", allow_pickle=False) as saved:
            train_pool, dev_pool = saved["train"], saved["dev"]
            if (str(saved["train_sha"]) != ranking_hash(train_pool) or str(saved["dev_sha"]) != ranking_hash(dev_pool)
                    or str(saved["model_sha"]) != file_hash(folder / "lightgbm-funnel100.txt")):
                raise ValueError("LightGBM funnel checksum mismatch")
    train_pool, dev_pool = train_pool[:, :width], dev_pool[:, :width]
    pairs = train_pairs(project, train_rows, train_pool, args.layout_groups)
    pilot, remaining = pilot_indices(project, dev_rows)
    gold = np.asarray([project.items[row["item_id"]] for row in dev_rows])
    cfg = {"shortlist": args.shortlist, "dev_pool": ranking_hash(dev_pool), "train_pool": ranking_hash(train_pool),
           "training_pairs": digest(pairs), "model_revision": REVISION, "train_batch_size": args.train_batch_size,
           "batch_size": args.batch_size, "training_groups": min(args.layout_groups, len(train_rows))}
    folder = folder / f"layouts-{digest(cfg)[:16]}"
    write_json(folder / "layout-inputs.json", cfg)
    # Pin the reviewed checkpoint before loading either set of weights.
    pin_model(folder)
    results = {}
    for layout in LAYOUTS:
        state = train_layout(project, train_rows, pairs, layout, folder / layout, args.train_batch_size)
        ranks, time = score_layout(project, dev_rows, dev_pool, pilot, layout, state, args.batch_size)
        results[layout] = {**time, "coverage": coverage(ranks, gold[pilot], dev_pool[pilot], depths=(10, width))}
        del state
    winner = max(LAYOUTS, key=lambda layout: (results[layout]["coverage"]["10"]["hits"], layout == "smart"))
    state = train_layout(project, train_rows, pairs, winner, folder / winner, args.train_batch_size)
    ranks, time = score_layout(project, dev_rows, dev_pool, remaining, winner, state, args.batch_size)
    confirmed = coverage(ranks, gold[remaining], dev_pool[remaining], depths=(10, width))
    result = {"inputs": cfg, "pilot": results, "pilot_winner": winner,
              "confirmation": {**time, "coverage": confirmed},
              "advance": all(c["10"]["gained"] > c["10"]["lost"]
                             for c in (results[winner]["coverage"], confirmed))}
    write_json(folder / "comparison.json", result)
    print("DeBERTa layout pilot:", json.dumps({"folder": str(folder), **result}), flush=True)


def score_hash(scores):
    return hashlib.sha256(scores.astype("<f8", copy=False).tobytes()).hexdigest()


def direct_lightgbm_reference(project, folder, dev, pilot, remaining, gold, *, need_scores=False):
    rows, full_pool, sources = dev
    candidates = full_pool[:, :50]
    checkpoint = folder / "lightgbm-direct50.txt"
    report_path = folder / "lightgbm.json"
    if not checkpoint.is_file() or not report_path.is_file():
        raise ValueError("Run features with the same retrieval selection and training group count first")
    report = read_json(report_path)
    weights = file_hash(checkpoint)
    if weights != report["direct50"]["sha256"] or (sources is not None and list(sources) != report["source_order"]):
        raise ValueError("LightGBM weights or feature order differ from the recorded direct-50 pilot")
    path = folder / "lightgbm-direct50-dev.npz"
    pool_sha = ranking_hash(candidates)
    ranking = scores = None
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            ranking = saved["ranking"]
            if (str(saved["model_sha"]) != weights or str(saved["pool_sha"]) != pool_sha
                    or str(saved["ranking_sha"]) != ranking_hash(ranking)):
                raise ValueError("Cached direct-50 LightGBM ranking failed its fingerprint check")
            if "scores" in saved:
                scores = saved["scores"]
                if (str(saved["scores_sha"]) != score_hash(scores)
                        or not np.array_equal(order(candidates, scores), ranking)):
                    raise ValueError("Cached direct-50 LightGBM scores failed their fingerprint check")
    replay = ranking is None or (need_scores and scores is None)
    if replay:
        import lightgbm as lgb

        print("Replaying the saved direct-50 LightGBM model", flush=True)
        if sources is None:
            full_pool, sources = verified_dev_pool(project, folder, rows)
            if ranking_hash(full_pool[:, :50]) != pool_sha:
                raise ValueError("Replayed LightGBM candidates differ from the archived logits")
        if list(sources) != report["source_order"]:
            raise ValueError("LightGBM features are in a different order from the direct-50 pilot")
        encoder, products, listing, encoder_weights = ranker_inputs(project)
        if encoder_weights != report["encoder_weights"]:
            raise ValueError("The feature encoder differs from the checkpoint used for direct LightGBM")
        # Match the original feature matrix, then select its direct-50 prefix.
        info = features(rows, full_pool, sources, encoder, products, listing)[:, :50]
        booster = lgb.Booster(model_file=str(checkpoint))
        scores = booster.predict(info.reshape(-1, info.shape[-1]), num_threads=4).reshape(candidates.shape)
        replayed_ranking = order(candidates, scores)
        if ranking is not None and not np.array_equal(replayed_ranking, ranking):
            raise ValueError("Replayed LightGBM scores changed the cached candidate order")
        ranking = replayed_ranking
    for name, indices in (("pilot", pilot), ("confirmation", remaining)):
        hits = (ranking[indices, :10] == gold[indices, None]).any(1).sum()
        if hits != report["direct50"]["results"][name]["50"]["recall_at_10"]["hits"]:
            raise ValueError(f"The direct-50 LightGBM ranking does not reproduce the recorded {name} hits")
    if replay:
        atomic_write(path, lambda f: np.savez_compressed(f, ranking=ranking, model_sha=weights,
                                                        pool_sha=pool_sha, ranking_sha=ranking_hash(ranking),
                                                        scores=scores, scores_sha=score_hash(scores)))
    return ranking, weights, scores


def evaluate_neural(project, rows, candidates, reference, gold, indices, state, args, directory, split):
    scores, runtime = score_logits(project, rows, candidates, indices, args.layout, state, args.batch_size,
                                   fast=args.fast_inference, max_length=args.max_length)
    raw, lightgbm, targets = candidates[indices], reference[indices], gold[indices]
    neural = order(raw, scores)
    methods = {"raw_retrieval": raw, **blended_orders(lightgbm, neural)}
    metrics = {k: coverage(r, targets, lightgbm, depths=(10,))["10"] for k, r in methods.items()}
    controls = {k: coverage(r, targets, lightgbm, depths=(10,))["10"]
                for k, r in blended_orders(lightgbm, raw).items() if k.startswith("rrf_")}
    polarity = coverage(order(raw, -scores), targets, lightgbm, depths=(10,))["10"]
    atomic_write(directory / f"{split}-logits.npz", lambda f: np.savez_compressed(
        f, query_ids=[rows[i]["query_id"] for i in indices], candidates=raw, logits=scores))
    return {**runtime, "methods": metrics, "lightgbm_raw_fusion_controls": controls,
            "diagnostics": separation(raw, scores, targets),
            "reversed_logits_diagnostic": polarity}


def recovery_pilot(project, folder, train, dev, args):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Run the DeBERTa pilots on the course GPU.")
    rows, dev_pool, _ = dev
    candidates = dev_pool[:, :50]
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    pilot, remaining = pilot_indices(project, rows)
    feature_folder = args.feature_run or folder
    if args.feature_run is not None:
        feature_record = saved_candidates(project, feature_folder)
        current = read_json(folder / "candidates.json")
        if any(feature_record[key] != current[key] for key in ("dev_pool", "dev_sources", "retrieval_weights")):
            raise ValueError("Saved feature run uses a different development pool or retrieval recipe")
    lightgbm, lgb_sha, _ = direct_lightgbm_reference(project, feature_folder, dev, pilot, remaining, gold)
    settings = {"stage": args.stage, "layout": args.layout, "shortlist": "direct50", "seed": SEED,
                "dev_pool_sha256": ranking_hash(candidates), "lightgbm_sha256": lgb_sha,
                "revision": REVISION, "inference_batch_size": args.batch_size}
    if args.feature_run is not None:
        settings["feature_run"] = feature_folder.resolve().relative_to(project.out.resolve()).as_posix()
    if args.fast_inference:
        settings["inference_window_queries"] = 64
    if args.stage == "listwise":
        train_rows, train_pool, _ = train
        groups = grouped_pairs(project, train_rows, train_pool[:, :50], args.layout_groups, args.hard_negatives)
        settings.update(training_pairs=digest(groups), groups_per_batch=args.groups_per_batch,
                        hard_negatives=args.hard_negatives, peak_lr=args.learning_rate)
        if args.accumulation_steps != 1:
            settings["accumulation_steps"] = args.accumulation_steps
        if args.max_length != MAX_LENGTH:
            settings.update(max_length=args.max_length, token_budget=token_budget_config(args.max_length))
    directory = folder / f"deberta-{args.stage}-{digest(settings)[:16]}"
    if args.stage == "zero-shot":
        state, audit = load_checked(torch.device("cuda"), directory)
        training = None
    else:
        state, audit, training = train_listwise(project, train_rows, groups, args.layout, directory,
                                                args.groups_per_batch, args.learning_rate,
                                                args.accumulation_steps, max_length=args.max_length)
    result = {"folder": str(directory), "inputs": settings, "loading": audit, "training": training,
              "pilot": evaluate_neural(project, rows, candidates, lightgbm, gold, pilot, state, args, directory,
                                       "pilot")}
    metrics = result["pilot"]["methods"]
    winner = max((name for name in metrics if name != "raw_retrieval"), key=lambda k: metrics[k]["hits"])
    result.update(pilot_winner=winner, confirmation=None, advance=False)
    if args.stage == "listwise" and winner != "lightgbm":
        confirmation = evaluate_neural(project, rows, candidates, lightgbm, gold, remaining, state, args, directory,
                                       "confirmation")
        # Expose only the selected method's confirmation result for model selection.
        result["confirmation"] = {"method": winner, "coverage": confirmation["methods"][winner],
                                  "lightgbm": confirmation["methods"]["lightgbm"],
                                  "seconds": confirmation["seconds"], "pairs": confirmation["pairs"]}
        result["advance"] = result["confirmation"]["coverage"]["hits"] > result["confirmation"]["lightgbm"]["hits"]
    write_json(directory / "comparison.json", result)
    label = "DeBERTa zero-shot:" if args.stage == "zero-shot" else "DeBERTa listwise pilot:"
    print(label, json.dumps(result), flush=True)


def saved_candidates(project, folder):
    record = read_json(folder / "candidates.json")
    if record["inputs"] != project.hashes or record["split"] != project.split_id or record["seed"] != SEED:
        raise ValueError("Saved candidate run uses a different release, split, or seed")
    return record


def verified_dev_pool(project, folder, rows):
    record = saved_candidates(project, folder)
    weights = record["retrieval_weights"]
    sources = sources_for(project, rows, dev=True, weights=weights)
    full_pool = pool(sources, weights)[:, :100]
    if (ranking_hash(full_pool) != record["dev_pool"]
            or {k: ranking_hash(v) for k, v in sources.items()} != record["dev_sources"]):
        raise ValueError("Development pool and sources differ from the saved run")
    return full_pool, sources


def pruned_score_inputs(raw, lightgbm, depth, *scores):
    keep = (raw[:, :, None] == lightgbm[:, None, :depth]).any(axis=2)
    if not np.all(keep.sum(axis=1) == depth):
        raise ValueError("LightGBM and DeBERTa must use the same depth-50 pool")
    return tuple(values[keep].reshape(-1, depth) for values in (raw, *scores))


def score_blend_order(candidates, lightgbm_scores, neural_scores, blend):
    a, b = Z_WEIGHTS[blend]
    return order(candidates, a * query_zscore(lightgbm_scores) + b * query_zscore(neural_scores))


def score_depth_replay(raw, lightgbm_scores, neural_scores, lightgbm, gold, splits, blend, scoring):
    full = score_blend_order(raw, lightgbm_scores, neural_scores, blend)
    results = {}
    for depth in (25, 30, 35, 50):
        candidates, lgb, neural = pruned_score_inputs(raw, lightgbm, depth, lightgbm_scores, neural_scores)
        ranking = score_blend_order(candidates, lgb, neural, blend)
        report = {}
        for name, indices in splits:
            target = gold[indices]
            report[name] = {
                "shortlist_coverage": coverage(candidates[indices], target, raw[indices], depths=(50,))["50"],
                "recall_at_10": coverage(ranking[indices], target, full[indices], depths=(10,))["10"],
            }
        hits = sum(metrics["recall_at_10"]["hits"] for metrics in report.values())
        hours = TEST_QUERIES * depth * scoring["seconds"] / scoring["pairs"] / 3600
        results[str(depth)] = {"splits": report, "dev_hits": hits, "dev_recall_at_10": hits / len(raw),
                               "estimated_test_scoring_hours": hours}
    return results


def checkpoint_token_length(summary):
    inputs = summary["inputs"]
    training = summary["training"]["settings"]
    length = inputs.get("max_length", MAX_LENGTH)
    if length not in TOKEN_BUDGETS or training.get("max_length", MAX_LENGTH) != length:
        raise ValueError("Training and scoring use different checkpoint token lengths")
    if length != MAX_LENGTH:
        budget = token_budget_config(length)
        if inputs.get("token_budget") != budget or training.get("token_budget") != budget:
            raise ValueError("Checkpoint token budget differs from the current input layout")
    return length


def measure_pruned_depth(project, checkpoint, summary, rows, candidates, destination, *, compare_lengths):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Run the reduced-depth timing on the course GPU with BF16 support.")
    weights_path = checkpoint / "weights.pt"
    training = read_json(checkpoint / "training.json")
    if summary["training"] != training or training["weights_sha256"] != file_hash(weights_path):
        raise ValueError("Listwise weights or training manifest differ from the saved run")
    max_length = checkpoint_token_length(summary)
    start = perf_counter()
    state, _ = load_checked(torch.device("cuda"), destination)
    state[1].load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    load_seconds = perf_counter() - start
    layout = summary["inputs"]["layout"]
    indices = np.arange(len(rows))
    measurements = {}
    lengths = (MAX_LENGTH, COMPACT_LENGTH) if compare_lengths else (max_length,)
    for max_length in lengths:
        print(f"Timing batch-16 DeBERTa at depth {candidates.shape[1]} with a {max_length}-token budget "
              f"on {len(rows):,} queries", flush=True)
        warmup = perf_counter()
        score_logits(project, rows, candidates, indices[:3], layout, state, 16, max_length=max_length)
        warmup_seconds = perf_counter() - warmup
        torch.cuda.reset_peak_memory_stats()
        logits_now, runtime = score_logits(project, rows, candidates, indices, layout, state, 16,
                                           max_length=max_length, count_tokens=compare_lengths)
        name = f"logits-{max_length}.npz" if compare_lengths else "logits.npz"
        atomic_write(destination / name, lambda stream: np.savez_compressed(
            stream, query_ids=[row["query_id"] for row in rows], candidates=candidates, logits=logits_now))
        measurements[max_length] = logits_now, {
            **runtime, "batch_size": 16, "max_length": max_length, "gpu": torch.cuda.get_device_name(),
            "precision": str(state[3]), "load_and_warmup_seconds": round(load_seconds + warmup_seconds, 2),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        }
    return measurements


def archived_dev_scores(project, checkpoint, rows, pilot, confirmation):
    raw = np.empty((len(rows), 50), dtype=np.int32)
    logits_full = np.empty(raw.shape, dtype=np.float32)
    archives = {}
    for name, indices in (("pilot", pilot), ("confirmation", confirmation)):
        path = checkpoint / f"{name}-logits.npz"
        if not path.exists():
            raise ValueError(f"Missing saved DeBERTa logits at {path}")
        with np.load(path, allow_pickle=False) as saved:
            candidates, values = saved["candidates"], saved["logits"]
            if (saved["query_ids"].tolist() != [rows[i]["query_id"] for i in indices]
                    or values.shape != candidates.shape or not np.isfinite(values).all()):
                raise ValueError(f"Invalid saved {name} query order or logits")
            check_ranking(candidates, len(indices), 50, len(project.catalog))
            raw[indices], logits_full[indices] = candidates, values
        archives[name] = {"candidates_sha256": ranking_hash(raw[indices]),
                          "logits_sha256": score_hash(logits_full[indices])}
    return raw, logits_full, archives


def blend_replay(project, checkpoint, *, rrf_only, depth_blend=None, depth_bench=None):
    summary = read_json(checkpoint / "comparison.json")
    inputs = summary["inputs"]
    if (inputs["stage"] != "listwise" or inputs["shortlist"] != "direct50" or inputs["seed"] != SEED
            or inputs["revision"] != REVISION or summary["confirmation"] is None):
        raise ValueError("Blend replay needs a completed direct-50 listwise run with both scored splits")
    folder = checkpoint.parent
    saved_candidates(project, folder)
    rows = project.rows("dev")
    pilot, confirmation = pilot_indices(project, rows)
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    raw, logits_full, archives = archived_dev_scores(project, checkpoint, rows, pilot, confirmation)
    if ranking_hash(raw) != inputs["dev_pool_sha256"]:
        raise ValueError("Archived candidates differ from the checkpoint's direct-50 pool")
    feature_folder = project.out / inputs["feature_run"] if "feature_run" in inputs else folder
    reference, lgb_sha, lgb_scores = direct_lightgbm_reference(
        project, feature_folder, (rows, raw, None), pilot, confirmation, gold, need_scores=not rrf_only)
    if lgb_sha != inputs["lightgbm_sha256"]:
        raise ValueError("Direct LightGBM model differs from the saved checkpoint comparison")
    neural = order(raw, logits_full)
    original = summary["pilot_winner"]
    ranks = blended_orders(reference[pilot], neural[pilot])
    confirm_ranks = blended_orders(reference[confirmation], neural[confirmation])
    for name, ranking in ranks.items():
        metric = coverage(ranking, gold[pilot], reference[pilot], depths=(10,))["10"]
        if metric != summary["pilot"]["methods"][name]:
            raise ValueError(f"Archived pilot ranks do not reproduce the {name} result")
    incumbent = confirm_ranks[original]
    if coverage(incumbent, gold[confirmation], reference[confirmation], depths=(10,))["10"] != (
            summary["confirmation"]["coverage"]):
        raise ValueError("Archived confirmation ranks do not reproduce the originally selected blend")

    provenance = {
        "input_scores": archives, "split": project.split_id, "dev_pool_sha256": inputs["dev_pool_sha256"],
        "checkpoint_sha256": summary["training"]["weights_sha256"], "lightgbm_sha256": lgb_sha,
        "lightgbm_scores_sha256": score_hash(lgb_scores) if not rrf_only else None,
        "pilot_queries": len(pilot), "confirmation_queries": len(confirmation),
    }
    if depth_bench is not None:
        selection = pilot if depth_bench.dev_split == "pilot" else confirmation
        raw, reference, lgb_scores, logits_full, gold = (
            data[selection] for data in (raw, reference, lgb_scores, logits_full, gold)
        )
        candidates, lightgbm, logits_saved = pruned_score_inputs(raw, reference, depth_bench.depth,
                                                               lgb_scores, logits_full)
        simulation = score_blend_order(candidates, lightgbm, logits_saved, depth_blend)
        full = score_blend_order(raw, lgb_scores, logits_full, depth_blend)
        report = {
            **provenance, "depth": depth_bench.depth, "blend": depth_blend, "split_scored": depth_bench.dev_split,
            "scored_queries": len(selection), "candidates_sha256": ranking_hash(candidates),
            "layout": inputs["layout"],
            "simulated_recall_at_10_vs_depth50": coverage(simulation, gold, full, depths=(10,))["10"],
        }
        name = f"depth-bench-{depth_blend}-{depth_bench.depth}-{depth_bench.dev_split}"
        if depth_bench.compare_lengths:
            name += "-384-vs-512"
        measured = measure_pruned_depth(project, checkpoint, summary, [rows[i] for i in selection], candidates,
                                       checkpoint / name, compare_lengths=depth_bench.compare_lengths)
        runs, rankings = {}, {}
        for length, (logits_now, runtime) in measured.items():
            ranked = rankings[length] = score_blend_order(candidates, lightgbm, logits_now, depth_blend)
            hours = TEST_QUERIES * depth_bench.depth * runtime["seconds"] / runtime["pairs"] / 3600
            runs[length] = {
                "runtime": runtime, "measured_logits_sha256": score_hash(logits_now),
                "token_budget": token_budget_config(length),
                "measured_recall_at_10_vs_depth50": coverage(ranked, gold, full, depths=(10,))["10"],
                "measured_recall_at_10_vs_simulation": coverage(ranked, gold, simulation, depths=(10,))["10"],
                "top10_exact_vs_simulation": int((ranked[:, :10] == simulation[:, :10]).all(axis=1).sum()),
                "max_logit_delta_vs_saved": float(np.abs(logits_now - logits_saved).max()),
                "estimated_test_scoring_hours": hours,
            }
        if depth_bench.compare_lengths:
            compact, reference_rank = rankings[COMPACT_LENGTH], rankings[MAX_LENGTH]
            time_ratio = runs[COMPACT_LENGTH]["runtime"]["seconds"] / runs[MAX_LENGTH]["runtime"]["seconds"]
            report.update(runs=runs, comparison={
                "recall_at_10_384_vs_512": coverage(compact, gold, reference_rank, depths=(10,))["10"],
                "top10_exact_queries": int((compact[:, :10] == reference_rank[:, :10]).all(axis=1).sum()),
                "speedup_384_vs_512": 1 / time_ratio, "scoring_time_reduction": 1 - time_ratio,
            })
        else:
            report.update(runs[checkpoint_token_length(summary)])
        destination = checkpoint / f"{name}.json"
        write_json(destination, report)
        label = "DeBERTa token-budget benchmark:" if depth_bench.compare_lengths else "DeBERTa reduced-depth benchmark:"
        print(label, json.dumps({"report": str(destination), **report}), flush=True)
        return
    if depth_blend is not None:
        splits = (("pilot", pilot), ("confirmation_exploratory", confirmation))
        scoring = {key: summary["confirmation"][key] for key in ("seconds", "pairs")}
        depths = score_depth_replay(raw, lgb_scores, logits_full, reference, gold, splits, depth_blend, scoring)
        previous_path = checkpoint / "blend-replay.json"
        if previous_path.exists():
            previous = read_json(previous_path)
            if any(previous[key] != value for key, value in provenance.items()):
                raise ValueError("Depth replay inputs differ from the saved blend replay")
            expected = previous["confirmation_exploratory"].get(depth_blend)
            full = depths["50"]
            if full["splits"]["pilot"]["recall_at_10"]["hits"] != previous["pilot"][depth_blend]["hits"]:
                raise ValueError("Depth 50 did not reproduce the saved pilot z-score result")
            if expected and full["dev_recall_at_10"] != expected["combined_dev_recall_at_10"]:
                raise ValueError("Depth 50 did not reproduce the saved dev z-score result")
        report = {**provenance, "blend": depth_blend, "weights_lightgbm_deberta": Z_WEIGHTS[depth_blend],
                  "reference_scoring": scoring, "depth_simulation": depths}
        destination = checkpoint / f"depth-replay-{depth_blend}.json"
        write_json(destination, report)
        print("Saved score depth replay:", json.dumps({"report": str(destination), **report}), flush=True)
        return

    calibration = None
    score_winner = None
    if not rrf_only:
        lightgbm_z, deberta_z = query_zscore(lgb_scores), query_zscore(logits_full)
        features_z = np.stack((lightgbm_z, deberta_z), axis=-1)
        pilot_labels = raw[pilot] == gold[pilot, None]
        oof, weights = logistic_pilot_scores(features_z[pilot], pilot_labels)
        score_methods = {name: a * lightgbm_z[pilot] + b * deberta_z[pilot]
                         for name, (a, b) in Z_WEIGHTS.items()}
        score_methods["logistic"] = oof
        for name, values in score_methods.items():
            ranks[name] = order(raw[pilot], values)
        score_winner = max(score_methods, key=lambda name: int(
            (ranks[name][:, :10] == gold[pilot, None]).any(axis=1).sum()))
        if score_winner == "logistic":
            scores = weights[0] + features_z[confirmation] @ weights[1:]
        else:
            a, b = Z_WEIGHTS[score_winner]
            scores = a * lightgbm_z[confirmation] + b * deberta_z[confirmation]
        confirm_ranks[score_winner] = order(raw[confirmation], scores)
        calibration = {"pilot_query_folds": CALIBRATION_FOLDS, "seed": SEED, "l2": LOGISTIC_L2,
                       "feature_order": ["lightgbm_z", "deberta_z"],
                       "intercept": float(weights[0]), "coefficients": weights[1:].tolist()}

    pilot_metrics = {name: coverage(ranking, gold[pilot], reference[pilot], depths=(10,))["10"]
                     for name, ranking in ranks.items()}
    methods = dict.fromkeys(name for name in (original, "rrf_2_1", score_winner) if name is not None)
    comparisons = {}
    for name in methods:
        ranking = confirm_ranks[name]
        versus_lightgbm = coverage(ranking, gold[confirmation], reference[confirmation], depths=(10,))["10"]
        comparisons[name] = {
            "vs_lightgbm": versus_lightgbm,
            "vs_original_blend": coverage(ranking, gold[confirmation], incumbent, depths=(10,))["10"],
            "combined_dev_recall_at_10": (pilot_metrics[name]["hits"] + versus_lightgbm["hits"]) / len(rows),
        }
    report = {
        **provenance, "original_method": original,
        "score_method_selected_on_pilot": score_winner, "z_score_weights_lightgbm_deberta": Z_WEIGHTS,
        "logistic": calibration, "pilot": pilot_metrics, "confirmation_exploratory": comparisons,
    }
    destination = checkpoint / ("blend-replay-rrf.json" if rrf_only else "blend-replay.json")
    write_json(destination, report)
    print("Saved score blend replay:", json.dumps({"report": str(destination), **report}), flush=True)


def shortlist_recall(raw, scores, lightgbm, gold, method):
    full = blended_orders(lightgbm, order(raw, scores))[method]
    full_hits = int((full[:, :10] == gold[:, None]).any(axis=1).sum())
    covered = (raw == gold[:, None]).any(axis=1)
    results = {}
    for width in (30, 35, 50):
        mask = (raw[:, :, None] == lightgbm[:, None, :width]).any(axis=2)
        if not np.all(mask.sum(axis=1) == width):
            raise ValueError("LightGBM and DeBERTa must use the same depth-50 pool")
        candidates = raw[mask].reshape(-1, width)
        neural = order(candidates, scores[mask].reshape(-1, width))
        combined = blended_orders(lightgbm[:, :width], neural)[method]
        shortlisted = (candidates == gold[:, None]).any(axis=1)
        recall = coverage(combined, gold, full, depths=(10,))["10"]
        results[str(width)] = {
            "shortlist_coverage": {"hits": int(shortlisted.sum()), "recall": float(shortlisted.mean()),
                                   "lost_vs_full50": int((covered & ~shortlisted).sum())},
            "recall_at_10": recall,
            "fraction_of_full50_hits_retained": (full_hits - recall["lost"]) / full_hits if full_hits else None,
            "pairs": int(candidates.size),
        }
    return results


def audit_misses(project, checkpoint):
    from retrieval.miss_audit import SIGNAL_DEFINITIONS, audit_details, cached_sources, gold_positions

    summary = read_json(checkpoint / "comparison.json")
    manifest = saved_candidates(project, checkpoint.parent)
    replay = read_json(checkpoint / "blend-replay.json")
    inputs = summary["inputs"]
    if (replay["split"] != project.split_id or replay["score_method_selected_on_pilot"] != "logistic"
            or replay["checkpoint_sha256"] != summary["training"]["weights_sha256"]
            or any(replay[key] != inputs[key] for key in ("dev_pool_sha256", "lightgbm_sha256"))):
        raise ValueError("Audit requires the matching listwise checkpoint and logistic replay")

    rows = project.rows("dev")
    pilot, confirmation = pilot_indices(project, rows)
    raw, logits_full, archives = archived_dev_scores(project, checkpoint, rows, pilot, confirmation)
    if archives != replay["input_scores"] or ranking_hash(raw) != replay["dev_pool_sha256"]:
        raise ValueError("Saved shortlist or logits do not match the logistic replay")
    feature_run = inputs.get("feature_run")
    feature_folder = project.out / feature_run if feature_run else checkpoint.parent
    cache = feature_folder / "lightgbm-direct50-dev.npz"
    if not cache.is_file():
        raise ValueError(f"Missing LightGBM cache at {cache}. Use the saved score cache from blend-replay.")
    with np.load(cache, allow_pickle=False) as saved:
        scores = saved["scores"]
        lightgbm = order(raw, scores)
        if (str(saved["pool_sha"]) != replay["dev_pool_sha256"]
                or str(saved["model_sha"]) != replay["lightgbm_sha256"]
                or score_hash(scores) != replay["lightgbm_scores_sha256"]
                or not np.array_equal(saved["ranking"], lightgbm)):
            raise ValueError("LightGBM score cache does not match the logistic replay")

    sources = cached_sources(project, rows, manifest["dev_sources"], split="dev")
    deep = pool(sources, manifest["retrieval_weights"])
    if ranking_hash(deep[:, :100]) != manifest["dev_pool"] or not np.array_equal(deep[:, :50], raw):
        raise ValueError("Cached retrieval sources do not regenerate the recorded candidate pool")
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    features_z = np.stack((query_zscore(scores), query_zscore(logits_full)), axis=-1)
    logistic = replay["logistic"]
    if (logistic["seed"] != SEED or logistic["l2"] != LOGISTIC_L2
            or logistic["pilot_query_folds"] != CALIBRATION_FOLDS
            or logistic["feature_order"] != ["lightgbm_z", "deberta_z"]):
        raise ValueError("Saved logistic recipe does not match the audit implementation")
    pilot_logits, _ = logistic_pilot_scores(features_z[pilot], raw[pilot] == gold[pilot, None])
    margins = np.empty(raw.shape, dtype=np.float64)
    margins[pilot] = pilot_logits
    margins[confirmation] = logistic["intercept"] + features_z[confirmation] @ logistic["coefficients"]
    final = order(raw, margins)
    for name, indices, expected in (
        ("pilot", pilot, replay["pilot"]["logistic"]),
        ("confirmation", confirmation, replay["confirmation_exploratory"]["logistic"]["vs_lightgbm"]),
    ):
        if coverage(final[indices], gold[indices], lightgbm[indices], depths=(10,))["10"] != expected:
            raise ValueError(f"The CPU audit did not reproduce the saved {name} logistic result")
    groups, details = audit_details(project, rows, gold, deep, sources, final, lightgbm, order(raw, logits_full), pilot)
    positions = gold_positions(deep, gold)
    report = {
        "checkpoint_sha256": replay["checkpoint_sha256"], "split": project.split_id, "queries": len(rows),
        "dev_hits_at_10": len(rows) - len(details), "misses": len(details),
        "shortlist_hits_by_depth": {str(k): int(((positions > 0) & (positions <= k)).sum())
                                    for k in (35, 40, 50, 100, 200)},
        "groups": groups, "signal_definitions": SIGNAL_DEFINITIONS,
        "signal_order": list(SIGNAL_DEFINITIONS),
    }
    detail_path = checkpoint / "miss-audit-queries.json"
    write_json(detail_path, details)
    destination = checkpoint / "miss-audit.json"
    write_json(destination, report)
    print("CPU miss audit:", json.dumps({"report": str(destination), "queries_file": str(detail_path), **report}), flush=True)


def inference_benchmark(project, checkpoint):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Run the inference benchmark on the course GPU with BF16 support.")
    saved = read_json(checkpoint / "comparison.json")
    training = read_json(checkpoint / "training.json")
    inputs = saved["inputs"]
    weights_path = checkpoint / "weights.pt"
    if (inputs["stage"] != "listwise" or inputs["shortlist"] != "direct50" or inputs["revision"] != REVISION
            or saved["training"] != training or training["weights_sha256"] != file_hash(weights_path)):
        raise ValueError("Expected a completed, pinned direct-50 listwise checkpoint")
    max_length = checkpoint_token_length(saved)
    folder = checkpoint.parent
    rows = project.rows("dev")
    full_pool, sources = verified_dev_pool(project, folder, rows)
    raw = full_pool[:, :50]
    if ranking_hash(raw) != inputs["dev_pool_sha256"]:
        raise ValueError("Direct-50 development pool differs from the checkpoint's saved run")
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    pilot, remaining = pilot_indices(project, rows)
    feature_folder = project.out / inputs["feature_run"] if "feature_run" in inputs else folder
    lightgbm, lgb_sha, _ = direct_lightgbm_reference(project, feature_folder, (rows, full_pool, sources),
                                                   pilot, remaining, gold)
    if lgb_sha != inputs["lightgbm_sha256"]:
        raise ValueError("Direct LightGBM model differs from the saved checkpoint comparison")
    layout = inputs["layout"]
    method = saved["pilot_winner"]
    if method == "lightgbm":
        method = "rrf_2_1"
    target = gold[pilot]
    candidates = raw[pilot]
    reference = lightgbm[pilot]
    with np.load(checkpoint / "pilot-logits.npz", allow_pickle=False) as archived:
        if (archived["query_ids"].tolist() != [rows[i]["query_id"] for i in pilot]
                or not np.array_equal(archived["candidates"], candidates)):
            raise ValueError("Saved pilot logits use different queries or candidates")
        archived_ranks = order(candidates, archived["logits"])

    state, _ = load_checked(torch.device("cuda"), checkpoint / "inference-benchmark")
    state[1].load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)

    def measure(batch_size, fast):
        score_logits(project, rows, raw, pilot[:3], layout, state, batch_size, fast=fast, max_length=max_length)
        torch.cuda.reset_peak_memory_stats()
        scores, runtime = score_logits(project, rows, raw, pilot, layout, state, batch_size,
                                       fast=fast, max_length=max_length)
        return scores, {**runtime, "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3)}

    print("Timing DeBERTa reference at batch 16 on 500 queries", flush=True)
    baseline, runtime = measure(16, False)
    ranks = order(candidates, baseline)
    final = blended_orders(reference, ranks)[method]
    archive_matches = np.array_equal(ranks, archived_ranks)
    trials = {}
    for batch_size in (64, 128):
        print(f"Timing DeBERTa fast inference at batch {batch_size} on 500 queries", flush=True)
        torch.cuda.empty_cache()
        try:
            scores, timing = measure(batch_size, True)
        except torch.cuda.OutOfMemoryError:
            trials[str(batch_size)] = {"status": "cuda_out_of_memory"}
            continue
        fast_ranks = order(candidates, scores)
        fast_final = blended_orders(reference, fast_ranks)[method]
        same_standalone = (fast_ranks == ranks).all(axis=1)
        same_final = (fast_final == final).all(axis=1)
        trials[str(batch_size)] = {
            **timing, "speedup": runtime["seconds"] / timing["seconds"],
            "pairs_per_second": timing["pairs"] / timing["seconds"],
            "standalone_exact_queries": int(same_standalone.sum()), "final_exact_queries": int(same_final.sum()),
            "final_top10_exact_queries": int((fast_final[:, :10] == final[:, :10]).all(axis=1).sum()),
            "max_logit_delta": float(np.abs(scores - baseline).max()),
            "recall_at_10": coverage(fast_final, target, final, depths=(10,))["10"],
            "identical_rankings": bool(same_standalone.all() and same_final.all()),
        }
    verified = [size for size, trial in trials.items() if archive_matches and trial.get("identical_rankings")]
    fastest = min(verified, key=lambda size: trials[size]["seconds"], default=None)
    cutoffs = shortlist_recall(candidates, baseline, reference, target, method)
    rate = trials[fastest]["pairs_per_second"] if fastest else runtime["pairs"] / runtime["seconds"]
    for width, result in cutoffs.items():
        result["estimated_test_scoring_hours"] = TEST_QUERIES * int(width) / rate / 3600
    report = {"checkpoint_sha256": training["weights_sha256"], "dev_pool_sha256": inputs["dev_pool_sha256"],
              "lightgbm_sha256": lgb_sha, "pilot_queries": len(pilot), "layout": layout, "method": method,
              "precision": str(state[3]), "gpu": torch.cuda.get_device_name(),
              "reference": {**runtime, "saved_pilot_rankings_match": archive_matches,
                            "recall_at_10": coverage(final, target, reference, depths=(10,))["10"]},
              "fast_window_queries": 64, "trials": trials,
              "fastest_verified_batch_size": int(fastest) if fastest else None,
              "shortlist_simulation": cutoffs, "test_projection_batch_size": int(fastest) if fastest else 16}
    if max_length != MAX_LENGTH:
        report.update(max_length=max_length, token_budget=token_budget_config(max_length))
    destination = checkpoint / "inference-benchmark.json"
    write_json(destination, report)
    print("DeBERTa inference benchmark:", json.dumps({"report": str(destination), **report}), flush=True)


def lightgbm_export(project, folder, student_id):
    import lightgbm as lgb

    record = saved_candidates(project, folder)
    weights = tuple(record["retrieval_weights"])
    if weights != FIXED_COLBERT_BLEND:
        raise ValueError("Use the frozen ColBERT 4:2:1 feature run for this export")
    report = read_json(folder / "lightgbm.json")
    checkpoint = folder / "lightgbm-direct50.txt"
    checkpoint_sha = file_hash(checkpoint)
    if checkpoint_sha != report["direct50"]["sha256"] or set(report["source_order"]) != set(record["dev_sources"]):
        raise ValueError("Direct LightGBM checkpoint or saved feature sources differ")
    rows = project.rows("test")
    if len(rows) != TEST_QUERIES:
        raise ValueError(f"Expected {TEST_QUERIES:,} test queries")
    start = perf_counter()
    test_sha = file_hash(project.data / "test_queries.json")
    sources = sources_for(project, rows, dev=False, weights=weights, test_sha=test_sha)
    if list(sources) != report["source_order"]:
        raise ValueError("Test sources have different LightGBM feature ordering")
    full_pool = pool(sources, weights)[:, :100]
    print(f"Scoring {len(rows):,} test queries with saved direct LightGBM", flush=True)
    encoder, products, listing, encoder_weights = ranker_inputs(project)
    if encoder_weights != report["encoder_weights"]:
        raise ValueError("Feature encoder differs from the checkpoint used to train direct LightGBM")
    booster = lgb.Booster(model_file=str(checkpoint))
    ranking = full_pool.copy()
    for start_row in range(0, len(rows), 128):
        batch = slice(start_row, start_row + 128)
        batch_sources = {name: ranked[batch] for name, ranked in sources.items()}
        info = features(rows[batch], full_pool[batch], batch_sources, encoder, products, listing)[:, :50]
        candidates = full_pool[batch, :50]
        scores = booster.predict(info.reshape(-1, info.shape[-1]), num_threads=4).reshape(candidates.shape)
        ranking[batch, :50] = order(candidates, scores)
    if file_hash(project.data / "test_queries.json") != test_sha:
        raise ValueError("The test queries changed during export")
    config = {"retrieval_weights": list(weights), "lightgbm_sha256": checkpoint_sha,
              "encoder_sha256": encoder_weights, "source_order": list(sources),
              "sources": {k: ranking_hash(v) for k, v in sources.items()}, "test_sha256": test_sha}
    method = f"{STUDY}/{folder.name}/lightgbm-direct50-{digest(config)[:12]}"
    save_run(project, method, "test", rows, ranking, config, perf_counter() - start)
    destination = project.out / method / "test" / f"{student_id}_final.csv"
    export_test_csv(project, method, destination)
    print("Direct LightGBM CSV:", json.dumps({"path": str(destination), "queries": len(rows),
                                            "sha256": file_hash(destination),
                                            "seconds": round(perf_counter() - start, 2)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("features", "layouts", "zero-shot", "listwise",
                                         "inference-bench", "blend-replay", "depth-bench", "audit-misses", "promote-cpu",
                                         "export-lightgbm", "variant-features", "variant-listwise"))
    parser.add_argument("--retrieval-selection", type=Path)
    parser.add_argument("--train-groups", type=int, default=2000)
    parser.add_argument("--layout-groups", type=int, default=768)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--fast-inference", action="store_true",
                        help="use length-sorted 64-query windows and reuse prefix tokens during scoring")
    parser.add_argument("--shortlist", choices=("direct50", "funnel40", "funnel50"), default="direct50")
    parser.add_argument("--layout", choices=LAYOUTS, default="prefix", help="input layout for zero-shot and listwise")
    parser.add_argument("--max-length", type=int, choices=TOKEN_BUDGETS,
                        help="token budget for listwise training and evaluation")
    parser.add_argument("--hard-negatives", type=int, default=7)
    parser.add_argument("--groups-per-batch", type=int, default=1)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--checkpoint-run", type=Path, help="completed listwise run for benchmarking or blend replay")
    parser.add_argument("--rrf-only", action="store_true", help="replay rank blends without rebuilding LightGBM margins")
    parser.add_argument("--depth-blend", choices=Z_WEIGHTS,
                        help="fixed z-score blend for depth replay or timing")
    parser.add_argument("--depth", type=int, choices=(25, 30, 35, 50), default=25, help="shortlist width for depth-bench")
    parser.add_argument("--compare-lengths", action="store_true",
                        help="time fresh 512- and 384-token scores on the same depth-bench candidates")
    parser.add_argument("--dev-split", choices=("pilot", "confirmation"), default="pilot",
                        help="development queries to score with depth-bench")
    parser.add_argument("--feature-run", type=Path, help="saved feature run for training, promotion, or export")
    parser.add_argument("--student-id", default="2024320360")
    parser.add_argument("--shortlist-run", type=Path, help="selected ColBERT fusion replay directory")
    parser.add_argument("--colbert-run", type=Path, help="completed tuned ColBERT run supplying selected rankings")
    parser.add_argument("--baseline-audit", type=Path, help="earlier miss-audit directory for paired recovery counts")
    args = parser.parse_args()
    if args.max_length is None:
        args.max_length = COMPACT_LENGTH if args.stage == "variant-listwise" else MAX_LENGTH
    if not 1 <= args.train_groups <= 16000 or min(args.layout_groups, args.train_batch_size, args.batch_size) < 1:
        parser.error("Use 1–16000 training groups and positive layout and batch sizes")
    if args.stage in ("zero-shot", "listwise") and args.shortlist != "direct50":
        parser.error("The frozen and listwise diagnostics use the saved direct-50 LightGBM reference")
    if args.stage in ("listwise", "variant-listwise") and (not 1 <= args.hard_negatives < 50
                                     or min(args.groups_per_batch, args.accumulation_steps) < 1
                                     or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Use 1–49 negatives, positive group and accumulation counts and a finite positive learning rate")
    if args.max_length != MAX_LENGTH and args.stage not in ("listwise", "variant-listwise"):
        parser.error("--max-length applies to listwise training and evaluation")
    if args.stage in ("inference-bench", "blend-replay", "depth-bench", "audit-misses") and args.checkpoint_run is None:
        parser.error(f"{args.stage} requires --checkpoint-run")
    if args.rrf_only and args.stage != "blend-replay":
        parser.error("--rrf-only applies to blend-replay")
    if args.depth_blend and (args.stage not in ("blend-replay", "depth-bench") or args.rrf_only):
        parser.error("--depth-blend requires depth-bench or blend-replay with raw scores")
    if args.stage == "depth-bench" and (args.depth_blend is None or args.batch_size != 16):
        parser.error("depth-bench requires --depth-blend and uses batch size 16")
    if args.compare_lengths and args.stage != "depth-bench":
        parser.error("--compare-lengths applies to depth-bench")
    if args.stage == "export-lightgbm" and (args.feature_run is None or not args.student_id.isdecimal()):
        parser.error("export-lightgbm requires --feature-run and a numeric --student-id")
    if args.stage == "promote-cpu" and args.feature_run is None:
        parser.error("promote-cpu requires --feature-run")
    if args.stage in ("variant-features", "variant-listwise") and (args.shortlist_run is None or args.colbert_run is None):
        parser.error(f"{args.stage} requires --shortlist-run and --colbert-run")
    if args.stage == "variant-listwise" and (args.feature_run is None or args.max_length != COMPACT_LENGTH
                                             or args.layout != "prefix" or args.batch_size != 16
                                             or args.hard_negatives != 7):
        parser.error("variant-listwise requires --feature-run, prefix layout, 384 tokens, batch 16 and seven negatives")
    if args.fast_inference and args.stage not in ("zero-shot", "listwise"):
        parser.error("--fast-inference applies to listwise and zero-shot scoring")
    os.environ.setdefault("HF_HOME", str(Path.cwd().parent / "hf"))
    project = Project(Path("project_release/project_release"), Path("runs"))
    if args.stage == "inference-bench":
        inference_benchmark(project, args.checkpoint_run)
        return
    if args.stage == "blend-replay":
        blend_replay(project, args.checkpoint_run, rrf_only=args.rrf_only, depth_blend=args.depth_blend)
        return
    if args.stage == "depth-bench":
        blend_replay(project, args.checkpoint_run, rrf_only=False, depth_blend=args.depth_blend, depth_bench=args)
        return
    if args.stage == "audit-misses":
        audit_misses(project, args.checkpoint_run)
        return
    if args.stage == "promote-cpu":
        from retrieval.candidate_promotion import promotion_pilot

        record = saved_candidates(project, args.feature_run)
        train = training_rows(project, args.train_groups)
        if digest([row["query_id"] for row in train]) != record["train_ids"]:
            raise ValueError("The selected training group count does not reproduce the saved feature run")
        promotion_pilot(project, train, record)
        return
    if args.stage in ("variant-features", "variant-listwise"):
        from retrieval.variant_reranking import run

        run(project, args)
        return
    if args.stage == "export-lightgbm":
        lightgbm_export(project, args.feature_run, args.student_id)
        return
    folder, train, dev = get_pools(project, args.train_groups, args.retrieval_selection)
    if args.stage == "features":
        feature_pilot(project, folder, train, dev)
    elif args.stage == "layouts":
        layout_pilot(project, folder, train, dev, args)
    else:
        recovery_pilot(project, folder, train, dev, args)


if __name__ == "__main__":
    main()
