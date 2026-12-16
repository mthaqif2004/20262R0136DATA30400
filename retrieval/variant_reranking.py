"""Fit variant-aware rerankers against the selected tuned ColBERT shortlist."""

import json
import random
from functools import lru_cache
from time import perf_counter

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from retrieval_upgrade import BM25_RUN, COLBERT, VARIANT, coverage, pilot_indices

from .candidate_promotion import PRIMARY, feature_columns, listing_features, source_union, union_features
from .colbert_mixed import three_source_order
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .deberta_benchmark import COMPACT_LENGTH, token_budget_config
from .miss_audit import cached_sources
from .product_clues import clues, overlap, title_words
from .score_blend import fit_logistic, query_zscore


DEPTH = 50
FOLDS = 5
NEGATIVES = 7
VARIANT_SLOTS = 4
BASE_PARAMS = {"device_type": "cpu", "num_leaves": 15, "min_data_in_leaf": 30, "lambda_l2": 1.0,
               "lambdarank_truncation_level": 13}
META_PARAMS = {"device_type": "cpu", "num_leaves": 7, "min_data_in_leaf": 50, "lambda_l2": 2.0,
               "lambdarank_truncation_level": 13}
BASE_ROUNDS = 100
META_ROUNDS = 60


def selected_pool(project, args):
    selection = read_json(args.shortlist_run / "comparison.json")
    chosen = selection["selected_on_pilot"]
    if chosen not in ("three_2k", "three_16k"):
        raise ValueError("This reranker expects the pilot-selected three-source ColBERT shortlist")
    key = chosen.removeprefix("three_")
    colbert = read_json(args.colbert_run / "comparison.json")
    inputs = selection["inputs"]
    if (inputs["split"] != project.split_id or colbert["split"] != project.split_id
            or inputs["tuned_weights_sha256"][key] != colbert["training"]["weights_sha256"]):
        raise ValueError("ColBERT checkpoint or replay does not match the selected shortlist")
    rows = project.rows("dev")
    pilot, confirmation = pilot_indices(project, rows)
    ids = [row["query_id"] for row in rows]
    with np.load(args.shortlist_run / "selected-dev.npz", allow_pickle=False) as saved:
        ranking = saved["ranking"]
        if (saved["ids"].tolist() != ids or str(saved["sha256"]) != selection["selected_ranking_sha256"]
                or ranking_hash(ranking) != selection["selected_ranking_sha256"]):
            raise ValueError("Selected candidate ranking failed its saved fingerprint")
    check_ranking(ranking, len(rows), 100, len(project.catalog))
    sources = cached_sources(project, rows, {name: inputs["source_sha256"][name] for name in (BM25_RUN, VARIANT)},
                             split="dev")
    tuned = np.empty((len(rows), 200), dtype=np.int32)
    for label, indices in (("pilot", pilot), ("confirmation", confirmation)):
        subset = [rows[i] for i in indices]
        expected = colbert[label]["tuned_ranking_sha256"]
        tuned[indices] = cached_sources(project, subset, {COLBERT: expected}, split=label)[COLBERT]
    if (ranking_hash(tuned) != inputs["tuned_ranks_sha256"][key]
            or not np.array_equal(three_source_order(sources, tuned, (1, 2, 1)), ranking)):
        raise ValueError("Cached sources do not recreate the pilot-selected three-source shortlist")
    sources[COLBERT] = tuned
    config = {"split": project.split_id, "catalog": project.hashes["catalog"], "seed": SEED,
              "candidate_sha256": ranking_hash(ranking[:, :DEPTH]), "selection": chosen,
              "colbert_weights_sha256": colbert["training"]["weights_sha256"],
              "source_hashes": {name: ranking_hash(sources[name]) for name in PRIMARY},
              "base_model": BASE_PARAMS, "base_rounds": BASE_ROUNDS,
              "folds": FOLDS, "feature_columns": ["fused_rank", *feature_columns(PRIMARY)]}
    folder = project.out / "variant-reranking-v1" / digest(config)[:20]
    return rows, ranking[:, :DEPTH], sources, pilot, confirmation, folder, config


def shortlist_features(rows, candidates, sources, catalog):
    extract = listing_features(catalog)
    output = []
    for i, row in enumerate(rows):
        ids, ranks, scores = source_union([sources[name][i] for name in PRIMARY])
        locate = np.searchsorted(ids, candidates[i])
        if np.any(locate == len(ids)) or not np.array_equal(ids[locate], candidates[i]):
            raise ValueError("A shortlist candidate is outside the verified source union")
        values = union_features(row, ids, ranks, scores, extract)[locate]
        position = np.arange(1, len(locate) + 1, dtype=np.float32)
        output.append(np.column_stack((position, values)))
    return np.stack(output).astype(np.float32, copy=False)


def cross_fitted_scores(x, targets, pilot, confirmation, destination):
    from reranking_upgrade import lightgbm_rank

    scores = np.empty(targets.shape, dtype=np.float64)
    folds = np.random.default_rng(SEED).permutation(pilot)
    for held in np.array_split(folds, FOLDS):
        use = np.setdiff1d(pilot, held, assume_unique=True)
        predictions, _ = lightgbm_rank(x[use], targets[use], (x[held],), None, overrides=BASE_PARAMS,
                                      rounds=BASE_ROUNDS)
        scores[held] = predictions[0]
    predictions, _ = lightgbm_rank(x[pilot], targets[pilot], (x[confirmation],), destination,
                                  overrides=BASE_PARAMS, rounds=BASE_ROUNDS)
    scores[confirmation] = predictions[0]
    return scores


def run_features(rows, candidates, sources, pilot, confirmation, folder, config, project, gold):
    from reranking_upgrade import order

    start = perf_counter()
    x = shortlist_features(rows, candidates, sources, project.catalog)
    targets = candidates == gold[:, None]
    model = folder / "lightgbm.txt"
    scores = cross_fitted_scores(x, targets, pilot, confirmation, model)
    ranked = order(candidates, scores)
    packed = folder / "lightgbm-dev.npz"
    atomic_write(packed, lambda f: np.savez_compressed(f, ids=[row["query_id"] for row in rows], candidates=candidates,
                                                      features=x, scores=scores))
    report = {"inputs": config, "artifact_sha256": file_hash(packed), "weights_sha256": file_hash(model),
              "fold_fit_queries": len(pilot), "confirmation_queries": len(confirmation),
              "pilot_out_of_fold": coverage(ranked[pilot], gold[pilot], candidates[pilot], depths=(10, 50)),
              "confirmation": coverage(ranked[confirmation], gold[confirmation], candidates[confirmation], depths=(10, 50)),
              "seconds": round(perf_counter() - start, 2)}
    output = folder / "lightgbm.json"
    write_json(output, report)
    print("Variant LightGBM:", json.dumps({"folder": str(folder), "report": str(output), **report}), flush=True)


def mine_variant_pairs(project, rows, pool, count):
    @lru_cache(maxsize=None)
    def clues_for(pid):
        item = project.catalog[pid]
        return title_words(item["title"]), clues(f'{item["title"]} {item["features"]}')

    examples, verified = [], 0
    for i in random.Random(SEED).sample(range(len(rows)), count):
        gold = project.items[rows[i]["item_id"]]
        title, identifiers = clues_for(gold)
        ranks = [int(pid) for pid in pool[i] if pid != gold]
        variants = []
        for pid in ranks:
            wrong_title, wrong_ids = clues_for(pid)
            shared = len(title & wrong_title)
            if shared >= 2 and 2 * shared >= min(len(title), len(wrong_title)) and overlap(identifiers, wrong_ids)[1]:
                variants.append(pid)
                if len(variants) == VARIANT_SLOTS:
                    break
        verified += len(variants)
        negatives = list(dict.fromkeys((*variants, *ranks)))[:NEGATIVES]
        if len(negatives) != NEGATIVES:
            raise ValueError("Training shortlist has too few distinct negatives")
        examples.append((i, [gold, *negatives]))
    return examples, verified


def checked_lgb_artifact(folder, config, candidates, rows):
    report = read_json(folder / "lightgbm.json")
    archive = folder / "lightgbm-dev.npz"
    if (report["inputs"] != config or report["artifact_sha256"] != file_hash(archive)
            or report["weights_sha256"] != file_hash(folder / "lightgbm.txt")):
        raise ValueError("The CPU LightGBM run does not match this shortlist")
    with np.load(archive, allow_pickle=False) as saved:
        if (saved["ids"].tolist() != [row["query_id"] for row in rows]
                or not np.array_equal(saved["candidates"], candidates)):
            raise ValueError("Saved LightGBM candidates do not match the DeBERTa shortlist")
        return saved["features"], saved["scores"]


def compare_audit(audit_folder, project, rows, indices, ranking, gold):
    summary = read_json(audit_folder / "miss-audit.json")
    details = read_json(audit_folder / "miss-audit-queries.json")
    misses = {row["query_id"]: row for row in details}
    dev_ids = {row["query_id"] for row in rows}
    if (summary["split"] != project.split_id or summary["queries"] != len(rows)
            or len(misses) != len(details) or len(misses) != summary["misses"] or not misses.keys() <= dev_ids):
        raise ValueError("Earlier miss audit does not match the dev query set")
    final_hits = (ranking[:, :10] == gold[indices, None]).any(axis=1)
    prior = [misses.get(rows[i]["query_id"]) for i in indices]
    cohort = {
        "prior_retrieval_misses": lambda miss: miss["stage"] == "retrieval",
        "prior_in_pool_misses": lambda miss: miss["stage"] == "reranking",
        "prior_in_pool_variants": lambda miss: miss["stage"] == "reranking" and "variant_lookalike" in miss["signals"],
        "prior_in_pool_base_disagreements": lambda miss: miss["top10_agreement"] in
        ("lightgbm_only_top10", "deberta_only_top10"),
    }
    return {"net_hits_vs_original": int(final_hits.sum()) - sum(miss is None for miss in prior),
            "prior_hits_lost": sum(miss is None and not hit for miss, hit in zip(prior, final_hits, strict=True)),
            "cohorts": {name: {"queries": sum(miss is not None and matches(miss) for miss in prior),
                               "recovered": sum(miss is not None and matches(miss) and bool(hit)
                                                for miss, hit in zip(prior, final_hits, strict=True))}
                        for name, matches in cohort.items()}}


def run(project, args):
    from reranking_upgrade import lightgbm_rank, order, saved_candidates, score_hash, score_logits

    rows, candidates, sources, pilot, confirmation, folder, config = selected_pool(project, args)
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    if args.stage == "variant-features":
        run_features(rows, candidates, sources, pilot, confirmation, folder, config, project, gold)
        return

    import torch

    from .deberta_recovery import train_listwise

    if not torch.cuda.is_available():
        raise SystemExit("Run the variant listwise stage on the course NVIDIA GPU.")
    x, lightgbm = checked_lgb_artifact(folder, config, candidates, rows)
    train = project.rows("train")
    manifest = saved_candidates(project, args.feature_run)
    if digest([row["query_id"] for row in train]) != manifest["train_ids"]:
        raise ValueError("Use the 16,000-group feature run for the frozen training caches")
    frozen_hashes = {name: manifest["train_sources"][name] for name in PRIMARY}
    frozen = cached_sources(project, train, frozen_hashes, split="train")
    print("Mining variant negatives from the cached training-only pool", flush=True)
    train_pool = three_source_order(frozen, frozen[COLBERT], (1, 2, 1))
    pairs, verified = mine_variant_pairs(project, train, train_pool, args.train_groups)
    train_cfg = {"epochs": 2, "seed": SEED, "groups": len(pairs), "pairs_sha256": digest(pairs),
                 "negative_pool_sha256": ranking_hash(train_pool), "groups_per_batch": args.groups_per_batch,
                 "accumulation_steps": args.accumulation_steps, "learning_rate": args.learning_rate,
                 "token_budget": token_budget_config(COMPACT_LENGTH), "verified_variant_negatives": verified,
                 "max_variant_negatives_per_group": VARIANT_SLOTS, "training_sources": frozen_hashes}
    directory = folder / f"deberta-variant-{digest(train_cfg)[:20]}"
    write_json(directory / "variant-mining.json", train_cfg)
    state, loading, trainer = train_listwise(project, train, pairs, "prefix", directory, args.groups_per_batch,
                                              args.learning_rate, args.accumulation_steps,
                                              max_length=COMPACT_LENGTH, epochs=2)
    neural = np.empty(candidates.shape, dtype=np.float32)
    timing = {}
    for name, indices in (("pilot", pilot), ("confirmation", confirmation)):
        archive = directory / f"{name}-logits.npz"
        metadata = directory / f"{name}-logits.json"
        expected = {"weights_sha256": trainer["weights_sha256"], "candidates_sha256": ranking_hash(candidates[indices])}
        if metadata.is_file() and archive.is_file():
            info = read_json(metadata)
            if any(info[key] != value for key, value in expected.items()) or info["artifact_sha256"] != file_hash(archive):
                raise ValueError("Saved variant DeBERTa logits differ from the current weights or shortlist")
            with np.load(archive, allow_pickle=False) as saved:
                neural[indices] = saved["logits"]
            timing[name] = info["runtime"]
        else:
            print(f"Scoring the selected {name} shortlist at 384 tokens", flush=True)
            logits, timing[name] = score_logits(project, rows, candidates, indices, "prefix", state, 16,
                                                 max_length=COMPACT_LENGTH)
            neural[indices] = logits
            atomic_write(archive, lambda f: np.savez_compressed(f, logits=logits))
            write_json(metadata, {**expected, "artifact_sha256": file_hash(archive), "runtime": timing[name]})
    targets = candidates == gold[:, None]
    raw_z = np.stack((query_zscore(lightgbm), query_zscore(neural)), axis=-1)
    meta_x = np.concatenate((x, lightgbm[..., None], neural[..., None], raw_z), axis=-1).astype(np.float32)
    logistic = fit_logistic(raw_z[pilot], targets[pilot])
    (meta_scores,), meta_stats = lightgbm_rank(meta_x[pilot], targets[pilot], (meta_x[confirmation],),
                                              directory / "stacker.txt", overrides=META_PARAMS, rounds=META_ROUNDS)
    orders = {"lightgbm": order(candidates[confirmation], lightgbm[confirmation]),
              "deberta": order(candidates[confirmation], neural[confirmation]),
              "logistic": order(candidates[confirmation], logistic[0] + raw_z[confirmation] @ logistic[1:]),
              "stacker": order(candidates[confirmation], meta_scores)}
    metrics = {name: coverage(ranks, gold[confirmation], candidates[confirmation], depths=(10, 50))
               for name, ranks in orders.items()}
    recovery = ({name: compare_audit(args.baseline_audit, project, rows, confirmation, ranks, gold)
                 for name, ranks in orders.items()} if args.baseline_audit else None)
    report = {"shortlist": config, "training": train_cfg, "loading": loading, "weights_sha256": trainer["weights_sha256"],
              "lightgbm_scores_sha256": score_hash(lightgbm), "deberta_scores_sha256": score_hash(neural),
              "stacker": {**meta_stats, "params": META_PARAMS, "rounds": META_ROUNDS,
                          "feature_columns": [*config["feature_columns"], "lightgbm_margin", "deberta_logit",
                                              "lightgbm_z", "deberta_z"],
                          "sha256": file_hash(directory / "stacker.txt")},
              "logistic_weights": logistic.tolist(), "confirmation": metrics, "paired_recovery": recovery,
              "inference": timing, "pilot_stacker_fit_queries": len(pilot), "confirmation_queries": len(confirmation)}
    output = directory / "comparison.json"
    write_json(output, report)
    print("Variant reranking:", json.dumps({"report": str(output), **report}), flush=True)
