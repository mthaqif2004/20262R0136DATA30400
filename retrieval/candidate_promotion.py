"""Compare CPU candidate promotion methods over cached top-200 source rankings."""

import json
from functools import lru_cache
from time import perf_counter

import numpy as np

from candidate_audit import ranking_hash
from retrieval_upgrade import BM25_RUN, COLBERT, DEPTH, ORIGINAL, VARIANT, coverage, pilot_indices, pool

from .data import SEED, atomic_write, digest, file_hash, write_json
from .lexical import tokens
from .miss_audit import PROXY_STOP, cached_sources, gold_positions
from .product_clues import clues, overlap, title_words
from .score_blend import query_zscore


PRIMARY = (BM25_RUN, VARIANT, COLBERT)
DEPTHS = (35, 40, 50, 100)
RULES = {
    "flat_rrf": {"family_weight": 2, "cap_family": False, "quota_period": 0},
    "capped_equal": {"family_weight": 1, "cap_family": True, "quota_period": 0},
    "capped_variants_x2": {"family_weight": 2, "cap_family": True, "quota_period": 0},
    "capped_quota8": {"family_weight": 2, "cap_family": True, "quota_period": 8},
    "capped_quota12": {"family_weight": 2, "cap_family": True, "quota_period": 12},
}
LGB_SETTINGS = {"objective": "lambdarank", "metric": "ndcg", "lambdarank_truncation_level": 53,
                "seed": SEED, "deterministic": True, "force_col_wise": True, "device_type": "cpu",
                "num_threads": 4, "verbosity": -1, "learning_rate": 0.05, "num_leaves": 31,
                "min_data_in_leaf": 50}
LGB_ROUNDS = 100


def source_union(source_rows, extra=None):
    ids = np.unique(source_rows).astype(np.int32, copy=False)
    if extra is not None:
        ids = np.union1d(ids, extra).astype(np.int32, copy=False)
    ranks = np.zeros((len(ids), len(source_rows)), dtype=np.int16)
    for col, ranking in enumerate(source_rows):
        ranks[np.searchsorted(ids, ranking), col] = np.arange(1, len(ranking) + 1)
    scores = np.divide(1.0, 60 + ranks, where=ranks > 0, out=np.zeros(ranks.shape, dtype=np.float64))
    return ids, ranks, scores


def reserved_order(fused, sparse, colbert, period, limit):
    if not period:
        return fused[:limit]
    streams = [iter(fused), iter(sparse), iter(colbert)]
    used, output = set(), []
    for position in range(limit):
        slot = position % period
        stream = 1 if slot == period - 2 else 2 if slot == period - 1 else 0
        item = next((int(pid) for pid in streams[stream] if pid not in used), None)
        if item is None:
            item = next(int(pid) for pid in streams[0] if pid not in used)
        output.append(item)
        used.add(item)
    return output


def rule_ranks(sources, rule):
    settings = RULES[rule]
    output = []
    for source_rows in zip(*sources, strict=True):
        ids, _, scores = source_union(source_rows)
        family = scores[:, 1] * settings["family_weight"]
        if scores.shape[1] > len(PRIMARY):
            old = scores[:, len(PRIMARY):]
            if settings["cap_family"]:
                best_old = 0.8 * old.max(axis=1)
                family = np.maximum(family, best_old) + 0.25 * np.minimum(family, best_old)
            else:
                family += old.sum(axis=1)
        fused = ids[np.argsort(-(family + scores[:, 0] + scores[:, 2]), kind="stable")]
        output.append(reserved_order(fused, source_rows[0], source_rows[2], settings["quota_period"], max(DEPTHS)))
    return np.asarray(output, dtype=np.int32)


def listing_features(catalog):
    @lru_cache(maxsize=None)
    def extract(pid):
        item = catalog[pid]
        store = tokens(item["store"])
        phrase = " ".join(store) if set(store) - PROXY_STOP else ""
        identifiers = clues(f'{item["title"]} {item["features"]}')
        measurements = {name: values for name, values in identifiers.items() if name not in ("model", "count")}
        return (title_words(item["title"]), title_words(item["store"]), phrase,
                title_words(item["features"]), title_words(item["description"]), measurements,
                identifiers.get("count", set()), identifiers.get("model", set()))

    return extract


TEXT_COLUMNS = ("title_overlap", "store_overlap", "store_phrase_match", "features_overlap",
                "description_overlap", "features_only_overlap", "description_only_overlap",
                "description_field_gap", "measurement_matches", "measurement_conflicts",
                "pack_matches", "pack_conflict", "model_matches", "model_conflict")
AGREEMENT_COLUMNS = ("source_count", "source_top10_count", "source_top35_count",
                     "source_top50_count", "source_top100_count", "best_source_rank",
                     "rrf_sum", "contriever_source_count", "independent_family_count")


def feature_columns(source_names):
    names = [name.replace("-", "_").replace("/", "_") for name in source_names]
    return ([f"{metric}_{name}" for metric in ("rank", "rrf", "rrf_z") for name in names]
            + list(AGREEMENT_COLUMNS) + list(TEXT_COLUMNS))


def union_features(row, ids, ranks, scores, extract, *, positions=None):
    has_rank = ranks > 0
    rank_feature = np.where(has_rank, ranks, DEPTH + 1)
    contrievers = has_rank[:, 1].astype(np.int8) + has_rank[:, len(PRIMARY):].sum(axis=1)
    agreement = [has_rank.sum(axis=1)]
    agreement.extend((has_rank & (ranks <= depth)).sum(axis=1) for depth in (10, 35, 50, 100))
    agreement.extend((rank_feature.min(axis=1), scores.sum(axis=1), contrievers,
                      has_rank[:, 0].astype(np.int8) + has_rank[:, 2] + (contrievers > 0)))
    source_data = np.column_stack((rank_feature, scores, query_zscore(scores.T).T, *agreement))
    if positions is not None:
        ids = ids[positions]
        source_data = source_data[positions]
    text = " ".join(review["text"] for review in row["reviews"])
    words, identifiers = title_words(text), clues(text)
    store_text = f" {' '.join(tokens(text))} "
    pack, model = identifiers.get("count", set()), identifiers.get("model", set())
    measurements = {name: values for name, values in identifiers.items() if name not in ("model", "count")}
    pairs = []
    for pid in ids:
        title, store, phrase, features, description, sizes, counts, models = extract(int(pid))
        title_terms, store_terms = words & title, words & store
        visible = title_terms | store_terms
        feature_terms, desc_terms = words & features, words & description
        feature_only, desc_only = len(feature_terms - visible), len(desc_terms - visible)
        size_matches, size_conflicts = overlap(measurements, sizes)
        pack_matches, model_matches = len(pack & counts), len(model & models)
        pairs.append((len(title_terms), len(store_terms), len(phrase) >= 3 and f" {phrase} " in store_text,
                      len(feature_terms), len(desc_terms), feature_only, desc_only,
                      len(visible) <= 1 and len(feature_terms | desc_terms) >= 2,
                      size_matches, size_conflicts, pack_matches, bool(pack and counts and not pack_matches),
                      model_matches, bool(model and models and not model_matches)))
    return np.column_stack((source_data, np.asarray(pairs))).astype(np.float32)


def fit_promoter(train, sources, extract, items, names, destination):
    import lightgbm as lgb

    examples, labels, groups = [], [], []
    for row, source_rows in zip(train, zip(*sources, strict=True), strict=True):
        ids, ranks, scores = source_union(source_rows)
        target = ids == items[row["item_id"]]
        if target.any():
            examples.append(union_features(row, ids, ranks, scores, extract))
            labels.append(target)
            groups.append(len(ids))
    if not groups:
        raise ValueError("No gold products in the cached training unions")
    values, targets = np.concatenate(examples), np.concatenate(labels).astype(np.int8)
    del examples, labels
    dataset = lgb.Dataset(values, label=targets, group=groups, feature_name=feature_columns(names))
    booster = lgb.train(LGB_SETTINGS, dataset, num_boost_round=LGB_ROUNDS)
    atomic_write(destination, lambda stream: stream.write(booster.model_to_string().encode("utf-8")))
    return booster, {"train_groups": len(groups), "candidate_pairs": sum(groups), "sha256": file_hash(destination)}


def learned_ranks(rows, sources, extract, booster, indices):
    output = []
    for start in range(0, len(indices), 32):
        candidates, examples = [], []
        for i in indices[start:start + 32]:
            ids, ranks, scores = source_union([ranking[i] for ranking in sources])
            candidates.append(ids)
            examples.append(union_features(rows[i], ids, ranks, scores, extract))
        predictions = booster.predict(np.concatenate(examples), num_threads=LGB_SETTINGS["num_threads"])
        if not np.isfinite(predictions).all():
            raise ValueError("Promoter produced a nonfinite candidate score")
        offset = 0
        for ids in candidates:
            values = predictions[offset:offset + len(ids)]
            output.append(ids[np.argsort(-values, kind="stable")[:max(DEPTHS)]])
            offset += len(ids)
    return np.asarray(output, dtype=np.int32)


def combined_coverage(per_split, queries):
    total = {}
    for depth in map(str, DEPTHS):
        items = [part[depth] for part in per_split.values()]
        hits = sum(item["hits"] for item in items)
        total[depth] = {"hits": hits, "recall": hits / queries, "gained": sum(item["gained"] for item in items),
                        "lost": sum(item["lost"] for item in items)}
    return total


def promotion_pilot(project, train, manifest):
    start = perf_counter()
    rows = project.rows("dev")
    pilot, confirmation = pilot_indices(project, rows)
    dev_sources = cached_sources(project, rows, manifest["dev_sources"], split="dev")
    train_sources = cached_sources(project, train, manifest["train_sources"], split="train")
    incumbent = pool(dev_sources, manifest["retrieval_weights"])[:, :max(DEPTHS)]
    if ranking_hash(incumbent) != manifest["dev_pool"]:
        raise ValueError("Cached sources do not reproduce the incumbent dev rankings")
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    splits = {"pilot": pilot, "confirmation": confirmation}
    config = {"split": project.split_id, "seed": SEED, "train_ids": manifest["train_ids"],
              "train_sources": manifest["train_sources"], "dev_sources": manifest["dev_sources"],
              "incumbent_sha256": manifest["dev_pool"], "rules": RULES, "lightgbm_settings": LGB_SETTINGS,
              "lightgbm_rounds": LGB_ROUNDS, "selection_depth_order": [40, 35, 50, 100]}
    folder = project.out / "candidate-promotion-v1" / digest(config)[:16]
    extract = listing_features(project.catalog)
    baseline = {k: coverage(incumbent[v], gold[v], incumbent[v], depths=DEPTHS) for k, v in splits.items()}
    results, outputs = {}, {}

    for label, names in (("three_sources", PRIMARY), ("five_sources", (*PRIMARY, *ORIGINAL))):
        print(f"Evaluating {label}: {', '.join(names)}", flush=True)
        source_arrays = [dev_sources[name] for name in names]
        train_arrays = [train_sources[name] for name in names]
        pilot_rules = {rule: rule_ranks([ranks[pilot] for ranks in source_arrays], rule) for rule in RULES}
        pilot_metrics = {rule: coverage(ranking, gold[pilot], incumbent[pilot], depths=DEPTHS)
                         for rule, ranking in pilot_rules.items()}
        best = max((rule for rule, settings in RULES.items() if settings["cap_family"]),
                   key=lambda rule: tuple(pilot_metrics[rule][str(depth)]["hits"]
                                          for depth in config["selection_depth_order"]))
        rules = {"flat_rrf": "flat_rrf", "selected_cap_or_quota": best}
        if label == "five_sources":
            rules["fixed_three_source_rule"] = results["three_sources"]["selected_rule"]
        ranks = {kind: {"pilot": pilot_rules[rule],
                        "confirmation": rule_ranks([source[confirmation] for source in source_arrays], rule)}
                 for kind, rule in rules.items()}
        print(f"Fitting {label} LightGBM promoter on {len(train):,} cached training queries", flush=True)
        booster, training = fit_promoter(train, train_arrays, extract, project.items, names, folder / f"{label}.txt")
        ranks["lightgbm"] = {key: learned_ranks(rows, source_arrays, extract, booster, indices)
                             for key, indices in splits.items()}
        metrics = {kind: {key: coverage(parts[key], gold[indices], incumbent[indices], depths=DEPTHS)
                          for key, indices in splits.items()} for kind, parts in ranks.items()}
        oracle = {}
        for key, indices in splits.items():
            hits = np.logical_or.reduce([gold_positions(source[indices], gold[indices]) > 0 for source in source_arrays])
            oracle[key] = {"hits": int(hits.sum()), "recall": float(hits.mean())}
        results[label] = {"sources": names, "union_top200_oracle": oracle, "selected_rule": best,
                          "pilot_rules": pilot_metrics, "selected_methods": metrics, "lightgbm_training": training,
                          "full_dev_diagnostic": {kind: combined_coverage(values, len(rows))
                                                  for kind, values in metrics.items()},
                          "feature_columns": feature_columns(names)}
        outputs[label] = ranks

    legacy = {}
    for kind, five_kind in (("same_capped_rule", "fixed_three_source_rule"), ("lightgbm", "lightgbm")):
        three = "selected_cap_or_quota" if kind == "same_capped_rule" else kind
        legacy[kind] = {key: coverage(outputs["five_sources"][five_kind][key], gold[indices],
                                      outputs["three_sources"][three][key], depths=DEPTHS)
                        for key, indices in splits.items()}
    rank_artifact = {}
    for label, kinds in outputs.items():
        for kind, parts in kinds.items():
            combined = np.empty_like(incumbent)
            for key, indices in splits.items():
                combined[indices] = parts[key]
            rank_artifact[f"{label}__{kind}"] = combined
    atomic_write(folder / "dev-rankings.npz", lambda stream: np.savez_compressed(
        stream, ids=[row["query_id"] for row in rows], **rank_artifact))
    report = {
        "configuration": config, "source_score_definition": "RRF proxy 1/(60+rank), absent=0; z-scored within query union",
        "pilot_queries": len(pilot), "confirmation_queries": len(confirmation), "incumbent": baseline,
        "incumbent_full_dev": combined_coverage(baseline, len(rows)),
        **results, "legacy_sources_vs_three": legacy, "ranking_sha256": {k: ranking_hash(v) for k, v in rank_artifact.items()},
        "seconds": round(perf_counter() - start, 2),
    }
    destination = folder / "comparison.json"
    write_json(destination, report)
    quick = {label: {kind: values["confirmation"] for kind, values in result["selected_methods"].items()}
             for label, result in results.items()}
    print("CPU candidate promotion:", json.dumps({
        "report": str(destination), "incumbent_full_dev": report["incumbent_full_dev"], "confirmation": quick,
        "selected_rules": {label: result["selected_rule"] for label, result in results.items()},
        "legacy_sources_vs_three": {kind: values["confirmation"] for kind, values in legacy.items()},
        "seconds": report["seconds"],
    }), flush=True)
