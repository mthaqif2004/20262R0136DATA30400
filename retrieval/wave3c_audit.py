"""CPU-only analysis of the fixed Wave 3A/3B development artifacts."""

import argparse
import hashlib
import io
import json
import os
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from tokenizers import Tokenizer

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import lightgbm_rank, order
from retrieval_upgrade import pilot_indices

from .candidate_promotion import feature_columns
from .data import SEED, atomic_write, file_hash, read_json, write_json
from .lexical import tokens
from .miss_audit import gold_positions
from .product_clues import clues, title_words
from .score_blend import query_zscore
from .variant_reranking import BASE_PARAMS, BASE_ROUNDS, META_PARAMS, META_ROUNDS
from .wave3a import COURSE, Native, ranker_features, release_rows, require, weighted_rrf
from .wave3b import NAMES, REVIEW_FEATURES, WEIGHTS
from .wave3b_cache import fold_indices


A = "runs/wave3a-v1/20261206T010700Z-dbdf31-fix1"
B = "runs/wave3b-v1/20261206T062848Z"
MODEL_NAMES = ("wave2_deberta", "wave3b_deberta", "lightgbm")
BLENDS = ("rank_average", "ridge", "logistic", "compact_stacker")
CACHE_FILES = {NAMES[1]: "a1-contriever-v3-dev.npz", NAMES[2]: "a2-selected-colbert-dev.npz"}
COLORS = set("black white blue navy gray grey green yellow pink purple red orange brown beige ivory silver gold teal lime maroon".split())
SIZES = re.compile(r"\b(?:size\s*[:=-]?\s*(xxs|xs|s|m|l|xl|xxl|[0-9]+(?:\.5)?)\b|(small|medium|large|extra large)\b)", re.I)
FILLER = set("product item really great good nice would bought well works think used use one got get much like love easy better using perfect also little first make made just purchased recommend amazon happy pleased order received".split())
REPRO_SECONDS = 9000
TARGET_HITS = 1601


def arrays(z, path):
    with np.load(io.BytesIO(z.read(path)), allow_pickle=False) as pack:
        return dict(pack)


def load_inputs(archive):
    manifest = read_json(Path("runs/split.json"))
    ids = manifest["queries"]["dev"]
    require(len(ids) == 2000 and len(set(ids)) == 2000, "Expected 2,000 distinct development IDs")
    catalog_path = COURSE / "catalog.json"
    require(file_hash(catalog_path) == manifest["inputs"]["catalog"], "Catalog fingerprint differs")
    catalog = read_json(catalog_path)
    allowed = release_rows(COURSE / "train_gold.json", ids)
    dev = [allowed[q] for q in ids]
    items = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = np.asarray([items[row["item_id"]] for row in dev])
    pilot, conf = pilot_indices(SimpleNamespace(out=Path("runs")), dev)
    with ZipFile(archive) as z:
        a_bytes = z.read(f"{A}/report.json")
        a, b = json.loads(a_bytes), json.loads(z.read(f"{B}/report.json"))
        require(a["status"] == b["status"] == "complete" and b["wave3a_path"] == A
                and b["wave3a_report_sha256"] == hashlib.sha256(a_bytes).hexdigest(), "The run reports do not match")
        fused = arrays(z, f"{A}/a3-fused-dev.npz")
        ranking = fused["ranking"]
        check_ranking(ranking, len(ids), 200, len(catalog))
        require(fused["ids"].tolist() == ids and str(fused["split"]) == manifest["split_id"]
                and str(fused["sha256"]) == ranking_hash(ranking) and tuple(fused["sources"]) == NAMES
                and tuple(fused["weights"]) == WEIGHTS and int(fused["rrf_k"]) == 60,
                "Unexpected four-way shortlist")
        slots = ranking[:, :50]
        require(b["shortlist_sha256"] == ranking_hash(slots), "Wave 3B shortlist fingerprint differs")
        archived_scores = {}
        for phase in ("baseline", "wave3b"):
            pack = arrays(z, f"{B}/{phase}/dev-scores.npz")
            require(pack.pop("ids").tolist() == ids and np.array_equal(pack.pop("candidates"), slots),
                    f"Misaligned {phase} score rows")
            for name, values in pack.items():
                require(values.shape == slots.shape and np.isfinite(values).all(), f"Invalid {phase} {name} scores")
                hit = gold_positions(order(slots, values), gold)
                expected = b[phase]["metrics"][name]
                for split, index in (("pilot", pilot), ("confirmation", conf), ("pooled_dev", slice(None))):
                    require(recall((hit[index] > 0) & (hit[index] <= 10))["hits"] == expected[split]["hits"],
                            f"{phase} {name} score rows disagree with the reported {split} hit count")
            archived_scores[phase] = pack
        require(np.array_equal(archived_scores["baseline"]["lightgbm"], archived_scores["wave3b"]["lightgbm"]),
                "Both score archives must use the same Wave 3A LightGBM")
        frozen_base = arrays(z, f"{B}/baseline/nested-base.npz")
        require(np.array_equal(frozen_base["pilot"], pilot)
                and np.array_equal(frozen_base["base"], archived_scores["baseline"]["lightgbm"])
                and frozen_base["folds"].shape == (5, 500, 50) and np.isfinite(frozen_base["folds"]).all(),
                "Saved LightGBM nesting is misaligned")
        native = {}
        for name in NAMES:
            options = ([f"{A}/{CACHE_FILES[name]}"] if name in CACHE_FILES else
                       [f"{A}/a3-{name}-dev.npz", *[p for p in z.namelist()
                           if p.startswith("runs/step2-validation-v1/") and p.endswith(f"/{name}-native.npz")]])
            aligned = []
            for path in options:
                if path not in z.namelist():
                    continue
                pack = arrays(z, path)
                if pack["ids"].tolist() != ids:
                    continue
                raw_rank, scores = pack["ranking"], pack["native_scores"]
                check_ranking(raw_rank, len(ids), raw_rank.shape[1], len(catalog))
                require(scores.shape == raw_rank.shape and np.isfinite(scores).all()
                        and ("sha256" not in pack or str(pack["sha256"]) == ranking_hash(raw_rank)),
                        f"Invalid {name} native scores")
                aligned.append((path, Native(raw_rank, scores)))
            require(len(aligned) == 1, f"Expected one aligned native cache for {name}, found {len(aligned)}")
            native[name] = aligned[0]
        require(np.array_equal(weighted_rrf(tuple(native[n][1].ranks for n in NAMES), WEIGHTS), ranking),
                "Native rankings do not reproduce the archived four-way fusion")
        reviews = arrays(z, f"{A}/a3-review-features.npz")
        require(reviews["ids"].tolist() == ids and tuple(reviews["feature_columns"]) == REVIEW_FEATURES
                and str(reviews["sha256"]) == ranking_hash(ranking) and np.array_equal(reviews["ranking"], ranking)
                and str(reviews["weights_sha256"]) == a["arms"]["A1"]["full_checkpoint_sha256"]
                and reviews["features"].shape == (len(ids), ranking.shape[1], len(REVIEW_FEATURES))
                and np.isfinite(reviews["features"]).all(), "Saved review features do not match the four-way shortlist")
    return SimpleNamespace(dev=dev, gold=gold, pilot=pilot, conf=conf, ranking=ranking, slots=slots, catalog=catalog,
                           project=SimpleNamespace(catalog=catalog), a=a, b=b, scores=archived_scores,
                           frozen_base=frozen_base, native=native, reviews=reviews["features"])


def split_indices(ctx):
    return {"pilot": ctx.pilot, "confirmation": ctx.conf, "pooled": np.arange(len(ctx.dev))}


def recall(hits):
    return {"hits": int(hits.sum()), "n": len(hits), "recall": float(hits.mean()) if len(hits) else None}


def score_metrics(ctx, values):
    ranks = gold_positions(order(ctx.slots, values), ctx.gold)
    hit = (ranks > 0) & (ranks <= 10)
    return {key: recall(hit[idx]) for key, idx in split_indices(ctx).items()}


def mean_correlation(a, b):
    a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    keep = scale > 0
    return {"mean": float(np.mean((a[keep] * b[keep]).sum(1) / scale[keep])) if keep.any() else None,
            "defined_queries": int(keep.sum())}


def diversity(ctx, values):
    ranks = {name: order(ctx.slots, values[name])[:, :10] for name in MODEL_NAMES}
    learned_ranks = {name: rankdata(values[name], method="average", axis=1) for name in MODEL_NAMES}
    all_hits = np.column_stack([(ranks[n] == ctx.gold[:, None]).any(1) for n in MODEL_NAMES])
    result = {}
    for label, idx in split_indices(ctx).items():
        pairs = {}
        for a, b in combinations(MODEL_NAMES, 2):
            intersect = (ranks[a][idx, :, None] == ranks[b][idx, None, :]).any(2).sum(1)
            pairs[f"{a} / {b}"] = {"pearson": mean_correlation(values[a][idx], values[b][idx]),
                                     "spearman": mean_correlation(learned_ranks[a][idx], learned_ranks[b][idx]),
                                     "mean_top10_overlap": float(intersect.mean()),
                                     "mean_top10_jaccard": float((intersect / (20 - intersect)).mean())}
        count = all_hits[idx].sum(1)
        result[label] = {"pairs": pairs, "union_oracle_at10": recall(count > 0),
                         "hits_by_number_of_models": {n: int((count == n).sum()) for n in range(4)},
                         "unique_gold_hits": {name: int(((count == 1) & all_hits[idx, i]).sum())
                                              for i, name in enumerate(MODEL_NAMES)}}
    return result


def blend_arrays(slots, ranker_scores, raw_rank):
    z = np.stack([query_zscore(score) for score in ranker_scores], axis=-1)
    rank = np.stack([rankdata(-score, method="average", axis=1) for score in ranker_scores], axis=-1)
    x = np.concatenate((z, rank / slots.shape[1], raw_rank[..., None]), axis=-1).astype(np.float32)
    return z, x, -rank.mean(2)


def linear_scores(x, y, predict):
    z, target = x.reshape(-1, x.shape[-1]), y.ravel().astype(float)
    mean = z.mean(0)
    centered = z - mean
    ridge = np.linalg.solve(centered.T @ centered + np.eye(z.shape[1]) * len(z) * .01,
                            centered.T @ (target - target.mean()))

    def objective(params):
        logits = params[0] + z @ params[1:]
        err = expit(logits) - target
        return (np.mean(np.logaddexp(0, logits) - target * logits) + .005 * (params[1:] @ params[1:]),
                np.r_[err.mean(), z.T @ err / len(z) + .01 * params[1:]])

    result = minimize(objective, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B")
    require(result.success, f"Logistic optimization failed: {result.message}")
    return {"ridge": target.mean() + (predict - mean) @ ridge,
            "logistic": result.x[0] + predict @ result.x[1:]}


def fit_blends(ctx, values, base, fit, held, target):
    group = np.r_[fit, held]
    width = ctx.slots.shape[1]
    raw_rank = np.broadcast_to(np.arange(1, width + 1) / width, (len(group), width))
    z, x, average = blend_arrays(ctx.slots[group], (values[MODEL_NAMES[0]][group], values[MODEL_NAMES[1]][group], base[group]), raw_rank)
    split = len(fit)
    predictions = linear_scores(z[:split], target[fit], z[split:])
    (predictions["compact_stacker"],), _ = lightgbm_rank(x[:split], target[fit], (x[split:],), None,
                                                       overrides=META_PARAMS, rounds=META_ROUNDS)
    return {**predictions, "rank_average": average[split:]}


def refit_cv_base(ctx, x, target, fit, held):
    result = np.full(target.shape, np.nan)
    for a, b in [*fold_indices(fit, 5), (fit, held)]:
        (result[b],), _ = lightgbm_rank(x[a], target[a], (x[b],), None, overrides=BASE_PARAMS, rounds=BASE_ROUNDS)
    return result


def fit_pilot(ctx, values):
    target = ctx.slots == ctx.gold[:, None]
    scores = {name: np.empty(target.shape) for name in BLENDS}
    for (fit, held), margins in zip(fold_indices(ctx.pilot, 5), ctx.frozen_base["folds"], strict=True):
        base = np.full(target.shape, np.nan)
        base[ctx.pilot] = margins
        for name, result in fit_blends(ctx, values, base, fit, held, target).items():
            scores[name][held] = result
    pilot_hits = {name: int(np.sum((order(ctx.slots[ctx.pilot], scores[name][ctx.pilot])[:, :10]
                                   == ctx.gold[ctx.pilot, None]).any(1))) for name in BLENDS}
    selected = max(BLENDS, key=pilot_hits.__getitem__)
    for name, result in fit_blends(ctx, values, ctx.frozen_base["base"], ctx.pilot, ctx.conf, target).items():
        scores[name][ctx.conf] = result
    print("Pilot selection frozen:", selected, pilot_hits, flush=True)
    return selected, scores


def fit_experiments(ctx, values):
    target = ctx.slots == ctx.gold[:, None]
    selected, scores = fit_pilot(ctx, values)
    native = {name: saved[1] for name, saved in ctx.native.items()}
    x = ranker_features(ctx, ctx.ranking, native, NAMES, SimpleNamespace(check=lambda: None))
    x = np.concatenate((x, ctx.reviews[:, :50]), axis=-1)
    columns = ("fused_rank", *feature_columns(NAMES), *(f"{name}_{suffix}" for name in NAMES
               for suffix in ("native", "native_z", "gap_to_top1")))
    require(tuple(ctx.a["arms"]["A3"]["lightgbm_control_columns"]) == columns
            and x.shape[-1] == len(columns) + len(REVIEW_FEATURES), "Feature columns for nested CV differ")
    cv = {name: np.empty(target.shape) for name in BLENDS}
    fold_report = {name: [] for name in BLENDS}
    for number, (fit, held) in enumerate(fold_indices(np.arange(len(ctx.dev)), 5), 1):
        base = refit_cv_base(ctx, x, target, fit, held)
        for name, value in fit_blends(ctx, values, base, fit, held, target).items():
            cv[name][held] = value
            hits = (order(ctx.slots[held], value)[:, :10] == ctx.gold[held, None]).any(1)
            fold_report[name].append(recall(hits))
        print("Completed all-dev diagnostic fold", number, flush=True)
    result = {}
    for name in BLENDS:
        result[name] = {**score_metrics(ctx, scores[name]), "all_dev_outer_cv": score_metrics(ctx, cv[name])["pooled"],
                        "cv_folds": fold_report[name]}
    return selected, scores, result


def at_depths(ctx, positions, depths):
    return {label: {k: recall((positions[idx] > 0) & (positions[idx] <= k)) for k in depths}
            for label, idx in split_indices(ctx).items()}


def rank_buckets(positions, mask):
    return {name: {"top_10": int(((ranks > 0) & (ranks <= 10) & mask).sum()),
                   "11_to_20": int(((ranks >= 11) & (ranks <= 20) & mask).sum()),
                   "21_to_50": int(((ranks >= 21) & (ranks <= 50) & mask).sum()),
                   "absent": int(((ranks == 0) & mask).sum())} for name, ranks in positions.items()}


def short(text, limit=235):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def audit_review(tokenizer, reviews, gold_terms, wrong_terms):
    texts = [item["text"] for item in reviews]
    offsets = [encoding.offsets for encoding in tokenizer.encode_batch(texts, add_special_tokens=False)]
    seen, prefix = set().union(*(title_words(t) for t in texts)), set()
    for text, positions in zip(texts, offsets, strict=True):
        end = positions[min(31, len(positions) - 1)][1] if positions else 0
        prefix.update(title_words(text[:end]))
    missing = (seen - prefix) & (gold_terms - wrong_terms)
    recovered = set()
    best = (0, texts[0])
    if missing:
        for text, positions in zip(texts, offsets, strict=True):
            chosen = (0, set())
            for i in range(max(1, len(positions) - 32 + 1)):
                window = positions[i:i + 32]
                if not window:
                    continue
                excerpt = text[window[0][0]:window[-1][1]]
                words = title_words(excerpt)
                # Select on the listing's words. The removal of prefix terms is only for evaluation.
                value = len(words & gold_terms)
                if value > chosen[0]:
                    chosen = (value, words)
                if value > best[0]:
                    best = (value, excerpt)
            recovered.update(chosen[1] & missing)
    return seen, sorted(missing), sorted(recovered), short(best[1])


def variant_differences(item, other):
    title, other_title = title_words(item["title"]), title_words(other["title"])
    shared = len(title & other_title)
    store = title_words(item["store"]) - {"store", "official", "generic", "unknown", "amazon", "unbranded"}
    same_store = bool(store) and store == title_words(other["store"]) - {
        "store", "official", "generic", "unknown", "amazon", "unbranded"}
    if shared < 2 or (not same_store and 2 * shared < min(len(title), len(other_title))):
        return []
    a, b = (clues(f'{value["title"]} {value["features"]}') for value in (item, other))
    differences = sorted({("pack count" if k == "count" else "model" if k == "model" else f"measurement ({k})")
                          for k in a.keys() & b.keys() if not (a[k] & b[k])})
    colors, other_colors = title & COLORS, other_title & COLORS
    if colors and other_colors and colors.isdisjoint(other_colors):
        differences.append("color")
    size_aliases = {"small": "s", "medium": "m", "large": "l", "extra large": "xl"}
    sizes = []
    for value in (item, other):
        labels = [first or second for first, second in SIZES.findall(value["title"].casefold())]
        sizes.append({size_aliases.get(size, size) for size in labels})
    if all(sizes) and sizes[0].isdisjoint(sizes[1]):
        differences.append("named size")
    return differences


def missing_store_phrase(row, item):
    store_phrase = tokens(item["store"])
    meaningful = set(store_phrase) - {"store", "official", "generic", "unknown", "amazon", "unbranded"}
    query = " ".join(tokens(" ".join(review["text"] for review in row["reviews"])))
    return bool(meaningful) and f" {' '.join(store_phrase)} " not in f" {query} "


def miss_examples(ctx, tokenizer, positions, fused_pos, reference, masks):
    split = set(ctx.pilot.tolist())
    details = []
    for i in np.flatnonzero(np.logical_or.reduce(list(masks.values()))):
        row, item = ctx.dev[i], ctx.catalog[ctx.gold[i]]
        decoys = reference[i, :10]
        wrong = ctx.catalog[decoys[0]]
        a, b = (title_words(f'{v["title"]} {v["features"]}') - FILLER for v in (item, wrong))
        review_words, beyond, recovered, excerpt = audit_review(tokenizer, row["reviews"], a, b)
        desc = title_words(item["description"]) - FILLER
        review_clues = clues(" ".join(review["text"] for review in row["reviews"]))
        listing_clues = clues(f'{item["title"]} {item["features"]}')
        variants = []
        for pid in decoys:
            if pid != ctx.gold[i]:
                one = ctx.catalog[pid]
                differences = variant_differences(item, one)
                if differences:
                    variants.append({"title": short(one["title"], 135), "conflicts": differences})
        overlap = review_words & a
        exact = any(review_clues[key] & listing_clues[key] for key in review_clues.keys() & listing_clues.keys())
        signals = {"variant_trap": bool(variants), "review_evidence_beyond_32": bool(beyond),
                   "snippet_recovers_tail_evidence": bool(recovered),
                   "low_title_features_overlap": len(overlap) <= 2 and not exact,
                   "description_only_evidence": len((desc - a) & review_words) >= 2 and len(overlap) <= 2}
        signals["brand_or_store_phrase_missing"] = missing_store_phrase(row, item)
        main = next((key for key in ("variant_trap", "snippet_recovers_tail_evidence", "review_evidence_beyond_32",
                                    "description_only_evidence", "low_title_features_overlap") if signals[key]),
                    "unexplained_by_text_heuristics")
        details.append({"query_id": row["query_id"], "split": "pilot" if i in split else "confirmation",
                        "cohorts": [label for label, mask in masks.items() if mask[i]], "query_excerpt": excerpt,
                        "gold_title": short(item["title"], 135), "top1_decoy": short(wrong["title"], 135),
                        "fused_gold_rank": int(fused_pos[i]) or None,
                        "gold_ranks": {name: int(value[i]) or None for name, value in positions.items()},
                        "signals": [k for k, hit in signals.items() if hit], "primary_signal": main,
                        "variant_decoys": variants, "tail_only_terms": beyond,
                        "snippet_recovered_terms": recovered, "title_feature_matches": len(overlap)})
    counts = {}
    for label in masks:
        subset = [entry for entry in details if label in entry["cohorts"]]
        counts[label] = {"primary": dict(Counter(v["primary_signal"] for v in subset)),
                         "overlapping": dict(Counter(s for v in subset for s in v["signals"])),
                         "pilot_overlapping": dict(Counter(s for v in subset if v["split"] == "pilot" for s in v["signals"]))}
    selected = []
    groups = (("variant_trap", "signal"), ("snippet_recovers_tail_evidence", "signal"),
              ("low_title_features_overlap", "signal"), ("near_miss", "rank"), ("deep_miss", "rank"))
    source = sorted((v for v in details if "current_1425_blend" in v["cohorts"]), key=lambda v: v["split"] != "pilot")
    for name, key in groups:
        group = []
        for entry in source:
            rank = entry["gold_ranks"]["current_1425_blend"]
            eligible = name in entry["signals"] if key == "signal" else ((11 <= rank <= 20) if name == "near_miss" else rank >= 21)
            if eligible and all(entry["query_id"] != item["query_id"] for item in selected):
                group.append({**entry, "example_bucket": name})
        selected.extend(group[:3])
    for entry in source:
        if len(selected) == 15:
            break
        if all(entry["query_id"] != item["query_id"] for item in selected):
            selected.append({**entry, "example_bucket": entry["primary_signal"]})
    return counts, selected


def audit_misses(ctx, tokenizer, values, new_blend):
    # 341 misses refer to the prior full baseline stacker whose pilot selected it and whose pooled score was 1,425.
    reference = order(ctx.slots, ctx.scores["baseline"]["stacker_full"])
    rankings = {"lightgbm": order(ctx.slots, values["lightgbm"]), "wave3b_deberta": order(ctx.slots, values["wave3b_deberta"]),
                "current_1425_blend": reference, "wave3b_pilot_selected_full": order(ctx.slots, ctx.scores["wave3b"]["stacker_full"]),
                "new_pilot_selected_ensemble": order(ctx.slots, new_blend)}
    positions = {k: gold_positions(value, ctx.gold) for k, value in rankings.items()}
    fused_pos = gold_positions(ctx.ranking, ctx.gold)
    in_pool = (fused_pos > 0) & (fused_pos <= 50)
    masks = {key: in_pool & (positions[key] > 10) for key in ("current_1425_blend", "wave3b_deberta")}
    masks["outside_fused50"] = ~in_pool
    signals, examples = miss_examples(ctx, tokenizer, positions, fused_pos, reference, masks)
    depths = (10, 15, 20, 25, 30, 50)
    in_report = {"miss_cohorts": {name: {"n": int(mask.sum()), "rank_buckets": rank_buckets(positions, mask),
                                        "text_signals": signals[name]} for name, mask in masks.items()
                                  if name != "outside_fused50"},
                 "cascade_ceiling": {k: at_depths(ctx, ranks, depths) for k, ranks in positions.items()},
                 "examples": examples}
    source_pos = {name: gold_positions(cache.ranks, ctx.gold) for name, (_, cache) in ctx.native.items()}
    out_mask = masks["outside_fused50"]
    depth_counts = {}
    for name, ranks in source_pos.items():
        depth = ctx.native[name][1].ranks.shape[1]
        depth_counts[name] = {str(k): int(((ranks > 0) & (ranks <= k) & out_mask).sum()) if depth >= k else None
                              for k in (50, 100, 200, 500)}
    union = np.min(np.stack([np.where(v > 0, v, np.iinfo(np.int32).max) for v in source_pos.values()]), axis=0)
    out_report = {"n": int(out_mask.sum()), "individual_retrievers": depth_counts,
                  "any_retriever": {str(k): int(((union <= k) & out_mask).sum()) for k in (50, 100, 200)},
                  "outside_all_four_at200": int(((union > 200) & out_mask).sum()),
                  "missed_at_500_status": "No fingerprint-matched depth-500 cache was supplied",
                  "fused_deeper": at_depths(ctx, fused_pos, (50, 75, 100, 200)),
                  "additional_gold_from_current_outside50": {str(k): int(((fused_pos > 0) & (fused_pos <= k) & out_mask).sum())
                                                             for k in (75, 100, 200)},
                  "in_pool_missing_store_phrase_reference": recall(np.asarray([
                      missing_store_phrase(ctx.dev[i], ctx.catalog[ctx.gold[i]]) for i in np.flatnonzero(in_pool)])),
                  "text_signals": signals["outside_fused50"]}
    return in_report, out_report


def public_checkpoints():
    hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    entries = (
        ("BAAI/bge-reranker-v2-m3", "model.safetensors",
         "Public file listing. The multilingual training disclosure does not establish checkpoint-specific exclusion of Amazon QA or retrieval. Leave out of the sprint pending provenance review."),
        ("microsoft/deberta-v3-large", "pytorch_model.bin",
         "Public and explicitly ungated. The publisher lists a fill-mask backbone. A relevance head would need training and separate timing."),
        ("cross-encoder/ms-marco-electra-base", "model.safetensors",
         "Public file listing and documented MS MARCO Passage Ranking supervision. Candidate for exact revision and weight verification before a pilot."),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", "model.safetensors",
         "Existing provenance-audited MS MARCO Passage checkpoint in MODEL_PROVENANCE.md. Candidate for an inexpensive inference-only pilot."),
    )
    checkpoints = []
    for name, filename, status in entries:
        model_dir = hub / ("models--" + name.replace("/", "--")) / "snapshots"
        snapshots = sorted(p.parent.name for p in model_dir.glob(f"*/{filename}") if p.is_file())
        checkpoints.append({"model": name, "public_files": f"https://huggingface.co/{name}/tree/main",
                            "model_card": f"https://huggingface.co/{name}", "status": status,
                            "laptop_weight_snapshots": snapshots})
    return checkpoints


def plan(ctx, ensemble, selected, in_pool, out_pool):
    observed = ctx.b["wave3b"]["scoring"]
    seconds = observed["projected_test_at50_seconds"]
    dev = observed["cold_seconds"]
    reference = in_pool["cascade_ceiling"]["current_1425_blend"]
    depths = (20, 25, 30, 50)
    costs = {k: {"one_500_query_pilot_seconds_estimate": dev * 500 / 2000 * k / 50,
                 "test_seconds_same_throughput_estimate": seconds * k / 50,
                 "two_x_slower_model_test_seconds_scenario": 2 * seconds * k / 50,
                 "remaining_under_9000s_after_same_throughput_scoring": REPRO_SECONDS - seconds * k / 50,
                 "lightgbm_pilot_ceiling": in_pool["cascade_ceiling"]["lightgbm"]["pilot"][k],
                 "lightgbm_pooled_ceiling": in_pool["cascade_ceiling"]["lightgbm"]["pooled"][k],
                 "blend_pooled_ceiling_for_diagnosis": reference["pooled"][k]} for k in depths}
    pooled_at50 = out_pool["fused_deeper"]["pooled"][50]["hits"]
    known_blend = reference["pooled"][10]["hits"]
    selected_hits = ensemble[selected]["pooled"]["hits"]
    pooled_92 = 1840
    pilot_conversion = ensemble[selected]["pilot"]["hits"] / out_pool["fused_deeper"]["pilot"][50]["hits"]
    a_stage = ctx.a["stages"]
    retriever_reference = {key: a_stage[key]["seconds"] for key in ("A1.full.train_only_mining", "A1.full.train320",
                                                                      "A1.full.dev_evaluation")}
    return {"usable_l4_hours": 5.15, "protected_l4_hours": 8.0, "stage4_cap_seconds": REPRO_SECONDS,
            "strict_target_hits": TARGET_HITS, "hits_needed_over_1425": TARGET_HITS - known_blend,
            "hits_needed_over_selected_three_model_blend": TARGET_HITS - selected_hits,
            "measured_wave3b_training_seconds": ctx.b["stages"]["training.deberta_4000_updates"]["seconds"],
            "same_shortlist_needed_conversion": TARGET_HITS / pooled_at50,
            "recovery_without_loss_needed_from_selected_ensemble_in_pool_misses":
                (TARGET_HITS - selected_hits) / (pooled_at50 - selected_hits),
            "hit_recovery_without_loss_needed_from_current_in_pool_misses":
                (TARGET_HITS - known_blend) / (pooled_at50 - known_blend),
            "options": {
                "free_three_model_blend": {"l4_minutes": 0, "pilot_selected": selected,
                                           "two_full_deberta_test_scoring_seconds": seconds + ctx.b["baseline"]["scoring"]["projected_test_at50_seconds"],
                                           "observed": ensemble[selected]},
                "candidate_conditioned_review_snippets_with_frozen_reranker": {
                    "pilot_probe_timebox_l4_minutes_proposed": 15,
                    "tail_evidence_in_blend_misses": in_pool["miss_cohorts"]["current_1425_blend"]["text_signals"]["overlapping"].get("review_evidence_beyond_32", 0),
                    "tail_evidence_resurfaced_by_snippet": in_pool["miss_cohorts"]["current_1425_blend"]["text_signals"]["overlapping"].get("snippet_recovers_tail_evidence", 0),
                    "scoring_and_candidate_ceilings_by_depth": costs,
                    "model_speed_status": "Same-throughput estimates use measured Wave 3B pair rate. New layout, model and cold pipeline throughput require a pilot."},
                "retrieval_shortlist_ceiling": {"current_recall_at50": pooled_at50 / len(ctx.dev),
                    "additional_at75_or100": out_pool["additional_gold_from_current_outside50"],
                    "additional_gold_needed_to_reach_92_at50": pooled_92 - pooled_at50,
                    "fraction_of_100_slot_extra_golds_needed_to_reach_92_at50_without_losses":
                        (pooled_92 - pooled_at50) / out_pool["additional_gold_from_current_outside50"]["100"],
                    "required_conversion_at_92_retrieval_recall": TARGET_HITS / pooled_92,
                    "recall_at_92_if_pilot_conversion_held_constant": .92 * pilot_conversion,
                    "wave3a_v3_measured_reference_seconds": retriever_reference,
                    "one_retrieval_ablation_timebox_l4_minutes_proposed": 35}},
            "stage4_scope": "GPU_RUN.md specifies an inference mode with published weights and SHA-256 checks, and a separate pipeline mode that rebuilds the winner. Current run_gpu.sh has neither integrated Wave 3A/3B nor implemented infer/pipeline. A full cold run is required."}


def percent(x):
    return f"{x:.2%}"


def item_metric(x):
    return f"{percent(x['recall'])} ({x['hits']}/{x['n']})"


def md_escape(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(report):
    one, two, three, four = (report[k] for k in ("ensemble", "in_pool", "out_of_pool", "wave3c_plan"))
    options = four["options"]
    selected = one["selected_on_pilot"]
    oracle = one["diversity"]["pooled"]["union_oracle_at10"]
    parts = ["# DATA304 Wave 3C CPU diagnostic", "",
             f"The union of the three top-10 lists reaches **{item_metric(oracle)}**. The pilot selected **{selected}**, which reached **{item_metric(one['blends'][selected]['pooled'])}** pooled. Strictly exceeding 80% requires **1,601 hits**, another **{four['hits_needed_over_selected_three_model_blend']}** beyond that blend.",
             "",
             "Inputs were the completed Wave 3A and Wave 3B dev archives. CPU only (0 L4 hours). The loader decoded only the 2,000 manifest-allowlisted dev records. The 500-query pilot chose the blend. Confirmation is evaluation only in that protocol. The separate all-dev CV refits the LightGBM base and blends inside its outer folds. It diagnoses pilot sensitivity conditional on the frozen upstream rankings and checkpoints.",
             "", "## 1. Ensemble and diversity", "",
             "| Method | Pilot OOF | Confirmation | Pooled | Nested all-dev CV |", "|---|---:|---:|---:|---:|"]
    for name, metrics in one["blends"].items():
        cells = [item_metric(metrics[key]) for key in ("pilot", "confirmation", "pooled", "all_dev_outer_cv")]
        parts.append(f"| {name} | " + " | ".join(cells) + " |")
    parts.extend(["", "| Model pair | Mean within-query Pearson | Mean Spearman | Shared top 10 | Mean Jaccard |",
                  "|---|---:|---:|---:|---:|"])
    for name, vals in one["diversity"]["pooled"]["pairs"].items():
        parts.append(f"| {name} | {vals['pearson']['mean']:.3f} | {vals['spearman']['mean']:.3f} | {vals['mean_top10_overlap']:.2f}/10 | {vals['mean_top10_jaccard']:.3f} |")
    parts.extend(["", "Union oracle by split — " + ", ".join(f"{key} {item_metric(value['union_oracle_at10'])}"
                  for key, value in one["diversity"].items()) + ". Unique pooled gold hits — " + ", ".join(
                  f"{key} {value}" for key, value in one["diversity"]["pooled"]["unique_gold_hits"].items()) + ".",
                  f"The union is {TARGET_HITS - oracle['hits']} hits short of the target. A blend that reorders all 50 slots can also promote golds from below each model's top 10.",
                  "", "## 2. In-pool misses and cascade ceilings", "",
                  "The 341 misses are from the archived 1,425-hit baseline full stacker, which was selected on its pilot. The Wave 3B standalone has 472. JSON also includes the Wave 3B full stacker and the new pilot-selected ensemble.",
                  "", "| Cohort | Model | Gold @1–10 | @11–20 | @21–50 |", "|---|---|---:|---:|---:|"])
    methods = ("lightgbm", "wave3b_deberta", "current_1425_blend")
    for name, cohort in two["miss_cohorts"].items():
        for method in methods:
            rank = cohort["rank_buckets"][method]
            parts.append(f"| {name} ({cohort['n']}) | {method} | {rank['top_10']} | {rank['11_to_20']} | {rank['21_to_50']} |")
    parts.extend(["", "| Pooled cascade ceiling | @15 | @20 | @25 | @30 |", "|---|---:|---:|---:|---:|"])
    for name in ("lightgbm", "current_1425_blend", "new_pilot_selected_ensemble"):
        row = two["cascade_ceiling"][name]["pooled"]
        parts.append(f"| {name} | " + " | ".join(item_metric(row[k]) for k in (15, 20, 25, 30)) + " |")
    parts.extend(["", "| Cohort | Variant trap | Tail-only evidence | Snippet resurfaces evidence | Low title/features overlap |",
                  "|---|---:|---:|---:|---:|"])
    for name, cohort in [*two["miss_cohorts"].items(), ("outside fused 50", {"text_signals": three["text_signals"]})]:
        tally = cohort["text_signals"]["overlapping"]
        parts.append(f"| {name} | " + " | ".join(str(tally.get(key, 0)) for key in ("variant_trap",
                     "review_evidence_beyond_32", "snippet_recovers_tail_evidence", "low_title_features_overlap")) + " |")
    parts.extend(["", "Signals overlap. Store/name and title are proxies for related variants. The snippet test measures listing-matched words resurfacing in a 32-token window. Low lexical overlap is a vocabulary-gap proxy. Ranking effects require a scorer.",
                  "", "### 15 failure examples", "",
                  "Ranks are fused / LightGBM / Wave 3B DeBERTa / reference blend. Query excerpts come from the supplied dev reviews. Pilot examples come first within each category. Confirmation examples are illustrative only.", "",
                  "| Query ID and excerpt | Gold ranks | Top-1 decoy → gold | Likely failure mode |", "|---|---|---|---|"])
    for example in two["examples"]:
        rank = [example["fused_gold_rank"], *(example["gold_ranks"][k] for k in methods)]
        why = example["example_bucket"].replace("_", " ")
        if example["variant_decoys"]:
            why += ". Variant differences include " + ", ".join(example["variant_decoys"][0]["conflicts"])
        if example["snippet_recovered_terms"]:
            why += ". Tail words include " + ", ".join(example["snippet_recovered_terms"][:4])
        if example["example_bucket"] == "low_title_features_overlap":
            why += f". Only {example['title_feature_matches']} content words match the gold title or features"
        fields = (f"{example['query_id']} ({example['split']}) · {example['query_excerpt']}", "/".join(str(k) for k in rank),
                  f"{example['top1_decoy']} → {example['gold_title']}", why)
        parts.append("| " + " | ".join(map(md_escape, fields)) + " |")
    parts.extend(["", "## 3. The 234 out-of-pool misses", "",
                  "| Source | Gold @50 | @100 | @200 | @500 |", "|---|---:|---:|---:|---:|"])
    for name, counts in three["individual_retrievers"].items():
        parts.append(f"| {name} | " + " | ".join(str(counts[str(k)]) if counts[str(k)] is not None else "Unavailable"
                      for k in (50, 100, 200, 500)) + " |")
    any_source = three["any_retriever"]
    deeper = three["additional_gold_from_current_outside50"]
    store_misses = three["text_signals"]["overlapping"].get("brand_or_store_phrase_missing", 0)
    store_baseline = three["in_pool_missing_store_phrase_reference"]
    parts.extend(["", f"Any source finds **{any_source['100']} at @100** and **{any_source['200']} at @200**. **{three['outside_all_four_at200']}** are outside all four cached top-200 lists. Fused depth 75 restores **{deeper['75']}** golds, depth 100 restores **{deeper['100']}**, and depth 200 restores **{deeper['200']}**. These are candidate gains before reranking.",
                  f"The gold store phrase is absent in {store_misses}/{three['n']} out-of-pool queries and {store_baseline['hits']}/{store_baseline['n']} in-pool queries. It is an incomplete brand proxy. The table in section 2 shows how often tail evidence and low overlap occurred.",
                  "", "## 4. Quantified Wave 3C plan", "",
                  f"- **Use the free blend as the dev benchmark.** It costs zero GPU hours to replay. Both full depth-50 DeBERTa passes project to **{options['free_three_model_blend']['two_full_deberta_test_scoring_seconds']/60:.1f} minutes** for test scoring alone. At the current @50 ceiling, >80% requires converting **{percent(four['same_shortlist_needed_conversion'])}** of in-pool golds. Holding its hits fixed, the new blend would need to recover **{percent(four['recovery_without_loss_needed_from_selected_ensemble_in_pool_misses'])}** of its in-pool misses.",
                  f"- **Frozen review snippets and cascade.** The snippet heuristic resurfaces discriminative words in **{options['candidate_conditioned_review_snippets_with_frozen_reranker']['tail_evidence_resurfaced_by_snippet']}** of the 341 reference misses. Start at depth 50 with the pinned reranker to preserve the 88.30% ceiling. Its 500-query scoring pass projects to **{options['candidate_conditioned_review_snippets_with_frozen_reranker']['scoring_and_candidate_ceilings_by_depth'][50]['one_500_query_pilot_seconds_estimate']/60:.1f} minutes** at the measured rate. Allow a 15-minute L4 timebox for control and snippet scoring, loading, and parity checks. A LightGBM-only top-20 or top-25 cascade cannot reach 80% on this replay. At depth 30 the reranker would need **{percent(TARGET_HITS/two['cascade_ceiling']['lightgbm']['pooled'][30]['hits'])}** of the remaining candidates that are gold.",
                  f"- **Lift retrieval.** Getting to 92% @50 requires **{options['retrieval_shortlist_ceiling']['additional_gold_needed_to_reach_92_at50']}** new golds in 50 slots. At the free blend's pilot gold-to-hit conversion, 92% shortlist recall gives a **{percent(options['retrieval_shortlist_ceiling']['recall_at_92_if_pilot_conversion_held_constant'])}** scenario. Passing 80% at 92% @50 requires **{percent(options['retrieval_shortlist_ceiling']['required_conversion_at_92_retrieval_recall'])}** conversion. Replay top-100-to-50 promotion on CPU first. A subsequent retriever ablation has a proposed 35-minute timebox, using the prior v3 mining, training and scoring timings as a reference.",
                  "", "| Cross-encoder slots from LightGBM | Pilot candidate ceiling | Pooled candidate ceiling | Same throughput on test | 2× slower scenario |",
                  "|---|---:|---:|---:|---:|"])
    for depth, data in options["candidate_conditioned_review_snippets_with_frozen_reranker"]["scoring_and_candidate_ceilings_by_depth"].items():
        parts.append(f"| {depth} | {item_metric(data['lightgbm_pilot_ceiling'])} | {item_metric(data['lightgbm_pooled_ceiling'])} | {data['test_seconds_same_throughput_estimate']/60:.1f} min | {data['two_x_slower_model_test_seconds_scenario']/60:.1f} min |")
    parts.extend(["", f"The projections scale the measured Wave 3B packing and scoring time by candidate count. The Wave 3B training stage alone took {four['measured_wave3b_training_seconds']/60:.1f} minutes. New models and cold retrieval, download and export require timing. " + four["stage4_scope"],
                  "", "### Checkpoint availability and provenance", ""])
    for model in report["checkpoints"]:
        cache = "Local weights found." if model["laptop_weight_snapshots"] else "Full weights absent from the checked laptop Hub cache."
        parts.append(f"- **{model['model']}**. {model['status']} {cache} [Model card]({model['model_card']}) · [Files]({model['public_files']}).")
    return "\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ctx = load_inputs(args.archive)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    values = dict(zip(MODEL_NAMES, (ctx.scores["baseline"]["deberta"], ctx.scores["wave3b"]["deberta"],
                                   ctx.scores["baseline"]["lightgbm"]), strict=True))
    checks = diversity(ctx, values)
    print("Union oracle:", checks["pooled"]["union_oracle_at10"], flush=True)
    winner, scores, ensembles = fit_experiments(ctx, values)
    in_pool, out_pool = audit_misses(ctx, tokenizer, values, scores[winner])
    result = {"gpu_hours": 0, "selection": "500 pilot OOF queries only", "holdout_records_decoded": 0,
              "archive_sha256": file_hash(args.archive), "baseline_run": B, "retrieval_run": A,
              "ensemble": {"diversity": checks, "selected_on_pilot": winner, "blends": ensembles,
                           "standalone": {name: score_metrics(ctx, values[name]) for name in MODEL_NAMES}},
              "in_pool": in_pool, "out_of_pool": out_pool, "checkpoints": public_checkpoints(),
              "wave3c_plan": plan(ctx, ensembles, winner, in_pool, out_pool)}
    write_json(args.out / "data304-wave3c-audit.json", result)
    atomic_write(args.out / "data304-wave3c-audit.md", lambda f: f.write(markdown(result).encode("utf-8")))
    print("Wrote", args.out / "data304-wave3c-audit.md", flush=True)


if __name__ == "__main__":
    main()
