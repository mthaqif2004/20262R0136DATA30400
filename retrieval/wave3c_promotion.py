"""Build a development-only CPU shortlist promoter from the four frozen rank caches."""

import argparse
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from tokenizers import Tokenizer

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import lightgbm_rank, order

from .candidate_promotion import feature_columns, listing_features, source_union, union_features
from .data import atomic_write, file_hash, read_json, write_json
from .deberta_benchmark import TEST_QUERIES
from .lexical import BM25, TOKEN, tokens
from .miss_audit import PROXY_STOP, gold_positions
from .product_clues import WORD_STOP, clues, title_words
from .score_blend import query_zscore
from .variant_reranking import BASE_PARAMS, BASE_ROUNDS
from .wave3a import Native, require
from .wave3b import NAMES
from .wave3b_cache import fold_indices
from .wave3c_audit import COLORS, FILLER, item_metric, load_inputs, recall, split_indices


WIDTHS, NUM_ROUNDS = (150, 200), 100
POOL_DEPTHS, REPORT_DEPTHS = (100, 150, 200), (10, 20, 30, 50)
SLOT_COUNT, EXPORT_HITS = 50, 1840
TRAINING_PARAMS = {**BASE_PARAMS, "lambdarank_truncation_level": 53, "num_leaves": 23,
                   "min_data_in_leaf": 48, "lambda_l2": 2.0}
RULES = ("lightgbm", "lg35_rrf15", "lg40_rrf10", "lg30_rrf20", "rank_blend_2_1", "rank_blend_1_1")
CANDIDATE_MODELS = {
    "default": TRAINING_PARAMS,
    "shallow": {**TRAINING_PARAMS, "lambdarank_truncation_level": 13, "num_leaves": 15, "min_data_in_leaf": 36},
    "regularized": {**TRAINING_PARAMS, "num_leaves": 7, "min_data_in_leaf": 65, "lambda_l2": 4.0},
}
CACHE_WEIGHTS = (0.0, 0.5, 1.0, 2.0)
STOP = FILLER | WORD_STOP | {"was", "were", "have", "has", "had", "been", "they", "their", "them",
                            "but", "when", "then", "who", "how", "what", "which", "than", "out", "can", "its"}
SIZE = re.compile(r"\bsize\s*[:=-]?\s*(xxs|xs|s|m|l|xl|xxl|\d+(?:\.5)?)\b|\b(extra large|small|medium|large)\b")
SIZE_ALIAS = {"small": "s", "medium": "m", "large": "l", "extra large": "xl"}
NATIVE_COLUMNS = ("native", "score_minus_max", "score_minus_mean", "score_zscore", "gap_to_first",
                  "gap_to_second", "has_native_score")
SNIPPET_COLUMNS = ("term_coverage", "snippet_coverage", "idf_overlap", "rare_term_hits", "phrase_hit",
                   "attribute_hits", "attribute_conflicts", "terms_missing_title_features",
                   "idf_missing_title_features")
VARIANT_COLUMNS = ("cluster_size", "anchor_rrf_rank", "anchor_title_stem_overlap", "query_attr_hits",
                   "query_attr_conflicts", "size_conflict", "pack_conflict", "color_conflict", "model_conflict",
                   "measurement_conflicts", "fewer_conflicts_than_anchor", "conflict_count_minus_anchor",
                   "attrs_in_common_with_anchor")


def usable(word):
    return (len(word) >= 3 or any(char.isdigit() for char in word)) and word not in STOP


def attrs(text):
    text = text.casefold()
    data = dict(clues(text))
    color = set(tokens(text)) & COLORS
    size = {SIZE_ALIAS.get(a or b, a or b) for a, b in SIZE.findall(text)}
    if color:
        data["color"] = color
    if size:
        data["named_size"] = size
    return data


@lru_cache(maxsize=65536)
def stem(word):
    if len(word) >= 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) >= 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def phrases(words):
    return {(a, b) for a, b in zip(words, words[1:]) if usable(a) and usable(b)}


class CatalogFeatures:
    def __init__(self, catalog):
        self.catalog = catalog
        df = Counter()
        self.fields = []
        for item in catalog:
            fields = tuple(tokens(item[key]) for key in ("title", "features", "store", "description"))
            self.fields.append(fields)
            df.update({word for words in fields for word in words if usable(word)})
        self.idf = {name: float(np.log1p((len(catalog) - n + .5) / (n + .5))) for name, n in df.items()}
        self.rare = {name for name, n in df.items() if n <= len(catalog) / 100}
        self.item = lru_cache(maxsize=None)(self.item)

    def item(self, pid):
        title, feature, store, desc = self.fields[pid]
        listing = self.catalog[pid]
        visible = {word for words in (title, feature) for word in words if usable(word)}
        terms = visible | {word for words in (store, desc) for word in words if usable(word)}
        title_stems = {stem(word) for word in title if usable(word) and word not in COLORS and word.isalpha()}
        brand = " ".join(store) if set(store) - PROXY_STOP else ""
        titles_and_features = f"{listing['title']} {listing['features']}"
        return terms, visible, phrases(title) | phrases(feature), attrs(titles_and_features), title_stems, brand


def binary_matrix(rows, n_columns):
    index, indptr = [], [0]
    for keys in rows:
        index.extend(sorted(keys))
        indptr.append(len(index))
    return csr_matrix((np.ones(len(index), dtype=np.float32), index, indptr), shape=(len(indptr) - 1, n_columns))


def window_rows(review_data, vocab, cap):
    windows, spans = [], []
    for text, offsets, starts, ends, words in review_data:
        if not len(offsets):
            continue
        start_ix = np.arange(max(1, len(offsets) - cap + 1))
        begin = offsets[start_ix, 0]
        end = offsets[np.minimum(start_ix + cap - 1, len(offsets) - 1), 1]
        first = np.searchsorted(starts, begin, side="left")
        last = np.searchsorted(ends, end, side="right")
        for p, q, lo, hi in zip(first, last, begin, end, strict=True):
            windows.append({vocab[term] for term in words[p:q] if term in vocab})
            spans.append((text, int(lo), int(hi)))
    if not windows:
        return [set()], [("", 0, 0)]
    return windows, spans


def review_features(row, products, tokenizer, catalog):
    texts = [review["text"] for review in row["reviews"]]
    review_data = []
    query_words = set()
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    for text, packed in zip(texts, encoded, strict=True):
        matches = list(TOKEN.finditer(text))
        words = [m[0].casefold() for m in matches]
        query_words.update(word for word in words if usable(word) and word in catalog.idf)
        review_data.append((text, np.asarray(packed.offsets, dtype=np.int32),
                            [m.start() for m in matches], [m.end() for m in matches], words))
    vocab = {word: i for i, word in enumerate(sorted(query_words))}
    idf = np.array([catalog.idf[word] for word in vocab], dtype=np.float32)
    product_terms = [{vocab[word] for word in terms & query_words} for terms, *_ in products]
    matrix = binary_matrix(product_terms, len(vocab)).multiply(idf).tocsr()
    result = []
    for cap in (32, 64):
        windows, spans = window_rows(review_data, vocab, cap)
        candidates = binary_matrix(windows, len(vocab))
        weights = (matrix @ candidates.T).toarray()
        best = weights.argmax(axis=1)

        @lru_cache(maxsize=None)
        def snippet(index):
            text, lo, hi = spans[index]
            part = text[lo:hi]
            return phrases(tokens(part)), attrs(part)

        cols = []
        rare = {vocab[word] for word in catalog.rare & query_words}
        for i, (window, visible) in enumerate(zip(best, (p[1] for p in products), strict=True)):
            window = int(window)
            overlap = windows[window] & product_terms[i]
            novel = overlap - {vocab[word] for word in visible & query_words}
            phrase, query_attrs = snippet(window)
            identifiers = products[i][3]
            keys = query_attrs.keys() & identifiers.keys()
            matches = sum(bool(query_attrs[key] & identifiers[key]) for key in keys)
            cols.append((len(overlap) / max(1, len(vocab)), len(overlap) / max(1, len(windows[window])),
                         weights[i, window], len(overlap & rare), bool(products[i][2] & phrase), matches,
                         len(keys) - matches, len(novel), float(idf[list(novel)].sum()) if novel else 0.0))
        result.append(np.asarray(cols, dtype=np.float32))
    return np.column_stack(result)


def sibling_features(row, products):
    n = len(products)
    vocab = {word: i for i, word in enumerate(sorted(set().union(*(p[4] for p in products))))}
    titles = binary_matrix(({vocab[word] for word in p[4]} for p in products), len(vocab))
    shared = (titles @ titles.T).toarray()
    lengths = np.asarray([len(p[4]) for p in products])
    denom = np.maximum(1, np.minimum(lengths[:, None], lengths[None, :]))
    fraction = shared / denom
    brands = np.asarray([p[5] for p in products])
    same_brand = (brands[:, None] == brands[None, :]) & (brands[:, None] != "")
    linked = ((shared >= 3) & (fraction >= .70)) | (same_brand & (shared >= 2) & (fraction >= .5))
    _, clusters = connected_components(csr_matrix(linked), directed=False)
    anchors = np.full(int(clusters.max()) + 1, n)
    np.minimum.at(anchors, clusters, np.arange(n))
    relative = anchors[clusters]
    query_attrs = attrs(" ".join(review["text"] for review in row["reviews"]))
    hits, conflicts = [], []
    for _, _, _, values, _, _ in products:
        keys = values.keys() & query_attrs.keys()
        mismatch = {key for key in keys if not (values[key] & query_attrs[key])}
        hits.append(len(keys) - len(mismatch))
        conflicts.append(mismatch)
    counts = np.asarray([len(x) for x in conflicts])
    named = ("named_size", "count", "color", "model")
    return np.column_stack((np.bincount(clusters)[clusters], relative + 1, fraction[np.arange(n), relative],
                            hits, counts, *[[key in value for value in conflicts] for key in named],
                            [len(value - set(named)) for value in conflicts], counts < counts[relative],
                            counts - counts[relative], [len(products[i][3].keys() & products[j][3].keys())
                                                        for i, j in enumerate(relative)]))


def native_features(fused, native):
    general, baseline = [], []
    for source in NAMES:
        current = native[source]
        sorting = np.argsort(current.ranks)
        ids = current.ranks[sorting]
        index = np.searchsorted(ids, fused).clip(0, len(ids) - 1)
        matched = ids[index] == fused
        scores = current.scores.astype(np.float64)
        values, mean, best = scores[sorting[index]], scores.mean(), scores.max()
        second = np.partition(scores, len(scores) - 2)[-2]
        z = (values - mean) / max(scores.std(), 1e-12)
        numeric = np.column_stack((values, values - best, values - mean, z, best - values, second - values))
        numeric[~matched] = np.nan
        general.append(np.column_stack((numeric, matched)))
        baseline.append(numeric[:, (0, 3, 4)])
    return np.column_stack(general), np.column_stack(baseline)


def build_features(rows, ranking, sources, catalog, tokenizer, *, check=lambda: None, allow_outside_union=False):
    """The same feature builder accepts unlabeled query records at inference."""
    start = perf_counter()
    listing = listing_features(catalog)
    profiles = CatalogFeatures(catalog)
    warm = perf_counter() - start
    features, legacy = [], []
    for i, (row, fused) in enumerate(zip(rows, ranking, strict=True)):
        check()
        native = {name: Native(cache.ranks[i], cache.scores[i]) for name, cache in sources.items()}
        ids, ranks, reciprocal = source_union([native[name].ranks for name in NAMES], fused if allow_outside_union else None)
        position = np.searchsorted(ids, fused)
        require(np.all(position < len(ids)) and np.array_equal(ids[position], fused), "Fused IDs outside the retriever union")
        products = [profiles.item(int(pid)) for pid in fused]
        base = np.column_stack((np.arange(1, 1 + len(fused)), union_features(row, ids, ranks, reciprocal, listing, positions=position)))
        new, old = native_features(fused, native)
        legacy.append(np.column_stack((base[:50], old[:50])).astype(np.float32))
        snippets = review_features(row, products, tokenizer, profiles)
        variants = sibling_features(row, products)
        features.append(np.column_stack((base, new, snippets, variants)).astype(np.float32))
        if (i + 1) % 500 == 0:
            print("CPU features", i + 1, "/", len(rows), f"{perf_counter() - start:.1f}s", flush=True)
    columns = ("fused_rank", *feature_columns(NAMES),
               *(f"{source}_{key}" for source in NAMES for key in NATIVE_COLUMNS),
               *(f"review{cap}_{key}" for cap in (32, 64) for key in SNIPPET_COLUMNS), *VARIANT_COLUMNS)
    features = np.stack(features)
    require(features.shape[-1] == len(columns), "Promoter feature column drift")
    return features, np.stack(legacy), columns, {"catalog_cpu_seconds": warm,
             "queries_cpu_seconds": perf_counter() - start - warm}


def ranking_metrics(ctx, ranking, depths=REPORT_DEPTHS):
    ranks = gold_positions(ranking, ctx.gold)
    return {label: {str(k): recall((ranks[idx] > 0) & (ranks[idx] <= k)) for k in depths}
            for label, idx in split_indices(ctx).items()}


def coverage_pools(ctx):
    result = {}
    for depth in POOL_DEPTHS:
        hits = np.logical_or.reduce([(cache.ranks[:, :depth] == ctx.gold[:, None]).any(1)
                                    for _, cache in ctx.native.values()])
        result[str(depth)] = {"fused": {k: v[str(depth)] for k, v in ranking_metrics(ctx, ctx.ranking, (depth,)).items()},
                              "union_per_source": {k: recall(hits[idx]) for k, idx in split_indices(ctx).items()},
                              "sources": {name: {k: v[str(depth)] for k, v in ranking_metrics(ctx, cache.ranks, (depth,)).items()}
                                          for name, (_, cache) in ctx.native.items()}}
    return result


def cross_fitted(ctx, features, candidates, params, rounds):
    target = candidates == ctx.gold[:, None]
    output = np.empty(candidates.shape, dtype=np.float64)
    diagnostic = np.empty_like(output)
    for train, held in fold_indices(ctx.pilot, 5):
        pred, _ = lightgbm_rank(features[train], target[train], (features[held],), None,
                                overrides=params, rounds=rounds)
        output[held] = pred[0]
    for number, (train, held) in enumerate(fold_indices(np.arange(len(ctx.dev)), 5), 1):
        pred, _ = lightgbm_rank(features[train], target[train], (features[held],), None,
                                overrides=params, rounds=rounds)
        diagnostic[held] = pred[0]
        print("CPU CV", candidates.shape[1], "slots", number, "/ 5", flush=True)
    return output, diagnostic, target


def promote(candidates, scores, rule):
    if rule == "lightgbm":
        return order(candidates, scores)[:, :50]
    if rule.startswith("rank_blend_"):
        left, right = map(int, rule.removeprefix("rank_blend_").split("_"))
        ranking = np.argsort(-scores, axis=1, kind="stable")
        model_rank = np.argsort(ranking, axis=1) + 1
        rrf_rank = np.arange(1, candidates.shape[1] + 1)
        return order(candidates, left / (60 + model_rank) + right / (60 + rrf_rank))[:, :50]
    take = int(rule.split("_")[0].removeprefix("lg"))
    top_lg = order(candidates, scores)[:, :take]
    result = []
    for rrf, lg in zip(candidates, top_lg, strict=True):
        output = list(dict.fromkeys([*lg, *rrf[:50]]))[:50]
        result.append(output)
    return np.asarray(result, dtype=candidates.dtype)


def paired_hits(ctx, ranking, reference, k):
    current = (ranking[:, :k] == ctx.gold[:, None]).any(1)
    prior = (reference[:, :k] == ctx.gold[:, None]).any(1)
    return {label: {"gain": int((current[idx] & ~prior[idx]).sum()), "lost": int((~current[idx] & prior[idx]).sum())}
            for label, idx in split_indices(ctx).items()}


def evaluate_rules(ctx, candidates, scores, cv):
    result = {}
    for rule in RULES:
        pilot = promote(candidates[ctx.pilot], scores[ctx.pilot], rule)
        hits = gold_positions(pilot, ctx.gold[ctx.pilot])
        values = {str(k): recall((hits > 0) & (hits <= k)) for k in REPORT_DEPTHS}
        cv_ranking = promote(candidates, cv, rule)
        result[rule] = {"pilot": values, "all_dev_cv": ranking_metrics(ctx, cv_ranking)["pooled"],
                        "pilot_tie_key": [values[str(k)]["hits"] for k in (50, 10, 20, 30)]}
    return result


def evaluate(ctx, features, legacy, columns, out, timings):
    original = order(ctx.slots, ctx.scores["baseline"]["lightgbm"])
    checkpoints = {}
    trials = {}
    for width in WIDTHS:
        x, candidates = features[:, :width], ctx.ranking[:, :width]
        scores, cv, labels = cross_fitted(ctx, x, candidates, TRAINING_PARAMS, NUM_ROUNDS)
        trials[str(width)] = evaluate_rules(ctx, candidates, scores, cv)
        checkpoints[width] = (scores, cv, labels)
    policy = max(((width, rule) for width in WIDTHS for rule in RULES),
                 key=lambda item: trials[str(item[0])][item[1]]["pilot_tie_key"])
    width, rule = policy
    print("Pilot selected", width, rule, trials[str(width)][rule]["pilot_tie_key"], flush=True)
    # Freeze one rule and pool depth before using the held confirmation split.
    inference_seconds = {}
    for current in WIDTHS:
        scores, cv, target = checkpoints[current]
        x, candidates = features[:, :current], ctx.ranking[:, :current]
        path = out / "data304-wave3c-promoter-lightgbm.txt" if current == width else None
        predictions, _ = lightgbm_rank(x[ctx.pilot], target[ctx.pilot], (), path,
                                      overrides=TRAINING_PARAMS, rounds=NUM_ROUNDS) if path is not None else (None, None)
        if predictions is None:
            (scores[ctx.conf],), _ = lightgbm_rank(x[ctx.pilot], target[ctx.pilot], (x[ctx.conf],), None,
                                                   overrides=TRAINING_PARAMS, rounds=NUM_ROUNDS)
        else:
            import lightgbm

            booster = lightgbm.Booster(model_file=str(path))
            start = perf_counter()
            full = booster.predict(x.reshape(-1, x.shape[-1]), num_threads=4).reshape(len(ctx.dev), current)
            _ = promote(candidates, full, rule)
            inference_seconds[str(current)] = perf_counter() - start
            scores[ctx.conf] = full[ctx.conf]
        for method in RULES:
            output = promote(candidates, scores, method)
            trials[str(current)][method].update(ranking_metrics(ctx, output))
            trials[str(current)][method]["vs_rrf_at50"] = paired_hits(ctx, output, ctx.slots, 50)
    # Train the original @50 feature recipe afresh without including any held query.
    legacy = np.concatenate((legacy, ctx.reviews[:, :50]), axis=-1)
    truth = ctx.slots == ctx.gold[:, None]
    diagnostic = np.empty(truth.shape, dtype=np.float64)
    for fit, held in fold_indices(np.arange(len(ctx.dev)), 5):
        (diagnostic[held],), _ = lightgbm_rank(legacy[fit], truth[fit], (legacy[held],), None,
                                             overrides=BASE_PARAMS, rounds=BASE_ROUNDS)
    selected_scores, selected_cv, _ = checkpoints[width]
    ranks = promote(ctx.ranking[:, :width], selected_scores, rule)
    cv_ranks = promote(ctx.ranking[:, :width], selected_cv, rule)
    baselines = {"rrf": ranking_metrics(ctx, ctx.slots), "wave3a_lightgbm": ranking_metrics(ctx, original)}
    baselines["rrf"]["all_dev_cv"] = baselines["rrf"]["pooled"]
    baselines["wave3a_lightgbm"]["all_dev_cv"] = ranking_metrics(ctx, order(ctx.slots, diagnostic))["pooled"]
    if width != 200:
        import lightgbm

        # Measure a width-200 booster and the same selection rule even if the pilot froze at 150.
        x = features
        target = ctx.ranking == ctx.gold[:, None]
        holdout_free = out / ".promoter-benchmark-model.txt"
        lightgbm_rank(x[ctx.pilot], target[ctx.pilot], (), holdout_free, overrides=TRAINING_PARAMS, rounds=NUM_ROUNDS)
        booster = lightgbm.Booster(model_file=str(holdout_free))
        start = perf_counter()
        full = booster.predict(x.reshape(-1, x.shape[-1]), num_threads=4).reshape(len(ctx.dev), 200)
        _ = promote(ctx.ranking, full, rule)
        inference_seconds["200"] = perf_counter() - start
        holdout_free.unlink()
    timing = {**timings, "lightgbm_and_promotion_cpu_seconds": inference_seconds}
    return (policy, ranks, cv_ranks, selected_scores, selected_cv, trials, baselines, timing)


def aligned_scores(candidates, other, raw):
    sort = np.argsort(candidates, axis=1)
    sorted_ids = np.take_along_axis(candidates, sort, axis=1)
    indices = np.asarray([a[np.searchsorted(x, y).clip(0, len(x) - 1)] for a, x, y in
                          zip(sort, sorted_ids, other, strict=True)])
    valid = np.take_along_axis(candidates, indices, axis=1) == other
    return np.where(valid, np.take_along_axis(raw, indices, axis=1), 0.0), valid


def shortlist_order(candidates, selected, scores):
    aligned, valid = aligned_scores(candidates, selected, scores)
    require(valid.all(), "Reranker saw a candidate outside its input pool")
    return order(selected, aligned)


def followup_pilot(ctx, features):
    """Compare fixed robustness settings and use an optional shallow head for ordering."""
    best = None
    summary = {}
    p = ctx.pilot
    for width in WIDTHS:
        x, candidates = features[p, :width], ctx.ranking[p, :width]
        target = candidates == ctx.gold[p, None]
        scores = {}
        for name, params in CANDIDATE_MODELS.items():
            oof = np.empty(target.shape)
            for fit, hold in fold_indices(np.arange(len(p)), 5):
                (oof[hold],), _ = lightgbm_rank(x[fit], target[fit], (x[hold],), None, overrides=params, rounds=NUM_ROUNDS)
            scores[name] = oof
        for name, score in scores.items():
            for rule in RULES:
                shortlist = promote(candidates, score, rule)
                for head in ("none", "shallow") if name != "shallow" else ("none",):
                    ranked = shortlist if head == "none" else shortlist_order(candidates, shortlist, scores[head])
                    position = gold_positions(ranked, ctx.gold[p])
                    counts = tuple(int(((position > 0) & (position <= k)).sum()) for k in (50, 10, 20, 30))
                    key = (width, name, rule, head)
                    summary["/".join(map(str, key))] = counts
                    if best is None or counts > best[0]:
                        best = counts, key, ranked, score, scores.get(head)
        print("Pilot-only screen", width, "completed. Leader:", best[:2], flush=True)
    return best, summary


def apply_followup(ctx, features, screen, result, out):
    """Read the frozen pilot receipt and evaluate the winner on confirmation and all-dev folds."""
    import lightgbm

    width, name, rule, head = screen["key"]
    key = (width, name, rule, head)
    old_count = result["trials"][str(result["selected"]["width"])][result["selected"]["rule"]]["pilot_tie_key"]
    result["followup_pilot"] = {"tested_oof_counts_in_order_50_10_20_30": screen["summary"], "winner": key,
                                "pilot_tie_key": screen["hits"], "replaced_initial_leader": screen["hits"] > old_count}
    if screen["hits"] <= old_count:
        return
    candidates = ctx.ranking[:, :width]
    x = features[:, :width]
    labels = candidates == ctx.gold[:, None]
    dest = out / "data304-wave3c-promoter-lightgbm.txt"
    ordering_dest = out / "data304-wave3c-promoter-ordering.txt"
    timing = 0

    def fit(name, oof, path):
        nonlocal timing
        scores = np.empty(labels.shape)
        cv = np.empty(labels.shape)
        scores[ctx.pilot] = oof
        for number, (train, held) in enumerate(fold_indices(np.arange(len(ctx.dev)), 5), 1):
            (cv[held],), _ = lightgbm_rank(x[train], labels[train], (x[held],), None,
                                           overrides=CANDIDATE_MODELS[name], rounds=NUM_ROUNDS)
            print("Follow-up all-dev fold", name, number, "/ 5", flush=True)
        lightgbm_rank(x[ctx.pilot], labels[ctx.pilot], (), path, overrides=CANDIDATE_MODELS[name], rounds=NUM_ROUNDS)
        booster = lightgbm.Booster(model_file=str(path))
        start = perf_counter()
        full200 = booster.predict(features.reshape(-1, features.shape[-1]), num_threads=4).reshape(len(features), 200)
        timing += perf_counter() - start
        scores[ctx.conf] = full200[ctx.conf, :width]
        return scores, cv, full200

    scores, scores_cv, full200 = fit(name, screen["score"], dest)
    ranking, ranking_cv = promote(candidates, scores, rule), promote(candidates, scores_cv, rule)
    start = perf_counter()
    benchmark_ranks = promote(ctx.ranking, full200, rule)
    timing += perf_counter() - start
    if head != "none":
        scores, scores_cv, full_order = fit(head, screen["head"], ordering_dest)
        ranking = shortlist_order(candidates, ranking, scores)
        ranking_cv = shortlist_order(candidates, ranking_cv, scores_cv)
        start = perf_counter()
        _ = shortlist_order(ctx.ranking, benchmark_ranks, full_order)
        timing += perf_counter() - start
        result["ordering_booster_path"] = str(ordering_dest)
        result["ordering_booster_sha256"] = file_hash(ordering_dest)
    require(np.array_equal(ranking[ctx.pilot], screen["rank"]), "Finalized pilot ranks differ from the frozen receipt")
    check_ranking(ranking, len(ctx.dev), 50, len(ctx.catalog))
    record = {**ranking_metrics(ctx, ranking), "all_dev_cv": ranking_metrics(ctx, ranking_cv)["pooled"],
              "vs_rrf_at50": paired_hits(ctx, ranking, ctx.slots, 50), "pilot_tie_key": screen["hits"]}
    label = f"{name}/{rule}" if head == "none" else f"{name}/{rule} + {head} order"
    result["trials"][str(width)][label] = record
    result["selected"] = {"width": width, "rule": label, "membership_rule": rule, "model": name,
                          "ordering_head": head, "selection_key": [50, 10, 20, 30]}
    result["training_params"] = CANDIDATE_MODELS[name]
    result["booster_sha256"] = file_hash(dest)
    result["cached_deberta_replay"] = cache_blend(ctx, ranking, ranking_cv, candidates, scores, scores_cv)
    times = result["cpu_timing"]
    times["lightgbm_and_promotion_cpu_seconds"] = {"200": timing}
    result["cpu_timing"] = summarize_minutes(times, len(ctx.dev))
    result["promoted_shortlist_path"] = save_shortlist(ctx, out, ranking, ranking_cv, record, width, rule)


def cache_blend(ctx, ranks, cv_ranks, candidates, scores, cv):
    neural = (query_zscore(ctx.scores["baseline"]["deberta"]) + query_zscore(ctx.scores["wave3b"]["deberta"])) / 2

    def margins(promoted, raw):
        cpu, aligned = aligned_scores(candidates, promoted, raw)
        nn, cached = aligned_scores(ctx.slots, promoted, neural)
        require(aligned.all(), "A promoted candidate is absent from its input pool")
        return query_zscore(cpu), nn, cached

    cpu, nn, cached = margins(ranks, scores)
    cv_cpu, cv_nn, _ = margins(cv_ranks, cv)
    rankings = {w: (ranks if w == 0 else order(ranks, cpu + w * nn)) for w in CACHE_WEIGHTS}
    pilot = ctx.pilot
    selected = max(CACHE_WEIGHTS, key=lambda w: int((rankings[w][pilot, :10] == ctx.gold[pilot, None]).any(1).sum()))
    result = {}
    old = order(ctx.slots, ctx.scores["baseline"]["lightgbm"])
    for w, rank in rankings.items():
        cv_rank = cv_ranks if w == 0 else order(cv_ranks, cv_cpu + w * cv_nn)
        result[str(w)] = {**{key: value["10"] for key, value in ranking_metrics(ctx, rank, (10,)).items()},
                           "all_dev_cv": ranking_metrics(ctx, cv_rank, (10,))["pooled"]["10"],
                           "vs_unblended": paired_hits(ctx, rank, ranks, 10), "vs_wave3a": paired_hits(ctx, rank, old, 10)}
    return {"selected_weight_on_pilot": selected, "fixed_weight_replays": result,
            "mean_cached_scores_per_promoted_50": float(cached.sum(1).mean()),
            "promoted_gold_with_no_deberta_score": {key: int(((ranks[idx] == ctx.gold[idx, None]) & ~cached[idx]).sum())
                                                      for key, idx in split_indices(ctx).items()},
            "method": "Both cached per-query normalized DeBERTa logits averaged. Unscored candidates keep the CPU margin. Weight zero uses the selected shortlist order."}


def determinism(ctx, replay):
    return {"cached_four_way_replayed_exactly": True, "bm25_w2_dev_cpu_replay": replay,
            "test_at200_runtime_verified": False,
            "source_rank_sha256": {n: ranking_hash(cache.ranks) for n, (_, cache) in ctx.native.items()},
            "contriever_v3_and_variants": "The exact dense implementation has deterministic Torch flags and row-ID tie breaks. Freeze checkpoint and catalog hashes, BF16 encoding, document batch size 48, nine query groups per dense batch and the exact input order. Redo both rank digests on the target L4.",
            "colbert_4k": "Hold catalog order and 64-document encoding batches, eight canonical query groups and 128-document blocks fixed. Fingerprint query IDs in order, pad partial batches to the canonical shape, remove padded rows, and freeze CUDA/runtime and the checkpoint hash. Keep FP16 MaxSim with FP32 sums and use catalog-row ties. Revalidate pilot rankings if tail padding or batching changes before freezing Stage 4 hashes.",
            "colbert_step2_evidence": "The prior 16K checkpoint saw 16 of 2,000 rank rows change on rescore. This establishes historical batch/runtime sensitivity, not the exact cause or repeatability of the 4K test run."}


def replay_bm25(ctx):
    start = perf_counter()
    index = BM25(ctx.catalog, title_weight=2)
    ranks = np.asarray([index.search(row["reviews"], 200) for row in ctx.dev], dtype=np.int32)
    cached = ctx.native["bm25-w2"][1].ranks
    return {"queries": len(ranks), "depth": 200, "rows_changed": int(np.any(ranks != cached, axis=1).sum()),
            "fresh_sha256": ranking_hash(ranks), "cached_sha256": ranking_hash(cached),
            "index_and_rank_cpu_seconds": perf_counter() - start}


def summarize_minutes(timings, count):
    features = timings["catalog_cpu_seconds"] + timings["queries_cpu_seconds"]
    infer = timings["lightgbm_and_promotion_cpu_seconds"]["200"]
    projection = timings["catalog_cpu_seconds"] + (timings["queries_cpu_seconds"] + infer) * TEST_QUERIES / count
    return {**timings, "dev_feature_cpu_seconds": features, "dev_at200_cpu_total_seconds": features + infer,
            "projected_test_at200_cpu_total_seconds": projection, "test_queries": TEST_QUERIES,
            "available_non_gpu_margin_seconds": 2400, "projected_margin_remaining_seconds": 2400 - projection,
            "method": "Catalog preparation is fixed. Per-query features and trained booster scoring scale with query count. Model training, initial retrieval, cold AWS I/O and neural scoring are separate."}


def format_recalls(metrics):
    return " / ".join(f"{metrics[str(k)]['recall']:.2%}" for k in REPORT_DEPTHS)


def markdown(result):
    width, rule = result["selected"]["width"], result["selected"]["rule"]
    chosen = result["trials"][str(width)][rule]
    baseline = result["baselines"]
    p = chosen["pooled"]
    delta = p["50"]["hits"] - baseline["rrf"]["pooled"]["50"]["hits"]
    t = result["cpu_timing"]
    report = ["# DATA304 Wave 3C Step 1 CPU shortlist promotion", "",
              f"The pilot selected **{width} → 50 with `{rule}`**. The promoter reached **{item_metric(p['50'])} Recall@50** ({delta:+d} hits vs. RRF) and **{item_metric(p['10'])} Recall@10**. The pooled target is 92.50% (1,850 hits). The export threshold is 92.00% (1,840 hits).", "",
              "The audit used CPU only (0 L4 hours). The loader decoded only the 2,000 manifest-allowlisted dev rows. All pilot scores are query-level five-fold OOF. The 1,500 confirmation queries use models fitted on the pilot. The separate 2,000-query five-fold CV is diagnostic and holds out whole query groups for each fit. It is conditional on the previously frozen retrievers and shortlist.",
              "", "## 1. Cached candidate pools and reproducibility", "",
              "The fused pools are prefixes of the frozen four-way RRF list. The union is the variable-width set from truncating each source separately.", "",
              "| Depth | Fused pilot | Fused confirmation | Fused pooled | Union pilot | Union confirmation | Union pooled |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for depth, row in result["pools"].items():
        vals = [item_metric(row[group][key]) for group in ("fused", "union_per_source") for key in ("pilot", "confirmation", "pooled")]
        report.append(f"| {depth} | " + " | ".join(vals) + " |")
    replay = result["determinism"]["bm25_w2_dev_cpu_replay"]
    report.extend(["", f"BM25-w2 changed **{replay['rows_changed']}/{replay['queries']}** dev rows on CPU recomputation. Its @200 SHA-256 was `{replay['fresh_sha256']}`. The four cached sources also reproduced the archived RRF shortlist exactly.",
                   "", "- **Contriever-v3 and variants.** " + result["determinism"]["contriever_v3_and_variants"],
                   "- **ColBERT-4K.** " + result["determinism"]["colbert_4k"],
                   "- **Test @200 verification.** Target L4 replay remains pending for the GPU ranks. " + result["determinism"]["colbert_step2_evidence"],
                   "", "## 2. CPU features", "",
                   "The catalog contains title, store, features, and description. It has no candidate reviews. Every candidate retrieves its own IDF-best 32- and 64-token windows from the five query-provided reviews. The feature matrix records query and window coverage, IDF and rare-term hits, exact content bigrams, matching and conflicting attributes, and overlap anchored in fields beyond title and features. No labels, query IDs, or label-derived candidate reviews enter the features.",
                   "", "Native score relatives use each retriever's cached top-200 distribution. Missing scores retain a presence indicator and missing values. Variant clusters use common brand and title stems or strong title-stem overlap. The first fused candidate anchors the cluster. The model sees whether the candidate has fewer explicit size, pack, color, model, or measurement conflicts with the query than that anchor.",
                   "", "## 3. LambdaRank and promotion rules", "",
                   "Each cell lists Recall@10 / @20 / @30 / @50. Selection ranked pilot OOF @50 first, then @10, @20 and @30. Quotas fill unique LGBM slots first and backfill from RRF in stable order.", "",
                   "| Rule | Pilot OOF (500) | Confirmation (1,500) | Pooled (2,000) | All-dev CV (2,000) |", "|---|---|---|---|---|"])
    highlights = [("Frozen 4-way RRF", baseline["rrf"]), ("Wave 3A LightGBM", baseline["wave3a_lightgbm"])]
    highlights.extend((f"{current} / {name}", rules[name]) for current, rules in result["trials"].items()
                      for name in dict.fromkeys(("lightgbm", "lg35_rrf15", max(RULES, key=lambda key: rules[key]["pilot_tie_key"]))))
    if rule not in RULES:
        highlights.append((f"{width} / {rule}", chosen))
    for name, metrics in highlights:
        row = [format_recalls(metrics[key]) for key in ("pilot", "confirmation", "pooled", "all_dev_cv")]
        report.append(f"| {name} | " + " | ".join(row) + " |")
    paired = chosen["vs_rrf_at50"]["pooled"]
    cached = result["cached_deberta_replay"]
    weight = str(cached["selected_weight_on_pilot"])
    blended = cached["fixed_weight_replays"][weight]
    report.extend(["", f"The selected shortlist gained **{paired['gain']}** golds and lost **{paired['lost']}** at @50 versus RRF. The full JSON records the rule and model comparisons and exact split counts.",
                   "", f"**Cached DeBERTa replay.** Pilot chose neural weight {weight}. Recall@10 was {item_metric(blended['pilot'])} pilot OOF, {item_metric(blended['confirmation'])} confirmation, {item_metric(blended['pooled'])} pooled, and {item_metric(blended['all_dev_cv'])} all-dev CV. A mean of {cached['mean_cached_scores_per_promoted_50']:.2f}/50 promoted candidates had cached logits. {cached['promoted_gold_with_no_deberta_score']['pooled']} promoted golds had only the CPU score. Fresh neural scoring may change the ranking.",
                   "", "## 4. CPU runtime and Stage 4 cap", "",
                   f"Laptop CPU took **{t['dev_feature_cpu_seconds']:.3f} s** for cold @200 features, including **{t['catalog_cpu_seconds']:.3f} s** for catalog preparation, and **{t['lightgbm_and_promotion_cpu_seconds']['200']:.3f} s** for booster prediction and promotion. At 19,858 queries, the projection is **{t['projected_test_at200_cpu_total_seconds']/60:.2f} min** of the ~40-minute non-GPU margin. That leaves **{t['projected_margin_remaining_seconds']/60:.2f} min** for the rest of that margin.",
                   "", "The projection uses laptop throughput and the archived dev candidate workload. The final clean-checkout L4 run still needs an end-to-end timing including retrieval, model and artifact load, CPU promotion, and export.", "",
                   f"The frozen pilot-trained booster and feature-column order are recorded in JSON. " +
                   (f"Promoted shortlist saved at `{result['promoted_shortlist_path']}`." if result["promoted_shortlist_path"]
                    else "The frozen dev selection fell below the 92.00% shortlist-export threshold.")])
    return "\n".join(report) + "\n"


def save_shortlist(ctx, out, ranked, cv, metrics, width, rule):
    if metrics["pooled"]["50"]["hits"] < EXPORT_HITS:
        return None
    path = out / "data304-wave3c-promoted-dev-top50.npz"
    atomic_write(path, lambda f: np.savez_compressed(f, ids=[row["query_id"] for row in ctx.dev], ranking=ranked,
        all_dev_cv_ranking=cv, pilot=ctx.pilot, confirmation=ctx.conf, sha256=ranking_hash(ranked),
        upstream_sha256=ranking_hash(ctx.ranking), depth=width, rule=rule))
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--bm25-replay", type=Path, help="Reuse a fingerprint-matched CPU BM25 replay receipt")
    parser.add_argument("--features", type=Path, help="Reuse matching timed CPU features from a prior local build")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ctx = load_inputs(args.archive)
    replay = read_json(args.bm25_replay) if args.bm25_replay else replay_bm25(ctx)
    require(replay["cached_sha256"] == ranking_hash(ctx.native["bm25-w2"][1].ranks), "BM25 replay mismatch")
    if args.features is not None:
        with np.load(args.features, allow_pickle=False) as saved:
            require(str(saved["ranking_sha"]) == ranking_hash(ctx.ranking), "CPU feature cache ranking differs")
            features, legacy, columns = saved["x"], saved["legacy"], saved["columns"].tolist()
            timings = json.loads(str(saved["timing"]))
    else:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        tokenizer.no_truncation()
        features, legacy, columns, timings = build_features(ctx.dev, ctx.ranking,
                                                            {key: value[1] for key, value in ctx.native.items()},
                                                            ctx.catalog, tokenizer)
    require(features.shape[:2] == ctx.ranking.shape and len(columns) == features.shape[-1], "Invalid CPU feature matrix")
    policy, ranked, cv, margins, cv_margins, trials, baselines, timings = evaluate(ctx, features, legacy, columns, args.out, timings)
    width, rule = policy
    check_ranking(ranked, len(ctx.dev), 50, len(ctx.catalog))
    metrics = trials[str(width)][rule]
    path = save_shortlist(ctx, args.out, ranked, cv, metrics, width, rule)
    result = {"gpu_hours": 0, "holdout_records_decoded": 0, "splits": {"pilot": 500, "confirmation": 1500, "pooled": 2000},
              "pools": coverage_pools(ctx), "determinism": determinism(ctx, replay),
              "feature_columns": columns, "training_params": TRAINING_PARAMS, "rounds": NUM_ROUNDS,
              "selected": {"width": width, "rule": rule, "selection_key": [50, 10, 20, 30]},
              "trials": trials, "baselines": baselines, "cached_deberta_replay": cache_blend(ctx, ranked, cv, ctx.ranking[:, :width], margins, cv_margins),
              "cpu_timing": summarize_minutes(timings, len(ctx.dev)), "promoted_shortlist_path": path,
              "booster_path": str(args.out / "data304-wave3c-promoter-lightgbm.txt"),
              "booster_sha256": file_hash(args.out / "data304-wave3c-promoter-lightgbm.txt"),
              "tokenizer_sha256": file_hash(args.tokenizer), "input_archive_sha256": file_hash(args.archive)}
    best, screen = followup_pilot(ctx, features)
    counts, key, rank, score, head = best
    apply_followup(ctx, features, {"hits": list(counts), "key": key, "rank": rank, "score": score,
                                  "head": head, "summary": screen}, result, args.out)
    write_json(args.out / "data304-wave3c-promotion.json", result)
    atomic_write(args.out / "data304-wave3c-promotion.md", lambda f: f.write(markdown(result).encode("utf-8")))
    print("Step 1 report:", args.out / "data304-wave3c-promotion.md", flush=True)


if __name__ == "__main__":
    main()
