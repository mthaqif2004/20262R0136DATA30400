"""Per-review MiniLM packing and nested pilot-only score evaluation."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from reranking_upgrade import order

from .deberta_benchmark import COMPACT_LENGTH, TEST_QUERIES, listing_ids
from .score_blend import fit_logistic, query_zscore
from .wave3a import require
from .wave3b import NEW_BUDGET
from .wave3b_cache import fold_indices
from .wave3c_probe import count_hits, inference_probe
from .wave3c_probe_pack import PackedPairs, packed_inference


CAP = 160
NUM_REVIEWS = 5
POOL_RULES = ("max", "top2_mean", "mean", "logsumexp", "sorted5_logistic")


def pack_independent(tokenizer, rows, catalog, shortlist, check):
    size = shortlist.size * NUM_REVIEWS
    ids = np.full((size, COMPACT_LENGTH), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(size, dtype=np.int16)
    ends = np.empty_like(lengths)
    clipped = []

    @lru_cache(maxsize=None)
    def listing(pid):
        return listing_ids(tokenizer, catalog[pid], field_limits=NEW_BUDGET["listing_fields"])

    for i, (row, candidates) in enumerate(zip(rows, shortlist, strict=True)):
        check()
        reviews = [tokenizer.encode(r["text"], add_special_tokens=False) for r in row["reviews"]]
        require(len(reviews) == NUM_REVIEWS, "Exactly five supplied reviews are required")
        clipped.extend(len(r) > CAP for r in reviews)
        heads = [[tokenizer.cls_token_id, *r[:CAP], tokenizer.sep_token_id] for r in reviews]
        for j, pid in enumerate(candidates):
            tail = listing(int(pid))
            slot = (i * shortlist.shape[1] + j) * NUM_REVIEWS
            for k, head in enumerate(heads, slot):
                end = len(head) + len(tail)
                require(end <= COMPACT_LENGTH, "Single-review pair exceeds the 384-token cap")
                ids[k, :len(head)], ids[k, len(head):end] = head, tail
                ends[k], lengths[k] = len(head), end
    return PackedPairs(ids, lengths, ends), {"cap_per_review": CAP, "reviews": len(clipped),
            "reviews_truncated_at_160": int(sum(clipped)),
            "queries_with_any_review_truncated": sum(any(clipped[i:i + NUM_REVIEWS]) for i in range(0, len(clipped), NUM_REVIEWS))}


def feature_sets(scores):
    require(scores.ndim == 3 and scores.shape[-1] == NUM_REVIEWS and np.isfinite(scores).all(),
            "Expected five finite review logits per candidate")
    sorted_scores = np.sort(scores.astype(np.float64), axis=-1)[..., ::-1]
    fixed = {"max": sorted_scores[..., 0], "top2_mean": sorted_scores[..., :2].mean(-1),
             "mean": sorted_scores.mean(-1), "logsumexp": logsumexp(scores.astype(np.float64), axis=-1)}
    return fixed, sorted_scores


def metrics_for_checkpoint(shortlist, gold, scores, nested_base, deberta):
    target = shortlist == gold[:, None]
    fixed, sorted5 = feature_sets(scores)
    standalone = {**fixed, "sorted5_logistic": np.empty(target.shape, dtype=np.float64)}
    oof = {rule: {name: np.empty(target.shape, dtype=np.float64) for name in ("with_lightgbm", "with_lightgbm_and_wave3b")}
           for rule in POOL_RULES}
    normalized = {key: query_zscore(v)[..., None] for key, v in fixed.items()}
    normalized["sorted5_logistic"] = np.stack([query_zscore(sorted5[..., i]) for i in range(NUM_REVIEWS)], axis=-1)
    base_folds = fold_indices(np.arange(len(shortlist)), 5)
    require(nested_base.shape == (len(base_folds), *shortlist.shape), "Invalid archived nested LightGBM margins")
    old = query_zscore(deberta)[..., None]
    for (fit, held), base in zip(base_folds, nested_base, strict=True):
        cpu = query_zscore(base)[..., None]
        for rule, neural in normalized.items():
            if rule == "sorted5_logistic":
                w = fit_logistic(neural[fit], target[fit])
                standalone[rule][held] = w[0] + neural[held] @ w[1:]
            for key, anchors in (("with_lightgbm", (cpu,)), ("with_lightgbm_and_wave3b", (cpu, old))):
                features = np.concatenate((neural, *anchors), axis=-1)
                w = fit_logistic(features[fit], target[fit])
                oof[rule][key][held] = w[0] + features[held] @ w[1:]
    return {rule: {"standalone": count_hits(order(shortlist, standalone[rule]), gold, (10, 20)),
                   **{key: count_hits(order(shortlist, values), gold, (10, 20)) for key, values in oof[rule].items()}}
            for rule in POOL_RULES}


def test_projections(timing, load_seconds, pack_seconds, n):
    cold_pair_rate = (timing["scoring_seconds"] + pack_seconds) / (n * 50 * NUM_REVIEWS)
    return {str(depth): {"test_queries": TEST_QUERIES, "pairs": TEST_QUERIES * depth * NUM_REVIEWS,
                         "projected_total_seconds": cold_pair_rate * TEST_QUERIES * depth * NUM_REVIEWS + load_seconds}
            for depth in (50, 35)}


def score_checkpoint(torch, model, device, packed, sprint, load_seconds, pack_seconds, pilot_size):
    model.eval()
    start = perf_counter()
    batch, probe = inference_probe(torch, model, device, packed, sprint.check)
    benchmark_seconds = perf_counter() - start
    raw, timing = packed_inference(torch, model, device, torch.bfloat16, packed, batch, sprint.check, segments=True)
    return raw.reshape(pilot_size, 50, NUM_REVIEWS), {**timing, "checkpoint_load_seconds": load_seconds,
               "packing_seconds_shared_cold": pack_seconds, "batch_probe_seconds": benchmark_seconds, "batch_probe": probe,
               "cold_stage4_projection": test_projections(timing, load_seconds, pack_seconds, pilot_size)}
