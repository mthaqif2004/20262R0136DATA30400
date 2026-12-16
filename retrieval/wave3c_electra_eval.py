"""Pilot-selected ELECTRA reranking and cascade comparison."""

import numpy as np

from reranking_upgrade import order

from .deberta_benchmark import TEST_QUERIES
from .score_blend import fit_logistic, query_zscore
from .wave3b_cache import fold_indices
from .wave3c_dual_reviews import feature_sets
from .wave3c_probe import count_hits
from .wave3c_shipping_audit import evaluate, neural_features


UPSTREAM_SECONDS = 2675.15
MINILM_SECONDS = 1682.93
TIME_DEPTHS = (15, 20, 25, 30, 35, 50)
CASCADE_DEPTHS = (15, 20, 25, 30, 35)
TWO_WAY_DEPTHS = (25, 30, 35, 50)


def timing(pairs, packing, scoring, loading):
    cold_pair_seconds = (packing + scoring) / pairs
    result = {}
    for k in TIME_DEPTHS:
        count = TEST_QUERIES * k * 5
        electra = count * cold_pair_seconds + loading
        alone = UPSTREAM_SECONDS + electra
        cascade = alone + MINILM_SECONDS
        result[str(k)] = {"test_pairs": count, "electra_cold_seconds": electra,
                          "electra_lightgbm_pipeline_seconds": alone, "minilm_electra_pipeline_seconds": cascade,
                          "electra_lightgbm_passes_140_min": alone <= 8400,
                          "minilm_electra_passes_140_min": cascade <= 8400}
    return {"cold_pairs_per_second_excluding_checkpoint_load": 1 / cold_pair_seconds,
            "checkpoint_load_seconds": loading, "upstream_seconds": UPSTREAM_SECONDS, "minilm_at50_seconds": MINILM_SECONDS,
            "stage4_cap_seconds": 9000, "stage4_buffered_target_seconds": 8400, "by_depth": result,
            "scope": "Project from measured dev packing and scoring throughput. Candidates selected by the cascade may have different length distributions. Clean-checkout asset I/O and live shallow-depth parity require validation."}


def standalone(ctx, slots, raw, check):
    fixed, sorted_scores = feature_sets(raw)
    target = slots == ctx.gold[:, None]
    x = np.stack([query_zscore(sorted_scores[..., i]) for i in range(5)], axis=-1)
    outputs = [np.empty(slots.shape, np.float64) for _ in range(2)]
    for fit, held, dest in [(a, b, outputs[0]) for a, b in fold_indices(ctx.pilot, 5)] + [
            (ctx.pilot, ctx.conf, outputs[0])] + [(a, b, outputs[1]) for a, b in fold_indices(np.arange(len(slots)), 5)]:
        check()
        coef = fit_logistic(x[fit], target[fit])
        dest[held] = coef[0] + x[held] @ coef[1:]
    models = {name: (value, value) for name, value in fixed.items()}
    models["sorted5_logistic"] = outputs
    splits = (("pilot_oof", ctx.pilot), ("confirmation", ctx.conf), ("pooled_dev", slice(None)))
    return {name: {key: count_hits(order(slots[idx], regular[idx]), ctx.gold[idx], (10, 20)) for key, idx in splits} | {
        "all_dev_5fold_cv": count_hits(order(slots, cv), ctx.gold, (10, 20))} for name, (regular, cv) in models.items()}


def score_options(ctx, slots, cpu, minilm, electra, check):
    single = standalone(ctx, slots, electra, check)
    two = {}
    for k in TWO_WAY_DEPTHS:
        print(f"ELECTRA + LightGBM, RRF head @{k}", flush=True)
        features = np.concatenate((cpu[:, :k], neural_features(electra[:, :k])), axis=-1)
        metrics = evaluate(ctx, features, slots[:, :k], check=check)["stage1"]
        two[str(k)] = {key: {d: value[d] for d in ("10", "20")} for key, value in metrics.items()}
    features = np.concatenate((cpu, neural_features(minilm)), axis=-1)
    cascade = evaluate(ctx, features, slots, second_review_logits=electra, depths=CASCADE_DEPTHS, check=check)
    return {"standalone_at50": single, "electra_lightgbm": two, "minilm_electra_cascade": cascade}


def shipping_decision(evaluation, projections):
    options = []
    for name, methods, timing_key in (("electra_lightgbm", evaluation["electra_lightgbm"], "electra_lightgbm_pipeline_seconds"),
            ("minilm_electra_cascade", evaluation["minilm_electra_cascade"], "minilm_electra_pipeline_seconds")):
        for method, metrics in methods.items():
            if method == "stage1":
                continue
            k = method.rsplit("@", 1)[-1]
            options.append({"method": name, "depth": int(k), "stage2_head": method, "metrics": metrics,
                            "seconds": projections["by_depth"][k][timing_key],
                            "pilot_hits": metrics["pilot_oof"]["10"]["hits"]})
    options.extend([
        {"method": "cached_minilm_deberta30_lightgbm", "depth": 30, "seconds": 8245.97, "pilot_hits": 379,
         "pooled_recall_at10": .7205, "all_dev_cv_recall_at10": .7265},
        {"method": "cached_minilm_deberta20_linear", "depth": 20, "seconds": 6950.03, "pilot_hits": 377,
         "pooled_recall_at10": .719, "all_dev_cv_recall_at10": .7235},
    ])
    ranked = sorted(options, key=lambda a: (-a["pilot_hits"], a["seconds"]))
    return {"selection_metric": "Pilot OOF Recall@10, then lower projected time",
            "best_at_most_140_minutes": next((a for a in ranked if a["seconds"] <= 8400), None),
            "fallback_at_most_125_minutes": next((a for a in ranked if a["seconds"] <= 7500), None),
            "ranked_candidates": ranked, "timing_verified_clean_checkout": False}
