"""Query-level cross-fitting and pilot selection for per-review MiniLM."""

import numpy as np

from candidate_audit import ranking_hash
from reranking_upgrade import lightgbm_rank, order

from .deberta_benchmark import TEST_QUERIES
from .score_blend import fit_logistic, query_zscore
from .variant_reranking import BASE_PARAMS, BASE_ROUNDS
from .wave3a import require
from .wave3b_cache import fold_indices
from .wave3c_dual_reviews import POOL_RULES, feature_sets
from .wave3c_probe import count_hits, promote_scores


NAMES = ("standalone", "two_way", "three_way", "four_way")
PROMOTION = ((1, 1, 0), (1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2))


def slice_fifty(ranks, raw, expected):
    require(ranks.ndim == 2 and ranks.shape[1] == 100 and raw.shape == (*ranks.shape, 5),
            "Expected five scores per candidate on the exact top-100 pool")
    require(expected.shape == (len(ranks), 50) and np.array_equal(ranks[:, :50], expected),
            "The top-50 prefix differs from the archived shortlist")
    return ranks[:, :50], raw[:, :50]


def measures(ctx, ordinary, cv, depths):
    splits = (("pilot_oof", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None)))
    return {name: count_hits(ordinary[idx], ctx.gold[idx], depths) for name, idx in splits} | {
        "all_dev_5fold_cv": count_hits(cv, ctx.gold, depths)}


def base_predict(x, target, fit, held, check, model_file=None):
    check()
    (pred,), _ = lightgbm_rank(x[fit], target[fit], (x[held],), model_file, overrides=BASE_PARAMS, rounds=BASE_ROUNDS)
    return pred


def nested_all_dev(x, target, check):
    for fit, held in fold_indices(np.arange(len(target)), 5):
        margins = np.full(target.shape, np.nan)
        for train, score in [*fold_indices(fit, 5), (fit, held)]:
            margins[score] = base_predict(x, target, train, score, check)
        yield fit, held, margins


def logistic_fit_predict(features, target, fit, held):
    coefs = fit_logistic(features[fit], target[fit])
    return coefs[0] + features[held] @ coefs[1:], coefs.tolist()


def fit_block(target, fit, held, base, fixed, neural, wave3b, wave2):
    # Margins in an outer fold come from base fits which exclude every outer-held query.
    cpu = query_zscore(base)[..., None]
    outputs, coefficients = {}, {}
    for rule in POOL_RULES:
        x = neural[rule]
        if rule == "sorted5_logistic":
            standalone, coef = logistic_fit_predict(x, target, fit, held)
            coefficients[rule] = {"standalone": coef}
        else:
            standalone = fixed[rule][held]
            coefficients[rule] = {}
        outputs[rule] = {"standalone": standalone}
        predictors = (cpu, wave3b, wave2)
        for i, name in enumerate(NAMES[1:], start=1):
            inputs = np.concatenate((x, *predictors[:i]), axis=-1)
            outputs[rule][name], coefficients[rule][name] = logistic_fit_predict(inputs, target, fit, held)
    return outputs, coefficients


def evaluate_reranking(ctx, slots, raw, x50, ordinary_base, pilot_folds, wave3b, wave2, check):
    target = slots == ctx.gold[:, None]
    fixed, sorted_scores = feature_sets(raw)
    neural = {key: query_zscore(value)[..., None] for key, value in fixed.items()}
    neural["sorted5_logistic"] = np.stack([query_zscore(sorted_scores[..., i]) for i in range(5)], axis=-1)
    wave3b, wave2 = query_zscore(wave3b)[..., None], query_zscore(wave2)[..., None]
    require(pilot_folds.shape == (5, len(ctx.pilot), slots.shape[1]), "Archived pilot folds do not align")
    ordinary, all_cv = ({rule: {name: np.empty(slots.shape, dtype=np.float64) for name in NAMES}
                         for rule in POOL_RULES} for _ in range(2))

    def score(fit, held, base, dest):
        check()
        preds, coefs = fit_block(target, fit, held, base, fixed, neural, wave3b, wave2)
        for rule, methods in preds.items():
            for name, scores in methods.items():
                dest[rule][name][held] = scores
        return coefs

    for (fit, held), pilot_base in zip(fold_indices(ctx.pilot, 5), pilot_folds, strict=True):
        margins = np.full(slots.shape, np.nan)
        margins[ctx.pilot] = pilot_base
        score(fit, held, margins, ordinary)
    coefficients = score(ctx.pilot, ctx.confirmation, ordinary_base, ordinary)
    for fit, held, margin in nested_all_dev(x50, target, check):
        score(fit, held, margin, all_cv)
    evaluated = {rule: {name: measures(ctx, order(slots, values), order(slots, all_cv[rule][name]), (10, 20))
                        for name, values in methods.items()} for rule, methods in ordinary.items()}
    selected = {name: max(POOL_RULES, key=lambda r: tuple(evaluated[r][name]["pilot_oof"][k]["hits"] for k in ("10", "20")))
                for name in NAMES}
    return {"methods": evaluated, "selected_pool_by_pilot_oof": selected,
            "selected_metrics": {name: evaluated[rule][name] for name, rule in selected.items()},
            "pilot_fitted_coefficients": {name: coefficients[rule].get(name) for name, rule in selected.items()},
            "cv_scope": "All-dev CV independently refits the base and stacker per fixed pooling rule. Selected-rule CV remains diagnostic because rule selection used the pilot."}


def evaluate_promotion(ctx, ranks, raw, features, destination, check):
    target = ranks == ctx.gold[:, None]
    pilot_base, cv = (np.empty(ranks.shape, dtype=np.float64) for _ in range(2))
    for idx, output in ((ctx.pilot, pilot_base), (np.arange(len(ranks)), cv)):
        for fit, held in fold_indices(idx, 5):
            output[held] = base_predict(features, target, fit, held, check)
    pilot_base[ctx.confirmation] = base_predict(features, target, ctx.pilot, ctx.confirmation, check, destination)
    pools, _ = feature_sets(raw)
    methods, orders = {}, {}
    for rule, logits in pools.items():
        for weights in PROMOTION:
            key = f"{rule}:{','.join(map(str, weights))}"
            standard = promote_scores(ranks, logits, pilot_base, weights)
            cv_rank = promote_scores(ranks, logits, cv, weights)
            orders[key] = (standard, cv_rank)
            methods[key] = measures(ctx, standard, cv_rank, (10, 20, 35, 50))
    selected = max(methods, key=lambda k: tuple(methods[k]["pilot_oof"][d]["hits"] for d in ("50", "35", "10")))
    return {"methods": methods, "selected_method_by_pilot_oof": selected, "selected_metrics": methods[selected],
            "rrf_control": measures(ctx, ranks, ranks, (10, 20, 35, 50)),
            "promotion_rank_sha256": ranking_hash(orders[selected][0]),
            "weights_order": ["minilm", "lightgbm", "raw_rrf"]}, *orders[selected]


def go_gates(result):
    standalone = result["selected_metrics"]["standalone"]["pooled_dev"]["10"]
    three = result["selected_metrics"]["three_way"]["pooled_dev"]["10"]
    # The experiment is fixed at 2,000 dev rows. The gates use exact hit counts.
    require(standalone["n"] == three["n"] == 2000, "Go-gates require the complete 2,000-query dev split")
    return {"beat_rrf_standalone": standalone["hits"] > 1315,
            "scale_to_heavy_backbone": standalone["hits"] >= 1380 or three["hits"] >= 1490,
            "standalone_hits": standalone["hits"], "three_way_hits": three["hits"],
            "standalone_pool_selected_on_pilot": result["selected_pool_by_pilot_oof"]["standalone"],
            "three_way_pool_selected_on_pilot": result["selected_pool_by_pilot_oof"]["three_way"]}


def project_runtime(n, pairs, packing, scoring, loading, upstream, colbert, old50, new50):
    result = {}
    lexical_dense_colbert = upstream + colbert
    for depth in (35, 50, 100):
        test_pairs = TEST_QUERIES * depth * 5
        mini = (packing + scoring) * test_pairs / pairs + loading
        for_two = lexical_dense_colbert + mini
        for_three = for_two + new50 * depth / 50
        for_four = for_three + old50 * depth / 50
        result[str(depth)] = {"test_pairs": test_pairs, "minilm_cold_seconds": mini,
            "projected_two_way_pipeline_seconds": for_two, "projected_three_way_pipeline_seconds": for_three,
            "projected_four_way_pipeline_seconds": for_four,
            "two_way_with_10min_headroom": for_two <= 8400, "three_way_with_10min_headroom": for_three <= 8400,
            "four_way_with_10min_headroom": for_four <= 8400}
    promotion = {}
    for depth in (35, 50):
        three = result["100"]["projected_two_way_pipeline_seconds"] + new50 * depth / 50
        four = three + old50 * depth / 50
        promotion[str(depth)] = {"projected_three_way_pipeline_seconds": three, "projected_four_way_pipeline_seconds": four,
                                 "three_way_with_10min_headroom": three <= 8400, "four_way_with_10min_headroom": four <= 8400}
    return {"projected_by_depth": result, "at100_promotion_then_deberta_by_slots": promotion,
            "measured_dev_queries": n, "stage4_cap_seconds": 9000,
            "upstream_planning_seconds": upstream, "cold_colbert_seconds": colbert,
            "archived_wave2_deberta_at50_seconds": old50, "archived_wave3b_deberta_at50_seconds": new50,
            "scope": "Cold estimates extrapolate measured MiniLM @100 pair throughput and add startup and archived upstream estimates. A full @100 promotion pass is charged @100. DeBERTa extrapolations above 50 slots are hypothetical. Clean-checkout run_gpu.sh integration and timing remain to be measured."}
