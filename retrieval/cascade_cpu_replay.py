"""Nested dev-only replay of Stage 4 heads and cached ELECTRA routing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from candidate_audit import ranking_hash
from reranking_upgrade import lightgbm_rank, order
from .data import file_hash, read_json, write_json
from .product_clues import title_words
from .score_blend import fit_logistic, query_zscore
from .stage4_assets import cpu_assets
from .stage4_cpu import head_features
from .wave3a import require
from .wave3b_cache import fold_indices
from .wave3c_audit import load_inputs
from .wave3c_probe import count_hits
from .wave3c_promotion import attrs
from .wave3c_shipping_audit import BOOSTER, ROUNDS, neural_features, relative


ROUTES = ((20, 10), (15, 15), (25, 10), (20, 15))
REFERENCE = 1453
RUN = "20261206T134313Z-135302"
CONTROL = (30, 0, "control")


def trees(x, y, fit, held):
    require(not np.intersect1d(fit, held).size, "Query fold overlap")
    (margins,), _ = lightgbm_rank(x[fit], y[fit], (x[held],), None,
                                  overrides={**BOOSTER, "num_threads": 1}, rounds=ROUNDS)
    return margins


def base_oof(x, y, fit, folds=5):
    result = np.zeros(y.shape, dtype=np.float64)
    for train, held in fold_indices(fit, folds):
        result[held] = trees(x, y, train, held)
    return result


def take(x, cols):
    return x[np.arange(len(cols))[:, None], cols]


def stage_two(x, margins, db, depth):
    picks = np.argsort(-margins, axis=1, kind="stable")[:, :depth]
    first, d = take(margins, picks), take(db, picks)
    return picks, first, d, head_features(take(x, picks), first, d)


def router_block(ctx, x, db, target, train, held, depths, route_depths):
    """Cross-fit stage one and the DeBERTa-only router inside one outer split."""
    base = base_oof(x, target, train)
    base[held] = trees(x, target, train, held)
    group = np.r_[train, held]
    result = {}
    for k in depths:
        picks, first, d, features = stage_two(x[group], base[group], db[group], k)
        ids = take(ctx.slots[group], picks)
        y = ids == ctx.gold[group, None]
        split = len(train)
        scores = np.full(ids.shape, np.nan)
        scores[split:] = trees(features, y, np.arange(split), np.arange(split, len(group)))
        result[k] = (picks, ids, first, d, features, y, scores)
    if route_depths:
        # When generating a router prediction for an inner-held query, even the stage-one
        # margins used to fit the router come from models that exclude that inner fold.
        for fit, val in fold_indices(train, 5):
            inner = base_oof(x, target, fit, folds=2)
            inner[val] = base[val]
            rows = np.r_[fit, val]
            for k in route_depths:
                picked, _, _, data = stage_two(x[rows], inner[rows], db[rows], k)
                labels = take(ctx.slots[rows], picked) == ctx.gold[rows, None]
                prediction = trees(data, labels, np.arange(len(fit)), np.arange(len(fit), len(rows)))
                # val's stage-one shortlist is the same as in the outer training matrix.
                loc = np.searchsorted(train, val)
                require(np.array_equal(result[k][0][loc], picked[len(fit):]), "Sequential shortlist alignment failed")
                result[k][-1][loc] = prediction
    return group, result


def electra_features(logits, route, mini, d):
    """Extract relative statistics over scored candidates only."""
    selected = take(logits, route)
    ordered = np.sort(selected, axis=-1)
    values = (selected.mean(-1), ordered[..., -1], ordered[..., -2:].mean(-1), logsumexp(selected, axis=-1))
    summary = [part for score in values for part in (score, *relative(score))]
    mini_z, d_z = query_zscore(take(mini, route)), query_zscore(take(d, route))
    e_z = query_zscore(values[-1])
    summary.extend((e_z - mini_z, e_z - d_z, np.abs(e_z - mini_z), np.abs(e_z - d_z)))
    extras = np.full((*mini.shape, len(summary) + 1), np.nan, np.float32)
    extras[..., -1] = 0
    extras[np.arange(len(route))[:, None], route] = np.stack((*summary, np.ones(route.shape)), -1)
    return extras


def sibling_features(catalog, slots, scores):
    @lru_cache(maxsize=None)
    def profile(pid):
        item = catalog[pid]
        return title_words(item["title"]), attrs(item["title"] + " " + item["features"])

    @lru_cache(maxsize=32768)
    def compare(a, b):
        left, la = profile(a)
        right, ra = profile(b)
        common = la.keys() & ra.keys()
        conflicts = {k for k in common if la[k].isdisjoint(ra[k])}
        return (len(left & right) / max(1, len(left | right)), len(conflicts), int("count" in conflicts),
                int("named_size" in conflicts), int(bool(conflicts - {"count", "named_size", "color", "model"})))

    ranking = np.argsort(-scores, axis=1, kind="stable")
    head = take(slots, ranking[:, :1]).ravel()
    shape = slots.shape
    relations = np.asarray([[compare(int(p), int(anchor)) for p in row]
                            for row, anchor in zip(slots, head, strict=True)], np.float32)
    top = take(scores, ranking[:, :2])
    return np.concatenate((relations, (top[:, :1] - scores).reshape(*shape, 1),
                           (top[:, 1:2] - scores).reshape(*shape, 1)), axis=-1)


def linear_features(first, db, static, raw_minilm, extra, columns):
    names = ("fused_rank", "source_count", "source_top10_count", "measurement_matches", "measurement_conflicts",
             "pack_conflict", "model_conflict", "query_attr_hits", "query_attr_conflicts")
    selected = [static[..., columns.index(name)] for name in names if name in columns]
    values = [first, db, logsumexp(raw_minilm, axis=-1), *selected]
    normalized = [query_zscore(np.nan_to_num(value, nan=0.)) for value in values]
    if extra is not None:
        normalized.extend((np.nan_to_num(extra[..., 20], nan=0.), extra[..., -1]))
    return np.stack(normalized, axis=-1)


def ridge(x, y, fit, held):
    train = x[fit].reshape(-1, x.shape[-1])
    values = y[fit].ravel().astype(float)
    coef = np.linalg.solve(train.T @ train + np.eye(x.shape[-1]) * len(train) * .01, train.T @ values)
    return x[held] @ coef


def member_scores(rich, linear, y, fit, held):
    coef = fit_logistic(linear[fit], y[fit])
    return np.stack([query_zscore(s) for s in (trees(rich, y, fit, held),
                     coef[0] + linear[held] @ coef[1:], ridge(linear, y, fit, held))], axis=-1)


def tune_blend(rich, linear, y, cut):
    fit, held = np.arange(cut), np.arange(cut, len(y))
    tune = member_scores(rich, linear, y, fit, held)
    candidates = ((1, 0, 0), (.75, .25, 0), (.75, 0, .25), (.5, .25, .25), (.5, .5, 0), (.5, 0, .5))
    def hits(weights):
        top = np.argsort(-(tune @ weights), axis=1, kind="stable")[:, :10]
        return int(take(y[held], top).any(1).sum())
    return max(candidates, key=hits)


def design_route(route, group, routing, x, mini, electra, columns, *, build_linear):
    kd, ke, mode = route
    picks, ids, first, d, rich, y, router = routing[kd]
    extra = None
    if ke or build_linear:
        neural = take(mini[group], picks)
    if ke:
        if mode == "sequential":
            require(np.isfinite(router).all(), "Missing cross-fitted Stage-2 ranks")
            selected = np.argsort(-router, axis=1, kind="stable")[:, :ke]
        else:
            selected = np.broadcast_to(np.arange(ke), (len(group), ke))
        extra = electra_features(take(electra[group], picks), selected, logsumexp(neural, axis=-1), d)
        rich = np.concatenate((rich, extra), axis=-1)
    lean = linear_features(first, d, take(x[group, :, :len(columns)], picks), neural, extra, columns) if build_linear else None
    return ids, rich, lean, y, router


def predict_routes(ctx, x, db, mini, electra, columns, train, held, configs):
    depths = sorted({config[0] for config in configs})
    routed = sorted({k for (k, _, mode), heads in configs.items() if mode == "sequential" or "sibling" in heads})
    group, routing = router_block(ctx, x, db, ctx.slots == ctx.gold[:, None], train, held, depths, routed)
    cut = len(train)
    fit, test = np.arange(cut), np.arange(cut, len(group))
    results, weights = {}, {}
    tune_routes = [route for route, heads in configs.items() if "ensemble" in heads]
    if tune_routes:
        calibration_train, calibration_val = fold_indices(train, 5)[0]
        tune_group, tune_data = router_block(ctx, x, db, ctx.slots == ctx.gold[:, None], calibration_train, calibration_val,
            sorted({r[0] for r in tune_routes}), sorted({r[0] for r in tune_routes if r[2] == "sequential"}))
        for route in tune_routes:
            _, rich, lean, y, _ = design_route(route, tune_group, tune_data, x, mini, electra, columns, build_linear=True)
            weights[(route, "ensemble")] = tune_blend(rich, lean, y, len(calibration_train))
    for route, heads in configs.items():
        ids, rich, lean, y, router = design_route(route, group, routing, x, mini, electra, columns, build_linear="ensemble" in heads)
        for head in heads:
            if head == "lightgbm":
                score = trees(rich, y, fit, test) if route[1] else router[test]
            elif head == "sibling":
                require(np.isfinite(router).all(), "Missing sibling comparator ranks")
                score = trees(np.concatenate((rich, sibling_features(ctx.catalog, ids, router)), axis=-1), y, fit, test)
            else:
                score = member_scores(rich, lean, y, fit, test) @ weights[(route, head)]
            results[route, head] = order(ids[test], score)[:, :10]
    return results, weights


def estimate(route):
    kd, ke, _ = route
    return 57.83 + 2.038 * kd + 2.574 * ke if ke else 118.96


def key(route, head):
    return f"D{route[0]}-E{route[1]}/{route[2]}/{head}"


def replay(ctx, x, db, mini, electra, columns, configs, *, pilot_only=False, workers=1):
    keys = [(route, head) for route, heads in configs.items() for head in heads]
    normal = {k: np.empty((len(x), 10), np.int32) for k in keys}
    cv = {k: np.empty((len(x), 10), np.int32) for k in keys}
    choices = {}
    blocks = [("pilot", *fold, normal) for fold in fold_indices(ctx.pilot, 5)]
    if not pilot_only:
        blocks += [("confirmation", ctx.pilot, ctx.conf, normal)]
        blocks += [("all_dev_cv", *fold, cv) for fold in fold_indices(np.arange(len(x)), 5)]
    def fit_block(block):
        label, train, held, output = block
        print(f"Starting {label} block ({len(train)} train, {len(held)} held)", flush=True)
        scores, weights = predict_routes(ctx, x, db, mini, electra, columns, train, held, configs)
        for k, ranking in scores.items():
            output[k][held] = ranking
        print(f"Completed {label} block ({len(held)} queries)", flush=True)
        return label, weights

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (label, weights) in enumerate(pool.map(fit_block, blocks), 1):
            choices[f"{label}-{i}"] = {key(*k): w for k, w in weights.items()}
    result = {}
    for route, head in keys:
        k = route, head
        metrics = {"pilot_oof": count_hits(normal[k][ctx.pilot], ctx.gold[ctx.pilot], (10,))["10"]}
        item = {"metrics": metrics, "minutes": estimate(route)}
        if not pilot_only:
            metrics.update(confirmation=count_hits(normal[k][ctx.conf], ctx.gold[ctx.conf], (10,))["10"],
                           pooled_dev=count_hits(normal[k], ctx.gold, (10,))["10"],
                           all_dev_cv=count_hits(cv[k], ctx.gold, (10,))["10"])
            hits = metrics["all_dev_cv"]["hits"]
            item.update(delta_hits=hits - REFERENCE, gate_passed=(hits >= 1468 and item["minutes"] <= 135)
                        or (hits >= 1475 and item["minutes"] <= 140))
        result[key(*k)] = item
    return result, choices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "features", "mini", "assets", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--electra", type=Path)
    p.add_argument("--electra-report", type=Path)
    p.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    a = p.parse_args()
    ctx = load_inputs(a.archive)
    manifest, _ = cpu_assets(a.assets)
    ids = [r["query_id"] for r in ctx.dev]
    require(file_hash(a.mini) == manifest["dev_mini_logits_sha256"], "MiniLM scores differ from archive")
    with np.load(a.mini, allow_pickle=False) as p, np.load(a.features, allow_pickle=False) as f:
        columns = f["columns"].tolist()
        require(f["ids"].tolist() == p["ids"].tolist() == ids and columns == manifest["retrieval_features"]
                and np.array_equal(ctx.slots, f["candidates"]) and np.array_equal(ctx.slots, p["candidates"][:, :50]), "Cached feature alignment differs")
        mini = p["logits"][:, :50]
        x = np.concatenate((f["features"], neural_features(mini)), axis=-1)
    db = ctx.scores["wave3b"]["deberta"]
    output = {"holdout_records_decoded": 0, "gpu_hours": 0, "incumbent_cv_hits": REFERENCE}
    if a.electra is None:
        configs = {CONTROL: ("lightgbm", "ensemble", "sibling")}
        output["results"], output["blend_weights"] = replay(ctx, x, db, mini, None, columns, configs, workers=a.workers)
    else:
        with np.load(a.electra, allow_pickle=False) as p:
            electra = p["logits"]
            require(p["ids"].tolist() == ids and np.array_equal(ctx.slots, p["candidates"])
                    and str(p["shortlist50_sha256"]) == ranking_hash(ctx.slots)
                    and electra.shape == (2000, 50, 5) and np.isfinite(electra).all(), "ELECTRA cache does not match the locked shortlist")
            output["electra_scores_sha256"] = file_hash(a.electra)
            output["electra_weights_sha256"] = str(p["weights_sha256"])
        if a.electra_report:
            report = read_json(a.electra_report)
            require(report["status"] == "complete" and RUN in report["scoring"]["score_path"]
                    and output["electra_scores_sha256"] == report["scoring"]["score_sha256"]
                    and output["electra_weights_sha256"] == report["training"]["weights"]["sha256"], "ELECTRA run receipt differs")
        output["electra_report_verified"] = a.electra_report is not None
        configs = {(kd, ke, mode): ("lightgbm",) for kd, ke in ROUTES for mode in ("parallel", "sequential")}
        pilot, _ = replay(ctx, x, db, mini, electra, columns, configs, pilot_only=True, workers=a.workers)
        best = max(configs, key=lambda route: (pilot[key(route, "lightgbm")]["metrics"]["pilot_oof"]["hits"], -estimate(route)))
        output["pilot_selected_route"] = key(best, "lightgbm")
        configs[CONTROL] = ("lightgbm", "ensemble", "sibling")
        configs[best] = ("lightgbm", "ensemble", "sibling")
        output["results"], output["blend_weights"] = replay(ctx, x, db, mini, electra, columns, configs, workers=a.workers)
    write_json(a.out, output)
    for name, result in output["results"].items():
        print(name, result)


if __name__ == "__main__":
    main()
