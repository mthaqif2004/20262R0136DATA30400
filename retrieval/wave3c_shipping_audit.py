"""CPU replay of rich stage-one rankers and a cross-fitted DeBERTa cascade."""

import argparse
import csv
import io
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from candidate_audit import ranking_hash
from reranking_upgrade import lightgbm_rank, order

from .data import file_hash, read_json, write_json
from .deberta_benchmark import TEST_QUERIES
from .score_blend import fit_logistic, query_zscore
from .wave3a import require
from .wave3b_cache import fold_indices
from .wave3c_audit import load_inputs
from .wave3c_promotion import CANDIDATE_MODELS
from .wave3c_probe import count_hits


DEPTHS = (15, 20, 25, 30)
BOOSTER = CANDIDATE_MODELS["regularized"]
ROUNDS = 100


def relative(scores):
    positions = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1) + 1
    top = np.partition(scores, -2, axis=1)[:, -2:]
    first, second = top[:, 1:2], top[:, :1]
    return (scores - first, query_zscore(scores), positions, first - scores, second - scores)


def neural_features(raw):
    sorted_scores = np.sort(raw, axis=-1)[..., ::-1]
    values = (raw.mean(-1), sorted_scores[..., 0], sorted_scores[..., -1], raw.std(-1),
              sorted_scores[..., :2].mean(-1), logsumexp(raw, axis=-1), *np.moveaxis(sorted_scores, -1, 0))
    features = [part for scores in values for part in (scores, *relative(scores))]
    return np.stack(features, axis=-1).astype(np.float32)


def fit_rank(features, labels, train, test):
    require(not np.intersect1d(train, test).size, "Training and scoring query groups overlap")
    (margins,), _ = lightgbm_rank(features[train], labels[train], (features[test],), None,
                                  overrides={**BOOSTER, "num_threads": 1}, rounds=ROUNDS)
    return margins


def evaluate(ctx, features, candidates, *, deberta=None, second_review_logits=None, depths=DEPTHS, check=lambda: None):
    n, width = candidates.shape
    labels = candidates == ctx.gold[:, None]
    require(deberta is None or second_review_logits is None, "Choose a single second-stage model")
    second = deberta if second_review_logits is None else logsumexp(second_review_logits, axis=-1)
    methods = ["stage1"]
    if second is not None:
        methods.extend(f"{method}@{k}" for k in depths for method in ("linear", "lightgbm"))
    standard = {method: np.empty_like(candidates) for method in methods}
    cv = {method: np.empty_like(candidates) for method in methods}
    pilot = fold_indices(ctx.pilot, 5)
    all_dev = fold_indices(np.arange(n), 5)
    stage1_pilot = np.empty(labels.shape, dtype=np.float64)

    def block(train, held, base, output):
        ordered = np.argsort(-base, axis=1, kind="stable")
        full = np.take_along_axis(candidates[held], ordered[held], axis=1)
        output["stage1"][held] = full
        if second is None:
            return
        # Outer-held rows never help fit either the shortlist scores or the stage-two models.
        available = np.r_[train, held]
        for k in depths:
            check()
            selected = ordered[available, :k]
            shortlist = np.take_along_axis(candidates[available], selected, axis=1)
            stage1 = np.take_along_axis(base[available], selected, axis=1)
            stage2 = np.take_along_axis(second[available], selected, axis=1)
            y = shortlist == ctx.gold[available, None]
            z = np.stack((query_zscore(stage1), query_zscore(stage2)), axis=-1)
            split = len(train)
            coef = fit_logistic(z[:split], y[:split])
            linear = coef[0] + z[split:] @ coef[1:]
            x = np.concatenate((features[available[:, None], selected], z, stage1[..., None], stage2[..., None],
                                np.stack(relative(stage2), axis=-1), np.stack(relative(stage1), axis=-1)), axis=-1)
            if second_review_logits is not None:
                x = np.concatenate((x, neural_features(second_review_logits[available[:, None], selected])), axis=-1)
            rich = fit_rank(x, y, np.arange(split), np.arange(split, len(available)))
            for method, result in (("linear", linear), ("lightgbm", rich)):
                ranked_head = order(shortlist[split:], result)
                output[f"{method}@{k}"][held] = np.column_stack((ranked_head, full[:, k:]))

    for name, folds, output in (("pilot", pilot, standard), ("all_dev", all_dev, cv)):
        for i, (train, held) in enumerate(folds, 1):
            check()
            base = np.zeros(labels.shape, dtype=np.float64)
            if second is not None:
                for fit, inner in fold_indices(train, 5):
                    check()
                    base[inner] = fit_rank(features, labels, fit, inner)
            base[held] = fit_rank(features, labels, train, held)
            if name == "pilot":
                stage1_pilot[held] = base[held]
            block(train, held, base, output)
            print(f"@{width} {name} fold {i}/5", flush=True)
    stage1_pilot[ctx.conf] = fit_rank(features, labels, ctx.pilot, ctx.conf)
    block(ctx.pilot, ctx.conf, stage1_pilot, standard)
    reports = {}
    splits = (("pilot_oof", ctx.pilot), ("confirmation", ctx.conf), ("pooled_dev", slice(None)))
    for method in methods:
        cutoffs = (10, 20, 35, 50) if method == "stage1" else (10, 20) if second_review_logits is not None else (10,)
        reports[method] = {name: count_hits(standard[method][idx], ctx.gold[idx], cutoffs) for name, idx in splits}
        reports[method]["all_dev_5fold_cv"] = count_hits(cv[method], ctx.gold, cutoffs)
    return reports


def export_proxy(ctx):
    start = perf_counter()
    n = 19858
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["query_id", *[f"item_id_{i}" for i in range(1, 11)]])
    for i in range(n):
        j = i % len(ctx.dev)
        writer.writerow([ctx.dev[j]["query_id"], *[ctx.catalog[k]["item_id"] for k in ctx.slots[j, :10]]])
    data = buffer.getvalue().encode()
    return {"seconds": perf_counter() - start, "rows": n, "bytes": len(data),
            "scope": "In-memory CSV formatting with recycled dev candidate IDs. Disk write and AWS setup are unmeasured."}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "logits", "outputs"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    ctx = load_inputs(args.archive)
    ids = [r["query_id"] for r in ctx.dev]
    with np.load(args.logits, allow_pickle=False) as pack:
        candidates, raw = pack["candidates"], pack["logits"]
        require(pack["ids"].tolist() == ids and np.array_equal(candidates, ctx.ranking[:, :100])
                and str(pack["candidates_sha256"]) == ranking_hash(candidates)
                and str(pack["shortlist50_sha256"]) == ranking_hash(ctx.slots)
                and str(pack["weights_sha256"]) == "2e466718bd05b3578791d480a1a48ea8449a7cbdda823b5e140178dcd156409c"
                and raw.shape == (2000, 100, 5) and np.isfinite(raw).all(), "Trained MiniLM scores differ from the run artifacts")
    result = {"gpu_hours": 0, "holdout_records_decoded": 0, "logits_sha256": file_hash(args.logits),
              "source_archive_sha256": file_hash(args.archive), "export_cpu_proxy": export_proxy(ctx),
              "boosting_params": BOOSTER, "boosting_rounds": ROUNDS, "test_query_count": TEST_QUERIES,
              "results": {}, "cpu_feature_timing": {}}
    for depth in (50, 100):
        path = args.outputs / f"wave3c-rich-features-at{depth}.npz"
        timing = read_json(path.with_suffix(".json"))
        require(timing["archive_sha256"] == result["source_archive_sha256"], "Wrong feature archive")
        with np.load(path, allow_pickle=False) as pack:
            require(pack["ids"].tolist() == ids and np.array_equal(pack["candidates"], candidates[:, :depth]), "Misaligned CPU features")
            lexical = pack["features"]
        start = perf_counter()
        features = np.concatenate((lexical, neural_features(raw[:, :depth])), axis=-1)
        timing["rich_minilm_features_dev_seconds"] = perf_counter() - start
        gold = candidates[:, :depth] == ctx.gold[:, None]
        # Measure a loaded CPU model separately from its offline fit.
        import tempfile
        import lightgbm

        with tempfile.TemporaryDirectory() as folder:
            model_file = Path(folder) / "timing.txt"
            lightgbm_rank(features[ctx.pilot], gold[ctx.pilot], (features[ctx.conf[:1]],), model_file,
                          overrides=BOOSTER, rounds=ROUNDS)
            start = perf_counter()
            booster = lightgbm.Booster(model_file=str(model_file))
            timing["lightgbm_load_seconds"] = perf_counter() - start
            start = perf_counter()
            booster.predict(features.reshape(-1, features.shape[-1]), num_threads=4)
            timing["lightgbm_inference_dev_seconds"] = perf_counter() - start
        result["cpu_feature_timing"][str(depth)] = timing
        result["results"][f"rich_cpu_only_at{depth}"] = evaluate(ctx, lexical, candidates[:, :depth])["stage1"]
        result["results"][f"rich_minilm_at{depth}"] = evaluate(ctx, features, candidates[:, :depth],
            deberta=ctx.scores["wave3b"]["deberta"] if depth == 50 else None)
        if depth == 50:
            second_x = np.zeros((len(ctx.dev), 30, features.shape[-1] + 14), dtype=np.float32)
            second_x[..., :features.shape[-1]] = features[:, :30]
            second_y = ctx.slots[:, :30] == ctx.gold[:, None]
            with tempfile.TemporaryDirectory() as folder:
                model_file = Path(folder) / "timing.txt"
                lightgbm_rank(second_x[ctx.pilot], second_y[ctx.pilot], (second_x[ctx.conf[:1]],), model_file,
                              overrides=BOOSTER, rounds=ROUNDS)
                start = perf_counter()
                booster = lightgbm.Booster(model_file=str(model_file))
                result["lightgbm_stage2_load_seconds"] = perf_counter() - start
                start = perf_counter()
                booster.predict(second_x.reshape(-1, second_x.shape[-1]), num_threads=4)
                result["lightgbm_stage2_dev_at30_seconds"] = perf_counter() - start
        write_json(args.outputs / "wave3c-shipping-replay.json", result)


if __name__ == "__main__":
    main()
