"""Wave 3A retrieval-only sprint. All fitting and selection use train or pilot data."""

import argparse
import json
import mmap
import random
import re
import signal
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import order
from retrieval_upgrade import BM25_RUN, COLBERT, VARIANT, cached_rank, coverage

from . import lexical
from .candidate_promotion import feature_columns, listing_features, source_union, union_features
from .colbert_mixed import three_source_order
from .colbert_tuning import fit as train_colbert
from .colbert_tuning import mixed_examples
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .miss_audit import cached_sources
from .product_clues import negative_pools
from .score_blend import query_zscore
from .variant_reranking import cross_fitted_scores, selected_pool


RUNS = Path("runs")
COURSE = Path("project_release/project_release")
FEATURE_RUN = RUNS / "reranking-upgrade-v1/98498822fceb19930300"
SELECTED = RUNS / "retrieval-upgrade-v1/colbert-fusion-replay-v1/cbf13413b87efab5fb70"
ARCHIVED_COLBERT = RUNS / "retrieval-upgrade-v1/colbert-mixed-v1/ca9c2ce20fe14572b32f"
VARIANT_CHECKPOINT = RUNS / "retrieval-upgrade-v1/variants/checkpoint"
RECORD = re.compile(rb'\{\s*"query_id"\s*:\s*"([A-Za-z0-9_-]+)"')
CONTRIEVER_V3 = "contriever-v3"
DEPTH = 200
METRICS = (10, 40, 50, 100)
REVIEW_FEATURES = ("max_review_sim", "top2_mean_review_sim", "min_review_sim", "review_sim_std")


class BudgetReached(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Sprint:
    def __init__(self, output, minutes, started, started_at):
        self.output = output
        self.started = started
        self.minutes = minutes
        self.deadline = started + 60 * minutes
        self.report = {"start_utc": started_at, "budget_minutes": minutes, "stages": {}, "arms": {}}

    def save(self):
        write_json(self.output / "report.json", self.report)

    def check(self):
        if perf_counter() >= self.deadline - 30:
            raise BudgetReached("Reached the Wave 3A budget boundary")

    @contextmanager
    def stage(self, name):
        self.check()
        entry = self.report["stages"][name] = {"start_utc": utc_now(), "status": "running"}
        start = perf_counter()
        self.save()
        print("BEGIN", name, entry["start_utc"], flush=True)
        try:
            yield
            entry["status"] = "complete"
        except BaseException:
            entry["status"] = "interrupted"
            raise
        finally:
            seconds = perf_counter() - start
            entry.update(end_utc=utc_now(), seconds=round(seconds, 3), l4_minutes=round(seconds / 60, 6))
            self.save()
            print("END", name, entry["end_utc"], entry["seconds"], "seconds",
                  entry["l4_minutes"], "L4 minutes", entry["status"], flush=True)

    def finish(self):
        elapsed = perf_counter() - self.started
        self.report.update(end_utc=utc_now(), elapsed_seconds=round(elapsed, 3),
                           l4_minutes=round(elapsed / 60, 6))
        self.save()
        print("L4_END", self.report["end_utc"], self.report["elapsed_seconds"], "seconds",
              self.report["l4_minutes"], "L4 minutes", flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def release_rows(path, ids):
    """Scan record headers and decode only explicitly allowlisted train and dev records."""
    wanted = set(ids)
    selected = {}
    decoder = json.JSONDecoder()
    require(len(wanted) == len(ids), "Repeated query ID in the allowed portions of the split")
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as contents:
        header = None
        for next_header in RECORD.finditer(contents):
            if header is not None:
                save_release_row(contents, header, next_header.start(), wanted, selected, decoder)
            header = next_header
        if header is not None:
            save_release_row(contents, header, len(contents), wanted, selected, decoder)
    require(selected.keys() == wanted, "Course release does not match the allowed split IDs")
    return selected


def save_release_row(contents, header, end, wanted, selected, decoder):
    query = header.group(1).decode("ascii")
    if query not in wanted:
        return
    row, _ = decoder.raw_decode(contents[header.start():end].decode("utf-8"))
    require(row["query_id"] == query and query not in selected and len(row["reviews"]) == 5,
            "Invalid allowed course record")
    selected[query] = row


def inputs():
    manifest = read_json(RUNS / "split.json")
    split = manifest["queries"]
    require(len(split["train"]) == 16000 and len(split["dev"]) == 2000, "Unexpected split sizes")
    catalog_file = COURSE / "catalog.json"
    require(file_hash(catalog_file) == manifest["inputs"]["catalog"], "Catalog fingerprint mismatch")
    catalog = read_json(catalog_file)
    allowed = release_rows(COURSE / "train_gold.json", split["train"] + split["dev"])
    rows = {name: [allowed[q] for q in split[name]] for name in ("train", "dev")}
    items = {item["item_id"]: i for i, item in enumerate(catalog)}
    project = SimpleNamespace(out=RUNS, rows=rows.__getitem__, catalog=catalog, items=items,
                              split_id=manifest["split_id"], hashes=manifest["inputs"])
    _, _, dev_sources, pilot, confirmation, _, config = selected_pool(
        project, SimpleNamespace(shortlist_run=SELECTED, colbert_run=ARCHIVED_COLBERT))
    feature = read_json(FEATURE_RUN / "candidates.json")
    require(feature["inputs"] == project.hashes and feature["split"] == project.split_id
            and feature["train_ids"] == digest(split["train"]), "Training cache manifest mismatch")
    train_source_hashes = {name: feature["train_sources"][name] for name in (BM25_RUN, VARIANT, COLBERT)}
    train_sources = cached_sources(project, rows["train"], train_source_hashes, split="train")
    with np.load(SELECTED / "selected-dev.npz", allow_pickle=False) as saved:
        baseline = saved["ranking"]
    gold = np.asarray([items[row["item_id"]] for row in rows["dev"]])
    archived = read_json(ARCHIVED_COLBERT / "comparison.json")
    return SimpleNamespace(project=project, train=rows["train"], dev=rows["dev"], train_sources=train_sources,
                           dev_sources=dev_sources, pilot=pilot, confirmation=confirmation, gold=gold,
                           baseline=baseline, selected=config, archived=archived, train_hashes=train_source_hashes)


def weighted_rrf(source_rows, weights, depth=DEPTH):
    result = []
    for group in zip(*source_rows, strict=True):
        ids, _, reciprocal = source_union(group)
        # Keep the incumbent addition order for the exact 1:2:1 recipe.
        scores = weights[1] * reciprocal[:, 1] + weights[0] * reciprocal[:, 0]
        for i in range(2, len(weights)):
            scores += weights[i] * reciprocal[:, i]
        result.append(ids[np.argsort(-scores, kind="stable")[:depth]])
    return np.asarray(result, dtype=np.int32)


def compare_splits(ranking, gold, pilot, confirmation, control, depths=METRICS):
    return {
        "pilot": coverage(ranking[pilot], gold[pilot], control[pilot], depths=depths),
        "confirmation": coverage(ranking[confirmation], gold[confirmation], control[confirmation], depths=depths),
        "pooled_dev": coverage(ranking, gold, control, depths=depths),
    }


def split_standalone(ranking, gold, control):
    return coverage(ranking, gold, control, depths=(10, 40, 50))


def interleave(pilot_part, confirmation_part, ctx):
    result = np.empty((len(ctx.dev), *pilot_part.shape[1:]), dtype=pilot_part.dtype)
    result[ctx.pilot] = pilot_part
    result[ctx.confirmation] = confirmation_part
    return result


@dataclass
class Native:
    ranks: np.ndarray
    scores: np.ndarray


def score_with_native(project, rows, module, score, original_ranks=None):
    scores = np.empty((len(rows), DEPTH), dtype=np.float32)
    issued = 0
    select = module.top_indices

    def gather(values, depth):
        nonlocal issued
        ranked = select(values, depth)
        ids = ranked if original_ranks is None else original_ranks[issued]
        scores[issued] = values[ids]
        issued += 1
        return ranked

    with patch.object(module, "top_indices", gather):
        ranks = np.asarray(score(), dtype=np.int32)
    check_ranking(ranks, len(rows), DEPTH, len(project.catalog))
    require(issued == len(rows) and np.isfinite(scores).all(), "Native score rows are invalid")
    return Native(ranks if original_ranks is None else original_ranks, scores)


def save_native(path, rows, result, config):
    atomic_write(path, lambda stream: np.savez_compressed(
        stream, ids=[r["query_id"] for r in rows], ranking=result.ranks, native_scores=result.scores,
        sha256=ranking_hash(result.ranks), config=json.dumps(config, sort_keys=True)))


def step2_native(ctx, scorer):
    reports = sorted((RUNS / "step2-validation-v1").glob("l4-*/report.json"),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    for report_path in reports:
        report = read_json(report_path)
        if report.get("status") != "complete" or scorer not in report.get("native_cache", {}):
            continue
        path = report_path.parent / f"{scorer}-native.npz"
        expected = ctx.dev_sources[scorer]
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as saved:
            scores = saved["native_scores"]
            if (saved["ids"].tolist() == [row["query_id"] for row in ctx.dev]
                    and np.array_equal(saved["ranking"], expected) and scores.shape == expected.shape
                    and np.isfinite(scores).all()):
                return Native(expected, scores)
    return None


def fused_choice(ctx, native):
    names = tuple(native)
    pilot = ctx.pilot
    gold = ctx.gold[pilot]
    baseline = ctx.baseline[pilot]
    choices = []
    for use in dict.fromkeys((names[:3], names)):
        source_rows = tuple(native[name].ranks[pilot] for name in use)
        best = None
        for bm25, colbert, previous in product((0.5, 1, 1.5), (0.5, 1, 1.5),
                                               (0.5, 1, 1.5, 2) if len(use) == 4 else (0,)):
            weights = (bm25, 2, colbert, previous)[:len(use)]
            ranked = weighted_rrf(source_rows, weights)
            metrics = coverage(ranked, gold, baseline, depths=METRICS)
            value = tuple(metrics[str(depth)]["hits"] for depth in (50, 40, 100, 10))
            if best is None or value > best[0]:
                best = (value, weights, metrics)
        choices.append((use, best))
    choice = choices[1] if len(choices) == 2 and choices[1][1][0][0] > choices[0][1][0][0] else choices[0]
    use, (_, weights, _) = choice
    ranking = weighted_rrf(tuple(native[name].ranks for name in use), weights)
    return use, weights, ranking, {
        "three_source_pilot": choices[0][1][2],
        "four_source_pilot": choices[1][1][2] if len(choices) > 1 else None,
        "selected_sources": use, "weights": weights, "rrf_k": 60,
        **compare_splits(ranking, ctx.gold, pilot, ctx.confirmation, ctx.baseline),
    }


def ranker_features(ctx, ranked, native, names, budget, *, depth=50):
    extract = listing_features(ctx.project.catalog)
    result = []
    normalized = {
        name: (query_zscore(native[name].scores), native[name].scores.max(axis=1))
        for name in names
    }
    for i, row in enumerate(ctx.dev):
        budget.check()
        candidates = ranked[i, :depth]
        sources = [native[name].ranks[i] for name in names]
        ids, ranks, reciprocal = source_union(sources)
        positions = np.searchsorted(ids, candidates)
        left = union_features(row, ids, ranks, reciprocal, extract, positions=positions)
        numeric = []
        for name, source in zip(names, sources, strict=True):
            current = native[name].scores[i]
            z, maximum = normalized[name]
            by_id = np.argsort(source)
            sorted_ids = source[by_id]
            index = np.searchsorted(sorted_ids, candidates).clip(0, len(source) - 1)
            valid = sorted_ids[index] == candidates
            index = by_id[index]
            columns = np.column_stack((current[index], z[i, index], maximum[i] - current[index]))
            columns[~valid] = np.nan
            numeric.append(columns)
        result.append(np.column_stack((np.arange(1, depth + 1), left, *numeric)))
    return np.asarray(result, dtype=np.float32)


def gpu_classes(sprint):
    from . import late_interaction, neural

    class Contriever(neural.Encoder):
        def __init__(self, device, listing_tokens):
            self.listing_tokens = listing_tokens
            super().__init__(device)

        def texts(self, texts, max_length):
            sprint.check()
            return super().texts(texts, max_length)

        def products(self, items):
            return self.texts([neural.document(item) for item in items], self.listing_tokens)

    class ColBERT(late_interaction.ColBERT):
        def token_vectors(self, texts, *, query, precision):
            sprint.check()
            return super().token_vectors(texts, query=query, precision=precision)

    return Contriever, ColBERT


def load_colbert(model_class, weight_path, expected_sha):
    from . import neural

    require(file_hash(weight_path) == expected_sha, "ColBERT checkpoint fingerprint mismatch")
    neural.seed_all(SEED)
    model = model_class(neural.torch.device("cuda"))
    model.load_state_dict(neural.torch.load(weight_path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def tuned_training_ranks(ctx, model_class, indices):
    from . import late_interaction, neural

    settings = ctx.archived["training"]["settings"]
    expected = ctx.archived["training"]["weights_sha256"]
    require(expected == ctx.selected["colbert_weights_sha256"], "Training miner is not the selected 16K model")
    rows = [ctx.train[i] for i in indices]
    config = {
        "model": late_interaction.MODEL, "revision": late_interaction.REVISION, "weights": expected,
        "training": digest(settings), "precision": "fp16", "doc_tokens": 180, "review_tokens": 32,
        "runtime": settings["runtime"],
    }

    def score(depth):
        model = load_colbert(model_class, ARCHIVED_COLBERT / "weights.pt", expected)
        return model.rank_encoded(model.encode_catalog(ctx.project.catalog), rows, depth,
                                  query_batch=8, doc_block=128)

    result = cached_rank(ctx.project, "colbert-mixed-tuned", rows, config, score)
    neural.torch.cuda.empty_cache()
    return result


def mine_contriever(ctx, indices, tuned_ranks):
    rows = [ctx.train[i] for i in indices]
    sources = {name: ctx.train_sources[name][indices] for name in (BM25_RUN, VARIANT)}
    ranks = three_source_order(sources, tuned_ranks, (1, 2, 1))
    _, variants, counts = negative_pools(rows, ctx.project.catalog, ctx.project.items, ranks, sources[BM25_RUN])
    return rows, np.asarray(variants, dtype=np.int32), {
        **counts, "fused_training_ranks_sha256": ranking_hash(ranks),
        "mined_negatives_sha256": ranking_hash(np.asarray(variants)),
    }


def contriever_encoding(neural, listing_tokens):
    return {**neural.ENCODING, "product_tokens": listing_tokens}


def fit_contriever(ctx, sprint, model_class, rows, negatives, listing_tokens, directory):
    from . import neural

    model = model_class(neural.torch.device("cuda"), listing_tokens)
    parent = read_json(VARIANT_CHECKPOINT / "model.json")
    args = SimpleNamespace(split="train", epochs=1, batch_size=parent["batch_size"])
    neural.train(ctx.project, args, model, parent=VARIANT_CHECKPOINT, directory=directory,
                 negative_pool=(negatives, ranking_hash(negatives)), negative_source="wave3a/train-only/three_16k",
                 learning_rate=1e-5, training_rows=rows if len(rows) != len(ctx.train) else None,
                 encoding=contriever_encoding(neural, listing_tokens), before_batch=sprint.check)
    record = read_json(directory / "model.json")
    print("Contriever checkpoint ready", len(rows), "queries", "listing_tokens", listing_tokens,
          "batch", record["batch_size"], "weights_sha256", record["weights_sha256"], flush=True)
    model.model.eval()
    return model, record


def contriever_matrix(ctx, model, record):
    from . import neural

    config = {**record["encoding"], **neural.runtime(model), "batch_size": 48,
              "weights": record["weights_sha256"], "training_config_id": record["config_id"]}
    return neural.torch.from_numpy(neural.catalog_embeddings(ctx.project, model, config)).to(model.device)


def evaluate_contriever(ctx, model, matrix, rows, original_ranks=None):
    from . import neural

    return score_with_native(ctx.project, rows, neural, lambda: neural.rank_queries(rows, model, matrix, 48, DEPTH),
                             original_ranks=original_ranks)


def arm_a1(ctx, sprint, contriever_class, colbert_class, sanity_checkpoint=None):
    from . import neural

    arm = sprint.report["arms"]["A1"] = {}
    sample = np.asarray(random.Random(SEED).sample(range(len(ctx.train)), 2000))
    with sprint.stage("A1.sanity.train_only_mining"):
        tuned = tuned_training_ranks(ctx, colbert_class, sample)
        rows, negatives, arm["sanity_mining"] = mine_contriever(ctx, sample, tuned)
    checkpoint = sanity_checkpoint or (sprint.output / "a1-sanity-256")
    stage = "A1.sanity.restore256" if sanity_checkpoint else "A1.sanity.train256"
    with sprint.stage(stage):
        model, record = fit_contriever(ctx, sprint, contriever_class, rows, negatives, 256,
                                      checkpoint)
        arm["sanity_training_history"] = record["history"]
        arm["sanity_checkpoint"] = {"path": str(checkpoint), "reused": sanity_checkpoint is not None,
                                    "weights_sha256": record["weights_sha256"]}
    p = ctx.pilot
    with sprint.stage("A1.sanity.pilot_evaluation"):
        matrix = contriever_matrix(ctx, model, record)
        pilot_rows = [ctx.dev[i] for i in p]
        native = evaluate_contriever(ctx, model, matrix, pilot_rows)
        standalone = split_standalone(native.ranks, ctx.gold[p], ctx.dev_sources[VARIANT][p])
        fused = weighted_rrf((ctx.dev_sources[BM25_RUN][p], native.ranks, ctx.dev_sources[COLBERT][p]), (1, 2, 1))
        fusion = coverage(fused, ctx.gold[p], ctx.baseline[p], depths=METRICS)
        reasons = []
        for label, metrics, depths in (("standalone", standalone, (50,)), ("fused", fusion, (40, 50))):
            for depth in depths:
                item = metrics[str(depth)]
                if item["gained"] > item["lost"]:
                    reasons.append(f"{label}@{depth}")
        arm["sanity_pilot"] = {"standalone_vs_variants": standalone, "fusion_vs_three_16k": fusion,
                               "passed": bool(reasons), "improved": reasons, "reference": "pilot only"}
        save_native(sprint.output / "a1-sanity-pilot.npz", pilot_rows, native, record)
    del matrix, model
    neural.torch.cuda.empty_cache()
    if not reasons:
        arm["status"] = "sanity_gate_failed"
        sprint.save()
        return VARIANT, None, VARIANT_CHECKPOINT

    with sprint.stage("A1.full.train_only_mining"):
        all_indices = np.arange(len(ctx.train))
        remaining = np.setdiff1d(all_indices, sample, assume_unique=True)
        all_tuned = np.empty_like(ctx.train_sources[COLBERT])
        all_tuned[sample] = tuned
        all_tuned[remaining] = tuned_training_ranks(ctx, colbert_class, remaining)
        rows, negatives, arm["full_mining"] = mine_contriever(ctx, all_indices, all_tuned)
    directory = sprint.output / "a1-contriever-v3-320"
    with sprint.stage("A1.full.train320"):
        model, record = fit_contriever(ctx, sprint, contriever_class, rows, negatives, 320, directory)
        arm["full_training_history"] = record["history"]
    with sprint.stage("A1.full.dev_evaluation"):
        matrix = contriever_matrix(ctx, model, record)
        parts = [evaluate_contriever(ctx, model, matrix, [ctx.dev[i] for i in indices])
                 for indices in (ctx.pilot, ctx.confirmation)]
        native = Native(interleave(parts[0].ranks, parts[1].ranks, ctx),
                        interleave(parts[0].scores, parts[1].scores, ctx))
        save_native(sprint.output / "a1-contriever-v3-dev.npz", ctx.dev, native, record)
        arm["full_standalone_vs_variants"] = compare_splits(
            native.ranks, ctx.gold, ctx.pilot, ctx.confirmation, ctx.dev_sources[VARIANT], (10, 50))
        arm["full_checkpoint_sha256"] = record["weights_sha256"]
        arm["status"] = "complete"
    del matrix, model
    neural.torch.cuda.empty_cache()
    return CONTRIEVER_V3, native, directory


def evaluate_colbert(ctx, model_class, path, sha, indices):
    from . import late_interaction, neural

    rows = [ctx.dev[i] for i in indices]
    model = load_colbert(model_class, path, sha)
    encoded = model.encode_catalog(ctx.project.catalog)
    data = score_with_native(ctx.project, rows, late_interaction, lambda: model.rank_encoded(
        encoded, rows, DEPTH, query_batch=8, doc_block=128))
    del encoded, model
    neural.torch.cuda.empty_cache()
    return data


def arm_a2(ctx, sprint, model_class, contriever_ranks):
    from . import late_interaction, neural

    torch = neural.torch
    arm = sprint.report["arms"]["A2"] = {
        "recipe": "archived 16K BF16 schedule with intermediate checkpoints",
        "inference": {"dtype": "fp16", "maxsim_sum_dtype": "fp32", "catalog_batch": 64,
                      "query_batch": 8, "doc_block": 128, "doc_tokens": 180, "review_tokens": 32},
    }
    directory = sprint.output / "a2-colbert-schedule"
    with sprint.stage("A2.recreate_training_recipe"):
        recipe = ctx.archived["training"]["settings"]
        require(recipe["training_source_sha256"] == ctx.train_hashes and recipe["steps"] == 8000
                and recipe["train_groups"] == 16000 and recipe["epochs"] == 1
                and recipe["initial_weights_sha256"] == late_interaction.WEIGHT_SHA
                and recipe["revision"] == late_interaction.REVISION and recipe["precision"] == "torch.bfloat16",
                "Saved ColBERT recipe does not match the pinned training inputs")
        groups, mining = mixed_examples(ctx.project, ctx.train,
                                       [ctx.train_sources[name] for name in (COLBERT, VARIANT, BM25_RUN)], 16000)
        require(recipe["training_examples_sha256"] == digest(groups) and recipe["mining"] == mining,
                "ColBERT training groups did not reproduce")
        settings = {**recipe, "runtime": {"torch": str(torch.__version__), "transformers": neural.transformers.__version__,
                                        "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0)}}
    checkpoints = {}

    def snapshot(step, encoder):
        if step in (2000, 4000):
            sprint.check()
            path = directory / f"updates-{step}.pt"
            atomic_write(path, lambda stream: torch.save(encoder.state_dict(), stream))
            checkpoints[step] = (path, file_hash(path))
            arm.setdefault("snapshot_sha256", {})[str(step)] = checkpoints[step][1]
            print("SNAPSHOT", step, checkpoints[step][1], utc_now(), flush=True)
            sprint.save()

    with sprint.stage("A2.train_16000_snapshot_schedule"):
        record, encoder = train_colbert(ctx.project, ctx.train, groups, settings, directory, torch.device("cuda"),
                                       torch.bfloat16, before_batch=sprint.check, on_update=snapshot)
        checkpoints[8000] = (directory / "weights.pt", record["weights_sha256"])
        arm["snapshot_sha256"]["8000"] = record["weights_sha256"]
        arm["training_seconds_recorded"] = record["seconds"]
        arm["training_runtime"] = settings["runtime"]
    del encoder, groups
    torch.cuda.empty_cache()
    pilot_scores = {}
    p = ctx.pilot
    for step, (path, sha) in checkpoints.items():
        with sprint.stage(f"A2.pilot_updates_{step}"):
            native = evaluate_colbert(ctx, model_class, path, sha, p)
            standalone = split_standalone(native.ranks, ctx.gold[p], ctx.dev_sources[COLBERT][p])
            fused = weighted_rrf((ctx.dev_sources[BM25_RUN][p], contriever_ranks[p], native.ranks), (1, 2, 1))
            fused_metrics = coverage(fused, ctx.gold[p], ctx.baseline[p], depths=(40, 50))
            arm.setdefault("pilot", {})[str(step)] = {"standalone_vs_original16k": standalone,
                                                       "fixed_fusion_vs_three_16k": fused_metrics}
            pilot_scores[step] = native
    # Freeze the checkpoint from pilot coverage before opening any confirmation rankings.
    def selection_key(step):
        entry = arm["pilot"][str(step)]
        fused = entry["fixed_fusion_vs_three_16k"]
        standalone = entry["standalone_vs_original16k"]
        return (fused["50"]["hits"], fused["40"]["hits"], standalone["50"]["hits"], standalone["40"]["hits"])

    winner = max(checkpoints, key=selection_key)
    arm["selected_updates"] = winner
    arm["selection_order"] = ["fused@50", "fused@40", "standalone@50", "standalone@40"]
    sprint.save()
    c = ctx.confirmation
    with sprint.stage("A2.selected_confirmation"):
        evaluated = evaluate_colbert(ctx, model_class, *checkpoints[winner], c)
        ranked = weighted_rrf((ctx.dev_sources[BM25_RUN][c], contriever_ranks[c], evaluated.ranks), (1, 2, 1))
        arm["confirmation"] = {
            "standalone_vs_original16k": split_standalone(evaluated.ranks, ctx.gold[c], ctx.dev_sources[COLBERT][c]),
            "fixed_fusion_vs_three_16k": coverage(ranked, ctx.gold[c], ctx.baseline[c], depths=(40, 50)),
        }
        selected = Native(interleave(pilot_scores[winner].ranks, evaluated.ranks, ctx),
                          interleave(pilot_scores[winner].scores, evaluated.scores, ctx))
        save_native(sprint.output / "a2-selected-colbert-dev.npz", ctx.dev, selected,
                    {"updates": winner, "weights_sha256": checkpoints[winner][1],
                     "inference": arm["inference"], "split": ctx.project.split_id})
    return selected


def load_contriever(ctx, model_class, directory):
    from . import neural

    torch = neural.torch
    record = read_json(directory / "model.json")
    weights = directory / "weights.pt"
    cap = record["encoding"]["product_tokens"]
    require(record["inputs"] == ctx.project.hashes and record["split_id"] == ctx.project.split_id
            and record["subset"] == "train" and record["encoding"] == contriever_encoding(neural, cap)
            and file_hash(weights) == record["weights_sha256"], "Contriever checkpoint fingerprint mismatch")
    model = model_class(torch.device("cuda"), cap)
    model.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.model.eval()
    return model, record


def baseline_native(ctx, sprint, model_class, need_variants):
    from . import neural

    result = {}
    for name in (BM25_RUN, VARIANT) if need_variants else (BM25_RUN,):
        cached = step2_native(ctx, name)
        if cached is not None:
            result[name] = cached
            continue
        with sprint.stage(f"A3.restore_native_{name}"):
            expected = ctx.dev_sources[name]
            if name == BM25_RUN:
                index = lexical.BM25(ctx.project.catalog, title_weight=2)
                native = score_with_native(ctx.project, ctx.dev, lexical, lambda: [
                    index.search(row["reviews"], DEPTH) for row in ctx.dev], original_ranks=expected)
            else:
                encoder, record = load_contriever(ctx, model_class, VARIANT_CHECKPOINT)
                matrix = contriever_matrix(ctx, encoder, record)
                native = evaluate_contriever(ctx, encoder, matrix, ctx.dev, original_ranks=expected)
                del matrix, encoder
                neural.torch.cuda.empty_cache()
            save_native(sprint.output / f"a3-{name}-dev.npz", ctx.dev, native, {"split": ctx.project.split_id})
            result[name] = native
    return result


def similarity_features(ctx, model_class, directory, candidates, sprint):
    from . import neural

    torch = neural.torch
    neural.seed_all(SEED)
    encoder, record = load_contriever(ctx, model_class, directory)
    products = contriever_matrix(ctx, encoder, record)
    values = np.empty((*candidates.shape, len(REVIEW_FEATURES)), dtype=np.float32)
    with torch.inference_mode():
        for first in range(0, len(ctx.dev), 16):
            sprint.check()
            last = min(first + 16, len(ctx.dev))
            reviews = encoder.review_vectors(ctx.dev[first:last])
            slots = torch.as_tensor(candidates[first:last], device=encoder.device, dtype=torch.long)
            scores = (reviews @ products[slots].transpose(1, 2)).float()
            best2 = torch.topk(scores, 2, dim=1).values
            values[first:last] = torch.stack((best2[:, 0], best2.mean(1), scores.amin(1),
                                               scores.std(1, correction=0)), dim=-1).cpu().numpy()
    weights_sha = record["weights_sha256"]
    del products, encoder
    torch.cuda.empty_cache()
    return values, weights_sha


def arm_a3(ctx, sprint, model_class, contriever_name, contriever, contriever_dir, colbert):
    arm = sprint.report["arms"]["A3"] = {}
    with sprint.stage("A3.pilot_fusion_and_confirmation"):
        baseline = baseline_native(ctx, sprint, model_class, True)
        native = {BM25_RUN: baseline[BM25_RUN], contriever_name: contriever if contriever is not None else baseline[VARIANT],
                  COLBERT: colbert}
        if contriever is not None:
            native[VARIANT] = baseline[VARIANT]
        names, weights, ranking, arm["fusion"] = fused_choice(ctx, native)
        arm["fallback_to_variants"] = contriever is None
        atomic_write(sprint.output / "a3-fused-dev.npz", lambda stream: np.savez_compressed(
            stream, ids=[row["query_id"] for row in ctx.dev], ranking=ranking, sources=names, weights=weights,
            rrf_k=60, split=ctx.project.split_id, sha256=ranking_hash(ranking)))
    with sprint.stage("A3.review_similarity_top200"):
        review, weights_sha = similarity_features(ctx, model_class, contriever_dir, ranking, sprint)
        atomic_write(sprint.output / "a3-review-features.npz", lambda stream: np.savez_compressed(
            stream, ids=[row["query_id"] for row in ctx.dev], ranking=ranking, features=review,
            feature_columns=REVIEW_FEATURES, weights_sha256=weights_sha, sha256=ranking_hash(ranking)))
    with sprint.stage("A3.lightgbm_pilot_oof_and_confirmation"):
        x = ranker_features(ctx, ranking, native, names, sprint)
        candidates = ranking[:, :50]
        targets = candidates == ctx.gold[:, None]
        fixed = {}
        for key, feature_matrix in (("native_control", x), ("native_plus_reviews", np.concatenate((x, review[:, :50]), axis=2))):
            sprint.check()
            scores = cross_fitted_scores(feature_matrix, targets, ctx.pilot, ctx.confirmation,
                                         sprint.output / f"a3-{key}.txt")
            ranked = order(candidates, scores)
            fixed[key] = compare_splits(ranked, ctx.gold, ctx.pilot, ctx.confirmation, candidates, (10,))
            fixed[key]["pooled_delta_vs_step2_hits"] = fixed[key]["pooled_dev"]["10"]["hits"] - 1325
        arm["lightgbm"] = fixed
        arm["lightgbm_selected_on_pilot"] = max(
            fixed, key=lambda key: fixed[key]["pilot"]["10"]["hits"])
        arm["lightgbm_control_columns"] = ["fused_rank", *feature_columns(names), *[
            f"{name}_{suffix}" for name in names for suffix in ("native", "native_z", "gap_to_top1")]]
        arm["added_features"] = REVIEW_FEATURES


def deadline_alarm(_signal, _frame):
    raise BudgetReached("Reached the emergency Wave 3A budget boundary")


def main(started=None, started_at=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for report and checkpoints")
    parser.add_argument("--minutes", type=float, default=75, help="Wave 3A budget, at most 75 minutes")
    parser.add_argument("--reuse-sanity", type=Path, help="Directory with the completed A1 2K checkpoint")
    args = parser.parse_args()
    if not 1 <= args.minutes <= 75:
        parser.error("Use a budget between 1 and 75 minutes")
    if args.reuse_sanity and not all((args.reuse_sanity / name).is_file()
                                     for name in ("model.json", "weights.pt")):
        parser.error("--reuse-sanity requires both model.json and weights.pt")
    started = perf_counter() if started is None else started
    started_at = utc_now() if started_at is None else started_at
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = Sprint(args.out, args.minutes, started, started_at)
    sprint.save()
    print("L4_START", sprint.report["start_utc"], flush=True)
    original_alarm = signal.signal(signal.SIGALRM, deadline_alarm)
    timer = signal.setitimer(signal.ITIMER_REAL, max(0.001, sprint.deadline - perf_counter() - 15))
    try:
        import lightgbm
        import torch

        with sprint.stage("preflight"):
            require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0)
                    and torch.cuda.is_bf16_supported(), "Expected a SageMaker NVIDIA L4 with BF16")
            sprint.report["runtime"] = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                                       "lightgbm": lightgbm.__version__}
            ctx = inputs()
            contriever_class, colbert_class = gpu_classes(sprint)
        with sprint.stage("A1"):
            name, a1_result, directory = arm_a1(ctx, sprint, contriever_class, colbert_class, args.reuse_sanity)
        with sprint.stage("A2"):
            a2_result = arm_a2(ctx, sprint, colbert_class,
                               a1_result.ranks if a1_result is not None else ctx.dev_sources[VARIANT])
        with sprint.stage("A3"):
            arm_a3(ctx, sprint, contriever_class, name, a1_result, directory, a2_result)
        sprint.report["status"] = "complete"
        return 0
    except (BudgetReached, KeyboardInterrupt) as error:
        sprint.report.update(status="stopped", reason=str(error) or "Interrupted")
        print("STOPPED", sprint.report["reason"], flush=True)
        return 2
    except Exception as error:
        sprint.report.update(status="failed", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original_alarm)
        if timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *timer)
        sprint.finish()
