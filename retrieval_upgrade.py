"""Run separate retrieval pilots and compare fixed-size shortlists on the course dev split."""

import argparse
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from candidate_audit import (BM25_RUN, DENSE_CHECKPOINTS, STUDY as AUDIT, audit, check_ranking,
                             ensemble, hit_vector, load_deep, ranking_hash)
from retrieval.data import SEED, Project, atomic_write, digest, file_hash, read_json, write_json
from retrieval.lexical import BM25
from retrieval.product_clues import negative_pools


STUDY = "retrieval-upgrade-v1"
DEPTH = 200
ORIGINAL = tuple(DENSE_CHECKPOINTS)
MIXED = DENSE_CHECKPOINTS[ORIGINAL[1]]
CONTROL, VARIANT, COLBERT = "control", "variants", "colbert"
FIXED_COLBERT_BLEND = (0, 2, 1)
OPTIONS = [(0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 2, 0), (0, 4, 0),
           (0, 0, 1), (0, 0, 2), (0, 0, 4), (0, 1, 2), (0, 2, 1), (0, 2, 2)]


def gpu_encoder():
    from retrieval import neural

    if not neural.torch.cuda.is_available():
        raise SystemExit("Run this stage on the course NVIDIA GPU.")
    neural.seed_all(SEED)
    return neural.Encoder(neural.torch.device("cuda"))


def cached_rank(project, name, rows, settings, score):
    ids = [row["query_id"] for row in rows]
    config = {"method": name, "ids": digest(ids), "inputs": project.hashes, "split": project.split_id,
              "depth": min(DEPTH, len(project.catalog)), **settings}
    path = project.out / STUDY / f"{name}-{digest(config)}.npz"
    ranks = load_deep(path, config, ids, config["depth"], len(project.catalog))
    if ranks is None:
        start = perf_counter()
        ranks = score(config["depth"])
        check_ranking(ranks, len(ids), config["depth"], len(project.catalog))
        atomic_write(path, lambda f: np.savez_compressed(f, ids=ids, ranking=ranks,
                                                        config=digest(config), sha256=ranking_hash(ranks)))
        print(f"{name}: {len(rows):,} queries in {perf_counter() - start:.1f}s", flush=True)
    return ranks


def baseline_dev(project, rows):
    ids = [row["query_id"] for row in rows]
    results_path = project.out / AUDIT / "coverage.json"
    if not results_path.exists():
        audit(project)
    report = read_json(results_path)
    if report["inputs"] != project.hashes or report["split"] != project.split_id:
        raise ValueError("Candidate audit uses a different release or split")
    sources = {}
    for method in (BM25_RUN, *ORIGINAL):
        cfg = {"method": method, "depth": DEPTH, "inputs": project.hashes, "split": project.split_id,
               "saved_dev_ranking": report["saved_source_hashes"][method]}
        path = project.out / AUDIT / f"top-{DEPTH}-{digest(cfg)}.npz"
        ranks = load_deep(path, cfg, ids, DEPTH, len(project.catalog))
        if ranks is None or ranking_hash(ranks) != report["deep_source_hashes"][method]:
            raise ValueError("Run the Priority 1 coverage audit on this instance to populate its top-200 cache")
        sources[method] = ranks
    return sources


def dense(project, rows, directory, name, encoder, *, test_sha=None):
    from retrieval import neural

    manifest = neural.load_checkpoint(project, directory, "train", encoder)
    encoder.model.eval()
    config = {**neural.ENCODING, **neural.runtime(encoder), "batch_size": 48,
              "weights": manifest["weights_sha256"], "training_config_id": manifest["config_id"]}

    def score(depth):
        matrix = neural.torch.from_numpy(neural.catalog_embeddings(project, encoder, config)).to(encoder.device)
        return neural.rank_queries(rows, encoder, matrix, config["batch_size"], depth)

    fingerprints = {"test_sha256": test_sha} if test_sha else {}
    return cached_rank(project, name, rows, {**config, **fingerprints}, score)


def colbert(project, rows, *, tuned=None, encoder=None, test_sha=None):
    from retrieval import late_interaction, neural

    if not neural.torch.cuda.is_available():
        raise SystemExit("Run ColBERT on the course NVIDIA GPU.")
    config = {"model": late_interaction.MODEL, "revision": late_interaction.REVISION,
              "weights": late_interaction.WEIGHT_SHA, "doc_tokens": late_interaction.DOC_LEN,
              "review_tokens": late_interaction.REVIEW_LEN, "precision": "fp16", "seed": SEED,
              "torch": str(neural.torch.__version__), "transformers": neural.transformers.__version__}
    if tuned is not None:
        weights = tuned / "weights.pt"
        manifest = read_json(tuned / "training.json")
        config["weights"] = manifest["weights_sha256"]
        config["training"] = digest(manifest["settings"])

    def score(depth):
        neural.seed_all(SEED)
        model = encoder if encoder is not None else late_interaction.ColBERT(neural.torch.device("cuda"))
        if tuned is not None and encoder is None:
            if file_hash(weights) != config["weights"]:
                raise ValueError("Tuned ColBERT checkpoint checksum mismatch")
            model.load_state_dict(neural.torch.load(weights, map_location="cpu", weights_only=True))
        return model.eval().rank(project.catalog, rows, depth)

    if test_sha:
        config["test_sha256"] = test_sha
    return cached_rank(project, COLBERT if tuned is None else "colbert-tuned", rows, config, score)


def refreshed_pools(project, rows, encoder, args):
    from retrieval import neural

    lexical, _ = neural.load_negatives(project, args, rows)
    current = dense(project, rows, project.out / MIXED, "mixed-parent", encoder)
    control, variants, counts = negative_pools(rows, project.catalog, project.items, current, lexical)
    pools = {CONTROL: np.asarray(control, dtype=np.int32), VARIANT: np.asarray(variants, dtype=np.int32)}
    record = {**counts, "split": project.split_id, "source_sha256": ranking_hash(current),
              "pool_sha256": {k: ranking_hash(v) for k, v in pools.items()}}
    print("Variant negative mining:", json.dumps(counts), flush=True)
    return pools, record


def refresh(project, arms):
    from retrieval import neural

    encoder = gpu_encoder()
    rows = project.rows("train")
    parent = project.out / MIXED
    args = SimpleNamespace(split="train", title_weight=2, epochs=1,
                           batch_size=read_json(parent / "model.json")["batch_size"])
    pools, record = refreshed_pools(project, rows, encoder, args)
    write_json(project.out / STUDY / "mining.json", record)
    for arm in arms:
        pool = pools[arm]
        directory = project.out / STUDY / arm / "checkpoint"
        neural.train(project, args, encoder, parent=parent, directory=directory,
                     negative_pool=(pool, ranking_hash(pool)), negative_source=f"{STUDY}/{arm}", learning_rate=1e-5)
        dense(project, project.rows("dev"), directory, arm, encoder)


def pilot_indices(project, rows):
    pilot = sorted(random.Random(SEED).sample(range(len(rows)), 500))
    previous = project.out / "rerank-pilot/pilot.json"
    if previous.exists() and [rows[i]["query_id"] for i in pilot] != read_json(previous)["query_ids"]:
        raise ValueError("Development pilot differs from the saved 500-query pilot")
    return np.asarray(pilot), np.setdiff1d(np.arange(len(rows)), pilot)


def combine(baseline, sources, weights):
    active = [(ranks, weight) for ranks, weight in zip(sources, weights, strict=True) if weight]
    if not active:
        return baseline
    ranks, strengths = zip((baseline, 4), *active, strict=True)
    output = []
    for ranked_group in zip(*ranks, strict=True):
        scores = Counter()
        for ranked, weight in zip(ranked_group, strengths, strict=True):
            for rank, candidate in enumerate(ranked, 1):
                scores[int(candidate)] += weight / (60 + rank)
        output.append(sorted(scores, key=lambda candidate: (-scores[candidate], candidate))[:baseline.shape[1]])
    return np.asarray(output, dtype=np.int32)


def coverage(ranking, gold, baseline, depths=(10, 50, 100)):
    result = {}
    for depth in depths:
        hits = hit_vector(ranking, gold, depth)
        base = hit_vector(baseline, gold, depth)
        result[str(depth)] = {"hits": int(hits.sum()), "recall": float(hits.mean()),
                              "gained": int((hits & ~base).sum()), "lost": int((base & ~hits).sum())}
    return result


def sources_for(project, rows, *, dev, weights, test_sha=None):
    if dev:
        sources = baseline_dev(project, rows)
    else:
        def bm25(depth):
            index = BM25(project.catalog, title_weight=2)
            return np.asarray([index.search(row["reviews"], depth) for row in rows], dtype=np.int32)

        settings = {"title_weight": 2}
        if test_sha:
            settings["test_sha256"] = test_sha
        sources = {BM25_RUN: cached_rank(project, BM25_RUN, rows, settings, bm25)}
    dense_names = (() if dev else ORIGINAL) + tuple(
        name for name, weight in zip((CONTROL, VARIANT), weights[:2], strict=True) if weight)
    if dense_names:
        encoder = gpu_encoder()
        for name in dense_names:
            directory = DENSE_CHECKPOINTS.get(name, f"{STUDY}/{name}/checkpoint")
            sources[name] = dense(project, rows, project.out / directory, name, encoder, test_sha=test_sha)
        del encoder
    if weights[2]:
        sources[COLBERT] = colbert(project, rows, test_sha=test_sha)
    return sources


def pool(sources, weights):
    base = ensemble((sources[name] for name in (BM25_RUN, *ORIGINAL)), DEPTH)
    return combine(base, [sources.get(name) for name in (CONTROL, VARIANT, COLBERT)], weights)


def compare(project, include):
    rows = project.rows("dev")
    active = [name in include for name in (CONTROL, VARIANT, COLBERT)]
    sources = sources_for(project, rows, dev=True, weights=active)
    pilot, remaining = pilot_indices(project, rows)
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    base = pool(sources, (0, 0, 0))
    options = [option for option in OPTIONS if all(not w or ok for w, ok in zip(option, active, strict=True))]
    pilot_sources = {name: ranks[pilot] for name, ranks in sources.items()}
    table = {option: coverage(pool(pilot_sources, option), gold[pilot], base[pilot]) for option in options}
    winner = max(options, key=lambda w: tuple(table[w][str(k)]["hits"] for k in (50, 100, 10)))
    ranking = pool(sources, winner)
    confirmation = coverage(ranking[remaining], gold[remaining], base[remaining])
    advance = all(part["50"]["gained"] > part["50"]["lost"] for part in (table[winner], confirmation))
    result = {"split": project.split_id, "inputs": project.hashes, "pilot_queries": len(pilot),
              "confirmation_queries": len(remaining), "weight_order": [CONTROL, VARIANT, COLBERT],
              "source_sha256": {name: ranking_hash(values) for name, values in sources.items()},
              "standalone_pilot": {name: coverage(pilot_sources[name], gold[pilot], base[pilot])
                                   for name in include},
              "pilot": [{"weights": w, "coverage": table[w]} for w in options], "pilot_winner": winner,
              "confirmation": confirmation, "advance": advance,
              "selected_weights": winner if advance else (0, 0, 0),
              "selected_dev_sha256": ranking_hash(ranking if advance else base)}
    label = "-".join(include)
    write_json(project.out / STUDY / f"comparison-{label}.json", result)
    print("Retrieval upgrade:", json.dumps(result), flush=True)


def paired_improvement(gained, lost):
    disagreements = gained + lost
    return sum(math.comb(disagreements, k) for k in range(gained, disagreements + 1)) / (1 << disagreements)


def tuned_colbert_comparison(sources, frozen_pool, tuned, gold, pilot, remaining):
    new_sources = {**sources, COLBERT: tuned}
    new_pool = pool(new_sources, FIXED_COLBERT_BLEND)
    frozen = sources[COLBERT]
    standalone, fixed = {}, {}
    for label, indices in (("pilot", pilot), ("confirmation", remaining), ("dev", slice(None))):
        standalone[label] = {"frozen": coverage(frozen[indices], gold[indices], frozen[indices]),
                             "tuned": coverage(tuned[indices], gold[indices], frozen[indices])}
        fixed[label] = {"frozen": coverage(frozen_pool[indices], gold[indices], frozen_pool[indices]),
                        "tuned": coverage(new_pool[indices], gold[indices], frozen_pool[indices])}

    top10 = standalone["pilot"]["tuned"]["10"]
    p_value = paired_improvement(top10["gained"], top10["lost"])
    sweep = None
    if top10["gained"] > top10["lost"] and p_value <= .05:
        pilot_sources = {name: ranks[pilot] for name, ranks in new_sources.items()}
        sweep = {f"4:2:{weight}": coverage(pool(pilot_sources, (0, 2, weight)), gold[pilot], frozen_pool[pilot])
                 for weight in (1, 2, 4)}
    advance = all(fixed[part]["tuned"]["50"]["gained"] > fixed[part]["tuned"]["50"]["lost"]
                  for part in ("pilot", "confirmation"))
    return {"fixed_weights_baseline_variant_colbert": [4, 2, 1], "standalone": standalone,
            "fixed_blend": fixed, "standalone_pilot_p_value_one_sided": p_value,
            "pilot_weight_check": sweep, "advance": advance,
            "frozen_dev_sha256": ranking_hash(frozen_pool), "tuned_dev_sha256": ranking_hash(new_pool)}


def colbert_tune(project, args):
    from retrieval import colbert_tuning, late_interaction, neural

    if not neural.torch.cuda.is_available():
        raise SystemExit("Run ColBERT fine-tuning on the course NVIDIA GPU.")
    started = perf_counter()
    record = read_json(args.retrieval_selection)
    if (record["split"] != project.split_id or record["inputs"] != project.hashes
            or tuple(record["selected_weights"]) != FIXED_COLBERT_BLEND):
        raise ValueError("Use the matching Stage 2 selection with weights [0, 2, 1]")
    dev = project.rows("dev")
    sources = sources_for(project, dev, dev=True, weights=FIXED_COLBERT_BLEND)
    if any(ranking_hash(ranks) != record["source_sha256"].get(name) for name, ranks in sources.items()):
        raise ValueError("A frozen Stage 2 source ranking fingerprint differs from the saved selection")
    frozen_pool = pool(sources, FIXED_COLBERT_BLEND)
    if ranking_hash(frozen_pool) != record["selected_dev_sha256"]:
        raise ValueError("The frozen Stage 2 shortlist does not reproduce")

    print("Verified the original 4:2:1 shortlist and frozen ColBERT ranking", flush=True)
    rows = project.rows("train")
    encoder = gpu_encoder()
    pools, mining = refreshed_pools(project, rows, encoder, SimpleNamespace(split="train", title_weight=2))
    del encoder
    original_mining = project.out / STUDY / "mining.json"
    if original_mining.exists() and read_json(original_mining) != mining:
        raise ValueError("Refreshed negatives differ from the saved Stage 2 mining result")
    groups = colbert_tuning.training_groups(rows, project.items, pools[VARIANT], args.train_groups)
    steps = math.ceil(len(groups) / args.groups_per_batch)
    device = neural.torch.device("cuda")
    precision = neural.torch.bfloat16 if neural.torch.cuda.is_bf16_supported() else neural.torch.float16
    settings = {"model": late_interaction.MODEL, "revision": late_interaction.REVISION,
                "initial_weights_sha256": late_interaction.WEIGHT_SHA, "inputs": project.hashes,
                "split": project.split_id, "seed": SEED, "epochs": 1, "steps": steps,
                "train_groups": len(groups), "groups_per_batch": args.groups_per_batch,
                "warmup_steps": min(steps - 1, math.ceil(0.05 * steps)), "learning_rate": args.learning_rate,
                "hard_negatives": colbert_tuning.HARD_NEGATIVES, "negatives_sha256": mining["pool_sha256"][VARIANT],
                "training_examples_sha256": digest(groups), "precision": str(precision),
                "uniform_loss": math.log(1 + colbert_tuning.HARD_NEGATIVES),
                "runtime": {"torch": str(neural.torch.__version__), "transformers": neural.transformers.__version__,
                            "numpy": np.__version__, "gpu": neural.torch.cuda.get_device_name(device)},
                "objective": "one-positive cross-entropy over five-review MaxSim"}
    directory = project.out / STUDY / "colbert-tuning-v1" / digest(settings)[:20]
    training, encoder = colbert_tuning.fit(project, rows, groups, settings, directory, device, precision)
    evaluation = perf_counter()
    tuned = colbert(project, dev, tuned=directory, encoder=encoder)
    pilot, remaining = pilot_indices(project, dev)
    gold = np.asarray([project.items[row["item_id"]] for row in dev])
    report = tuned_colbert_comparison(sources, frozen_pool, tuned, gold, pilot, remaining)
    report.update(folder=str(directory), split=project.split_id, training=training,
                  frozen_colbert_sha256=ranking_hash(sources[COLBERT]), tuned_colbert_sha256=ranking_hash(tuned),
                  evaluation_seconds=round(perf_counter() - evaluation, 2), total_seconds=round(perf_counter() - started, 2))
    write_json(directory / "comparison.json", report)
    print("ColBERT fine-tune pilot:", json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("refresh", "colbert", "compare", "colbert-tune", "colbert-mixed",
                                         "compare-colbert-fusion"))
    parser.add_argument("--arms", nargs="+", choices=(VARIANT, CONTROL), default=(VARIANT, CONTROL))
    parser.add_argument("--include", nargs="+", choices=(CONTROL, VARIANT, COLBERT),
                        default=(CONTROL, VARIANT, COLBERT))
    parser.add_argument("--retrieval-selection", type=Path,
                        default=Path("runs") / STUDY / "comparison-variants-colbert.json")
    parser.add_argument("--train-groups", type=int, default=2000)
    parser.add_argument("--feature-run", type=Path, help="16,000-group candidate run for colbert-mixed")
    parser.add_argument("--pilot-run", type=Path, help="passed 2,000-group ColBERT run for full colbert-mixed training")
    parser.add_argument("--full-run", type=Path, help="completed 16,000-group ColBERT run for CPU fusion replay")
    parser.add_argument("--reranker-run", type=Path, help="optional DeBERTa run for the inference timing projection")
    parser.add_argument("--groups-per-batch", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    args = parser.parse_args()
    if args.stage == "colbert-tune" and (not 1 <= args.train_groups <= 16000 or args.groups_per_batch < 1
                                        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("Use 1–16000 training groups, a positive group batch and a finite positive learning rate")
    if args.stage == "colbert-mixed":
        if (args.feature_run is None or not (2000 <= args.train_groups <= 4000 or args.train_groups == 16000)
                or not 2 <= args.groups_per_batch <= 4
                or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
            parser.error("colbert-mixed requires --feature-run, 2,000–4,000 or 16,000 training groups, "
                         "2–4 groups per batch and a finite positive learning rate")
        if args.train_groups == 16000 and args.pilot_run is None:
            parser.error("16,000-group colbert-mixed requires --pilot-run for the passed 2,000-group comparator")
    if args.stage == "compare-colbert-fusion" and (args.pilot_run is None or args.full_run is None):
        parser.error("compare-colbert-fusion requires --pilot-run and --full-run")
    os.environ.setdefault("HF_HOME", str(Path.cwd().parent / "hf"))
    project = Project(Path("project_release/project_release"), Path("runs"))
    if args.stage == "refresh":
        refresh(project, args.arms)
    elif args.stage == "colbert":
        colbert(project, project.rows("dev"))
    elif args.stage == "colbert-tune":
        colbert_tune(project, args)
    elif args.stage == "colbert-mixed":
        from retrieval.colbert_mixed import run

        run(project, args)
    elif args.stage == "compare-colbert-fusion":
        from retrieval.colbert_mixed import replay_fusions

        replay_fusions(project, args)
    else:
        compare(project, args.include)


if __name__ == "__main__":
    main()
