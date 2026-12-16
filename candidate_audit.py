"""Measure current retrieval coverage and DeBERTa throughput on the course dev split."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from retrieval.data import Project, atomic_write, digest, read_json, write_json
from retrieval.fusion import fuse, load_run
from retrieval.lexical import BM25


DEPTHS = (10, 20, 30, 50, 100, 200)
BM25_RUN = "bm25-w2"
DENSE_CHECKPOINTS = {
    "dense-tuned-train": "trained-train",
    "hard-negatives-v1/mixed/dense": "hard-negatives-v1/mixed/checkpoint",
}
STUDY = "candidate-audit-v1"


def ranking_hash(array):
    return hashlib.sha256(array.astype("<i4", copy=False).tobytes()).hexdigest()


def ensemble(sources, depth):
    lexical, parent, mixed = sources
    hybrid = [fuse(a, b, k=depth, weights=(1, 1)) for a, b in zip(lexical, parent, strict=True)]
    return np.asarray([fuse(a, b, k=depth, weights=(4, 1))
                       for a, b in zip(mixed, hybrid, strict=True)], dtype=np.int32)


def hit_vector(ranking, gold, depth):
    return (ranking[:, :depth] == gold[:, None]).any(1)


def audit_rows(deep, wider, gold, baseline, depths=DEPTHS):
    report = {}
    for depth in depths:
        raw_hits = {method: hit_vector(ranks, gold, depth) for method, ranks in deep.items()}
        union_hits = np.logical_or.reduce(list(raw_hits.values()))
        fused_hits = hit_vector(wider, gold, depth)
        union_sizes = [len(set().union(*(r[:depth] for r in rankings)))
                       for rankings in zip(*deep.values(), strict=True)]
        report[str(depth)] = {
            "sources_recall": {key: float(hits.mean()) for key, hits in raw_hits.items()},
            "union_recall_per_source_depth": float(union_hits.mean()),
            "mean_unique_union_candidates": float(np.mean(union_sizes)),
            "extended_ensemble_recall": float(fused_hits.mean()),
            "extended_ensemble_hits": int(fused_hits.sum()),
            "baseline_misses_recovered": int((fused_hits & ~baseline).sum()),
            "baseline_hits_absent": int((baseline & ~fused_hits).sum()),
        }
    return report


def check_ranking(ranking, num_queries, depth, catalog_size):
    if (ranking.shape != (num_queries, depth) or ranking.dtype.kind not in "iu"
            or ranking.min() < 0 or ranking.max() >= catalog_size
            or np.any(np.diff(np.sort(ranking, axis=1), axis=1) == 0)):
        raise ValueError("Invalid deep ranking shape, duplicate candidate or catalog index")


def load_deep(path, config, ids, depth, catalog_size):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as saved:
        ranking = saved["ranking"]
        if (str(saved["config"]) != digest(config) or saved["ids"].tolist() != ids
                or str(saved["sha256"]) != ranking_hash(ranking)):
            raise ValueError(f"Cached audit ranking does not match inputs: {path}")
    check_ranking(ranking, len(ids), depth, catalog_size)
    return ranking


def score_dense(project, rows, directory, dev_config, encoder, depth):
    from retrieval import neural

    manifest = neural.load_checkpoint(project, directory, "train", encoder)
    if (dev_config.get("weights") != manifest["weights_sha256"]
            or dev_config.get("training_config_id") != manifest["config_id"]):
        raise ValueError(f"Development ranking came from a different checkpoint than {directory}")
    config = {**neural.ENCODING, **neural.runtime(encoder),
              "batch_size": dev_config["batch_size"], "weights": manifest["weights_sha256"],
              "training_config_id": manifest["config_id"]}
    encoder.model.eval()
    products = neural.catalog_embeddings(project, encoder, config)
    matrix = neural.torch.from_numpy(products).to(encoder.device)
    return neural.rank_queries(rows, encoder, matrix, config["batch_size"], depth)


def audit(project):
    start = perf_counter()
    rows = project.rows("dev")
    ids = [r["query_id"] for r in rows]
    gold = np.asarray([project.items[r["item_id"]] for r in rows])
    depth = max(DEPTHS)
    catalog_size = len(project.catalog)
    if catalog_size < depth:
        raise ValueError(f"The candidate audit needs at least {depth} catalog items")
    methods = (BM25_RUN, *DENSE_CHECKPOINTS)
    originals, hashes = {}, {}
    for method in methods:
        originals[method], hashes[method] = load_run(project, method, "dev", rows)
        check_ranking(originals[method], len(rows), 100, catalog_size)
    baseline = hit_vector(ensemble(originals.values(), 100), gold, 10)
    print(f"Saved 4:1 ensemble baseline: {baseline.sum()}/{len(rows)} ({baseline.mean():.2%})",
          flush=True)

    deep, prefix_matches = {}, {}
    encoder = None
    folder = project.out / STUDY
    for method in methods:
        settings = {"method": method, "depth": depth, "inputs": project.hashes,
                    "split": project.split_id, "saved_dev_ranking": hashes[method]}
        path = folder / f"top-{depth}-{digest(settings)}.npz"
        ranking = load_deep(path, settings, ids, depth, catalog_size)
        if ranking is None:
            print(f"Scoring top {depth} on development: {method}", flush=True)
            dev_config = read_json(project.out / method / "dev/metrics.json")["config"]
            if method == BM25_RUN:
                index = BM25(project.catalog, title_weight=dev_config["title_weight"])
                ranking = np.asarray([index.search(r["reviews"], depth) for r in rows], dtype=np.int32)
                del index
            else:
                from retrieval import neural

                if encoder is None:
                    if not neural.torch.cuda.is_available():
                        raise SystemExit("Use the course CUDA environment to extend dense rankings to 200.")
                    neural.seed_all(neural.SEED)
                    encoder = neural.Encoder(neural.torch.device("cuda"))
                ranking = score_dense(project, rows, project.out / DENSE_CHECKPOINTS[method],
                                      dev_config, encoder, depth)
            check_ranking(ranking, len(rows), depth, catalog_size)
            atomic_write(path, lambda f: np.savez_compressed(f, ids=ids, ranking=ranking,
                                                             config=digest(settings),
                                                             sha256=ranking_hash(ranking)))
        deep[method] = ranking
        prefix_matches[method] = int((ranking[:, :100] == originals[method]).all(1).sum())

    if encoder is not None:
        del encoder
        neural.torch.cuda.empty_cache()
    wider = ensemble(deep.values(), depth)
    result = {"study": STUDY, "split": project.split_id, "inputs": project.hashes,
              "queries": len(rows), "baseline_hits_at_10": int(baseline.sum()),
              "baseline_recall_at_10": float(baseline.mean()), "saved_source_hashes": hashes,
              "deep_source_hashes": {m: ranking_hash(r) for m, r in deep.items()},
              "exact_top100_prefix_rows": prefix_matches,
              "depths": audit_rows(deep, wider, gold, baseline),
              "seconds": round(perf_counter() - start, 2)}
    write_json(folder / "coverage.json", result)
    print("Depth   BM25   Parent   Mixed    Union*  Shortlist")
    for k, row in result["depths"].items():
        b, p, m = row["sources_recall"].values()
        print(f"{k:>5} {b:>7.2%} {p:>7.2%} {m:>7.2%} "
              f"{row['union_recall_per_source_depth']:>8.2%} {row['extended_ensemble_recall']:>9.2%}")
    print("* Union uses k candidates per source. Shortlist is capped at k total.", flush=True)
    print("Candidate coverage:", json.dumps(result), flush=True)
    return result, rows, wider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-only", action="store_true", help="skip the DeBERTa timing test")
    parser.add_argument("--batch-size", type=int, default=16, help="DeBERTa inference batch size")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    os.environ.setdefault("HF_HOME", str(Path.cwd().parent / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    project = Project(Path("project_release/project_release"), Path("runs"))
    result, rows, shortlist = audit(project)
    if not args.coverage_only:
        from retrieval.deberta_benchmark import benchmark

        benchmark(project.catalog, rows, shortlist, result, project.out / STUDY, args.batch_size)


if __name__ == "__main__":
    main()
