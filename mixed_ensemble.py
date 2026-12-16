"""Compare a small set of saved-ranking blends, then export a confirmed winner."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np

from make_kaggle_submission import export_test_csv
from retrieval.category_ranking import comparison
from retrieval.data import Project, SEED, digest, read_json, save_run, write_json
from retrieval.fusion import fuse, load_run


MIXED = "hard-negatives-v1/mixed/dense"
BM25 = "bm25-w2"
PARENT = "dense-tuned-train"
STUDY = "mixed-ensemble-v1"
# Earlier entries win ties on pilot hits. Weights are mixed dense : secondary source.
OPTIONS = {
    "mixed alone": (None, None),
    "mixed + BM25 (4:1)": ("bm25", (4, 1)),
    "mixed + earlier hybrid (4:1)": ("hybrid", (4, 1)),
    "mixed + earlier hybrid (2:1)": ("hybrid", (2, 1)),
}
BASE = "mixed alone"


def blend(a, b, weights):
    return np.asarray([fuse(x, y, weights=weights) for x, y in zip(a, b, strict=True)],
                      dtype=np.int32)


def sources(project, subset, rows, need_hybrid):
    methods = [MIXED, BM25] + ([PARENT] if need_hybrid else [])
    ranks, fingerprints = {}, {}
    for method in methods:
        ranks[method], fingerprints[method] = load_run(project, method, subset, rows)
        if subset == "test":
            def config(split):
                return read_json(project.out / method / split / "metrics.json")["config"]
            dev, test = config("dev"), config("test")
            if method == BM25:
                matches = dev == test
            else:
                matches = all(dev.get(k) and dev[k] == test.get(k)
                              for k in ("weights", "training_config_id"))
            if not matches:
                raise ValueError(f"Test source differs from the development configuration: {method}")
    result = {"mixed": ranks[MIXED], "bm25": ranks[BM25]}
    if need_hybrid:
        result["hybrid"] = blend(ranks[BM25], ranks[PARENT], (1, 1))
    return result, fingerprints


def ranking(data, option, indices):
    source, weights = OPTIONS[option]
    mixed = data["mixed"][indices]
    if source is None:
        return mixed
    return blend(mixed, data[source][indices], weights)


def hits(ranked, targets):
    return (ranked[:, :10] == targets[:, None]).any(axis=1)


def select(data, targets, pilot):
    baseline = hits(data["mixed"][pilot], targets[pilot])
    results = {name: comparison(hits(ranking(data, name, pilot), targets[pilot]), baseline)
               for name in OPTIONS}
    winner = max(OPTIONS, key=lambda name: results[name]["hits"])
    return winner, results


def run(project, *, dev_only=False, pilot_size=500):
    rows = project.rows("dev")
    data, hashes = sources(project, "dev", rows, True)
    gold = np.array([project.items[row["item_id"]] for row in rows])
    baseline = hits(data["mixed"], gold)
    if not 0 < pilot_size < len(rows):
        raise ValueError("Pilot and confirmation groups must both be nonempty")
    pilot = sorted(random.Random(SEED).sample(range(len(rows)), pilot_size))
    pilot_ids = [rows[i]["query_id"] for i in pilot]
    old_pilot = project.out / "rerank-pilot/pilot.json"
    if old_pilot.exists() and pilot_ids != read_json(old_pilot)["query_ids"]:
        raise ValueError("Pilot membership differs from the earlier experiments")
    remaining = np.flatnonzero(~np.isin(np.arange(len(rows)), pilot))
    print(f"Mixed dense baseline: {baseline.sum()}/{len(rows)} ({baseline.mean():.2%})", flush=True)
    winner, table = select(data, gold, pilot)
    config = {"split": project.split_id, "source_hashes": hashes, "pilot_ids": pilot_ids,
              "options": OPTIONS, "earlier_hybrid_weights": [1, 1], "rrf_constant": 60,
              "winner": winner}
    folder = project.out / STUDY / digest(config)
    write_json(folder / "selection.json", {"config": config, "pilot_results": table})
    confirmed = comparison(hits(ranking(data, winner, remaining), gold[remaining]), baseline[remaining])
    advance = (table[winner]["hits"] > table[winner]["baseline_hits"]
               and confirmed["hits"] > confirmed["baseline_hits"])
    result = {"winner": winner, "pilot": table[winner], "remaining_dev": confirmed, "advance": advance,
              "earlier_hybrid_top10_hits_missed_by_mixed": int((hits(data["hybrid"], gold) & ~baseline).sum())}
    write_json(folder / "comparison.json", result)
    print("Ensemble comparison:", json.dumps(result), flush=True)
    if advance and not dev_only:
        start = perf_counter()
        test_rows = project.rows("test")
        test, test_hashes = sources(project, "test", test_rows, OPTIONS[winner][0] == "hybrid")
        method = f"{STUDY}/{folder.name}/winner"
        save_run(project, method, "test", test_rows, ranking(test, winner, slice(None)),
                 {"selection": folder.name, "blend": winner, "test_sources": test_hashes},
                 perf_counter() - start)
        destination = folder / "2024320360_final.csv"
        export_test_csv(project, method, destination)
        print(f"Ready for Kaggle: {destination.resolve()}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-only", action="store_true", help="skip the conditional test export")
    args = parser.parse_args()
    run(Project(Path("project_release/project_release"), Path("runs")), dev_only=args.dev_only)


if __name__ == "__main__":
    main()
