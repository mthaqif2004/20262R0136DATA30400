"""Shared data, split, ranking and artifact conventions for DATA304."""

import hashlib
import json
import os
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


SEED = 42
MODEL = "facebook/contriever-msmarco"
REVISION = "abe8c1493371369031bcb1e02acb754cf4e162fa"
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "project_release" / "project_release"
TOP_K = 100


def dense_name(model, trained_on):
    return "dense-frozen" if model == "frozen" else f"dense-tuned-{trained_on}"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
    try:
        with open(name, "wb") as stream:
            writer(stream)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, obj):
    atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2).encode("utf-8")))


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def stratified_split(gold):
    """Largest-remainder allocation gives exactly 2,000 per held-out set."""
    groups = defaultdict(list)
    for row in gold:
        groups[row["category_path"]].append(row["query_id"])
    rng = random.Random(SEED)
    groups = {k: sorted(v) for k, v in sorted(groups.items())}
    for ids in groups.values():
        rng.shuffle(ids)
    split = {}
    for subset, denominator in [("dev", 10), ("holdout", 9)]:
        target = len(gold) // 10
        n = {k: len(v) // denominator for k, v in groups.items()}
        keys = list(groups)
        rng.shuffle(keys)
        keys.sort(key=lambda k: len(groups[k]) % denominator, reverse=True)
        for k in keys[:target - sum(n.values())]:
            n[k] += 1
        split[subset] = sorted(q for k in groups for q in groups[k][:n[k]])
        groups = {k: v[n[k]:] for k, v in groups.items()}
    split["train"] = sorted(q for ids in groups.values() for q in ids)
    return split


class Project:
    def __init__(self, data, out):
        self.out = out
        self.data = data
        catalog_file = data / "catalog.json"
        gold_file = data / "train_gold.json"
        self.catalog = read_json(catalog_file)
        self.gold = read_json(gold_file)
        self.items = {r["item_id"]: i for i, r in enumerate(self.catalog)}
        self.queries = {r["query_id"]: r for r in self.gold}
        labels = {r["item_id"] for r in self.gold}
        if len(self.items) != len(self.catalog) or len(self.queries) != len(self.gold):
            raise ValueError("Duplicate product or query IDs in release")
        if len(labels) != len(self.gold) or not labels <= self.items.keys():
            raise ValueError("Expected one labeled group per catalog product")
        self.validate_reviews(self.gold)
        self.hashes = {"catalog": file_hash(catalog_file), "gold": file_hash(gold_file)}
        self.split = stratified_split(self.gold)
        self.split_id = digest(self.split)
        manifest = {"seed": SEED, "inputs": self.hashes, "split_id": self.split_id,
                    "queries": self.split}
        path = out / "split.json"
        if path.exists():
            if read_json(path) != manifest:
                raise ValueError("Existing split or input fingerprints differ. Use a new --out.")
        else:
            write_json(path, manifest)

    @staticmethod
    def validate_reviews(rows):
        if any(len(r["reviews"]) != 5 or not all(v["text"].strip() for v in r["reviews"])
               for r in rows):
            raise ValueError("Expected five nonempty reviews in each query")

    def rows(self, subset):
        if subset == "test":
            rows = read_json(self.data / "test_queries.json")
            self.validate_reviews(rows)
            if len({r["query_id"] for r in rows}) != len(rows):
                raise ValueError("Duplicate test query ID")
            return rows
        if subset == "all":
            return sorted(self.gold, key=lambda r: r["query_id"])
        return [self.queries[q] for q in self.split[subset]]


def top_indices(scores, k):
    """Resolve ties at the cutoff and within the result by catalog row order."""
    k = min(k, len(scores))
    cutoff = np.partition(scores, len(scores) - k)[-k]
    higher = np.flatnonzero(scores > cutoff)
    equal = np.flatnonzero(scores == cutoff)[:k - len(higher)]
    chosen = np.concatenate((higher, equal))
    return chosen[np.lexsort((chosen, -scores[chosen]))]


def metrics(ranking, gold):
    hits = ranking == np.asarray(gold)[:, None]
    return {f"recall@{k}": float(hits[:, :k].any(axis=1).mean()) for k in (10, 50, 100)}


def save_run(project, method, subset, rows, ranking, config, seconds):
    ranking = np.asarray(ranking, dtype=np.int32)
    expected = (len(rows), min(TOP_K, len(project.catalog)))
    if ranking.shape != expected or ranking.min() < 0 or ranking.max() >= len(project.catalog):
        raise ValueError("Invalid ranking shape or product index")
    if np.any(np.diff(np.sort(ranking, axis=1), axis=1) == 0):
        raise ValueError("Duplicate product in ranking")
    ids = [r["query_id"] for r in rows]
    info = {"method": method, "subset": subset, "config": config, "seed": SEED,
            "input_sha256": dict(project.hashes), "split_id": project.split_id,
            "queries": len(ids), "catalog_size": len(project.catalog),
            "seconds": round(seconds, 2),
            "ranking_sha256": hashlib.sha256(ranking.astype("<i4").tobytes()).hexdigest()}
    if subset == "test":
        info["input_sha256"]["test"] = file_hash(project.data / "test_queries.json")
    else:
        info["metrics"] = metrics(ranking, [project.items[r["item_id"]] for r in rows])
    output = project.out / method / subset
    atomic_write(output / "ranking.npz", lambda f: np.savez_compressed(f, ids=ids, ranking=ranking))
    write_json(output / "metrics.json", info)
    print(json.dumps({k: info[k] for k in ("method", "subset", "queries", "seconds", "metrics")
                      if k in info}), flush=True)
