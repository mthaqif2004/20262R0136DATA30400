"""Evaluate weighted reciprocal-rank fusion on saved top-100 runs."""

import hashlib
from collections import Counter
from time import perf_counter

import numpy as np

from .data import TOP_K, dense_name, file_hash, read_json, save_run


def load_run(project, name, subset, rows):
    root = project.out / name / subset
    info = read_json(root / "metrics.json")
    inputs = dict(project.hashes)
    if subset == "test":
        inputs["test"] = file_hash(project.data / "test_queries.json")
    if (info["method"] != name or info["subset"] != subset or info["input_sha256"] != inputs
            or info["split_id"] != project.split_id):
        raise ValueError("Ranking provenance mismatch")
    with np.load(root / "ranking.npz", allow_pickle=False) as packed:
        ranking = packed["ranking"]
        if packed["ids"].tolist() != [r["query_id"] for r in rows]:
            raise ValueError("Different query IDs or query order")
    if hashlib.sha256(ranking.astype("<i4").tobytes()).hexdigest() != info["ranking_sha256"]:
        raise ValueError("Ranking checksum mismatch")
    return ranking, info["ranking_sha256"]


def fuse(a, b, k=TOP_K, weights=(1, 1)):
    scores = Counter()
    for ranking, weight in zip((a, b), weights, strict=True):
        for rank, item in enumerate(ranking, 1):
            scores[int(item)] += weight / (60 + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def run(project, args):
    start = perf_counter()
    rows = project.rows(args.split)
    lex = f"bm25-w{args.title_weight}"
    dense = dense_name(args.model, args.trained_on)
    a, hash_a = load_run(project, lex, args.split, rows)
    b, hash_b = load_run(project, dense, args.split, rows)
    weights = tuple(args.weights)
    ranking = [fuse(x, y, weights=weights) for x, y in zip(a, b, strict=True)]
    name = f"rrf-{lex}-{dense}"
    if weights != (1, 1):
        name += f"-weights-{weights[0]}-{weights[1]}"
    save_run(project, name, args.split, rows, ranking,
             {"rrf_constant": 60, "weights": weights, "sources": {lex: hash_a, dense: hash_b}},
             perf_counter() - start)
