"""Frozen CPU scoring and strict, course-order CSV publication."""

import csv
import hashlib
import io
import json

import numpy as np

from reranking_upgrade import order

from .data import atomic_write, file_hash, top_indices
from .lexical import BM25
from .score_blend import query_zscore
from .stage4_assets import LINEAR, STAGE1, STAGE2
from .wave3a import Native, require
from .wave3c_shipping_audit import neural_features, relative


HEADER = ["query_id", *[f"item_id_{i}" for i in range(1, 11)]]
THREADS = 1


def bm25_native(rows, catalog, depth, check):
    index = BM25(catalog, title_weight=2)
    ranks = np.empty((len(rows), depth), dtype=np.int32)
    native = np.empty(ranks.shape, dtype=np.float32)
    for i, row in enumerate(rows):
        check()
        scores = index.scores(row["reviews"])
        ranks[i] = top_indices(scores, depth)
        native[i] = scores[ranks[i]]
        if (i + 1) % 2000 == 0:
            print(f"BM25 ranked {i + 1:,}/{len(rows):,}", flush=True)
    return Native(ranks, native)


def load_heads(manifest, models, *, depth=30):
    import lightgbm

    wave4b = "members" in manifest
    members = manifest["members"] if wave4b else (
        manifest.get("bagged", {}).get("members") or [{"stage1": STAGE1, "stage2": STAGE2, "linear": LINEAR}])
    first, second, linear = [], [], []
    width = len(manifest["retrieval_features"]) + 66
    second_key = "fallback" if wave4b and depth == 20 else "stage2"
    for member in members:
        a, b = [lightgbm.Booster(model_str=models[member[name]].decode("utf-8"), params={"num_threads": THREADS})
                for name in ("stage1", second_key)]
        require(a.num_feature() == width and b.num_feature() == width + 14, "Frozen CPU head schema differs")
        if not wave4b:
            c = json.loads(models[member["linear"]])
            require(c["features"] == ["stage1_head_score_zscore", "deberta_head_logit_zscore"]
                    and len(c["coefficients"]) == 2 and np.isfinite([c["intercept"], *c["coefficients"]]).all(),
                    "Frozen CPU linear head schema differs")
            linear.append(c)
        first.append(a)
        second.append(b)
    return first, second, linear


def mean_tree_scores(models, features):
    flat = features.reshape(-1, features.shape[-1])
    scores = np.zeros(len(flat), dtype=np.float64)
    for model in models:
        scores += model.predict(flat, num_threads=THREADS)
    return (scores / len(models)).reshape(features.shape[:2])


def stage1(features, logits, models, check):
    result = np.empty(features.shape[:2], dtype=np.float64)
    for start in range(0, len(features), 128):
        check()
        idx = slice(start, start + 128)
        x = np.concatenate((features[idx], neural_features(logits[idx])), axis=-1)
        result[idx] = mean_tree_scores(models, x)
    require(np.isfinite(result).all(), "Invalid LightGBM stage-one scores")
    return result


def head_features(selected, stage_one, deberta):
    z = np.stack((query_zscore(stage_one), query_zscore(deberta)), axis=-1)
    return np.concatenate((selected, z, stage_one[..., None], deberta[..., None],
                           np.stack(relative(deberta), axis=-1), np.stack(relative(stage_one), axis=-1)), axis=-1)


def linear_scores(models, z):
    scores = np.zeros(z.shape[:2], dtype=np.float64)
    for model in models:
        scores += model["intercept"] + z @ np.asarray(model["coefficients"])
    return scores / len(models)


def cascade(slots, raw_features, minilm, margins, chosen, deberta, head, boosters, linear, check):
    candidates = np.take_along_axis(slots, chosen, axis=1)
    stage_one = np.take_along_axis(margins, chosen, axis=1)
    if head == "linear":
        scores = linear_scores(linear, np.stack((query_zscore(stage_one), query_zscore(deberta)), axis=-1))
    else:
        scores = np.empty(deberta.shape, dtype=np.float64)
        for start in range(0, len(slots), 128):
            check()
            idx = slice(start, start + 128)
            x = np.concatenate((raw_features[idx], neural_features(minilm[idx])), axis=-1)
            picked = chosen[idx]
            second = deberta[idx]
            first = stage_one[idx]
            x = head_features(x[np.arange(len(x))[:, None], picked], first, second)
            scores[idx] = mean_tree_scores(boosters, x)
    return order(candidates, scores)[:, :10]


def validate_csv(content, query_ids, catalog_ids):
    text = content.decode("utf-8", errors="strict")
    require(not text.startswith("\ufeff") and '"' not in text and "\0" not in text
            and all(line.endswith("\r\n") for line in text.splitlines(keepends=True)), "Unexpected CSV encoding, quotes or line endings")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    require(next(reader, None) == HEADER, "CSV header differs from the course submission schema")
    allowed, seen = set(catalog_ids), set()
    count = 0
    for expected, row in zip(query_ids, reader, strict=True):
        require(len(row) == 11 and row[0] == expected and row[0] not in seen, f"CSV query order or row width differs at row {count + 2}")
        ids = row[1:]
        require(len(set(ids)) == 10 and all(item in allowed and item.casefold() not in {"nan", "null", "none"} for item in ids)
                and all(field and not any(ch.isspace() for ch in field) for field in row), f"Invalid catalog prediction at row {count + 2}")
        seen.add(row[0])
        count += 1
    return count


def export_submission(path, query_ids, catalog_ids, top10, expected_sha=None):
    require(len(set(catalog_ids)) == len(catalog_ids), "Duplicate catalog IDs")
    require(top10.shape == (len(query_ids), 10) and top10.dtype.kind in "iu" and top10.min() >= 0
            and top10.max() < len(catalog_ids), "Invalid submission rank array")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(HEADER)
    for query, ranking in zip(query_ids, top10, strict=True):
        writer.writerow([query, *[catalog_ids[i] for i in ranking]])
    content = buffer.getvalue().encode("utf-8")
    rows = validate_csv(content, query_ids, catalog_ids)
    sha = hashlib.sha256(content).hexdigest()
    require(expected_sha is None or expected_sha == sha, f"Submission SHA-256 mismatch: expected {expected_sha}, got {sha}")
    atomic_write(path, lambda f: f.write(content))
    require(sha == file_hash(path), "On-disk CSV SHA-256 mismatch")
    return {"path": str(path.resolve()), "rows": rows, "bytes": len(content), "sha256": sha}
