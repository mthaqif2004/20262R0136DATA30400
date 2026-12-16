"""Wave 3B baseline and training artifact reuse."""

import random
import shutil

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from retrieval_upgrade import STUDY
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .wave3a import DEPTH, require


BASELINE_FILES = ("dev-scores.npz", "logistic.json", "stacker_compact.txt", "stacker_full.txt", "loading.json")
TRAIN_RANK_NAMES = ("wave3b-contriever-v3-train", "wave3b-colbert-4k-train")
PAIRS_FILE = "mining-pairs.npz"


def ranks_on_disk(project, name):
    return sorted((project.out / STUDY).glob(f"{name}-*.npz"))


def matching_ranks(project, name, ids, expected):
    if expected is None:
        return None
    for path in ranks_on_disk(project, name):
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["sha256"]) != expected or saved["ids"].tolist() != ids:
                continue
            ranking = saved["ranking"]
            check_ranking(ranking, len(ids), min(DEPTH, len(project.catalog)), len(project.catalog))
            require(ranking_hash(ranking) == expected, f"Training rank fingerprint mismatch: {path}")
            return ranking
    return None


def previous_report(directory, current):
    report = read_json(directory / "report.json")
    for name in ("wave3a_report_sha256", "shortlist_sha256"):
        require(report.get(name) == current[name], f"Reuse folder has a different {name}")
    return report


def copy_file(source, target):
    def write(destination):
        with source.open("rb") as stream:
            shutil.copyfileobj(stream, destination)

    atomic_write(target, write)


def restore_baseline(source, destination, report, ctx, candidates, base_model, expected_weights, measures):
    baseline = report.get("baseline", {})
    require(baseline.get("weights_sha256") == expected_weights
            and report.get("lightgbm_checkpoint_sha256") == file_hash(base_model)
            and "scoring" in baseline and "metrics" in baseline,
            "Reuse folder is missing a complete baseline or uses different model weights")
    score_file = source / "baseline" / "dev-scores.npz"
    with np.load(score_file, allow_pickle=False) as data:
        require(data["ids"].tolist() == [row["query_id"] for row in ctx.dev]
                and np.array_equal(data["candidates"], candidates), "Reused baseline scores are misaligned")
        for name in ("lightgbm", "deberta", "logistic", "stacker_compact", "stacker_full"):
            scores = data[name]
            require(scores.shape == candidates.shape and np.isfinite(scores).all()
                    and measures(scores) == baseline["metrics"].get(name), f"Invalid reused baseline scores: {name}")
        base = data["lightgbm"]
    for name in BASELINE_FILES:
        candidate = source / "baseline" / name
        if candidate.is_file():
            copy_file(candidate, destination / name)
    return baseline, base


def fold_indices(pilot, count):
    held_folds = np.array_split(np.random.default_rng(SEED).permutation(pilot), count)
    return [(np.setdiff1d(pilot, held, assume_unique=True), held) for held in held_folds]


def write_folds(path, base, folds, pilot):
    atomic_write(path, lambda stream: np.savez_compressed(
        stream, base=base, pilot=pilot, folds=np.stack([values[pilot] for _, _, values in folds])))


def read_folds(path, expected_base, pilot, count):
    with np.load(path, allow_pickle=False) as saved:
        base, values = saved["base"], saved["folds"]
        require(np.array_equal(saved["pilot"], pilot) and np.array_equal(base, expected_base)
                and values.shape == (count, len(pilot), base.shape[1]) and np.isfinite(values).all(),
                "Saved nested LightGBM margins are inconsistent with the baseline")
    folds = []
    for (fit, held), value in zip(fold_indices(pilot, count), values, strict=True):
        margins = np.full(base.shape, np.nan, dtype=np.float64)
        margins[pilot] = value
        folds.append((fit, held, margins))
    return base, folds


def mining_identity(ctx, rrf_weights, negatives, variants):
    return {"split": ctx.project.split_id, "train_ids_sha256": digest([row["query_id"] for row in ctx.train]),
            "train_groups": len(ctx.train), "rrf_k": 60, "rrf_weights": list(rrf_weights),
            "hard_negatives": negatives, "max_variant_negatives_per_group": variants}


def restore_groups(source, mining, ctx, identity):
    path = source / PAIRS_FILE
    if not path.is_file():
        return None
    require(all(mining.get(k) == v for k, v in identity.items()), "Mined groups do not match the current recipe")
    with np.load(path, allow_pickle=False) as saved:
        rows = saved["groups"]
    n, width = identity["train_groups"], identity["hard_negatives"] + 1
    require(rows.shape == (n, width + 1) and rows.dtype.kind in "iu", "Invalid saved mining group shape")
    ordered = random.Random(SEED).sample(range(n), n)
    gold = [ctx.project.items[ctx.train[i]["item_id"]] for i in ordered]
    products = rows[:, 1:]
    require(rows[:, 0].tolist() == ordered and products[:, 0].tolist() == gold
            and (products >= 0).all() and (products < len(ctx.project.catalog)).all()
            and (np.diff(np.sort(products, axis=1), axis=1) != 0).all(), "Invalid saved mining group indices")
    groups = [(row[0], row[1:]) for row in rows.tolist()]
    require(digest(groups) == mining["pairs_sha256"], "Mined pair fingerprint mismatch")
    return groups


def save_mining(directory, groups, mining):
    rows = np.asarray([[index, *products] for index, products in groups], dtype=np.int32)
    atomic_write(directory / PAIRS_FILE, lambda stream: np.savez_compressed(stream, groups=rows))
    write_json(directory / "mining.json", mining)
