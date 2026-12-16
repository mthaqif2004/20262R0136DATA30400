"""Wave 4B cache identities, pilot selection, and blockwise retrieval."""

import hashlib
import json
import random
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from .data import SEED, file_hash, top_indices
from .stage4_assets import CATALOG_SHA
from .wave3a import Native, require, weighted_rrf
from .wave3b import NAMES, WEIGHTS, NEGATIVES, VARIANTS
from .wave3b_cache import mining_identity, restore_groups
from .wave3c_audit import A, B, CACHE_FILES, arrays
from .wave3c_probe import count_hits


MODEL = "FacebookAI/roberta-large"
REVISION = "722cf37b1afa9454edce342e7895e588b6ff1d59"
MODEL_SHA = "047c85f0b96269cd62e6f732644f067004eebd95af5b5d35965ae2528f13bf38"
ALPHAS = (0., .25, .5, .75, 1.)
TEST_QUERIES = 19858
DOC_BATCH, QUERY_BATCH, BLOCK = 32, 8, 4096


def provenance():
    return {"model": MODEL, "revision": REVISION, "safetensors_sha256": MODEL_SHA,
            "objective": "Self-supervised masked language modeling", "documented_supervised_retrieval_data": [],
            "documented_pretraining": ["BookCorpus", "English Wikipedia", "CC-News", "OpenWebText", "Stories"],
            "scope": "The published checkpoint has no documented Amazon retrieval supervision. Public sources do not establish page-level exclusion of incidental Amazon text in web corpora.",
            "paper": "https://arxiv.org/abs/1907.11692",
            "weights": f"https://huggingface.co/{MODEL}/blob/{REVISION}/model.safetensors"}


def load_inputs(root, expected, data_only=False):
    names = {"wave4b-dev-train.zip", "data304-dev-audit-inputs.zip"}
    if not data_only:
        names.update(("contriever-v3.pt", "mining-pairs.npz"))
    require(all((root / name).is_file() for name in names), "Missing input files: " + ", ".join(sorted(n for n in names if not (root / n).is_file())))
    hashes = {n: file_hash(root / n) for n in sorted(names)}
    for name, sha in expected.items():
        if name in names:
            require(hashes[name] == sha, f"Wave 4B input SHA-256 differs: {name}")
    with ZipFile(root / "wave4b-dev-train.zip") as z:
        require(set(z.namelist()) == {"catalog.json", "train.json", "dev.json", "split.json"}, "Unexpected course archive layout")
        catalog_raw = z.read("catalog.json")
        require(hashlib.sha256(catalog_raw).hexdigest() == CATALOG_SHA, "Catalog checksum differs")
        catalog = json.loads(catalog_raw)
        split = json.loads(z.read("split.json"))
        train = json.loads(z.read("train.json"))
        dev = json.loads(z.read("dev.json"))
    ids = [r["query_id"] for r in dev]
    require(set(split) == {"split_id", "train", "dev"} and ids == split["dev"]
            and [r["query_id"] for r in train] == split["train"] and len(train) == 16000 and len(dev) == 2000,
            "Expected allowlisted training/dev records")
    require(len(set(split["train"]+ids)) == 18000 and len(catalog) == 50000, "Invalid course datasets")
    items = {r["item_id"]: i for i, r in enumerate(catalog)}
    require(len(items) == len(catalog) and all(len(r["reviews"]) == 5 for r in train + dev), "Unexpected course record layout")
    p = np.asarray(sorted(random.Random(SEED).sample(range(len(dev)), 500)))
    c = np.setdiff1d(np.arange(len(dev)), p)
    gold = np.asarray([items[r["item_id"]] for r in dev])
    ctx = SimpleNamespace(train=train, dev=dev, gold=gold, pilot=p, confirmation=c,
                          project=SimpleNamespace(catalog=catalog, items=items, split_id=split["split_id"]))
    with ZipFile(root / "data304-dev-audit-inputs.zip") as z:
        b = json.loads(z.read(f"{B}/report.json"))
        raw_a = z.read(f"{A}/report.json")
        a = json.loads(raw_a)
        rank = arrays(z, f"{A}/a3-fused-dev.npz")
        require(a["status"] == b["status"] == "complete" and a["arms"]["A1"]["full_checkpoint_sha256"] == expected["contriever-v3.pt"]
                and b["wave3a_report_sha256"] == hashlib.sha256(raw_a).hexdigest()
                and np.array_equal(arrays(z, f"{B}/baseline/nested-base.npz")["pilot"], p)
                and rank["ids"].tolist() == ids and str(rank["split"]) == split["split_id"], "Wrong archived developer runs")
        baseline = rank["ranking"]
        require(ranking_hash(baseline) == str(rank["sha256"]) and ranking_hash(baseline[:, :50]) == b["shortlist_sha256"], "Wrong baseline shortlist")
        sources = {}
        for name in NAMES:
            options = [f"{A}/{CACHE_FILES[name]}"] if name in CACHE_FILES else [f"{A}/a3-{name}-dev.npz", *[n for n in z.namelist()
                        if n.startswith("runs/step2-validation-v1/") and n.endswith(f"/{name}-native.npz")]]
            pack = next((arrays(z, path) for path in options if path in z.namelist()), None)
            require(pack is not None and pack["ids"].tolist() == ids, f"Missing or misaligned {name} cache")
            r, s = pack["ranking"], pack["native_scores"]
            check_ranking(r, len(ids), 200, len(catalog))
            require(s.shape == r.shape and np.isfinite(s).all(), f"Invalid native scores for {name}")
            sources[name] = Native(r, s)
    require(np.array_equal(weighted_rrf(tuple(v.ranks for v in sources.values()), WEIGHTS), baseline)
            and count_hits(baseline, gold, (50,))["50"]["hits"] == 1766
            and count_hits(baseline[p], gold[p], (50,))["50"]["hits"] == 453, "Four-way replay differs")
    if not data_only:
        groups = restore_groups(root, b["mining"], ctx, mining_identity(ctx, WEIGHTS, NEGATIVES, VARIANTS))
        require(groups is not None and len(groups) == 16000, "Wave 3B training pairs missing")
        ctx.groups = groups
    ctx.catalog = catalog
    ctx.input_hashes = hashes
    return ctx, sources, baseline


def metrics(ctx, ranks, depths):
    return {name: count_hits(ranks[ix], ctx.gold[ix], depths) for name, ix in
            (("pilot", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None)))}


def key(ctx, ranks):
    hits = count_hits(ranks, ctx.gold[ctx.pilot], (50, 100))
    return hits["50"]["hits"], hits["100"]["hits"]


def choose_b1(ctx, sources, baseline, candidates):
    original = sources[NAMES[1]]
    ranks = [v.ranks for v in sources.values()]
    trials = {"locked": (original, baseline)}
    for alpha, candidate in candidates.items():
        fused = weighted_rrf(tuple(candidate.ranks if i == 1 else r for i, r in enumerate(ranks)), WEIGHTS)
        trials[str(alpha)] = candidate, fused
    winner = max(trials, key=lambda label: key(ctx, trials[label][1][ctx.pilot]))
    return winner, trials


def choose_fusion(ctx, sources, new):
    grid = [(tuple(WEIGHTS), w) for w in (.25, .5, 1., 1.5, 2., 3.)]
    for i in range(4):
        scaled = tuple(w * (.75 if i == j else 1.) for j, w in enumerate(WEIGHTS))
        grid.extend((scaled, w) for w in (1., 2.))
    ranks = tuple(v.ranks for v in sources.values())
    candidates = []
    for alpha, variant in new.items():
        for weights, w in grid:
            trial = weighted_rrf((*[v[ctx.pilot] for v in ranks], variant.ranks[ctx.pilot]), (*weights, w), depth=100)
            candidates.append((key(ctx, trial), alpha, (*weights, w)))
    _, alpha, weights = max(candidates, key=lambda v: (v[0], -v[2][-1], -v[1]))
    return alpha, weights, weighted_rrf((*ranks, new[alpha].ranks), weights, depth=200)


def ship_gate(ctx, fused, added_seconds):
    hits = count_hits(fused, ctx.gold, (50,))["50"]["hits"]
    return {"verdict": "PASS" if hits >= 1800 and added_seconds <= 480 else "FAIL",
            "pooled_at50_hits": hits, "added_l4_seconds": added_seconds, "target_added_seconds": 420,
            "required_hits": 1800, "maximum_added_seconds": 480}


def padded(values, size):
    for start in range(0, len(values), size):
        part = values[start:start + size]
        yield part + [part[-1]] * (size - len(part)), len(part)


def rank_reviews(torch, reviews, docs, alphas, depth=200, *, return_timing=False):
    """Keep the full score matrix off device and preserve catalog-row ties."""
    started = perf_counter()
    rows = len(reviews)
    mean = np.empty((rows, len(docs)), dtype=np.float32)
    peak = np.empty_like(mean)
    for start in range(0, len(docs), BLOCK):
        end = min(start + BLOCK, len(docs))
        raw = (reviews.float().flatten(0, 1) @ docs[start:end].float().T).reshape(rows, 5, -1)
        mean[:, start:end] = raw.mean(1).cpu().numpy()
        peak[:, start:end] = raw.amax(1).cpu().numpy()
    dot_seconds = perf_counter() - started
    started = perf_counter()
    results = {}
    for alpha in alphas:
        values = mean + alpha * peak
        ranks = np.array([top_indices(row, depth) for row in values], dtype=np.int32)
        results[alpha] = Native(ranks, np.take_along_axis(values, ranks, 1))
    if return_timing:
        return results, {"dot_seconds": dot_seconds, "ranking_seconds": perf_counter() - started}
    return results
