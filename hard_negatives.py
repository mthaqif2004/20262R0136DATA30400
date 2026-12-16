"""Compare two one-epoch Contriever continuations on the fixed development split."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from retrieval import neural
from retrieval.data import Project, SEED, read_json, save_run, write_json
from retrieval.fusion import fuse, load_run


STUDY = "hard-negatives-v1"


def mixed_pool(lexical, dense, gold):
    """Keep four lexical negatives. Add four high-ranking products outside the lexical eight."""
    if lexical.shape != (len(gold), 8) or len(dense) != len(gold):
        raise ValueError("Expected eight BM25 negatives and one dense ranking per training query")
    result = np.empty(lexical.shape, dtype=np.int32)
    for i, (lex, ranked, positive) in enumerate(zip(lexical, dense, gold, strict=True)):
        exclude = set(map(int, lex))
        if len(exclude) != 8 or positive in exclude:
            raise ValueError("Unexpected duplicate or positive in BM25 negatives")
        exclude.add(positive)
        new = [item for item in ranked if item not in exclude][:4]
        if len(set(new)) != 4:
            raise ValueError("Could not find four distinct additional dense negatives")
        result[i] = [*lex[:4], *new]
    return result


def ranked(project, encoder, directory, name, subset):
    """Only reuse a completed ranking tied to these checkpoint weights and queries."""
    weights = read_json(directory / "model.json")
    metadata = project.out / name / subset / "metrics.json"
    if metadata.is_file():
        config = read_json(metadata)["config"]
        if (config.get("weights") != weights["weights_sha256"]
                or config.get("training_config_id") != weights["config_id"]):
            raise ValueError(f"Existing {name}/{subset} ranking belongs to another checkpoint")
    else:
        args = SimpleNamespace(split=subset, model="tuned", trained_on="train", batch_size=48)
        neural.evaluate(project, args, encoder, directory=directory, method=name)
    return load_run(project, name, subset, project.rows(subset))


def compare(hits, reference):
    return {"hits": int(hits.sum()), "recall@10": float(hits.mean()),
            "gained": int((hits & ~reference).sum()), "lost": int((reference & ~hits).sum())}


def study(project, encoder):
    parent = neural.checkpoint_dir(project, "train")
    parent_info = neural.load_checkpoint(project, parent, "train", encoder)
    dev = project.rows("dev")
    train = project.rows("train")
    dev_gold = np.array([project.items[r["item_id"]] for r in dev])[:, None]
    train_gold = [project.items[r["item_id"]] for r in train]
    train_args = SimpleNamespace(split="train", title_weight=2,
                                 batch_size=parent_info["batch_size"], epochs=1)
    lexical, lex_sha = load_run(project, "bm25-w2", "dev", dev)
    lex_pool, pool_sha = neural.load_negatives(project, train_args, train)
    parent_name = "dense-tuned-train"
    if not (project.out / parent_name / "dev" / "metrics.json").exists():
        parent_name = f"{STUDY}/parent-dense"
    original, _ = ranked(project, encoder, parent, parent_name, "dev")
    original_hybrid = np.asarray([fuse(x, y, weights=(1, 2))
                                  for x, y in zip(lexical, original, strict=True)])
    baseline = (original_hybrid[:, :10] == dev_gold).any(1)
    print(f"Parent hybrid: {baseline.sum()}/{len(dev)} top-10 hits", flush=True)

    print(f"Mining from the parent checkpoint on {len(train):,} training queries", flush=True)
    dense_train, _ = ranked(project, encoder, parent, f"{STUDY}/parent-dense", "train")
    mixed = mixed_pool(lex_pool, dense_train, train_gold)
    mixed_sha = hashlib.sha256(mixed.astype("<i4", copy=False).tobytes()).hexdigest()
    results = {"dev_queries": len(dev), "parent_hybrid": compare(baseline, baseline)}
    hits = {}
    for arm, pool, sha in [("bm25", lex_pool, pool_sha), ("mixed", mixed, mixed_sha)]:
        print(f"Training continuation: {arm}", flush=True)
        directory = project.out / STUDY / arm / "checkpoint"
        neural.train(project, train_args, encoder, parent=parent, directory=directory,
                     negative_pool=(pool, sha), negative_source=arm, learning_rate=1e-5)
        name = f"{STUDY}/{arm}/dense"
        dense, dense_sha = ranked(project, encoder, directory, name, "dev")
        start = perf_counter()
        hybrid = np.asarray([fuse(x, y, weights=(1, 2))
                             for x, y in zip(lexical, dense, strict=True)])
        save_run(project, f"{STUDY}/{arm}/hybrid", "dev", dev, hybrid,
                 {"weights": [1, 2], "rrf_constant": 60,
                  "sources": {"bm25-w2": lex_sha, name: dense_sha}}, perf_counter() - start)
        hits[arm] = (hybrid[:, :10] == dev_gold).any(1)
        results[arm] = {"dense_recall@10": float((dense[:, :10] == dev_gold).any(1).mean()),
                        "hybrid_vs_parent": compare(hits[arm], baseline)}
    results["mixed_vs_bm25_control"] = compare(hits["mixed"], hits["bm25"])
    write_json(project.out / STUDY / "comparison.json", results)
    print("Hard-negative comparison:", json.dumps(results), flush=True)
    return results


def main():
    if not neural.torch.cuda.is_available():
        raise SystemExit("Select the course CUDA environment for this experiment.")
    project = Project(Path("project_release/project_release"), Path("runs"))
    neural.seed_all(SEED)
    study(project, neural.Encoder(neural.torch.device("cuda")))


if __name__ == "__main__":
    main()
