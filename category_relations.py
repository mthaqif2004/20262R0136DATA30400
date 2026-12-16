"""Run the DATA304 category and individual-review comparisons on the original tuned retriever."""

import argparse
import hashlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from retrieval.category_ranking import (Blend, Evidence, WEIGHTS, comparison, make_evidence,
                                        select_pilot, top10_hits, union_scores)
from retrieval.data import (Project, SEED, TOP_K, digest, file_hash, read_json, save_run,
                            write_json)
from retrieval.fusion import fuse, load_run


STUDY = "category-relations-v1"
DENSE = "dense-tuned-train"
HYBRID = "rrf-bm25-w2-dense-tuned-train-weights-1-2"
COURSE_SPLIT = "395318012f609d8b28477b05eac67371daeb22ed7f6bb45b72c5fd977d2c839a"
COURSE_BASELINE = "e5ec4826ab14bb5efbd5ba5fe194678c745b19fb1504ffa9289e9bc6ca7ae6c3"


def check_inputs(project, pilot_size=500):
    dev = project.rows("dev")
    if not 0 < pilot_size < len(dev):
        raise ValueError("The pilot and remaining development set must both be nonempty")
    pilot = sorted(random.Random(SEED).sample(range(len(dev)), pilot_size))
    pilot_ids = [dev[i]["query_id"] for i in pilot]
    earlier = project.out / "rerank-pilot/pilot.json"
    if earlier.exists() and read_json(earlier)["query_ids"] != pilot_ids:
        raise ValueError("Pilot IDs differ from the earlier 500-query pilot")
    pilot_set = set(pilot)
    remaining = [i for i in range(len(dev)) if i not in pilot_set]
    lexical, lex_hash = load_run(project, "bm25-w2", "dev", dev)
    dense, dense_hash = load_run(project, DENSE, "dev", dev)
    pools = [union_scores(x, y) for x, y in zip(lexical, dense, strict=True)]
    control = np.asarray([Evidence(ids, base, {}).ranking(Blend(), TOP_K) for ids, base in pools])
    reference = np.asarray([fuse(x, y, weights=(1, 2)) for x, y in zip(lexical, dense, strict=True)])
    if not np.array_equal(control, reference):
        raise ValueError("Zero bonus must reproduce the original hybrid ordering")
    sha = hashlib.sha256(control.astype("<i4").tobytes()).hexdigest()
    if (project.out / HYBRID / "dev/metrics.json").is_file():
        _, saved_sha = load_run(project, HYBRID, "dev", dev)
        if sha != saved_sha:
            raise ValueError("Zero bonus differs from the saved hybrid ranking")
    if project.split_id == COURSE_SPLIT and sha != COURSE_BASELINE:
        raise ValueError("Expected the original 55.35% hybrid control on the course split")
    targets = np.array([project.items[r["item_id"]] for r in dev])
    hits = (control[:, :10] == targets[:, None]).any(1)
    print(f"Verified zero-bonus ranking: {hits.sum()}/{len(dev)} hits; "
          f"pilot {hits[pilot].sum()}/{pilot_size}, remaining {hits[remaining].sum()}/{len(remaining)}",
          flush=True)
    return pools, targets, pilot, remaining, {"bm25": lex_hash, "dense": dense_hash, "hybrid": sha}


def study(project, encoder, checked):
    from retrieval import category, neural
    import torch
    from torch.nn import functional as F

    start = perf_counter()
    pools, targets, pilot, remaining, hashes = checked
    train, dev = project.rows("train"), project.rows("dev")
    neural.seed_all(SEED)
    parent = neural.load_checkpoint(project, neural.checkpoint_dir(project, "train"), "train", encoder)
    encoder.model.requires_grad_(False).eval()
    dense_config = read_json(project.out / DENSE / "dev/metrics.json")["config"]
    if (dense_config.get("weights") != parent["weights_sha256"]
            or dense_config.get("training_config_id") != parent["config_id"]):
        raise ValueError("Use the original SageMaker checkpoint and its development ranking")
    batch = dense_config["batch_size"]
    feature_config = {**neural.ENCODING, **neural.runtime(encoder), "batch_size": batch,
                      "weights": parent["weights_sha256"], "training_config_id": parent["config_id"]}
    tax_file = project.data / "category_taxonomy.txt"
    taxonomy = category.Taxonomy.read(tax_file)
    leaf_indices = {name: i for i, name in enumerate(taxonomy.leaves)}
    labels = [leaf_indices[" > ".join(x.strip() for x in r["category_path"].split(">"))] for r in train]
    if len(set(labels)) != len(taxonomy.leaves):
        raise ValueError("Expected training examples for every taxonomy leaf")
    config = {"study": STUDY, "inputs": project.hashes, "split": project.split_id,
              "taxonomy": file_hash(tax_file), "sources": hashes, "features": feature_config,
              "training": category.TRAINING, "pilot_ids": [dev[i]["query_id"] for i in pilot],
              "bonus_weights": [0, *WEIGHTS], "rrf_constant": 60, "base_weights": [1, 2]}
    root = project.out / STUDY
    run_id = digest(config)
    cache = root / run_id
    write_json(cache / "config.json", config)
    device = encoder.device
    products = neural.catalog_embeddings(project, encoder, feature_config)
    prod_tensor = torch.from_numpy(products).to(device)
    train_products = prod_tensor[[project.items[r["item_id"]] for r in train]]
    dim = products.shape[1]
    group_size = max(1, batch // 5)
    print(f"Preparing frozen features for {len(train):,} training pairs and {len(dev):,} dev queries",
          flush=True)
    query_features = category.frozen_features(cache / "train-queries.npy", train, group_size,
                                              (len(train), dim), encoder.queries)
    train_queries = torch.from_numpy(query_features).to(device)
    review_features = category.frozen_features(cache / "dev-reviews.npy", dev, group_size,
                                              (len(dev), 5, dim), encoder.review_vectors)
    dev_queries = F.normalize(torch.from_numpy(review_features).to(device).mean(1), dim=-1)
    names = category.frozen_features(cache / "taxonomy-names.npy", taxonomy.nodes, batch,
                                     (len(taxonomy.nodes), dim),
                                     lambda texts: encoder.texts(texts, neural.PRODUCT_LENGTH))
    name_vectors = torch.from_numpy(names).to(device)
    train_targets = torch.tensor(labels, device=device)
    posteriors = {}
    for kind in ("flat", "graph"):
        print(f"Fitting category heads and predicting catalog categories: {kind}", flush=True)
        model = category.fit_heads(name_vectors, taxonomy, kind == "graph", train_queries,
                                   train_products, train_targets, cache / f"{kind}.pt")
        posteriors[kind] = (category.probabilities(model, dev_queries, model.query),
                            category.probabilities(model, prod_tensor, model.product))

    evidence = make_evidence(pilot, pools, posteriors, products, review_features, True)
    winner, pilot_result, table = select_pilot(evidence, targets[pilot])
    selection = {"run_id": run_id, "winner": asdict(winner), "variants": table}
    write_json(cache / "pilot-selection.json", selection)
    print("Frozen pilot winner:", json.dumps({**asdict(winner), **pilot_result}), flush=True)

    selected_posteriors = {winner.category: posteriors[winner.category]} if winner.category_weight else {}
    confirm = make_evidence(remaining, pools, selected_posteriors, products, review_features,
                            bool(winner.review_weight))
    check = comparison(top10_hits(confirm, targets[remaining], winner),
                       top10_hits(confirm, targets[remaining], Blend()))
    result = {"run_id": run_id, "winner": asdict(winner), "pilot": pilot_result, "remaining_dev": check,
              "advance": (pilot_result["hits"] > pilot_result["baseline_hits"]
                          and check["hits"] > check["baseline_hits"])}
    ranking = [None] * len(dev)
    for indices, group in ((pilot, evidence), (remaining, confirm)):
        for i, row in zip(indices, group, strict=True):
            ranking[i] = row.ranking(winner, TOP_K)
    save_run(project, f"{STUDY}/{run_id}/winner", "dev", dev, ranking,
             {"configuration": run_id, "blend": asdict(winner)}, perf_counter() - start)
    write_json(root / "comparison.json", {**result, "pilot_variants": table})
    print("Category comparison:", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", help="verify rankings and pilot on CPU")
    args = parser.parse_args()
    project = Project(Path("project_release/project_release"), Path("runs"))
    checked = check_inputs(project)
    if args.check_inputs:
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from retrieval import neural
    if not neural.torch.cuda.is_available():
        raise SystemExit("Use the course CUDA notebook for the full comparison.")
    study(project, neural.Encoder(neural.torch.device("cuda")), checked)


if __name__ == "__main__":
    main()
