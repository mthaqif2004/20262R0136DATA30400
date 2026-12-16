"""Evaluate frozen MiniLM or fine-tune it on 4,000 training groups on the course GPU."""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from retrieval.data import DEFAULT_DATA, SEED, Project, atomic_write, digest, file_hash, read_json, write_json
from retrieval.fusion import load_run


MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
ROOT = Path(__file__).resolve().parent
REVIEW_TOKENS = 48
PRODUCT_FIELDS = {"title": 64, "store": 12, "features": 96, "description": 64}
PILOT_SIZE = 500
DEPTH = 50
K = 60
TRAIN_SIZE = 4000
NEGATIVES = 4
TRAIN_LR = 1e-5


def shortlist(lexical, dense):
    """Union of two top-50 lists, ordered by the 1:2 score over the original top-100 lists."""
    items, positions = np.unique(np.concatenate((lexical, dense)), return_inverse=True)
    rr = np.zeros((2, len(items)), dtype=np.float64)
    rr[0, positions[:len(lexical)]] = 1.0 / (K + np.arange(1, len(lexical) + 1))
    rr[1, positions[len(lexical):]] = 1.0 / (K + np.arange(1, len(dense) + 1))
    equal = np.lexsort((items, -(rr[0] + rr[1])))
    weighted = np.lexsort((items, -(rr[0] + 2 * rr[1])))
    keep = np.zeros(len(items), dtype=bool)
    keep[equal[:DEPTH]] = True
    keep[weighted[:DEPTH]] = True
    return items[weighted[keep[weighted]]]


def pilot_inputs(project, remaining=False):
    rows = project.rows("dev")
    selected = sorted(random.Random(SEED).sample(range(len(rows)), PILOT_SIZE))
    if remaining:
        pilot = set(selected)
        selected = [i for i in range(len(rows)) if i not in pilot]
    lexical, lex_hash = load_run(project, "bm25-w2", "dev", rows)
    dense, dense_hash = load_run(project, "dense-tuned-train", "dev", rows)
    pools = [shortlist(lexical[i], dense[i]) for i in selected]
    return [rows[i] for i in selected], pools, {"bm25": lex_hash, "dense": dense_hash}


def join_parts(parts, sep):
    output = []
    for part in parts:
        if part:
            if output:
                output.append(sep)
            output.extend(part)
    return output


def prepare_tokens(tokenizer, rows, catalog, pools):
    def tokenize(texts, limit):
        return tokenizer(texts, add_special_tokens=False, truncation=True, max_length=limit,
                         return_attention_mask=False, return_token_type_ids=False)["input_ids"]

    reviews = tokenize([r["text"] for row in rows for r in row["reviews"]], REVIEW_TOKENS)
    queries = [join_parts(reviews[i:i + 5], tokenizer.sep_token_id) for i in range(0, len(reviews), 5)]
    item_ids = sorted({int(i) for pool in pools for i in pool})
    docs = {}
    for start in range(0, len(item_ids), 512):
        ids = item_ids[start:start + 512]
        fields = [tokenize([catalog[i][field] for i in ids], limit)
                  for field, limit in PRODUCT_FIELDS.items()]
        for i, parts in zip(ids, zip(*fields, strict=True), strict=True):
            docs[i] = join_parts(parts, tokenizer.sep_token_id)
    return queries, docs


def pair_example(tokenizer, query, doc):
    prefix = [tokenizer.cls_token_id, *query, tokenizer.sep_token_id]
    suffix = [*doc, tokenizer.sep_token_id]
    return {"input_ids": prefix + suffix, "token_type_ids": [0] * len(prefix) + [1] * len(suffix)}


def score_query(model, tokenizer, device, query, docs, pool, batch_size):
    # Batch similarly sized products together, then restore their original positions.
    order = sorted(range(len(pool)), key=lambda pos: len(docs[pool[pos]]))
    result = np.empty(len(pool), dtype=np.float32)
    for start in range(0, len(pool), batch_size):
        positions = order[start:start + batch_size]
        examples = [pair_example(tokenizer, query, docs[pool[pos]]) for pos in positions]
        encoded = tokenizer.pad(examples, padding=True, return_attention_mask=True,
                                return_tensors="pt").to(device)
        logits = model(**encoded).logits
        if logits.shape != (len(positions), 1):
            raise ValueError("Expected one relevance logit per query-product pair")
        result[positions] = logits[:, 0].float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Reranker returned a non-finite score")
    return result


def evaluate(rows, pools, targets, scores):
    baseline = []
    cross_only = []
    blended = []
    output = []
    for pool, target, values in zip(pools, targets, scores, strict=True):
        values = values[:len(pool)]
        if not np.isfinite(values).all():
            raise ValueError("Incomplete scores")
        # Stable sort breaks ties by the incoming hybrid rank.
        ce_order = np.argsort(-values, kind="stable")
        ce_ranks = np.empty(len(pool), dtype=int)
        ce_ranks[ce_order] = np.arange(1, len(pool) + 1)
        hybrid_ranks = np.arange(1, len(pool) + 1)
        combined = 1 / (K + hybrid_ranks) + 1 / (K + ce_ranks)
        blended_top = pool[np.argsort(-combined, kind="stable")[:10]]
        baseline.append(target in pool[:10])
        cross_only.append(target in pool[ce_order[:10]])
        blended.append(target in blended_top)
        output.append(blended_top)
    base = np.array(baseline)

    def comparison(hits):
        hits = np.asarray(hits)
        return {"hits": int(hits.sum()), "recall@10": float(hits.mean()),
                "gained": int((hits & ~base).sum()), "lost": int((base & ~hits).sum())}

    return ({"queries": len(rows), "baseline": comparison(base),
             "cross_encoder_only": comparison(cross_only), "hybrid_plus_cross_encoder": comparison(blended)},
            np.array(output, dtype=np.int32))


def load_reranker(device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True, output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError("Checkpoint has missing or incompatible model weights")
    return tokenizer, model.to(device)


def run_evaluation(project, batch_size, prepare_only, trained=None, remaining=False):
    rows, pools, sources = pilot_inputs(project, remaining)
    stage = "remaining-dev" if remaining else "pilot"
    directory = trained.parent / stage if trained else project.out / "rerank-pilot"
    ids = [row["query_id"] for row in rows]
    targets = [project.items[row["item_id"]] for row in rows]
    candidates = np.full((len(rows), max(map(len, pools))), -1, dtype=np.int32)
    for i, pool in enumerate(pools):
        candidates[i, :len(pool)] = pool
    config = {"model": MODEL, "revision": REVISION, "seed": SEED, "pilot_size": len(rows),
              "candidate_depth_each": DEPTH, "rrf_k": K, "baseline_weights_bm25_dense": [1, 2],
              "primary": "hybrid_plus_cross_encoder", "blend_weights_hybrid_cross_encoder": [1, 1],
              "review_tokens_each": REVIEW_TOKENS, "product_field_limits": PRODUCT_FIELDS,
              "split_id": project.split_id, "inputs": project.hashes, "source_rankings": sources,
              "candidate_order_hash": digest(candidates.tolist()), "pilot_ids_hash": digest(ids)}
    if trained:
        config["trained_weights_sha256"] = file_hash(trained)
        config["development_subset"] = stage
    base_hits = sum(target in pool[:10] for target, pool in zip(targets, pools))
    covered = sum(target in pool for target, pool in zip(targets, pools))
    plan = {"config": config, "query_ids": ids, "pairs": sum(map(len, pools)),
            "baseline_hits": base_hits, "candidate_hits": covered}
    write_json(directory / "pilot.json", plan)
    print(f"{stage}: {len(rows)} queries, {plan['pairs']:,} pairs, baseline {base_hits}/{len(rows)}, "
          f"gold in shortlist {covered}/{len(rows)}", flush=True)
    if prepare_only:
        return

    # Set the persistent course cache before importing any Hugging Face modules.
    os.environ.setdefault("HF_HOME", str(ROOT.parent / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from retrieval.neural import seed_all
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("Open this script in the SageMaker conda_pytorch GPU kernel.")
    seed_all(SEED)
    device = torch.device("cuda")
    runtime = {"torch": str(torch.__version__), "transformers": transformers.__version__,
               "device": torch.cuda.get_device_name(0), "batch_size": batch_size, "precision": "fp32"}
    run_id = digest([config, runtime])
    cache = directory / f"scores-{run_id}.npz"
    scores = np.full(candidates.shape, np.nan, dtype=np.float32)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if not np.array_equal(data["candidates"], candidates) or data["ids"].tolist() != ids:
                raise ValueError("Score cache and candidate list disagree")
            scores = data["scores"]
            if scores.shape != candidates.shape:
                raise ValueError("Score cache has the wrong shape")
    todo = [i for i, pool in enumerate(pools) if not np.isfinite(scores[i, :len(pool)]).all()]
    started = perf_counter()
    if todo:
        print(f"Loading pinned MiniLM on {runtime['device']}. Queries left: {len(todo)}.", flush=True)
        tokenizer, model = load_reranker(device)
        if trained:
            model.load_state_dict(torch.load(trained, map_location="cpu", weights_only=True))
        model.eval()
        queries, docs = prepare_tokens(tokenizer, rows, project.catalog, pools)
        with torch.inference_mode():
            for n, i in enumerate(todo, 1):
                scores[i, :len(pools[i])] = score_query(model, tokenizer, device, queries[i],
                                                        docs, pools[i], batch_size)
                if n % 25 == 0 or n == len(todo):
                    atomic_write(cache, lambda f: np.savez_compressed(
                        f, ids=ids, candidates=candidates, scores=scores))
                    print(f"Scored {len(rows)-len(todo)+n}/{len(rows)} queries, "
                          f"{perf_counter()-started:.0f}s this run", flush=True)
    summary, top = evaluate(rows, pools, targets, scores)
    summary.update({"pairs": plan["pairs"], "candidate_hits": covered, "config": config,
                    "runtime": runtime, "seconds_this_invocation": round(perf_counter()-started, 2)})
    atomic_write(directory / "primary-top10.npz", lambda f: np.savez_compressed(f, ids=ids, ranking=top))
    write_json(directory / "metrics.json", summary)
    print("Remaining development result:" if remaining else "Pilot result:", json.dumps({key: summary[key] for key in
          ("queries", "baseline", "cross_encoder_only", "hybrid_plus_cross_encoder")}), flush=True)
    return summary


def training_inputs(project):
    from retrieval.neural import load_negatives

    train = project.rows("train")
    negatives, sha = load_negatives(project, SimpleNamespace(split="train", title_weight=2), train)
    if len(train) < TRAIN_SIZE or negatives.shape[1] < NEGATIVES:
        raise ValueError("Not enough training groups or mined negatives")
    by_category = defaultdict(list)
    for i, row in enumerate(train):
        by_category[row["category_path"]].append(i)
    # Sample proportionally to training category frequencies, rounding to exactly 4,000.
    counts = {k: len(v) * TRAIN_SIZE // len(train) for k, v in by_category.items()}
    categories = sorted(by_category, key=lambda k: (-(len(by_category[k]) * TRAIN_SIZE % len(train)), k))
    for k in categories[:TRAIN_SIZE - sum(counts.values())]:
        counts[k] += 1
    rng = random.Random(SEED)
    indices = [i for k in sorted(by_category) for i in rng.sample(by_category[k], counts[k])]
    rng.shuffle(indices)
    rows = [train[i] for i in indices]
    positives = [project.items[row["item_id"]] for row in rows]
    pools = np.column_stack((positives, negatives[indices, :NEGATIVES])).astype(np.int32)
    if np.any(np.diff(np.sort(pools, axis=1), axis=1) == 0):
        raise ValueError("Training group contains a duplicate product")
    return rows, pools, sha


def fit_epoch(model, tokenizer, device, queries, docs, pools, group_batch, directory,
              config_id, save_every=100):
    import torch
    import torch.nn.functional as F

    steps = (len(queries) + group_batch - 1) // group_batch
    warmup = max(1, round(steps * 0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_LR, weight_decay=0.01)
    resume = directory / "resume.pt"
    first, loss_sum = 0, 0.0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config_id"] != config_id:
            raise ValueError("Training resume configuration differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, loss_sum = state["steps_done"], state["loss_sum"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print(f"Resuming at update {first+1} of {steps}", flush=True)
    model.train()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    started = perf_counter()
    for step in range(first, steps):
        begin = step * group_batch
        end = min(begin + group_batch, len(queries))
        examples = [pair_example(tokenizer, queries[i], docs[pid])
                    for i in range(begin, end) for pid in pools[i]]
        encoded = tokenizer.pad(examples, padding=True, return_attention_mask=True,
                                return_tensors="pt").to(device)
        # Warm up to the peak rate, then linearly decay over the remaining updates.
        lr_scale = min((step + 1) / warmup, (steps - step) / max(1, steps - warmup))
        for group in optimizer.param_groups:
            group["lr"] = TRAIN_LR * lr_scale
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(**encoded).logits
        if logits.shape != (len(examples), 1):
            raise ValueError("Expected one relevance score per training pair")
        scores = logits.float().reshape(end - begin, pools.shape[1])
        # Column zero is each review group's true product. Other columns are its four negatives.
        loss = F.cross_entropy(scores, torch.zeros(end - begin, dtype=torch.long, device=device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += loss.item() * (end - begin)
        if (step + 1) % save_every == 0 or step + 1 == steps:
            state = {"config_id": config_id, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "steps_done": step + 1, "loss_sum": loss_sum,
                     "cpu_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}
            atomic_write(resume, lambda f: torch.save(state, f))
            print(f"Training {step+1}/{steps}, mean loss {loss_sum/end:.4f}, "
                  f"{perf_counter()-started:.0f}s this invocation", flush=True)
    return {"steps": steps, "mean_loss": loss_sum / len(queries)}


def train_checkpoint(project, rows, pools, config, directory):
    import torch
    import transformers
    from retrieval.neural import seed_all

    if not torch.cuda.is_available():
        raise SystemExit("Run fine-tuning in the course conda_pytorch GPU kernel.")
    device = torch.device("cuda")
    seed_all(SEED)
    config = {**config, "torch": str(torch.__version__), "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(0),
              "train_precision": "bf16" if torch.cuda.is_bf16_supported() else "fp32"}
    key = digest(config)
    weights = directory / "weights.pt"
    completed = directory / "model.json"
    if completed.exists():
        meta = read_json(completed)
        if meta["config_id"] != key or file_hash(weights) != meta["weights_sha256"]:
            raise ValueError("Saved weights or training configuration do not match")
        print("Reusing completed fine-tuned reranker.", flush=True)
        return weights
    tokenizer, model = load_reranker(device)
    queries, docs = prepare_tokens(tokenizer, rows, project.catalog, pools)
    history = fit_epoch(model, tokenizer, device, queries, docs, pools,
                        config["groups_per_batch"], directory, key)
    atomic_write(weights, lambda f: torch.save(model.state_dict(), f))
    write_json(completed, {"config": config, "config_id": key, "weights_sha256": file_hash(weights),
                           "training": history})
    (directory / "resume.pt").unlink(missing_ok=True)
    return weights


def run(batch_size, prepare_only, fine_tune=False, group_batch=4):
    project = Project(DEFAULT_DATA, ROOT / "runs")
    if not fine_tune:
        return run_evaluation(project, batch_size, prepare_only)
    os.environ.setdefault("HF_HOME", str(ROOT.parent / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    rows, pools, negatives_hash = training_inputs(project)
    pilot_rows, pilot_pools, _ = pilot_inputs(project)
    base_hits = sum(project.items[r["item_id"]] in pool[:10] for r, pool in zip(pilot_rows, pilot_pools))
    directory = project.out / "rerank-tuned-4k" / f"batch-{group_batch}"
    ids = [r["query_id"] for r in rows]
    config = {"model": MODEL, "revision": REVISION, "seed": SEED, "input_hashes": project.hashes,
              "split_id": project.split_id, "train_ids_hash": digest(ids),
              "training_pools_hash": digest(pools.tolist()), "bm25_negatives_sha256": negatives_hash,
              "groups": len(rows), "groups_per_batch": group_batch, "epochs": 1, "hard_negatives": NEGATIVES,
              "loss": "group softmax cross-entropy", "optimizer": "AdamW", "weight_decay": 0.01,
              "max_grad_norm": 1.0, "peak_lr": TRAIN_LR, "warmup_fraction": 0.05, "schedule": "linear",
              "review_tokens_each": REVIEW_TOKENS, "product_field_limits": PRODUCT_FIELDS}
    write_json(directory / "training-inputs.json", {"config": config, "train_query_ids": ids,
               "categories": len({r["category_path"] for r in rows}), "pairs": int(pools.size),
               "pilot_baseline_hits": base_hits, "pilot_count": len(pilot_rows)})
    print(f"Training plan: {len(rows):,} groups, {pools.size:,} pairs, 1 epoch. "
          f"Pilot baseline: {base_hits}/{len(pilot_rows)}.", flush=True)
    if prepare_only:
        return
    weights = train_checkpoint(project, rows, pools, config, directory)
    pilot = run_evaluation(project, batch_size, False, trained=weights)
    if pilot["hybrid_plus_cross_encoder"]["hits"] <= pilot["baseline"]["hits"]:
        print("Pilot did not beat the hybrid baseline. Stopping here.", flush=True)
        return
    print("Pilot passed. Evaluating the same weights on the other 1,500 development queries.", flush=True)
    run_evaluation(project, batch_size, False, trained=weights, remaining=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Check the shortlist and baseline on CPU")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fine-tune", action="store_true", help="Run the one-epoch supervised reranker pilot")
    parser.add_argument("--train-groups-per-batch", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.train_groups_per_batch < 1:
        parser.error("Batch sizes must be positive")
    run(args.batch_size, args.prepare_only, args.fine_tune, args.train_groups_per_batch)
