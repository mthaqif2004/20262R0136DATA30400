"""Colab T4 experiment. The input archive admits only the approved train/dev split."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from .data import MODEL as CONTRIEVER, REVISION as CONTRIEVER_REV, SEED, atomic_write, file_hash, read_json, top_indices, write_json
from .stage4_assets import LOCKED_FILES
from .wave3a import Native, require, weighted_rrf
from .wave3b import NAMES, WEIGHTS
from .wave4b_data import (ALPHAS, DOC_BATCH, QUERY_BATCH, TEST_QUERIES, choose_b1, choose_fusion,
                          load_inputs, metrics, padded, provenance, rank_reviews, ship_gate)
from .wave4b_train import encode, listing, pack, snapshot, train


EXPECTED = {
    "wave4b-dev-train.zip": "da91940f947c91a5f1fb022bdb82070cbbbf8123a3bd1dae545b9b3cdedf5ca7",
    "data304-dev-audit-inputs.zip": "51099deb415f5b59630d981fd658cbc5cfeac20ccc2c1ac7a83e05556c17a574",
    "contriever-v3.pt": LOCKED_FILES["contriever-v3.pt"],
}


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def stage(report, name):
    started = perf_counter()
    record = report["stages"][name] = {"start_utc": now(), "status": "complete"}
    print(f"BEGIN {name} {record['start_utc']}", flush=True)
    try:
        yield
    except BaseException:
        record["status"] = "interrupted"
        raise
    finally:
        record.update(end_utc=now(), seconds=perf_counter() - started)
        print(f"END {name} {record['end_utc']} {record['seconds']:.3f}s {record['status']}", flush=True)


def timed_cuda(torch, fn):
    torch.cuda.synchronize()
    start = perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, perf_counter() - start


def score(torch, model, tokenizer, ctx, alphas, format_doc, measure_centroid=False, *, dtype=None,
          check=lambda: None):
    device = next(model.parameters()).device
    result = {a: Native(np.empty((len(ctx.dev), 200), dtype=np.int32),
                        np.empty((len(ctx.dev), 200), dtype=np.float32)) for a in alphas}
    order = sorted(range(len(ctx.dev)), key=lambda i: ctx.dev[i]["query_id"])
    timings = {"review_encode_seconds": 0., "review_dot_seconds": 0.,
               "rank_seconds_per_alpha": 0., "centroid_scoring_seconds": 0.}
    with torch.inference_mode():
        docs = torch.empty((len(ctx.catalog), model.config.hidden_size), dtype=torch.float32, device=device)
        start = perf_counter()
        offset = 0
        for j, (items, keep) in enumerate(padded(ctx.catalog, DOC_BATCH), 1):
            check()
            ids, mask = pack(tokenizer, [format_doc(item) for item in items], 320)
            docs[offset:offset + keep] = encode(torch, model, ids, mask, dtype=dtype)[:keep]
            offset += keep
            if j % 250 == 0:
                print(f"Catalog encoded {offset:,}/{len(docs):,}", flush=True)
        torch.cuda.synchronize()
        timings["catalog_encode_seconds"] = perf_counter() - start
        for j, (rows, keep) in enumerate(padded(order, QUERY_BATCH), 1):
            check()
            def review_embeddings():
                texts = [r["text"] for i in rows for r in ctx.dev[i]["reviews"]]
                return encode(torch, model, *pack(tokenizer, texts, 96), dtype=dtype).reshape(QUERY_BATCH, 5, -1)
            reviews, seconds = timed_cuda(torch, review_embeddings)
            timings["review_encode_seconds"] += seconds
            ranking, call = rank_reviews(torch, reviews, docs, alphas, return_timing=True)
            timings["review_dot_seconds"] += call["dot_seconds"]
            timings["rank_seconds_per_alpha"] += call["ranking_seconds"] / len(alphas)
            if measure_centroid:
                def centroid():
                    matrix = (torch.nn.functional.normalize(reviews.mean(1), dim=-1) @ docs.T).cpu().numpy()
                    return [top_indices(row, 200) for row in matrix]
                _, seconds = timed_cuda(torch, centroid)
                timings["centroid_scoring_seconds"] += seconds
            selected = rows[:keep]
            for alpha, batch in ranking.items():
                result[alpha].ranks[selected] = batch.ranks[:keep]
                result[alpha].scores[selected] = batch.scores[:keep]
            if j % 50 == 0:
                print(f"Multi-review queries ranked {min(j * QUERY_BATCH, len(order)):,}/{len(order):,}", flush=True)
    for values in result.values():
        check_ranking(values.ranks, len(ctx.dev), 200, len(ctx.catalog))
        require(np.isfinite(values.scores).all(), "Invalid dense scores")
    return result, timings


def projected(timing, n):
    scale = TEST_QUERIES / n
    search = timing["review_dot_seconds"] + timing["rank_seconds_per_alpha"]
    return {
        "rate_assumption": "Same throughput as timed T4 components. L4 latency is unmeasured.",
        "test_queries": TEST_QUERIES,
        "cold_test_encode_seconds": timing["catalog_encode_seconds"] + scale * timing["review_encode_seconds"],
        "cold_test_retrieval_seconds": timing["catalog_encode_seconds"] + scale * (timing["review_encode_seconds"] + search),
        "test_overhead_vs_centroid_seconds": scale * max(0., search - timing["centroid_scoring_seconds"]),
    }


def write_ranks(path, ctx, native, **extra):
    atomic_write(path, lambda f: np.savez_compressed(f, ids=[r["query_id"] for r in ctx.dev],
        ranking=native.ranks, native_scores=native.scores, sha256=ranking_hash(native.ranks), **extra))


def b1(torch, args, ctx, sources, baseline):
    from huggingface_hub import snapshot_download
    from .neural import document
    from .stage4_gpu import FrozenDense

    path = Path(snapshot_download(CONTRIEVER, revision=CONTRIEVER_REV, token=False, local_files_only=args.offline,
        allow_patterns=["config.json", "tokenizer*.json", "vocab.txt", "special_tokens_map.json"]))
    encoder = FrozenDense(torch, path, args.inputs / "contriever-v3.pt", 320)
    model = encoder.model.to("cuda").eval()
    candidates, timing = score(torch, model, encoder.tokenizer, ctx, ALPHAS, document, measure_centroid=True)
    victor, trials = choose_b1(ctx, sources, baseline, candidates)
    chosen = trials[victor][0]
    cache = args.out / "b1-selected.npz"
    write_ranks(cache, ctx, chosen)
    result = {"selected": victor, "selection": "Pilot fused @50, then @100. Exact ties favor locked.",
              "timing": timing, "projection": projected(timing, len(ctx.dev)),
              "input_hashes": ctx.input_hashes, "selected_file_sha256": file_hash(cache),
              "trials": {label: {"standalone": metrics(ctx, native.ranks, (10, 50, 100)),
                                 "fused": metrics(ctx, fused, (50, 100))}
                         for label, (native, fused) in trials.items()}}
    return result, chosen


def read_b1(args, ctx):
    report = read_json(args.out / "b1-report.json")
    path = args.out / "b1-selected.npz"
    require(report["input_hashes"] == ctx.input_hashes and file_hash(path) == report["selected_file_sha256"],
            "B1 checkpoint identity differs")
    with np.load(path, allow_pickle=False) as cache:
        ranking, scores = cache["ranking"], cache["native_scores"]
        require(cache["ids"].tolist() == [r["query_id"] for r in ctx.dev]
                and ranking_hash(ranking) == str(cache["sha256"]), "B1 cache rows differ")
    return report, Native(ranking, scores)


def gpu_run(torch, args, report, ctx, sources, baseline):
    import transformers
    from .neural import seed_all

    device = torch.device("cuda:0")
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(device)
            and torch.cuda.get_device_capability(device) == (7, 5), "Select an NVIDIA T4 runtime in Colab")
    seed_all(SEED)
    report["runtime"] = {"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
                         "transformers": transformers.__version__, "autocast": "FP16", "gradient_checkpointing": True,
                         "catalog_batch": DOC_BATCH, "query_batch": QUERY_BATCH}
    with stage(report, "B1.contriever_mean_max"):
        if args.resume and (args.out / "b1-report.json").is_file():
            report["b1"], selected = read_b1(args, ctx)
            print("Reused B1 rankings", flush=True)
        else:
            report["b1"], selected = b1(torch, args, ctx, sources, baseline)
            write_json(args.out / "b1-report.json", report["b1"])
    print("B1_RESULT", json.dumps(report["b1"]), flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    with stage(report, "B2.roberta_training"):
        seed_all(SEED)
        started = perf_counter()
        model, tokenizer = snapshot(torch, device, args.offline)
        print(f"Pinned RoBERTa initialization took {perf_counter() - started:.2f}s", flush=True)
        receipt = args.out / "b2-training.json"
        if args.resume and receipt.is_file():
            report["b2"] = read_json(receipt)
            path = args.out / "weights.pt"
            require(report["b2"]["recipe"]["input_hashes"] == ctx.input_hashes and file_hash(path) == report["b2"]["sha256"],
                    "B2 checkpoint identity differs")
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            print("Reused trained RoBERTa weights", flush=True)
        else:
            report["b2"] = train(torch, model, tokenizer, ctx, args.out, args.resume)
            model.config.save_pretrained(args.out / "encoder")
            tokenizer.save_pretrained(args.out / "encoder")
            write_json(receipt, report["b2"])
        model.eval()
    print("B2_RESULT", json.dumps(report["b2"]), flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    with stage(report, "B3.roberta_scoring_and_fusion"):
        variants, timing = score(torch, model, tokenizer, ctx, ALPHAS, lambda item: listing(item, tokenizer.sep_token))
        sources[NAMES[1]] = selected
        alpha, weights, fused = choose_fusion(ctx, sources, variants)
        native = variants[alpha]
        path = args.out / "roberta-dev-ranks.npz"
        write_ranks(path, ctx, native, alpha=alpha, fused=fused, rrf_weights=weights, alphas=list(variants),
                    rankings_by_alpha=np.stack([v.ranks for v in variants.values()]),
                    scores_by_alpha=np.stack([v.scores for v in variants.values()]))
        four = tuple(v.ranks for v in sources.values())
        start = perf_counter()
        b1_fused = weighted_rrf(four, WEIGHTS, depth=50)
        four_seconds = perf_counter() - start
        start = perf_counter()
        timed_fused = weighted_rrf((*four, native.ranks), weights, depth=50)
        five_seconds = perf_counter() - start
        require(np.array_equal(timed_fused, fused[:, :50]), "Five-way fusion replay differs")
        projection = projected(timing, len(ctx.dev))
        new = projection["cold_test_retrieval_seconds"]
        overhead = report["b1"]["projection"]["test_overhead_vs_centroid_seconds"] if report["b1"]["selected"] != "locked" else 0.
        rrf_overhead = max(0., five_seconds - four_seconds) * TEST_QUERIES / len(ctx.dev)
        report["b3"] = {"selected_alpha": alpha, "rrf_k": 60, "rrf_sources": [*NAMES, "roberta-large"],
                        "rrf_weights": weights, "selection": "Pilot fused @50, then @100",
                        "standalone": {str(a): metrics(ctx, v.ranks, (10, 50, 100)) for a, v in variants.items()},
                        "fused": metrics(ctx, fused, (10, 50, 100)), "locked": metrics(ctx, baseline, (10, 50, 100)),
                        "timing": timing, "projection": projection, "roberta_added_seconds": new,
                        "b1_added_seconds": overhead, "rrf_added_seconds": rrf_overhead,
                        "b1_four_way_at50": metrics(ctx, b1_fused, (50,)),
                        "rank_artifact": str(path), "rank_artifact_sha256": file_hash(path)}
        report["ship_gate"] = ship_gate(ctx, fused, new + overhead + rrf_overhead)
    print("B3_RESULT", json.dumps(report["b3"]), flush=True)
    print("SHIP_GATE", json.dumps(report["ship_gate"]), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Validate all inputs on CPU and exit")
    mode.add_argument("--verify-data", action="store_true", help="Replay the archived dev shortlist on CPU and exit")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages and resume the Drive checkpoint if present")
    parser.add_argument("--offline", action="store_true", help="Use previously downloaded public model snapshots")
    args = parser.parse_args(argv)
    if not (args.verify or args.verify_data) and args.out is None:
        parser.error("--out is required for a T4 run")
    report = {"status": "running", "start_utc": now(), "holdout_records_decoded": 0,
              "provenance": provenance(), "stages": {}}
    print("PROVENANCE", json.dumps(report["provenance"]), flush=True)
    if args.verify or args.verify_data:
        ctx, _, baseline = load_inputs(args.inputs, EXPECTED, data_only=args.verify_data)
        print("CPU_VERIFY", json.dumps({"inputs": ctx.input_hashes, "train_queries": len(ctx.train),
                                        "pairs_verified": 0 if args.verify_data else len(ctx.groups),
                                        "locked_at50": metrics(ctx, baseline, (50,)),
                                        "holdout_records_decoded": 0}), flush=True)
        return 0
    require(args.resume or not (args.out / "checkpoint.pt").exists(), "Existing checkpoint. Launch with --resume.")
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    try:
        with stage(report, "preflight"):
            ctx, sources, baseline = load_inputs(args.inputs, EXPECTED)
            report["input_sha256"] = ctx.input_hashes
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        gpu_run(torch, args, report, ctx, sources, baseline)
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(end_utc=now(), elapsed_seconds=perf_counter() - start)
        write_json(args.out / "report.json", report)
        print(f"Report {args.out / 'report.json'}", flush=True)
    return 0
