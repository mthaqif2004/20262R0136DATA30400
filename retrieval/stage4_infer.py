"""Run the frozen retrieval cascade on the unlabeled course test release."""

from time import perf_counter

STARTED = perf_counter()

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from candidate_audit import check_ranking, ranking_hash

from .data import SEED, digest, file_hash, read_json, write_json
from .stage4_assets import BAG_ZIP, CATALOG_SHA, CPU_ZIP, FEATURE_TOKENIZER, LOCKED_FILES, SPLIT_SHA, checked_files, cpu_assets, verify_assets
from .stage4_cpu import bm25_native, cascade, export_submission, load_heads, stage1
from .wave3a import Native, require, utc_now, weighted_rrf
from .wave3b import NAMES, WEIGHTS
from .wave3c_promotion import build_features


MODES = {"locked": {(30, "lightgbm"), (20, "linear")}, "wave4b": {(30, "lightgbm"), (20, "lightgbm")}}
TEST_COUNT = 19_858


class Run:
    def __init__(self, minutes, *, started=STARTED):
        self.deadline = started + minutes * 60
        self.stages = {}

    def check(self):
        require(perf_counter() < self.deadline, "Stage 4 inference exceeded its wall-clock budget")

    @contextmanager
    def stage(self, name):
        self.check()
        start = perf_counter()
        print("BEGIN", name, utc_now(), flush=True)
        try:
            yield
        finally:
            seconds = perf_counter() - start
            self.stages[name] = seconds
            print("END", name, utc_now(), f"{seconds:.3f}s", flush=True)


def gpu_stage(clock, torch, name, scorer, model, *inputs):
    with clock.stage(name):
        try:
            return scorer(torch, model, *inputs, clock.check)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()


def canonical_rows(rows):
    ids = [row["query_id"] for row in rows]
    require(len(set(ids)) == len(ids) and all(isinstance(q, str) and q for q in ids), "Invalid test query IDs")
    require(all(len(row["reviews"]) == 5 and all(r["text"].strip() for r in row["reviews"]) for row in rows),
            "Expected five nonempty reviews for every test query")
    permutation = sorted(range(len(rows)), key=ids.__getitem__)
    return [rows[i] for i in permutation], ids, np.argsort(permutation)


def build_shortlist(sources, n, catalog_size, rrf=None):
    names, weights = (NAMES, WEIGHTS) if rrf is None else (rrf["sources"], rrf["weights"])
    require(tuple(sources) == tuple(names), "Stage 4 source order differs from the frozen RRF recipe")
    for source in sources.values():
        check_ranking(source.ranks, n, 200, catalog_size)
        require(source.scores.shape == source.ranks.shape and np.isfinite(source.scores).all(), "Invalid native retrieval scores")
    return weighted_rrf(tuple(source.ranks for source in sources.values()), weights, depth=50)


def static_features(rows, slots, sources, catalog, assets, manifest, check):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(assets / FEATURE_TOKENIZER))
    if "members" in manifest:
        from .stage4_wave4b import wave4b_static

        x, columns, timing = wave4b_static(rows, slots, sources, catalog, tokenizer, check)
    else:
        tokenizer.no_truncation()
        x, _, columns, timing = build_features(rows, slots, sources, catalog, tokenizer, check=check)
    require(list(columns) == manifest["retrieval_features"], "CPU retrieval feature schema changed")
    print("Rich CPU feature timing", timing, flush=True)
    return x


def rank_cascade(args, clock, manifest, models, rows, catalog, snapshots):
    import os
    import torch

    from .neural import seed_all
    from .stage4_gpu import (prepare_models, roberta_encoder, score_b1, score_colbert, score_deberta, score_dense,
                             score_minilm, score_roberta)

    require(os.environ.get("PYTHONHASHSEED") == "42", "Use run_gpu.sh infer to fix the process hash seed")
    rrf = manifest["rrf"] if "members" in manifest else None
    with clock.stage("load_pinned_weights"):
        first, second, linear = load_heads(manifest, models, depth=args.deberta_depth)
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
                "Use a CUDA GPU with native BF16 support, such as the course NVIDIA L4")
        seed_all(SEED)
        prepared = prepare_models(torch, snapshots, args.assets)
    with clock.stage("bm25_w2"):
        bm25 = bm25_native(rows, catalog, 200, clock.check)
    if rrf:
        v3 = gpu_stage(clock, torch, "contriever_v3_b1", score_b1, prepared.pop("v3"), catalog, rows,
                       rrf["contriever_alpha"])
    else:
        v3 = gpu_stage(clock, torch, "contriever_v3", score_dense, prepared.pop("v3"), catalog, rows)
    colbert = gpu_stage(clock, torch, "colbert_4k", score_colbert, prepared.pop("colbert"), catalog, rows)
    variants = gpu_stage(clock, torch, "variants_contriever", score_dense, prepared.pop("variants"), catalog, rows)
    sources = dict(zip(NAMES, (bm25, v3, colbert, variants), strict=True))
    if rrf:
        from .wave4b_cascade_eval import NEW

        with clock.stage("load_roberta_weights"):
            prepared["roberta"] = roberta_encoder(torch, snapshots["roberta"], args.assets / "roberta-large.pt")
        sources[NEW] = gpu_stage(clock, torch, "roberta_large", score_roberta, prepared.pop("roberta"), catalog, rows,
                                 rrf["roberta_alpha"])
    with clock.stage("rrf_and_cpu_features"):
        slots = build_shortlist(sources, len(rows), len(catalog), rrf)
        ranking_fingerprints = {name: ranking_hash(source.ranks) for name, source in sources.items()}
        ranking_fingerprints["rrf_at50"] = ranking_hash(slots)
        x = static_features(rows, slots, sources, catalog, args.assets, manifest, clock.check)
        del sources, bm25, v3, colbert, variants
    mini = gpu_stage(clock, torch, "perreview_minilm_at50", score_minilm, prepared.pop("minilm"), rows, catalog, slots)
    with clock.stage("stage1_rich_lightgbm"):
        margins = stage1(x, mini, first, clock.check)
        chosen = np.argsort(-margins, axis=1, kind="stable")[:, :args.deberta_depth]
    print(f"Scoring only the top {args.deberta_depth} candidates per query with DeBERTa", flush=True)
    shortlist = np.take_along_axis(slots, chosen, axis=1)
    logits = gpu_stage(clock, torch, "wave3b_deberta_cascade", score_deberta, prepared.pop("deberta"), rows, catalog, shortlist)
    with clock.stage("stage2_cpu_head"):
        top10 = cascade(slots, x, mini, margins, chosen, logits, args.head, second, linear, clock.check)
    return top10, ranking_fingerprints, len(first)


def run_production(args, clock, manifest, models, hashes):
    import lightgbm
    import torch
    import transformers

    from .stage4_gpu import MINILM_BATCH, model_snapshots

    with clock.stage("load_test_and_catalog"):
        catalog = read_json(args.data / "catalog.json")
        catalog_ids = [item["item_id"] for item in catalog]
        rows, original_ids, reverse = canonical_rows(read_json(args.data / "test_queries.json"))
        require(len(rows) == TEST_COUNT and len(catalog) == len(set(catalog_ids)) == 50_000,
                "Unexpected course test or catalog size")
    with clock.stage("load_pinned_model_assets"):
        snapshots = model_snapshots(args.offline, wave4b=args.pipeline == "wave4b")
    top10, ranking_fingerprints, folds = rank_cascade(args, clock, manifest, models, rows, catalog, snapshots)
    with clock.stage("validate_and_export"):
        submission = export_submission(args.output, original_ids, catalog_ids, top10[reverse], args.expected_sha256)
    runtime = {"torch": str(torch.__version__), "cuda": torch.version.cuda, "transformers": transformers.__version__,
               "lightgbm": lightgbm.__version__, "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0)}
    elapsed = perf_counter() - STARTED
    report = {"submission": submission, "elapsed_seconds": elapsed, "stages_seconds": clock.stages,
              "pipeline": args.pipeline, "depth": args.deberta_depth, "head": args.head, "within_140_minutes": elapsed <= 8400,
              "holdout_records_decoded": 0, "runtime": runtime, "asset_sha256": hashes, "seed": SEED,
              "ranking_sha256": ranking_fingerprints,
              "colbert_batching": {"query_batch": 8, "catalog_batch": 64, "doc_block": 128, "pad_tail": True},
              "minilm_batch": MINILM_BATCH, "deberta_batch": 16, "lightgbm_num_threads": 1,
              "cpu_model_folds": folds, "all_dev_oof": manifest.get("bagged", manifest)["all_dev_oof"],
              "rrf": manifest["rrf"]}
    if args.pipeline == "wave4b":
        report["multi_review_dtype"] = {"contriever-v3": "FP16", "roberta-large": "BF16"}
    write_json(args.output.with_name("stage4_report.json"), report)
    print(f"PASS CSV validator: {submission['rows']:,} rows, course-order IDs, ten unique valid catalog IDs per row", flush=True)
    print("STAGE4_RESULT", json.dumps(report), flush=True)
    if args.eval_holdout:
        evaluate_holdout(args, manifest, models, snapshots, catalog, submission)


def evaluate_holdout(args, manifest, models, snapshots, catalog, submission):
    from .wave3a import release_rows

    started = perf_counter()
    clock = Run(args.budget_minutes, started=started)
    with clock.stage("open_holdout_after_test_export"):
        require(file_hash(args.output) == submission["sha256"], "Published test CSV changed before holdout evaluation")
        split = read_json(args.split_manifest)
        require(split["split_id"] == SPLIT_SHA and digest(split["queries"]) == SPLIT_SHA
                and split["inputs"]["catalog"] == CATALOG_SHA, "Invalid course holdout split manifest")
        labels_path = args.data / "train_gold.json"
        require(file_hash(labels_path) == split["inputs"]["gold"], "Course labeled release fingerprint differs")
        ids = split["queries"]["holdout"]
        require(len(ids) == 2000, "Expected 2,000 sealed holdout rows")
        allowed = release_rows(labels_path, ids)
        rows, _, _ = canonical_rows([allowed[q] for q in ids])
    top10, _, _ = rank_cascade(args, clock, manifest, models, rows, catalog, snapshots)
    products = {row["item_id"]: i for i, row in enumerate(catalog)}
    gold = np.array([products[row["item_id"]] for row in rows])
    hits = int((top10 == gold[:, None]).any(1).sum())
    require(file_hash(args.output) == submission["sha256"], "Published test CSV changed during holdout evaluation")
    report = {"hits": hits, "recall_at_10": hits / len(ids), "holdout_records_decoded": len(ids),
              "test_csv_sha256": submission["sha256"], "elapsed_seconds": perf_counter() - started}
    write_json(args.output.with_name("stage4_holdout_report.json"), report)
    print("STAGE4_HOLDOUT_RESULT", json.dumps(report), flush=True)


def smoke(args, clock, manifest, models):
    """Exercise the real CPU feature, model and export paths with synthetic neural scores."""
    with TemporaryDirectory(prefix="data304-stage4-smoke-") as tmp:
        sandbox = Path(tmp)
        fixture = sandbox / "checkpoint.pt"
        fixture.write_bytes(b"stage4 fixture state")
        fingerprint = {fixture.name: file_hash(fixture)}
        checked_files(sandbox, fingerprint)
        fixture.write_bytes(b"tampered")
        try:
            checked_files(sandbox, fingerprint)
        except ValueError as err:
            require("SHA-256 mismatch" in str(err), "Smoke test did not identify a corrupt checkpoint")
        else:
            raise ValueError("Smoke test accepted a corrupt checkpoint")
        rows = [{"query_id": f"TE{i:05}", "reviews": [{"text": f"adapter latch size {i} industrial blue"}] * 5}
                for i in (7, 0, 8, 6, 1, 2, 4, 3, 5)]
        canonical, ids, reverse = canonical_rows(rows)
        catalog = [{"item_id": f"I{i:05}", "title": f"Industrial adapter {i}", "description": "blue latch",
                    "features": f"Size {i} inches", "store": "Acme"} for i in range(220)]
        first, second, linear = load_heads(manifest, models, depth=args.deberta_depth)
        rrf = manifest["rrf"] if "members" in manifest else None
        records = []
        for attempt in range(2):
            bm25 = bm25_native(canonical, catalog, 200, clock.check)
            native = [bm25]
            for roll in ((3, 17, 41, 63) if rrf else (3, 17, 41)):
                native.append(Native(np.roll(bm25.ranks, roll, axis=1), np.roll(bm25.scores, roll, axis=1)))
            sources = dict(zip(rrf["sources"] if rrf else NAMES, native, strict=True))
            slots = build_shortlist(sources, len(canonical), len(catalog), rrf)
            x = static_features(canonical, slots, sources, catalog, args.assets, manifest, clock.check)
            mini = np.cos(slots[..., None] + np.arange(5)).astype(np.float32)
            margins = stage1(x, mini, first, clock.check)
            chosen = np.argsort(-margins, axis=1, kind="stable")[:, :args.deberta_depth]
            deberta = np.sin(np.take_along_axis(slots, chosen, axis=1)).astype(np.float32)
            ranks = cascade(slots, x, mini, margins, chosen, deberta, args.head, second, linear, clock.check)
            target = sandbox / f"smoke-{attempt}.csv"
            expected = records[0]["sha256"] if attempt else args.expected_sha256
            records.append(export_submission(target, ids, [r["item_id"] for r in catalog], ranks[reverse], expected))
        require(records[0]["sha256"] == records[1]["sha256"], "CPU smoke runs wrote different CSV bytes")
        print("PASS CPU smoke: corrupt checkpoint rejected, both CSVs validated, SHA-256", records[0]["sha256"],
              "| holdout_records_decoded=0 | gpu_hours=0", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("stage4_artifacts"))
    parser.add_argument("--data", type=Path, default=Path("project_release/project_release"))
    parser.add_argument("--output", type=Path, default=Path("submissions/stage4_test_submission.csv"))
    parser.add_argument("--pipeline", choices=("wave4b", "locked"), default="wave4b")
    parser.add_argument("--deberta-depth", type=int, choices=(20, 30), default=30)
    parser.add_argument("--head", choices=("linear", "lightgbm"), default="lightgbm")
    parser.add_argument("--budget-minutes", type=float, default=150)
    parser.add_argument("--expected-sha256", help="Fail before replacing the CSV if the reproduced bytes differ")
    parser.add_argument("--offline", action="store_true", help="Use only locally cached pinned model configs and tokenizers")
    parser.add_argument("--eval-holdout", action="store_true", help="Evaluate the sealed split only after the test CSV is published")
    parser.add_argument("--split-manifest", type=Path, default=Path("runs/split.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Check all local asset hashes and CPU model schemas without GPU work")
    mode.add_argument("--smoke", action="store_true", help="Run two CPU-only synthetic inference passes using the frozen CPU heads")
    args = parser.parse_args()
    if (args.deberta_depth, args.head) not in MODES[args.pipeline]:
        parser.error("Wave 4B supports LightGBM at @30 or @20. The locked cascade supports @30 LightGBM or @20 linear.")
    if args.eval_holdout and (args.preflight or args.smoke):
        parser.error("--eval-holdout requires a published test export in the same run")
    if not 1 <= args.budget_minutes <= 150:
        parser.error("Wall-clock budget must be between 1 and 150 minutes")
    if args.expected_sha256:
        args.expected_sha256 = args.expected_sha256.lower()
        if not re.fullmatch(r"[0-9a-f]{64}", args.expected_sha256):
            parser.error("--expected-sha256 requires a 64-digit SHA-256 hex value")
    clock = Run(args.budget_minutes)
    with clock.stage("startup_sha256"):
        if args.pipeline == "wave4b":
            from .stage4_wave4b import load_archive, verify_assets as verify_wave4b_assets

            hashes = verify_wave4b_assets(args.assets, args.data, smoke=args.smoke)
            manifest, models = load_archive(args.assets)
        else:
            hashes = (checked_files(args.assets, {name: LOCKED_FILES[name] for name in (CPU_ZIP, BAG_ZIP, FEATURE_TOKENIZER)})
                      if args.smoke else verify_assets(args.assets, args.data))
            manifest, models = cpu_assets(args.assets, bagged=True)
        print("PASS SHA-256", json.dumps(hashes, sort_keys=True), flush=True)
    if args.preflight:
        load_heads(manifest, models, depth=30)
        if args.pipeline == "wave4b":
            load_heads(manifest, models, depth=20)
        print("PASS Stage 4 CPU preflight", flush=True)
    elif args.smoke:
        smoke(args, clock, manifest, models)
    else:
        run_production(args, clock, manifest, models, hashes)


if __name__ == "__main__":
    main()
