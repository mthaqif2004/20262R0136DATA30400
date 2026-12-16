"""Train an end-to-end five-review MiniLM on the sealed DATA304 split."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import ranking_hash
from reranking_upgrade import order

from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .wave3a import BudgetReached, ranker_features, require, utc_now
from .wave3b import NAMES, NEW_BUDGET, REVIEW_FEATURES
from .wave3b_checkpoint import Wave3BSprint
from .wave3c_dual_pilot import OTHER_STAGE4_PROXY_SECONDS, PROBE
from .wave3c_perreview_eval import evaluate_promotion, evaluate_reranking, go_gates, measures, project_runtime, slice_fifty
from .wave3c_perreview_train import LR, PAIRS_PER_GROUP, POOL_FORMULA, SAVE_EVERY, accumulate, pretokenize, probe_training, top50_negatives
from .wave3c_probe import A, B, cache_inputs, count_hits, inference_probe
from .wave3c_probe_pack import packed_inference
from .wave3c_probe_train import MINILM, REVISION, SHA, build_training_groups, fit_updates, initialize_minilm, publish_weights


DUAL = Path("runs/wave3c-dual-pilot-v1/20261206T121651Z-72323")


class PerReviewSprint(Wave3BSprint):
    run_name = "Wave 3C Per-Review MiniLM"


def validate_receipts(ctx, fused, train_fused, probe, dual):
    require(probe["status"] == "complete" and probe["dev_shortlist_sha256"] == ranking_hash(fused),
            "Wave 3C-Probe dev shortlist fingerprint differs")
    require(probe["training_shortlist_sha256"] == ranking_hash(train_fused),
            "Wave 3C-Probe training shortlist fingerprint differs")
    pilot_ids = [ctx.dev[i]["query_id"] for i in ctx.pilot]
    require(dual["status"] == "complete" and dual["scored_query_ids"] == pilot_ids
            and dual["shortlist_sha256"] == ranking_hash(fused[ctx.pilot, :50]),
            "Dual Frozen Pilot query order or pilot top-50 fingerprint differs")


def archived_controls(ctx, fused, b):
    ids = [row["query_id"] for row in ctx.dev]
    slots = fused[:, :50]
    path = B / "baseline/dev-scores.npz"
    with np.load(path, allow_pickle=False) as saved:
        wave2 = saved["deberta"]
        require(saved["ids"].tolist() == ids and np.array_equal(saved["candidates"], slots)
                and wave2.shape == slots.shape and np.isfinite(wave2).all(), "Wave 2 control alignment failed")
    require(count_hits(order(slots, wave2), ctx.gold, (10,))["10"] == b["baseline"]["metrics"]["deberta"]["pooled_dev"],
            "Wave 2 cached logits do not replay the archived control")
    return slots, wave2


def cpu_features(ctx, fused, sources, a, sprint):
    with np.load(A / "a3-review-features.npz", allow_pickle=False) as saved:
        reviews = saved["features"]
        require(saved["ids"].tolist() == [row["query_id"] for row in ctx.dev]
                and np.array_equal(saved["ranking"], fused) and str(saved["sha256"]) == ranking_hash(fused)
                and str(saved["weights_sha256"]) == a["arms"]["A1"]["full_checkpoint_sha256"]
                and tuple(saved["feature_columns"]) == REVIEW_FEATURES
                and reviews.shape == (*fused.shape, len(REVIEW_FEATURES)) and np.isfinite(reviews).all(),
                "Archived review features are misaligned")
    raw = ranker_features(ctx, fused, sources, NAMES, sprint, depth=100)
    require(raw.shape[2] == len(a["arms"]["A3"]["lightgbm_control_columns"]), "Wave 3A feature width changed")
    return np.concatenate((raw, reviews[:, :100]), axis=2)


def cached_groups(ctx, train_fused, sprint):
    with sprint.stage("training.cached_top50_groups"):
        row_order, products, mining = build_training_groups(ctx, train_fused, sprint.check, sampler=top50_negatives, deep_ranks=())
        eligible = np.sum(products[:, 1:] != products[:, :1], axis=1)
        histogram = np.bincount(eligible, minlength=8)
        mining["negative_slots_per_group"] = mining.pop("negatives_per_group")
        mining.update(source_rank_interval=[1, 50], active_negatives_per_group=histogram.tolist(),
                      groups_with_masked_slots=int((eligible < 7).sum()), masked_slots=int((7 - eligible).sum()),
                      masking_policy="Unused slots are excluded from listwise cross-entropy and the top-1 count.",
                      training_ranks_sha256=ranking_hash(train_fused),
                      pairs_sha256=ranking_hash(np.column_stack((row_order, products))),
                      training_ids_sha256=digest([row["query_id"] for row in ctx.train]))
        require(len(row_order) == 16000 and products.shape == (16000, 8), "Expected exactly 16,000 training groups")
        sprint.report["training"] = {"mining": mining}
        print("Per-review active negatives per group", json.dumps(mining["active_negatives_per_group"]), flush=True)
    return row_order, products, mining


def train(torch, device, model, tokenizer, ctx, train_fused, sprint, destination, resume, transformers_version):
    from transformers import get_linear_schedule_with_warmup

    from .neural import seed_all

    row_order, products, mining = cached_groups(ctx, train_fused, sprint)
    current = sprint.report["training"]
    with sprint.stage("training.batch_probe"):
        seed_all(SEED)
        if resume is None:
            probe = probe_training(torch, model, device, tokenizer, sprint.check)
        else:
            state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
            probe = state["recipe"]["probe"]
            del state
    choice = probe["selected"]
    effective, micro = choice["effective_groups"], choice["groups_per_batch"]
    require(effective in (8, 16) and micro in (1, 2, 4) and effective % micro == 0, "Invalid probe batch recipe")
    updates = len(row_order) // effective
    recipe = {"model": MINILM, "revision": REVISION, "initial_sha256": SHA, "split": ctx.project.split_id,
              "packing": {"review_cap": 160, "listing_fields": NEW_BUDGET["listing_fields"], "max_length": 384,
                          "reviews": 5, "candidates_per_group": 8, "pairs_per_group": PAIRS_PER_GROUP},
              "epoch_groups": 16000, "epochs": 1, "updates": updates, "effective_groups": effective,
              "peak_lr": LR, "warmup_steps": updates // 20, "schedule": "linear warmup then linear decay",
              "objective": "listwise cross-entropy over up to eight candidates, masking unused slots", "pooling": POOL_FORMULA,
              "precision": "torch.bfloat16", "seed": SEED, "probe": probe, "train_rank_sha256": mining["training_ranks_sha256"],
              "train_ids_sha256": mining["training_ids_sha256"], "pairs_sha256": mining["pairs_sha256"],
              "torch": str(torch.__version__), "transformers": transformers_version, "device": torch.cuda.get_device_name(device)}
    current["recipe"] = recipe
    with sprint.stage("training.pretokenize"):
        packed, packing = pretokenize(tokenizer, [ctx.train[i] for i in row_order], ctx.project.catalog, products, sprint.check)
        current["packing"] = packing
    with sprint.stage("training.listwise"):
        seed_all(SEED)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, foreach=False)
        scheduler = get_linear_schedule_with_warmup(optimizer, recipe["warmup_steps"], updates)
        record = fit_updates(torch, model, device, torch.bfloat16, packed, optimizer, scheduler, recipe, micro,
                             sprint, destination / "checkpoint.pt", resume=resume, every=SAVE_EVERY, accumulate_fn=accumulate)
        del optimizer, scheduler, packed
        current.update(record=record, weights=publish_weights(torch, model, tokenizer, destination))
        write_json(destination / "training.json", current)
    torch.cuda.empty_cache()


def score_dev(torch, device, model, tokenizer, ctx, fused, slots, sprint, destination, load_seconds, b, dual):
    candidates = fused[:, :100]
    ids = [row["query_id"] for row in ctx.dev]
    with sprint.stage("dev.pretokenize_at100"):
        start = perf_counter()
        packed, packing = pretokenize(tokenizer, ctx.dev, ctx.project.catalog, candidates, sprint.check)
        packing_seconds = perf_counter() - start
        require(packing["pairs"] == 1_000_000 and candidates.shape == (2000, 100), "Expected 1,000,000 development pairs")
    with sprint.stage("dev.scoring_at100"):
        model.eval()
        batch, probe = inference_probe(torch, model, device, packed, sprint.check)
        flat, timing = packed_inference(torch, model, device, torch.bfloat16, packed, batch, sprint.check, segments=True)
        raw = flat.reshape(2000, 100, 5)
        slice_fifty(candidates, raw, slots)
        path = destination / "dev-per-review-scores-at100.npz"
        atomic_write(path, lambda f: np.savez_compressed(f, ids=ids, candidates=candidates, logits=raw,
            candidates_sha256=ranking_hash(candidates), shortlist50_sha256=ranking_hash(slots),
            weights_sha256=sprint.report["training"]["weights"]["sha256"]))
        runtime = project_runtime(len(ids), timing["pairs"], packing_seconds, timing["scoring_seconds"], load_seconds,
            OTHER_STAGE4_PROXY_SECONDS, dual["pilot_a"]["settings"]["32_tok"]["cold_stage4_projection"]["total_seconds"],
            b["baseline"]["scoring"]["projected_test_at50_seconds"], b["wave3b"]["scoring"]["projected_test_at50_seconds"])
        sprint.report["scoring"] = {**timing, **packing, "packing_seconds": packing_seconds, "batch_probe": probe,
            "score_path": str(path), "score_sha256": file_hash(path), "stage4_runtime": runtime,
            "top50_exact_archived_prefix": True, "top50_sha256": ranking_hash(slots)}
        del packed
        model.to("cpu")
        torch.cuda.empty_cache()
    return candidates, raw


def run(args, sprint):
    import lightgbm
    import torch
    import transformers

    with sprint.stage("preflight.cached_ranks_and_pinned_checkpoint"):
        require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),
                "Expected an NVIDIA L4 with BF16 support")
        ctx, a, b, fused, sources, wave3b, ordinary_base, nested, train_fused = cache_inputs()
        probe, dual = read_json(PROBE / "report.json"), read_json(DUAL / "report.json")
        validate_receipts(ctx, fused, train_fused, probe, dual)
        slots, wave2 = archived_controls(ctx, fused, b)
        destination = sprint.output / "perreview_minilm"
        device = torch.device("cuda")
        start = perf_counter()
        tokenizer, model, provenance = initialize_minilm(torch, device, destination / "loading.json", offline=args.offline)
        torch.cuda.synchronize(device)
        load_seconds = perf_counter() - start
        sprint.report.update(runtime={"gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "lightgbm": lightgbm.__version__}, provenance=provenance,
            training_rank_cache_only=True, development_query_count=2000, training_query_count=16000,
            fused_dev_sha256=ranking_hash(fused), top50_sha256=ranking_hash(slots))
    train(torch, device, model, tokenizer, ctx, train_fused, sprint, destination, args.resume_checkpoint, transformers.__version__)
    candidates, raw = score_dev(torch, device, model, tokenizer, ctx, fused, slots, sprint, destination, load_seconds, b, dual)
    with sprint.stage("cpu.wave3a_features"):
        features = cpu_features(ctx, fused, sources, a, sprint)
    with sprint.stage("cpu.reranking_and_promotion"):
        rank50, raw50 = slice_fifty(candidates, raw, slots)
        reranking = evaluate_reranking(ctx, rank50, raw50, features[:, :50], ordinary_base, nested, wave3b, wave2, sprint.check)
        wave3b_ranks, wave2_ranks = order(slots, wave3b), order(slots, wave2)
        reranking["controls"] = {"wave3b_deberta": measures(ctx, wave3b_ranks, wave3b_ranks, (10, 20)),
            "wave2_deberta": measures(ctx, wave2_ranks, wave2_ranks, (10, 20)),
            "rrf": measures(ctx, slots, slots, (10, 20)),
            "archived_wave3a_lightgbm": measures(ctx, order(slots, ordinary_base), order(slots, ordinary_base), (10, 20))}
        # The archived LightGBM was only cross-fitted on the pilot. Its all-dev CV is not an archived control.
        del reranking["controls"]["archived_wave3a_lightgbm"]["all_dev_5fold_cv"]
        sprint.report["reranking"] = reranking
        sprint.report["go_gates"] = go_gates(reranking)
        promotion, promoted, cv = evaluate_promotion(ctx, candidates, raw, features, destination / "lightgbm-at100.txt", sprint.check)
        atomic_write(destination / "dev-promoted-top50.npz", lambda f: np.savez_compressed(f,
            ids=[row["query_id"] for row in ctx.dev], ranking=promoted, all_dev_cv_ranking=cv, sha256=ranking_hash(promoted)))
        sprint.report["promotion"] = promotion
        sprint.report["references"] = {"rrf_pooled_at50_hits": 1766, "rrf_pooled_at10_hits": 1315,
                                       "wave3b_deberta_pooled_at10_hits": 1294, "best_pooled_at10_hits": 1442}
        print("Per-review MiniLM gates", json.dumps(sprint.report["go_gates"]), flush=True)


def main(started=None, started_at=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for this run")
    parser.add_argument("--budget-minutes", type=float, default=60, help="Maximum L4 wall time, at most 60 minutes")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true", help="Require the pinned MiniLM snapshot to be cached")
    parser.add_argument("--dry-run", action="store_true", help="Print the expected artifacts without importing Torch")
    args = parser.parse_args()
    if not 1 <= args.budget_minutes <= 60:
        parser.error("Choose a budget from 1 to 60 minutes")
    if args.resume_checkpoint is not None and not args.resume_checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.resume_checkpoint}")
    if args.dry_run:
        print(json.dumps({"cpu_only": True, "budget_minutes": args.budget_minutes, "holdout_records_decoded": 0,
            "training_queries": 16000, "training_pairs_per_group": PAIRS_PER_GROUP, "development_pairs": 1000000,
            "checkpoint_interval": SAVE_EVERY, "pooling": POOL_FORMULA, "minilm_revision": REVISION, "weights_sha256": SHA,
            "archives": {str(folder): (folder / "report.json").is_file() for folder in (A, B, PROBE, DUAL)}}, indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required")
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = PerReviewSprint(args.out, args.budget_minutes, perf_counter() if started is None else started, started_at or utc_now())
    sprint.report.update(phase=sprint.run_name, status="running", holdout_records_decoded=0)
    sprint.save()
    print("L4_START", sprint.report["start_utc"], flush=True)
    with sprint.stop_signals():
        try:
            run(args, sprint)
            sprint.report["status"] = "complete"
            return 0
        except (BudgetReached, KeyboardInterrupt) as err:
            sprint.report.update(status="stopped", reason=str(err) or "Interrupted")
            print("STOPPED", sprint.report["reason"], flush=True)
            return 2
        except Exception as err:
            sprint.report.update(status="failed", reason=f"{type(err).__name__}: {err}")
            raise
        finally:
            sprint.finish()


if __name__ == "__main__":
    raise SystemExit(main())
