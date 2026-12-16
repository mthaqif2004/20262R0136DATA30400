"""Wave 3C L4 probe using cached retrieval and a sealed train/dev allowlist."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import lightgbm_rank, order

from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .deberta_benchmark import TEST_QUERIES
from .deberta_recovery import load_checked
from .score_blend import fit_logistic, query_zscore
from .wave3a import BudgetReached, inputs, require, step2_native, utc_now, weighted_rrf
from .wave3b import NAMES, NEW_BUDGET, WEIGHTS, read_native, wave3a_report
from .wave3b_cache import TRAIN_RANK_NAMES, fold_indices, matching_ranks
from .wave3b_checkpoint import Wave3BSprint
from .wave3c_probe_pack import FORMATS, PairPacker, packed_inference
from .wave3c_probe_train import (LR, MINILM, REVISION, SHA, build_training_groups, fit_updates, initialize_minilm,
                                 publish_weights, training_probe)
from .wave3c_promotion import CANDIDATE_MODELS, aligned_scores, build_features, promote


A = Path("runs/wave3a-v1/20261206T010700Z-dbdf31-fix1")
B = Path("runs/wave3b-v1/20261206T062848Z")
RANK_DEPTHS = (10, 20, 30, 35, 50)
PROMOTION_TRIALS = ((1, 1, 1), (2, 1, 1), (3, 1, 1), (1, 2, 1), (2, 1, 2), (4, 1, 1))
BLEND_TRIALS = ((1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 1))


class ProbeSprint(Wave3BSprint):
    run_name = "Wave 3C-Probe"


def cache_inputs():
    a, b = wave3a_report(A), read_json(B / "report.json")
    require(b["status"] == "complete" and b["wave3a_report_sha256"] == file_hash(A / "report.json"),
            "Wave 3B did not use the requested Wave 3A cache")
    ctx = inputs()
    ids = [row["query_id"] for row in ctx.dev]
    with np.load(A / "a3-fused-dev.npz", allow_pickle=False) as saved:
        fused = saved["ranking"]
        check_ranking(fused, len(ids), 200, len(ctx.project.catalog))
        require(saved["ids"].tolist() == ids and str(saved["split"]) == ctx.project.split_id
                and str(saved["sha256"]) == ranking_hash(fused) and tuple(saved["sources"]) == NAMES
                and tuple(saved["weights"]) == WEIGHTS and int(saved["rrf_k"]) == 60, "Wave 3A shortlist alignment failed")
    require(b["shortlist_sha256"] == ranking_hash(fused[:, :50]), "Wave 3B shortlist SHA-256 mismatch")
    source_files = {NAMES[1]: "a1-contriever-v3-dev.npz", NAMES[2]: "a2-selected-colbert-dev.npz"}
    sources = {}
    for name in NAMES:
        filename = source_files.get(name, f"a3-{name}-dev.npz")
        if (A / filename).is_file():
            sources[name], _ = read_native(A, filename, ids, ctx)
        else:
            require(name not in source_files, f"Missing required Wave 3A {filename}")
            sources[name] = step2_native(ctx, name)
            require(sources[name] is not None, f"Missing native cache for {name}. Supply the saved artifact before launch.")
    require(np.array_equal(weighted_rrf(tuple(sources[name].ranks for name in NAMES), WEIGHTS), fused),
            "Saved source rankings fail exact four-way replay")
    with np.load(B / "wave3b/dev-scores.npz", allow_pickle=False) as saved:
        require(saved["ids"].tolist() == ids and np.array_equal(saved["candidates"], fused[:, :50]),
                "Wave 3B scores are misaligned")
        static, lightgbm = saved["deberta"], saved["lightgbm"]
    require(static.shape == lightgbm.shape == (len(ids), 50) and np.isfinite(static).all() and np.isfinite(lightgbm).all(),
            "Wave 3B caches contain invalid scores")
    with np.load(B / "baseline/nested-base.npz", allow_pickle=False) as saved:
        nested = saved["folds"]
        require(saved["pilot"].tolist() == ctx.pilot.tolist() and np.array_equal(saved["base"], lightgbm)
                and nested.shape == (5, len(ctx.pilot), 50) and np.isfinite(nested).all(), "Pilot LightGBM folds are misaligned")
    train_receipt = read_json(B / "mining.json")
    require(train_receipt == b["mining"], "Wave 3B mining manifest differs from report")
    expected = train_receipt["training_source_sha256"]
    train_ids = [row["query_id"] for row in ctx.train]
    require(len(train_ids) == 16000, "Expected the 16K training split")
    train = {name: ctx.train_sources[name] for name in (NAMES[0], NAMES[3])}
    for name, artifact in zip(NAMES[1:3], TRAIN_RANK_NAMES, strict=True):
        train[name] = matching_ranks(ctx.project, artifact, train_ids, expected[name])
        require(train[name] is not None, f"Missing fingerprint-matched cached {artifact} ranks. No GPU mining fallback.")
    require(all(ranking_hash(train[name]) == expected[name] for name in NAMES), "Training rank fingerprint mismatch")
    train_fused = weighted_rrf(tuple(train[name] for name in NAMES), WEIGHTS)
    require(ranking_hash(train_fused) == train_receipt["training_pool_sha256"], "Training-only fusion failed its receipt check")
    return ctx, a, b, fused, sources, static, lightgbm, nested, train_fused


def count_hits(ranks, gold, depths=RANK_DEPTHS):
    return {str(k): {"hits": int((ranks[:, :k] == gold[:, None]).any(1).sum()), "n": len(gold),
                     "recall": float((ranks[:, :k] == gold[:, None]).any(1).mean())} for k in depths}


def score_report(ctx, ranks, cv_ranks):
    return {name: count_hits(ranks[indices], ctx.gold[indices]) for name, indices in
            (("pilot_oof", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None)))} | {
                "all_dev_5fold_cv": count_hits(cv_ranks, ctx.gold)}


def stage1_oof(candidates, gold, neural, nested):
    result = np.empty(neural.shape, dtype=np.float64)
    target = candidates == gold[:, None]
    for (fit, hold), base in zip(fold_indices(np.arange(len(gold)), 5), nested, strict=True):
        features = np.stack((query_zscore(base), query_zscore(neural)), axis=-1)
        params = fit_logistic(features[fit], target[fit])
        result[hold] = params[0] + features[hold] @ params[1:]
    return result


def evaluate_formats(candidates, gold, layouts, nested):
    result = {}
    for mode in FORMATS:
        raw = layouts[mode]
        blend = stage1_oof(candidates, gold, raw, nested)
        result[mode] = {"standalone": count_hits(order(candidates, raw), gold, (10, 20)),
                        "wave3a_lightgbm_logistic_oof": count_hits(order(candidates, blend), gold, (10, 20))}
    selected = max(FORMATS, key=lambda mode: (result[mode]["wave3a_lightgbm_logistic_oof"]["10"]["hits"],
                                            result[mode]["standalone"]["10"]["hits"], result[mode]["standalone"]["20"]["hits"]))
    return selected, result


def stage1(torch, device, ctx, b, shortlist, static, nested, sprint, history=None):
    p = ctx.pilot
    candidates = shortlist[p, :50]
    anchor = {"pilot_ids_sha256": digest([ctx.dev[i]["query_id"] for i in p]),
              "pilot_shortlist_sha256": ranking_hash(candidates), "weights_sha256": b["training"]["weights_sha256"]}
    if history is not None:
        saved = read_json(history / "stage1.json")
        require(saved["anchor"] == anchor and saved["selected_format"] in FORMATS, "Resume Stage 1 receipt differs")
        write_json(sprint.output / "stage1.json", saved)
        return {**saved, "reused_from": str(history)}
    state, _ = load_checked(device, sprint.output / "deberta", local_files_only=True)
    tokenizer, model, _, dtype = state
    path = B / "wave3b/weights.pt"
    require(file_hash(path) == anchor["weights_sha256"], "Wave 3B checkpoint SHA-256 mismatch")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    packer = PairPacker(tokenizer, ctx.project.catalog)
    layouts = {"static_32": static[p]}
    timing = {"static_32": {"source": "archived Wave 3B score rows"}}
    for mode in FORMATS[1:]:
        with sprint.stage(f"stage1.{mode}"):
            start = perf_counter()
            packed = packer.pack([ctx.dev[i] for i in p], candidates, mode, sprint.check)
            packing_seconds = perf_counter() - start
            raw, timing[mode] = packed_inference(torch, model, device, dtype, packed, 16, sprint.check, segments=False)
            timing[mode]["packing_seconds"] = packing_seconds
            layouts[mode] = raw.reshape(candidates.shape)
    selected, results = evaluate_formats(candidates, ctx.gold[p], layouts, nested)
    require(results["static_32"]["standalone"]["10"]["hits"] == 347, "Archived Wave 3B static pilot baseline differs")
    output = {"anchor": anchor, "selected_format": selected, "formats": results, "timing": timing,
              "selection_order": ["OOF blend @10", "standalone @10", "standalone @20"],
              "snippet_64_allocation": "Up to 64 tokens per chosen review, relevance-first allocation within 160 review tokens; review order is preserved in the pair"}
    write_json(sprint.output / "stage1.json", output)
    atomic_write(sprint.output / "stage1-pilot-scores.npz", lambda f: np.savez_compressed(f, candidates=candidates, **layouts))
    return output


def stage2(torch, device, ctx, train_fused, selected, tokenizer, model, sprint, resume):
    from transformers import __version__ as transformers_version, get_linear_schedule_with_warmup
    from .neural import seed_all

    destination = sprint.output / "minilm"
    with sprint.stage("stage2.training_groups"):
        rows, products, mining = build_training_groups(ctx, train_fused, sprint.check)
        mining.update(training_ranks_sha256=ranking_hash(train_fused), pairs_sha256=ranking_hash(np.column_stack((rows, products))))
        write_json(destination / "mining.json", mining)
    model.to(device)
    if resume is None:
        seed_all(SEED)
        with sprint.stage("stage2.vram_probe"):
            probe = training_probe(torch, model, device, torch.bfloat16, tokenizer, sprint.check)
    else:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        probe = saved["recipe"]["probe"]
        del saved
    picked = probe["selected"]
    effective, micro = picked["effective_groups"], picked["groups_per_batch"]
    require(effective in (8, 16) and len(rows) % effective == 0 and effective % micro == 0,
            "Unsafe effective training batch")
    updates = len(rows) // effective
    recipe = {"model": MINILM, "revision": REVISION, "initial_sha256": SHA, "dataset_split": ctx.project.split_id,
              "pairs_sha256": mining["pairs_sha256"], "format": selected, "budget": NEW_BUDGET,
              "updates": updates, "epochs": 1, "warmup": updates // 20, "effective_groups": effective,
              "peak_lr": LR, "precision": "torch.bfloat16", "seed": SEED, "probe": probe,
              "torch": str(torch.__version__), "transformers": transformers_version,
              "device": torch.cuda.get_device_name(device),
              "train_rank_sha256": mining["training_ranks_sha256"]}
    sprint.report["stage2"] = {"recipe": recipe, "mining": mining}
    with sprint.stage("stage2.pretokenize"):
        packer = PairPacker(tokenizer, ctx.project.catalog)
        packed = packer.pack([ctx.train[int(i)] for i in rows], products, selected, sprint.check)
        del packer
    with sprint.stage("stage2.train_minilm"):
        seed_all(SEED)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, foreach=False)
        schedule = get_linear_schedule_with_warmup(optimizer, recipe["warmup"], updates)
        record = fit_updates(torch, model, device, torch.bfloat16, packed, optimizer, schedule, recipe, micro,
                             sprint, destination / "checkpoint.pt", resume=resume)
        del optimizer, schedule, packed
        sprint.report["stage2"].update(record=record, weights=publish_weights(torch, model, tokenizer, destination))
        write_json(destination / "training.json", sprint.report["stage2"])
    torch.cuda.empty_cache()


def inference_probe(torch, model, device, packed, check, *, batch_sizes=(128, 256, 64)):
    order0 = np.argsort(packed.lengths, kind="stable")
    tail = max(batch_sizes)
    selection = order0[np.r_[np.linspace(0, len(order0) - tail - 1, 1024 - tail, dtype=int),
                             np.arange(len(order0) - tail, len(order0))]]
    models = []
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        for size in batch_sizes:
            check()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            item = {"batch_size": size}
            try:
                packed.forward(torch, model, device, torch.bfloat16, selection[:size], True)
                torch.cuda.synchronize(device)
                t = perf_counter()
                for offset in range(0, len(selection), size):
                    check()
                    raw = packed.forward(torch, model, device, torch.bfloat16, selection[offset:offset + size], True)
                    require(torch.isfinite(raw).all(), "Invalid logits during MiniLM batch probe")
                torch.cuda.synchronize(device)
                item.update(status="complete", pairs=len(selection), seconds=perf_counter() - t,
                            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)
            except torch.cuda.OutOfMemoryError:
                item["status"] = "oom"
                gc.collect()
            models.append(item)
    complete = [item for item in models if item["status"] == "complete"]
    require(bool(complete), "No candidate MiniLM inference batch fit")
    return min(complete, key=lambda item: item["seconds"])["batch_size"], models


def fit_cpu_control(ctx, fused, features, sprint):
    target = fused == ctx.gold[:, None]
    pilot_eval = np.empty(fused.shape, dtype=np.float64)
    cv = np.empty_like(pilot_eval)
    params = CANDIDATE_MODELS["regularized"]
    for groups, output in ((ctx.pilot, pilot_eval), (np.arange(len(ctx.dev)), cv)):
        for fit, held in fold_indices(groups, 5):
            sprint.check()
            (output[held],), _ = lightgbm_rank(features[fit], target[fit], (features[held],), None, overrides=params)
    sprint.check()
    (pilot_eval[ctx.confirmation],), _ = lightgbm_rank(features[ctx.pilot], target[ctx.pilot],
        (features[ctx.confirmation],), sprint.output / "cpu-promoter.txt", overrides=params)
    return pilot_eval, cv


def promote_scores(candidates, mini, cpu, weights):
    def inverse_rank(value):
        positions = np.argsort(np.argsort(-value, axis=1, kind="stable"), axis=1) + 1
        return 1 / (60 + positions)

    wm, wl, wr = weights
    return order(candidates, wm * inverse_rank(mini) + wl * inverse_rank(cpu)
                 + wr / (60 + np.arange(1, candidates.shape[1] + 1)))[:, :50]


def overlap_scores(candidates, ranking, mini, cpu, old_slots, old):
    mi, mini_valid = aligned_scores(candidates, ranking, mini)
    lg, cpu_valid = aligned_scores(candidates, ranking, cpu)
    neural, cached = aligned_scores(old_slots, ranking, query_zscore(old))
    require(mini_valid.all() and cpu_valid.all(), "Promoted scores cannot align to the scored candidates")
    return (query_zscore(mi), neural, query_zscore(lg)), cached


def evaluate_stage3(ctx, candidates, mini, cpu, cpu_cv, old_slots, old):
    p = ctx.pilot
    pilot_report = {}
    for weights in PROMOTION_TRIALS:
        ranks = promote_scores(candidates[p], mini[p], cpu[p], weights)
        values = count_hits(ranks, ctx.gold[p])
        pilot_report[weights] = values
    selected = max(PROMOTION_TRIALS, key=lambda x: (pilot_report[x]["50"]["hits"], pilot_report[x]["10"]["hits"]))
    promoted = promote_scores(candidates, mini, cpu, selected)
    cv_promoted = promote_scores(candidates, mini, cpu_cv, selected)
    margins, cached = overlap_scores(candidates, promoted, mini, cpu, old_slots, old)
    cv_margins, _ = overlap_scores(candidates, cv_promoted, mini, cpu_cv, old_slots, old)

    def mixed(ranking, margins, weights):
        return order(ranking, sum(score * weight for score, weight in zip(margins, weights, strict=True)))

    blend = max(BLEND_TRIALS, key=lambda w: count_hits(mixed(promoted[p], tuple(x[p] for x in margins), w), ctx.gold[p], (10,))["10"]["hits"])
    mini_rank = order(candidates, mini)
    cpu_rank, cpu_cv_rank = promote(candidates, cpu, "lg40_rrf10"), promote(candidates, cpu_cv, "lg40_rrf10")
    unscored = ((promoted == ctx.gold[:, None]) & ~cached).any(1)
    return {"minilm_standalone": score_report(ctx, mini_rank, mini_rank),
            "minilm_lightgbm_rrf": score_report(ctx, promoted, cv_promoted),
            "minilm_wave3b_lightgbm_overlap_blend": score_report(ctx, mixed(promoted, margins, blend),
                                                                mixed(cv_promoted, cv_margins, blend)),
            "cpu_control_replayed": score_report(ctx, cpu_rank, cpu_cv_rank),
            "archived_rrf_control": score_report(ctx, old_slots, old_slots),
            "historical_references": {"rrf_recall50": 0.883, "cpu_promotion_recall50": 0.887,
                                      "three_model_recall10": 0.721, "three_model_hits": 1442},
            "selected_promotion_weights_minilm_lightgbm_rrf": selected,
            "pilot_promotion_trials": [{"weights": weights, "metrics": values} for weights, values in pilot_report.items()],
            "selected_blend_weights_minilm_wave3b_lightgbm": blend,
            "promoted_gold_without_wave3b": {"pilot": int(unscored[p].sum()),
               "confirmation": int(unscored[ctx.confirmation].sum()), "pooled": int(unscored.sum())},
            "cv_design": "CPU LightGBM is refit per held fold. MiniLM was trained on the course train split only. Fixed rules selected on pilot OOF. All-dev CV is diagnostic conditional on those rules and frozen retrievers.",
            "missing_neural_score": "Outside Wave 3B cached candidates receive zero normalized DeBERTa contribution"}, promoted, cv_promoted


def stage3(torch, device, ctx, fused, sources, old, selected, tokenizer, model, sprint):
    candidates = fused[:, :150]
    destination = sprint.output / "minilm"
    with sprint.stage("stage3.pack_300000_pairs"):
        t = perf_counter()
        packer = PairPacker(tokenizer, ctx.project.catalog)
        packed = packer.pack(ctx.dev, candidates, selected, sprint.check)
        packing = perf_counter() - t
        del packer
    with sprint.stage("stage3.inference_batch_probe"):
        model.eval()
        batch_size, probe = inference_probe(torch, model, device, packed, sprint.check)
    with sprint.stage("stage3.score_dev_at150"):
        raw, timing = packed_inference(torch, model, device, torch.bfloat16, packed, batch_size, sprint.check, segments=True)
        mini = raw.reshape(candidates.shape)
        require(len(raw) == 300000 and candidates.shape == (2000, 150), "Expected 300,000 dev pairs")
        path = destination / "dev-scores-at150.npz"
        atomic_write(path, lambda f: np.savez_compressed(f, ids=[row["query_id"] for row in ctx.dev], candidates=candidates,
                  scores=mini, logits=mini, layout=selected, candidates_sha256=ranking_hash(candidates),
                  weights_sha256=sprint.report["stage2"]["weights"]["sha256"]))
        projected = (packing + timing["scoring_seconds"]) * TEST_QUERIES / len(ctx.dev)
        sprint.report["stage3"] = {"scoring": {**timing, "packing_seconds": packing,
            "projected_test_at150_seconds": projected, "test_pair_count": TEST_QUERIES * 150,
            "target_seconds": 2400, "target_met_in_projection": projected <= 2400, "batch_probe": probe},
            "score_path": str(path), "score_sha256": file_hash(path)}
        del packed
        model.to("cpu")
        torch.cuda.empty_cache()
    with sprint.stage("stage3.cpu_features_and_blends"):
        # Match the CPU promoter's 32-/64-token feature tokenizer independently of the MiniLM packing tokenizer.
        from .deberta_benchmark import MODEL as DEBERTA, REVISION as DEBERTA_REVISION
        from transformers import AutoTokenizer

        cpu_tokenizer = AutoTokenizer.from_pretrained(DEBERTA, revision=DEBERTA_REVISION, local_files_only=True,
                                                       trust_remote_code=False).backend_tokenizer
        cpu_tokenizer.no_truncation()
        features, _, _, elapsed = build_features(ctx.dev, candidates, sources, ctx.project.catalog,
                                                  cpu_tokenizer, check=sprint.check)
        cpu, cv = fit_cpu_control(ctx, candidates, features, sprint)
        evaluation, promoted, cv_promoted = evaluate_stage3(ctx, candidates, mini, cpu, cv, fused[:, :50], old)
        atomic_write(destination / "dev-promoted-top50.npz", lambda f: np.savez_compressed(
            f, ids=[row["query_id"] for row in ctx.dev], ranking=promoted, all_dev_cv_ranking=cv_promoted,
            sha256=ranking_hash(promoted), pilot=ctx.pilot, confirmation=ctx.confirmation))
        sprint.report["stage3"].update(evaluation=evaluation, cpu_feature_seconds=elapsed)


def probe_main(args, sprint):
    import torch

    with sprint.stage("preflight.cached_artifacts"):
        require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),
                "Wave 3C-Probe requires an NVIDIA L4 with BF16")
        import lightgbm
        import scipy

        ctx, _, b, fused, sources, static, _, nested, train_fused = cache_inputs()
        sprint.report.update(runtime={"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "lightgbm": lightgbm.__version__, "scipy": scipy.__version__}, training_rank_cache_only=True,
            dev_shortlist_sha256=ranking_hash(fused), training_shortlist_sha256=ranking_hash(train_fused))
        minilm_folder = sprint.output / "minilm"
        tokenizer, model, _ = initialize_minilm(torch, torch.device("cpu"), minilm_folder / "loading.json", offline=args.offline)
    device = torch.device("cuda")
    history = args.resume_checkpoint.parent.parent if args.resume_checkpoint is not None else None
    with sprint.stage("stage1.frozen_snippet_pilot"):
        sprint.report["stage1"] = stage1(torch, device, ctx, b, fused, static, nested, sprint, history)
        selected = sprint.report["stage1"]["selected_format"]
        print("Frozen pilot selected", selected, flush=True)
    torch.cuda.empty_cache()
    stage2(torch, device, ctx, train_fused, selected, tokenizer, model, sprint, args.resume_checkpoint)
    stage3(torch, device, ctx, fused, sources, static, selected, tokenizer, model, sprint)


def main(started=None, started_at=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New run directory")
    parser.add_argument("--budget-minutes", type=float, default=75)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--offline", action="store_true", help="Require the pinned MiniLM snapshot to already be cached")
    parser.add_argument("--dry-run", action="store_true", help="List settings and artifact paths without importing Torch")
    args = parser.parse_args()
    if not 1 <= args.budget_minutes <= 75:
        parser.error("Choose a budget from 1 to 75 minutes")
    if args.resume_checkpoint is not None and not args.resume_checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.resume_checkpoint}")
    if args.dry_run:
        paths = (A / "report.json", B / "report.json", B / "mining.json", B / "baseline/nested-base.npz", B / "wave3b/weights.pt")
        print(json.dumps({"cpu_only": True, "budget_minutes": args.budget_minutes, "model": MINILM, "revision": REVISION,
                          "weights_sha256": SHA, "stage1_formats": FORMATS, "dev_pair_count": 300000,
                          "artifact_paths": {str(path): path.is_file() for path in paths}}, indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required")
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = ProbeSprint(args.out, args.budget_minutes, perf_counter() if started is None else started, started_at or utc_now())
    sprint.report.update(phase="Wave 3C-Probe", holdout_records_decoded=0, status="running")
    sprint.save()
    print("L4_START", sprint.report["start_utc"], flush=True)
    with sprint.stop_signals():
        try:
            probe_main(args, sprint)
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
