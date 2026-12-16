"""One budgeted L4 ELECTRA run on cached course training ranks and development shortlists."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import ranking_hash

from .data import SEED, atomic_write, file_hash, read_json, write_json
from .deberta_benchmark import MODEL as FEATURE_TOKENIZER, REVISION as FEATURE_TOKENIZER_REVISION
from .wave3a import BudgetReached, require, utc_now
from .wave3b import NEW_BUDGET
from .wave3b_checkpoint import Wave3BSprint
from .wave3c_electra_eval import score_options, shipping_decision, timing
from .wave3c_electra_train import (CHECKPOINT_EVERY, EFFECTIVE_GROUPS, MODEL, PEAK_LR, REVISION, SHA, TrainingDeadline,
                                   initialize, probe_train, set_checkpointing, train_and_publish)
from .wave3c_perreview_minilm import cached_groups
from .wave3c_perreview_train import PAIRS_PER_GROUP, POOL_FORMULA, accumulate, pretokenize
from .wave3c_probe import cache_inputs, inference_probe
from .wave3c_probe_pack import packed_inference
from .wave3c_probe_train import fit_updates, publish_weights
from .wave3c_promotion import build_features


MINILM_RUN = Path("runs/wave3c-perreview-minilm-v1/20261206T125030Z-96918")
HARD_MINUTES = 115
EVAL_RESERVE_SECONDS = 900
SHUTDOWN_HEADROOM_SECONDS = 45


class ElectraSprint(Wave3BSprint):
    run_name = "Wave 3C Per-Review ELECTRA"
    training_log_label = "ELECTRA"
    training_cutoff = None

    def check(self):
        super().check()
        if self.training_cutoff is not None and perf_counter() >= self.training_cutoff:
            raise TrainingDeadline("Training cutoff reached. Saving the last completed update for dev scoring.")


def reserved_eval_seconds(benchmark_seconds, benchmark_pairs, full_pairs):
    return max(EVAL_RESERVE_SECONDS, 240 + 1.25 * benchmark_seconds * full_pairs / benchmark_pairs)


def minilm_cache(ctx, fused, experiment):
    report = read_json(experiment / "report.json")
    path = experiment / "perreview_minilm/dev-per-review-scores-at100.npz"
    weights = report["training"]["weights"]["sha256"]
    require(report["status"] == "complete" and report["holdout_records_decoded"] == 0
            and report["fused_dev_sha256"] == ranking_hash(fused)
            and report["top50_sha256"] == ranking_hash(fused[:, :50])
            and report["scoring"]["score_sha256"] == file_hash(path), "Trained MiniLM artifacts fail the run receipt")
    with np.load(path, allow_pickle=False) as saved:
        ranks, logits = saved["candidates"], saved["logits"]
        require(saved["ids"].tolist() == [row["query_id"] for row in ctx.dev]
                and np.array_equal(ranks, fused[:, :100]) and logits.shape == (2000, 100, 5) and np.isfinite(logits).all()
                and str(saved["candidates_sha256"]) == ranking_hash(ranks)
                and str(saved["shortlist50_sha256"]) == ranking_hash(fused[:, :50])
                and str(saved["weights_sha256"]) == weights, "MiniLM dev logits are misaligned")
    return np.ascontiguousarray(logits[:, :50]), report["training"]["mining"]


def train(torch, model, tokenizer, device, ctx, train_fused, archived, dev_probe, sprint, dest, transformers):
    from .neural import seed_all

    rows, products, mining = cached_groups(ctx, train_fused, sprint)
    for key in ("pairs_sha256", "training_ranks_sha256", "training_ids_sha256", "source_rank_interval"):
        require(mining[key] == archived[key], f"The archived MiniLM group recipe differs at {key}")
    current = sprint.report["training"]
    with sprint.stage("training.pretokenize"):
        packed, current["packing"] = pretokenize(tokenizer, [ctx.train[i] for i in rows], ctx.project.catalog, products, sprint.check)
    with sprint.stage("training.probe_bf16"):
        seed_all(SEED)
        probe = probe_train(torch, model, tokenizer, device, sprint.check)
    choice = probe["selected"]
    set_checkpointing(model, choice["gradient_checkpointing"])
    stop_seconds = reserved_eval_seconds(dev_probe["seconds"], dev_probe["pairs"], 500000)
    cutoff = sprint.deadline - stop_seconds - SHUTDOWN_HEADROOM_SECONDS
    require(perf_counter() + 30 < cutoff, "Insufficient time for training after reserving dev scoring and publication")
    updates = len(rows) // EFFECTIVE_GROUPS
    recipe = {"model": MODEL, "revision": REVISION, "initial_sha256": SHA, "split": ctx.project.split_id,
              "pairs_sha256": mining["pairs_sha256"], "train_rank_sha256": mining["training_ranks_sha256"],
              "packing": {"review_cap": 160, "listing_fields": NEW_BUDGET["listing_fields"], "max_tokens": 384,
                          "pairs_per_group": PAIRS_PER_GROUP}, "pooling": POOL_FORMULA,
              "objective": "Listwise cross-entropy with padding excluded", "epochs_max": 1, "epoch_groups": len(rows),
              "updates": updates, "effective_groups": EFFECTIVE_GROUPS, "peak_lr": PEAK_LR,
              "warmup_steps": updates // 20, "schedule": "linear warmup then linear decay", "seed": SEED,
              "precision": "torch.bfloat16", "probe": probe, "torch": str(torch.__version__),
              "transformers": transformers.__version__, "device": torch.cuda.get_device_name(device)}
    current.update(recipe=recipe, reserved_eval_seconds=stop_seconds, checkpoint_publication_reserve_seconds=SHUTDOWN_HEADROOM_SECONDS,
                   train_cutoff_elapsed_seconds=cutoff - sprint.started)
    print("ELECTRA training timebox", json.dumps({k: current[k] for k in ("reserved_eval_seconds", "train_cutoff_elapsed_seconds")}), flush=True)
    with sprint.stage("training.listwise_and_publish"):
        seed_all(SEED)
        optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=.01, foreach=False)
        scheduler = transformers.get_linear_schedule_with_warmup(optimizer, recipe["warmup_steps"], updates)

        def fit():
            sprint.training_cutoff = cutoff
            try:
                return fit_updates(torch, model, device, torch.bfloat16, packed, optimizer, scheduler, recipe,
                    choice["groups_per_batch"], sprint, dest / "checkpoint.pt", every=CHECKPOINT_EVERY, accumulate_fn=accumulate,
                    gradient_checkpointing=choice["gradient_checkpointing"])
            finally:
                sprint.training_cutoff = None

        current.update(train_and_publish(fit, lambda: publish_weights(torch, model, tokenizer, dest), sprint))
        write_json(dest / "training.json", current)
        model.eval()
    del optimizer, scheduler, packed
    torch.cuda.empty_cache()


def run(args, sprint):
    import lightgbm
    import torch
    import transformers

    dest = sprint.output / "perreview_electra"
    with sprint.stage("preflight.cache_and_model"):
        require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(), "Expected BF16 on NVIDIA L4")
        ctx, _, b, fused, sources, _, _, _, train_fused = cache_inputs()
        ctx.conf = ctx.confirmation
        slots = fused[:, :50]
        require(slots.shape == (2000, 50) and ranking_hash(slots) == b["shortlist_sha256"], "Wrong archived dev shortlist")
        mini, groups = minilm_cache(ctx, fused, MINILM_RUN)
        device = torch.device("cuda")
        start = perf_counter()
        tokenizer, model, provenance = initialize(torch, device, dest / "loading.json", offline=args.offline)
        torch.cuda.synchronize(device)
        model_load = perf_counter() - start
        sprint.report.update(provenance=provenance, top50_sha256=ranking_hash(slots),
                             runtime={"gpu": torch.cuda.get_device_name(device), "lightgbm": lightgbm.__version__})
    # Prepare both inference inputs and CPU features first, so the training cutoff reserves their actual remaining work.
    with sprint.stage("dev.prepare_at50"):
        start = perf_counter()
        packed, pack_info = pretokenize(tokenizer, ctx.dev, ctx.project.catalog, slots, sprint.check)
        packing_seconds = perf_counter() - start
        feature_tokenizer = transformers.AutoTokenizer.from_pretrained(FEATURE_TOKENIZER, revision=FEATURE_TOKENIZER_REVISION,
            local_files_only=True, trust_remote_code=False).backend_tokenizer
        feature_tokenizer.no_truncation()
        cpu, _, feature_columns, cpu_timing = build_features(ctx.dev, slots, sources, ctx.project.catalog, feature_tokenizer,
                                                            check=sprint.check)
        sprint.report["cpu_feature_timing"] = cpu_timing
    with sprint.stage("dev.probe_inference_before_training"):
        batch, trials = inference_probe(torch, model, device, packed, sprint.check, batch_sizes=(32, 64, 128))
        before = next(t for t in trials if t["batch_size"] == batch)
    train(torch, model, tokenizer, device, ctx, train_fused, groups, before, sprint, dest, transformers)
    with sprint.stage("dev.score_at50"):
        flat, record = packed_inference(torch, model, device, torch.bfloat16, packed, batch, sprint.check, segments=True)
        logits = flat.reshape(2000, 50, 5)
        score_file = dest / "dev-per-review-scores-at50.npz"
        atomic_write(score_file, lambda stream: np.savez_compressed(stream,
            ids=[row["query_id"] for row in ctx.dev], candidates=slots, logits=logits,
            shortlist50_sha256=ranking_hash(slots), weights_sha256=sprint.report["training"]["weights"]["sha256"]))
        projection = timing(record["pairs"], packing_seconds, record["scoring_seconds"], model_load)
        sprint.report["scoring"] = {**record, **pack_info, "packing_seconds": packing_seconds, "batch_probe": trials,
            "score_path": str(score_file), "score_sha256": file_hash(score_file), "stage4_runtime": projection}
        model.to("cpu")
        del packed
        torch.cuda.empty_cache()
    with sprint.stage("cpu.evaluate_and_select"):
        report = score_options(ctx, slots, cpu, mini, logits, sprint.check)
        sprint.report["evaluation"] = report
        sprint.report["reference_pooled_at10"] = {"minilm": .636, "wave3b_deberta": .647, "four_way_rrf": .6575}
        sprint.report["cpu_feature_columns"] = feature_columns
        decision = shipping_decision(report, projection)
        sprint.report["shipping_decision"] = decision
        print("ELECTRA shipping decision", json.dumps({k: v for k, v in decision.items() if k != "ranked_candidates"}), flush=True)


def main(started=None, started_at=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--budget-minutes", type=float, default=HARD_MINUTES)
    parser.add_argument("--offline", action="store_true", help="Require the audited model in the local Hugging Face cache")
    parser.add_argument("--dry-run", action="store_true", help="Show the recipe without importing Torch")
    args = parser.parse_args()
    if not 16 <= args.budget_minutes <= HARD_MINUTES:
        parser.error("Choose a budget from 16 to 115 minutes")
    if args.dry_run:
        print(json.dumps({"cpu_only": True, "budget_minutes": args.budget_minutes, "training_hard_limit_minutes": args.budget_minutes - 15,
            "epochs_max": 1, "updates_max": 1000, "checkpoint_every": CHECKPOINT_EVERY, "dev_pairs": 500000,
            "model": MODEL, "revision": REVISION, "weights_sha256": SHA, "holdout_records_decoded": 0}, indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required")
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = ElectraSprint(args.out, args.budget_minutes, perf_counter() if started is None else started, started_at or utc_now())
    sprint.report.update(phase=sprint.run_name, holdout_records_decoded=0, status="running")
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
