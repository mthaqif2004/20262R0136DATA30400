"""Pilot-only frozen ColBERT and per-review MiniLM experiments on the course L4."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from reranking_upgrade import order
from retrieval_upgrade import pilot_indices

from .data import atomic_write, digest, file_hash, read_json
from .wave3a import COURSE, RUNS, SELECTED, BudgetReached, load_colbert, release_rows, require, utc_now, weighted_rrf
from .wave3b import NAMES, WEIGHTS, wave3a_report
from .wave3b_checkpoint import Wave3BSprint
from .wave3c_dual_colbert import (CATALOG_BATCH, DOC_BLOCK, QUERY_BATCH, catalog_embeddings, cold_projection,
                                 parity, rank_fixed, safe_length)
from .wave3c_dual_reviews import metrics_for_checkpoint, pack_independent, score_checkpoint
from .wave3c_probe import A, B, count_hits
from .wave3c_probe_train import initialize_minilm


PROBE = Path("runs/wave3c-probe-v1/20261206T113124309526Z")
COLBERT_WEIGHTS = A / "a2-colbert-schedule/updates-4000.pt"
MINILM_WEIGHTS = PROBE / "minilm/weights.pt"
CATALOG_CACHE = RUNS / "retrieval-upgrade-v1/colbert-4k-catalog-v1"
ARCHIVED_BM25 = RUNS / "candidate-audit-v1/top-200-14f255efc830fa3cc818576a34a33d81e6ab68ab2737031901ec6e2ee6b5bd37.npz"
ARCHIVED_VARIANTS = RUNS / "retrieval-upgrade-v1/variants-6caad218c800c02560fddde4135f682e9b45b4fe2e74af97e04bfc02cf9ab272.npz"
PILOT_A_GATE = 460
PILOT_B_GATE = 372
THREE_MODEL_REFERENCE = 375
OTHER_STAGE4_PROXY_SECONDS = 2527.30  # BM25, two dense passes and CPU promotion from the sealed pivot audit.


class DualSprint(Wave3BSprint):
    run_name = "Wave 3C Dual Frozen Pilot"


def archive_rank(path, ids, catalog_size, expected=None):
    with np.load(path, allow_pickle=False) as saved:
        ranks = saved["ranking"]
        check_ranking(ranks, len(ids), 200, catalog_size)
        archived_sha = str(saved["sha256"])
        require(saved["ids"].tolist() == ids and archived_sha == ranking_hash(ranks)
                and (expected is None or archived_sha == expected),
                f"Ranking checksum or query order mismatch at {path}")
        return ranks


def load_pilot():
    a, b, probe = wave3a_report(A), read_json(B / "report.json"), read_json(PROBE / "report.json")
    require(b["status"] == probe["status"] == "complete"
            and b["wave3a_report_sha256"] == file_hash(A / "report.json"), "Archived completed run receipts differ")
    manifest = read_json(RUNS / "split.json")
    ids = manifest["queries"]["dev"]
    ids_only = [{"query_id": q} for q in ids]
    project = SimpleNamespace(out=RUNS)
    p, _ = pilot_indices(project, ids_only)
    require(len(ids) == 2000 and len(p) == 500 and len(set(ids)) == 2000, "Unrecognized development/pilot split")
    pilot_ids = [ids[i] for i in p]
    allowed = release_rows(COURSE / "train_gold.json", pilot_ids)
    rows = [allowed[q] for q in pilot_ids]
    path = COURSE / "catalog.json"
    catalog_sha = file_hash(path)
    require(catalog_sha == manifest["inputs"]["catalog"], "Catalog fingerprint differs")
    catalog = read_json(path)
    project.catalog = catalog
    items = {item["item_id"]: i for i, item in enumerate(catalog)}
    gold = np.asarray([items[row["item_id"]] for row in rows], dtype=np.int32)
    fused = archive_rank(A / "a3-fused-dev.npz", ids, len(catalog))
    require(ranking_hash(fused) == probe["dev_shortlist_sha256"]
            and ranking_hash(fused[:, :50]) == b["shortlist_sha256"], "Old pilot models used a different shortlist")
    anchors = read_json(SELECTED / "comparison.json")["inputs"]["source_sha256"]
    cached = {
        NAMES[0]: archive_rank(ARCHIVED_BM25, ids, len(catalog), anchors[NAMES[0]]),
        NAMES[1]: archive_rank(A / "a1-contriever-v3-dev.npz", ids, len(catalog)),
        NAMES[2]: archive_rank(A / "a2-selected-colbert-dev.npz", ids, len(catalog)),
        NAMES[3]: archive_rank(ARCHIVED_VARIANTS, ids, len(catalog), anchors[NAMES[3]]),
    }
    colbert_sha = a["arms"]["A2"]["snapshot_sha256"]["4000"]
    with np.load(A / "a2-selected-colbert-dev.npz", allow_pickle=False) as pack:
        config = json.loads(str(pack["config"]))
        require(config["updates"] == 4000 and config["weights_sha256"] == colbert_sha
                and config["split"] == manifest["split_id"], "Archived ColBERT does not match the 4K checkpoint")
    source = {name: cached[name][p] for name in NAMES}
    shortlist = fused[p, :50]
    require(np.array_equal(shortlist, weighted_rrf(tuple(source[name] for name in NAMES), WEIGHTS)[:, :50]),
            "Archived four-way RRF pilot shortlist failed replay")
    require(count_hits(shortlist, gold, (50,))["50"]["hits"] == 453, "Archived pilot RRF control changed")
    with np.load(B / "wave3b/dev-scores.npz", allow_pickle=False) as saved:
        require(saved["ids"].tolist() == ids and np.array_equal(saved["candidates"][p], shortlist), "Wave 3B scores misaligned")
        old, lightgbm = saved["deberta"][p], saved["lightgbm"][p]
    require(old.shape == lightgbm.shape == (500, 50) and np.isfinite(old).all() and np.isfinite(lightgbm).all(), "Invalid pilot logits")
    require(count_hits(order(shortlist, old), gold, (10,))["10"]["hits"] == 347, "Wave 3B pilot anchor changed")
    with np.load(B / "baseline/nested-base.npz", allow_pickle=False) as saved:
        folds = saved["folds"]
        require(np.array_equal(saved["pilot"], p) and np.array_equal(saved["base"][p], lightgbm)
                and folds.shape == (5, 500, 50) and np.isfinite(folds).all(), "Invalid pilot LightGBM nested folds")
    minilm_sha = probe["stage2"]["weights"]["sha256"]
    require(probe["stage3"]["evaluation"]["minilm_standalone"]["pilot_oof"]["10"]["hits"] == 288,
            "Archived concatenated MiniLM baseline changed")
    require(file_hash(MINILM_WEIGHTS) == minilm_sha and file_hash(COLBERT_WEIGHTS) == colbert_sha, "Frozen checkpoint checksum mismatch")
    return SimpleNamespace(rows=rows, ids=pilot_ids, gold=gold, source=source, shortlist=shortlist, old=old, folds=folds,
                           catalog=catalog, catalog_sha256=catalog_sha, colbert_sha=colbert_sha, minilm_sha=minilm_sha)


def run_colbert(torch, ctx, sprint, cache_root):
    from .late_interaction import ColBERT
    start = perf_counter()
    model = load_colbert(lambda device: ColBERT(device, local_files_only=True), COLBERT_WEIGHTS, ctx.colbert_sha)
    torch.cuda.synchronize(model.device)
    loading = perf_counter() - start
    with sprint.stage("pilot_a.catalog_cache"):
        encoded, cache = catalog_embeddings(torch, model, ctx, sprint, ctx.colbert_sha, cache_root)
    result = {"catalog": cache, "checkpoint_load_seconds": loading,
              "fixed_shapes": {"query_batch": QUERY_BATCH, "catalog_batch": CATALOG_BATCH, "doc_block": DOC_BLOCK},
              "canonical_pilot_ids_sha256": digest(ctx.ids), "settings": {}}
    sprint.report["pilot_a"] = result
    rankings = {}
    positions = model.model.config.max_position_embeddings
    for request in (32, 64, 96):
        label = f"{request}_tok"
        depth = safe_length(request, positions)
        with sprint.stage(f"pilot_a.{label}"):
            start = perf_counter()
            current = rank_fixed(torch, model, encoded, ctx.rows, len(ctx.catalog), depth, sprint.check)
            torch.cuda.synchronize(model.device)
            seconds = perf_counter() - start
            fused = weighted_rrf(tuple(current if name == NAMES[2] else ctx.source[name] for name in NAMES), WEIGHTS)
            metrics = count_hits(current, ctx.gold, (10, 50, 100, 200))
            result["settings"][label] = {"requested_tokens_per_review": request, "actual_tokens_per_review": depth,
              "content_tokens_per_review": depth - 3, "bert_positional_limit": positions,
              "total_query_tokens_across_reviews": 5 * depth, "standalone": metrics,
              "fused_rrf": count_hits(fused, ctx.gold, (50,)), "query_encode_and_rank_seconds": seconds,
              "cold_stage4_projection": cold_projection(seconds, len(ctx.rows), cache["cold_encode_seconds"], loading),
              "rank_sha256": ranking_hash(current)}
            rankings[label] = current
            print("ColBERT frozen pilot", label, result["settings"][label]["fused_rrf"]["50"], flush=True)
    with sprint.stage("pilot_a.repeat_32_control"):
        repeat = rank_fixed(torch, model, encoded, ctx.rows, len(ctx.catalog), 32, sprint.check)
        archived = ctx.source[NAMES[2]]
        result["control"] = {**parity(rankings["32_tok"], archived, repeat),
                             "archived_standalone": count_hits(archived, ctx.gold, (10, 50, 100, 200)),
                             "archived_fused": count_hits(ctx.shortlist, ctx.gold, (50,))}
        result["control"]["standalone_recall_parity"] = result["settings"]["32_tok"]["standalone"] == result["control"]["archived_standalone"]
        result["control"]["fused_recall_parity"] = result["settings"]["32_tok"]["fused_rrf"] == result["control"]["archived_fused"]
        atomic_write(sprint.output / "pilot_a/rankings.npz", lambda f: np.savez_compressed(f, ids=ctx.ids, **rankings))
    del model, encoded
    torch.cuda.empty_cache()


def run_reviews(torch, ctx, sprint, tokenizer, model, load_time, pretrained_report):
    device = torch.device("cuda")
    dest = sprint.output / "pilot_b"
    with sprint.stage("pilot_b.pack_125000_pairs"):
        started = perf_counter()
        packed, truncation = pack_independent(tokenizer, ctx.rows, ctx.catalog, ctx.shortlist, sprint.check)
        packing = perf_counter() - started
        require(len(packed.lengths) == 125000, "Expected 125,000 pairs per checkpoint")
    result = {"truncation": truncation, "packing_seconds": packing, "pretrained_provenance": pretrained_report,
              "concatenated_minilm_standalone_at10_hits": 288, "wave3b_deberta_standalone_at10_hits": 347,
              "lightgbm_control": "Wave 3A archived pilot folds on the same fixed 50 candidates",
              "oof_method": "Five group folds. Each learned rule uses its own training folds. Sorted-five blends fit the five features jointly with the other inputs. Archived nested LightGBM excludes each scored fold.",
              "checkpoints": {}}
    sprint.report["pilot_b"] = result
    raw_scores = {}
    for name in ("pretrained", "probe_finetuned"):
        with sprint.stage(f"pilot_b.{name}"):
            start = perf_counter()
            if name == "pretrained":
                model.to(device)
            else:
                model.load_state_dict(torch.load(MINILM_WEIGHTS, weights_only=True, map_location="cpu"), strict=True)
            model.eval()
            torch.cuda.synchronize(device)
            loaded = perf_counter() - start + load_time
            raw, timing = score_checkpoint(torch, model, device, packed, sprint, loaded, packing, len(ctx.rows))
            raw_scores[name] = raw
            scores = dest / "per_review_scores.npz"
            atomic_write(scores, lambda f: np.savez_compressed(f, ids=ctx.ids, candidates=ctx.shortlist,
                shortlist_sha256=ranking_hash(ctx.shortlist), **raw_scores))
            result["score_path"] = str(scores)
            result["score_sha256"] = file_hash(scores)
            result["checkpoints"][name] = {"timing": timing, "rules": metrics_for_checkpoint(ctx.shortlist, ctx.gold, raw, ctx.folds, ctx.old),
                                          "weights_sha256": pretrained_report["weights_sha256"] if name == "pretrained" else ctx.minilm_sha}
            print("MiniLM review pilot", name, "completed", flush=True)


def gate_summary(a, b):
    choice_a = max(a["settings"], key=lambda mode: (a["settings"][mode]["fused_rrf"]["50"]["hits"],
                                                   -a["settings"][mode]["query_encode_and_rank_seconds"]))
    a_hits = a["settings"][choice_a]["fused_rrf"]["50"]["hits"]
    cp, pool = max(((name, rule) for name, model in b["checkpoints"].items() for rule in model["rules"]),
                   key=lambda pair: b["checkpoints"][pair[0]]["rules"][pair[1]]["with_lightgbm"]["10"]["hits"])
    chosen = b["checkpoints"][cp]["rules"][pool]
    three = max(((name, rule) for name, model in b["checkpoints"].items() for rule in model["rules"]),
                key=lambda pair: b["checkpoints"][pair[0]]["rules"][pair[1]]["with_lightgbm_and_wave3b"]["10"]["hits"])
    three_hits = b["checkpoints"][three[0]]["rules"][three[1]]["with_lightgbm_and_wave3b"]["10"]["hits"]
    control = a["control"]
    parity_passed = control["fixed_batch_repeat_exact"] and control["standalone_recall_parity"] and control["fused_recall_parity"]
    pass_a, pass_b = parity_passed and a_hits >= PILOT_A_GATE, chosen["with_lightgbm"]["10"]["hits"] > PILOT_B_GATE
    projections = {depth: a["settings"][choice_a]["cold_stage4_projection"]["total_seconds"] +
                    b["checkpoints"][cp]["timing"]["cold_stage4_projection"][depth]["projected_total_seconds"] + OTHER_STAGE4_PROXY_SECONDS
                   for depth in ("50", "35")}
    if pass_a and pass_b:
        action = ("Evaluate the frozen A+B choices on confirmation and time the cold @50 pipeline before committing."
                  if projections["50"] <= 8400 else
                  "Keep A and B as separate candidates until a cold timing and a shallower shortlist quality check establish headroom.")
    elif pass_a:
        action = "Advance the longer ColBERT choice to confirmation and cold timing. Keep the current blend as the reranking reference."
    elif pass_b:
        action = "Advance the winning per-review rule to confirmation on the existing shortlist and time the cold pipeline."
    else:
        action = "Retain the incumbent retrieval and blend. Review the archived-control comparison before changing ColBERT config."
    return {"pilot_a_passed": pass_a, "pilot_b_passed": pass_b, "pilot_a_control_passed": parity_passed,
            "pilot_a_threshold_hits": PILOT_A_GATE, "pilot_a_selected_length": choice_a, "pilot_a_selected_hits": a_hits,
            "pilot_b_strict_reference_hits": PILOT_B_GATE, "pilot_b_selected_checkpoint": cp, "pilot_b_selected_pool": pool,
            "pilot_b_selected_hits": chosen["with_lightgbm"]["10"]["hits"],
            "pilot_b_best_three_way_checkpoint": three[0], "pilot_b_best_three_way_pool": three[1],
            "pilot_b_best_three_way_hits": three_hits, "pilot_b_three_way_reference_hits": THREE_MODEL_REFERENCE,
            "pilot_b_three_way_passed": three_hits > THREE_MODEL_REFERENCE,
            "recommended_wave3c_action": action, "a_plus_b_test_proxy_by_slots_seconds": projections,
            "other_pipeline_cached_planning_seconds": OTHER_STAGE4_PROXY_SECONDS, "stage4_cap_seconds": 9000,
            "conservative_subtotal_threshold_seconds": 8400,
            "runtime_scope": "Projection only. Combined A+B uses per-review MiniLM, without a DeBERTa pass. The other subtotal comes from the prior CPU pivot audit. Quality at 35 slots and cold runtime still require measurement."}


def run(args, sprint):
    import torch

    with sprint.stage("preflight.pilot_only"):
        require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),
                "Expected a BF16-capable NVIDIA L4")
        ctx = load_pilot()
        sprint.report.update(runtime={"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__)},
                             scored_query_ids=ctx.ids, shortlist_sha256=ranking_hash(ctx.shortlist))
        start = perf_counter()
        tok, mini, pretrained = initialize_minilm(torch, torch.device("cpu"), sprint.output / "pilot_b/loading.json", offline=args.offline)
        loading = perf_counter() - start
    with sprint.stage("pilot_a.frozen_colbert"):
        run_colbert(torch, ctx, sprint, args.catalog_cache)
    with sprint.stage("pilot_b.frozen_per_review_minilm"):
        run_reviews(torch, ctx, sprint, tok, mini, loading, pretrained)
    sprint.report["go_gates"] = gate_summary(sprint.report["pilot_a"], sprint.report["pilot_b"])
    print("Wave 3C Dual Pilot gates", json.dumps(sprint.report["go_gates"]), flush=True)


def main(started=None, started_at=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for pilot scores and timings")
    parser.add_argument("--budget-minutes", type=float, default=35, help="Hard maximum 35 L4 minutes")
    parser.add_argument("--catalog-cache", type=Path, default=CATALOG_CACHE, help="Directory for reusable checked catalog vectors")
    parser.add_argument("--offline", action="store_true", help="Use local Hugging Face snapshots only for MiniLM")
    parser.add_argument("--dry-run", action="store_true", help="Print settings without importing Torch")
    args = parser.parse_args()
    if not 1 <= args.budget_minutes <= 35:
        parser.error("Choose a budget from 1 to 35 minutes")
    if args.dry_run:
        print(json.dumps({"cpu_only": True, "pilot_only": 500, "training_updates": 0, "budget_minutes": args.budget_minutes,
                          "catalog_cache": str(args.catalog_cache), "per_checkpoint_b_pairs": 125000,
                          "colbert_4k_weights_present": COLBERT_WEIGHTS.is_file(), "probe_minilm_weights_present": MINILM_WEIGHTS.is_file()}, indent=2))
        return 0
    if args.out is None:
        parser.error("--out is required")
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = DualSprint(args.out, args.budget_minutes, perf_counter() if started is None else started, started_at or utc_now())
    sprint.report.update(phase="Wave 3C Dual Frozen Pilot", holdout_records_decoded=0, confirmation_records_decoded=0,
                         training_updates=0, status="running")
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
