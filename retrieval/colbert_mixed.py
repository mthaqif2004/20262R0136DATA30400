"""Pilot mixed-negative ColBERT using the audited initialization and exact catalog search."""

import json
import math
from time import perf_counter

import numpy as np

from candidate_audit import ranking_hash
from retrieval_upgrade import (BM25_RUN, COLBERT, FIXED_COLBERT_BLEND, ORIGINAL, STUDY, VARIANT,
                               cached_rank, coverage, paired_improvement, pilot_indices, pool)

from .candidate_promotion import PRIMARY, rule_ranks, source_union
from .colbert_tuning import MIXED_NEGATIVES, fit, mixed_examples
from .data import SEED, atomic_write, digest, read_json, write_json
from .deberta_benchmark import TEST_QUERIES
from .miss_audit import cached_sources


STANDALONE_DEPTHS = (10, 35, 40, 50, 100)
FUSION_DEPTHS = (35, 40, 50, 100)
GATE_DEPTHS = (40, 50)
WEIGHT_SWEEP = ((1, 2, 1), (1, 2, 2), (1, 1, 1), (2, 4, 3))
SELECTION_DEPTHS = (40, 50, 35, 100)


def compare_mixed_colbert(sources, tuned, gold):
    frozen = sources[COLBERT]
    incumbent = pool(sources, FIXED_COLBERT_BLEND)
    five_flat = rule_ranks([sources[name] for name in (*PRIMARY, *ORIGINAL)], "flat_rrf")
    frozen_three = rule_ranks([sources[name] for name in PRIMARY], "flat_rrf")
    tuned_three = rule_ranks([sources[BM25_RUN], sources[VARIANT], tuned], "flat_rrf")
    standalone = coverage(tuned, gold, frozen, depths=STANDALONE_DEPTHS)
    tuned_vs_incumbent = coverage(tuned_three, gold, incumbent, depths=FUSION_DEPTHS)
    tuned_vs_five = coverage(tuned_three, gold, five_flat, depths=FUSION_DEPTHS)
    standalone_gate = all(standalone[str(k)]["gained"] > standalone[str(k)]["lost"] for k in (50, 100))
    fusion_gate = all(tuned_vs_incumbent[str(k)]["gained"] > tuned_vs_incumbent[str(k)]["lost"]
                      for k in GATE_DEPTHS)
    return {
        "queries": len(gold),
        "standalone": {
            "frozen": coverage(frozen, gold, frozen, depths=STANDALONE_DEPTHS),
            "tuned_vs_frozen": standalone,
            "paired_p_one_sided": {k: paired_improvement(counts["gained"], counts["lost"])
                                   for k, counts in standalone.items() if k in ("50", "100")},
        },
        "fusion": {
            "incumbent_4_2_1": coverage(incumbent, gold, incumbent, depths=FUSION_DEPTHS),
            "five_source_flat_vs_incumbent": coverage(five_flat, gold, incumbent, depths=FUSION_DEPTHS),
            "three_source_frozen_vs_incumbent": coverage(frozen_three, gold, incumbent, depths=FUSION_DEPTHS),
            "three_source_tuned_vs_incumbent": tuned_vs_incumbent,
            "three_source_tuned_vs_five_flat": tuned_vs_five,
            "three_source_tuned_vs_frozen_three": coverage(tuned_three, gold, frozen_three, depths=FUSION_DEPTHS),
        },
        "gate": {
            "standalone_improves_at_50_and_100": standalone_gate,
            "three_source_fusion_beats_incumbent_at_40_and_50": fusion_gate,
            "three_source_fusion_matches_or_beats_five_flat_at_40_and_50": all(
                tuned_vs_five[str(k)]["gained"] >= tuned_vs_five[str(k)]["lost"] for k in GATE_DEPTHS
            ),
            "pass": standalone_gate and fusion_gate,
        },
    }


def three_source_order(sources, tuned, weights):
    a, b, c = weights
    ranks = []
    for group in zip(sources[BM25_RUN], sources[VARIANT], tuned, strict=True):
        ids, _, scores = source_union(group)
        total = b * scores[:, 1] + a * scores[:, 0] + c * scores[:, 2]
        ranks.append(ids[np.argsort(-total, kind="stable")[:max(FUSION_DEPTHS)]])
    return np.asarray(ranks, dtype=np.int32)


def compare_full_training(sources, tuned, gold, previous, previous_ranks=None, *, chosen=None):
    frozen = sources[COLBERT]
    incumbent = pool(sources, FIXED_COLBERT_BLEND)
    frozen_flat = rule_ranks([sources[name] for name in (*PRIMARY, *ORIGINAL)], "flat_rrf")
    tuned_flat = rule_ranks([sources[BM25_RUN], sources[VARIANT], tuned,
                            *[sources[name] for name in ORIGINAL]], "flat_rrf")
    options = WEIGHT_SWEEP if chosen is None else (chosen,)
    weights_metrics = {}
    for weights in options:
        ranked = three_source_order(sources, tuned, weights)
        weights_metrics[weights] = {
            "vs_incumbent": coverage(ranked, gold, incumbent, depths=FUSION_DEPTHS),
            "vs_frozen_five_flat": coverage(ranked, gold, frozen_flat, depths=FUSION_DEPTHS),
            "vs_tuned_five_flat": coverage(ranked, gold, tuned_flat, depths=FUSION_DEPTHS),
            "ranking_sha256": ranking_hash(ranked),
        }
    if chosen is None:
        chosen = max(options, key=lambda key: tuple(weights_metrics[key]["vs_incumbent"][str(k)]["hits"]
                                                   for k in SELECTION_DEPTHS))
    standalone = coverage(tuned, gold, frozen, depths=STANDALONE_DEPTHS)
    previous_scores = previous["standalone"]["tuned_vs_frozen"]
    paired_previous = None
    if previous_ranks is not None:
        if coverage(previous_ranks, gold, frozen, depths=STANDALONE_DEPTHS) != previous_scores:
            raise ValueError("Cached 2,000-group ColBERT ranks differ from their saved recall")
        paired_previous = coverage(tuned, gold, previous_ranks, depths=STANDALONE_DEPTHS)
    return {
        "queries": len(gold),
        "standalone": {
            "frozen": coverage(frozen, gold, frozen, depths=STANDALONE_DEPTHS),
            "tuned_2k_vs_frozen": previous_scores,
            "tuned_16k_vs_frozen": standalone,
            "net_hits_16k_vs_2k": {k: value["hits"] - previous_scores[k]["hits"] for k, value in standalone.items()},
            "tuned_16k_vs_2k_paired": paired_previous,
        },
        "fusion": {
            "incumbent_4_2_1": coverage(incumbent, gold, incumbent, depths=FUSION_DEPTHS),
            "five_source_flat_frozen_vs_incumbent": coverage(frozen_flat, gold, incumbent, depths=FUSION_DEPTHS),
            "five_source_flat_tuned_vs_incumbent": coverage(tuned_flat, gold, incumbent, depths=FUSION_DEPTHS),
            "five_source_flat_tuned_vs_frozen": coverage(tuned_flat, gold, frozen_flat, depths=FUSION_DEPTHS),
            "five_source_flat_tuned_sha256": ranking_hash(tuned_flat),
            "three_source_selected_weights": list(chosen),
            "three_source": {":".join(map(str, weights)): metrics for weights, metrics in weights_metrics.items()},
        },
    }, chosen


def fusion_replay_costs(pilot, full, reranker):
    train_2k, train_16k = [report["training"]["seconds"] for report in (pilot, full)]
    eval_2k, eval_16k = [report["evaluation_seconds"] for report in (pilot, full)]
    costs = {
        "measured_colbert_training_seconds": {"2k": train_2k, "16k": train_16k,
                                              "extra_16k_vs_2k": round(train_16k - train_2k, 2)},
        "measured_colbert_catalog_and_dev_evaluation_seconds": {"2k": eval_2k, "16k": eval_16k,
                                                               "extra_16k_vs_2k": round(eval_16k - eval_2k, 2)},
        "additional_contriever_rankers_in_five_source": list(ORIGINAL),
        "extra_legacy_contriever_training_from_scratch": (
            "Both are upstream checkpoints in the shared variant Contriever training recipe."
        ),
        "extra_legacy_contriever_cold_inference_seconds": None,
        "clean_inference_reuses_published_weights": True,
        "end_to_end_2_5_hour_fit_verified": False,
    }
    if reranker is not None:
        scoring = reranker["confirmation"]
        costs["deberta_scoring_reference_seconds"] = scoring["seconds"]
        costs["deberta_scoring_reference_pairs"] = scoring["pairs"]
        costs["inference_budget_by_depth"] = {}
        for depth in (35, 40, 50):
            seconds = TEST_QUERIES * depth * scoring["seconds"] / scoring["pairs"]
            costs["inference_budget_by_depth"][str(depth)] = {
                "projected_deberta_scoring_seconds": round(seconds, 2),
                "seconds_left_for_all_other_steps": round(2.5 * 3600 - seconds, 2),
            }
    return costs


def replay_options(sources, tuned):
    rankings = {
        "incumbent_4_2_1": pool(sources, FIXED_COLBERT_BLEND)[:, :max(FUSION_DEPTHS)],
        "five_frozen": rule_ranks([sources[name] for name in (*PRIMARY, *ORIGINAL)], "flat_rrf"),
    }
    for label, colbert_ranking in tuned.items():
        rankings[f"three_{label}"] = three_source_order(sources, colbert_ranking, (1, 2, 1))
        rankings[f"five_{label}"] = rule_ranks([sources[BM25_RUN], sources[VARIANT], colbert_ranking,
                                              *[sources[name] for name in ORIGINAL]], "flat_rrf")
    return rankings


def replay_fusions(project, args):
    started = perf_counter()
    selection = read_json(args.retrieval_selection)
    if (selection["inputs"] != project.hashes or selection["split"] != project.split_id
            or tuple(selection["selected_weights"]) != FIXED_COLBERT_BLEND):
        raise ValueError("Use the matching Stage 2 selection with weights [0, 2, 1]")
    reports = {"2k": read_json(args.pilot_run / "comparison.json"),
               "16k": read_json(args.full_run / "comparison.json")}
    rows = project.rows("dev")
    pilot, confirmation = pilot_indices(project, rows)
    sources = cached_sources(project, rows, selection["source_sha256"], split="dev")
    if ranking_hash(pool(sources, FIXED_COLBERT_BLEND)) != selection["selected_dev_sha256"]:
        raise ValueError("Cached sources do not reproduce the incumbent rankings")
    frozen_hash = ranking_hash(sources[COLBERT])
    for name, count in (("2k", 2000), ("16k", 16000)):
        run = reports[name]
        if (run["split"] != project.split_id or run["frozen_colbert_sha256"] != frozen_hash
                or run["training"]["settings"]["train_groups"] != count or run["confirmation"] is None):
            raise ValueError(f"Invalid or incomplete {name} ColBERT comparison for this dev release")
    if reports["16k"]["pilot_2k_weights_sha256"] != reports["2k"]["training"]["weights_sha256"]:
        raise ValueError("The full run references a different 2K ColBERT checkpoint")
    tuned = {}
    for split, indices in (("pilot", pilot), ("confirmation", confirmation)):
        expected = {name: run[split]["tuned_ranking_sha256"] for name, run in reports.items()}
        matched = cached_sources(project, [rows[i] for i in indices], expected, split=split)
        for name, ranks in matched.items():
            if name not in tuned:
                tuned[name] = np.empty_like(sources[COLBERT])
            tuned[name][indices] = ranks
    rankings = replay_options(sources, tuned)
    gold = np.asarray([project.items[row["item_id"]] for row in rows])
    splits = {"pilot": pilot, "confirmation": confirmation, "dev": slice(None)}
    incumbent = rankings["incumbent_4_2_1"]
    metrics = {
        key: {name: coverage(ranking[indices], gold[indices], incumbent[indices], depths=FUSION_DEPTHS)
              for name, ranking in rankings.items()}
        for key, indices in splits.items()
    }
    for split in ("pilot", "confirmation"):
        prior = reports["2k"][split]["fusion"]["three_source_tuned_vs_incumbent"]
        recent = reports["16k"][split]["fusion"]["five_source_flat_tuned_vs_incumbent"]
        if (metrics[split]["three_2k"] != prior or metrics[split]["five_16k"] != recent):
            raise ValueError(f"Cached {split} fusions do not reproduce the previous reference comparisons")
    options = ("three_2k", "three_16k", "five_2k", "five_16k")
    winner = max(options, key=lambda name: tuple(metrics["pilot"][name][str(k)]["hits"] for k in SELECTION_DEPTHS))
    pairs = {"three_16k_vs_2k": ("three_16k", "three_2k"), "five_16k_vs_2k": ("five_16k", "five_2k"),
             "five_vs_three_2k": ("five_2k", "three_2k"), "five_vs_three_16k": ("five_16k", "three_16k")}
    comparisons = {label: {split: coverage(rankings[a][indices], gold[indices], rankings[b][indices],
                                            depths=FUSION_DEPTHS)
                           for split, indices in splits.items()}
                   for label, (a, b) in pairs.items()}
    reranker = read_json(args.reranker_run / "comparison.json") if args.reranker_run else None
    if reranker is not None and reranker["inputs"]["dev_pool_sha256"] != ranking_hash(incumbent[:, :50]):
        raise ValueError("The DeBERTa timing reference uses a different incumbent shortlist")
    inputs = {"split": project.split_id, "seed": SEED, "source_sha256": selection["source_sha256"],
              "tuned_weights_sha256": {name: record["training"]["weights_sha256"] for name, record in reports.items()},
              "tuned_ranks_sha256": {name: ranking_hash(ranks) for name, ranks in tuned.items()},
              "reranker_timing_checkpoint_sha256": reranker["training"]["weights_sha256"] if reranker else None}
    folder = project.out / STUDY / "colbert-fusion-replay-v1" / digest(inputs)[:20]
    ranking_sha = ranking_hash(rankings[winner])
    atomic_write(folder / "selected-dev.npz", lambda f: np.savez_compressed(
        f, ids=[row["query_id"] for row in rows], ranking=rankings[winner], sha256=ranking_sha))
    report = {"inputs": inputs, "selection_depth_order": list(SELECTION_DEPTHS), "selected_on_pilot": winner,
              "selected_ranking_sha256": ranking_sha, "coverage": metrics, "paired_ablation": comparisons,
              "compute_cost": fusion_replay_costs(reports["2k"], reports["16k"], reranker),
              "seconds": round(perf_counter() - started, 2)}
    destination = folder / "comparison.json"
    write_json(destination, report)
    print("CPU ColBERT fusion replay:", json.dumps({
        "report": str(destination), "selected_on_pilot": winner, "confirmation": metrics["confirmation"],
        "dev": metrics["dev"], "compute_cost": report["compute_cost"], "seconds": report["seconds"],
    }), flush=True)


def checked_pilot(path, project, args, initialization, training_hashes, frozen_hash):
    prior = read_json(path / "comparison.json")
    settings = prior["training"]["settings"]
    expected = {**initialization, "inputs": project.hashes, "split": project.split_id, "seed": SEED,
                "epochs": 1, "groups_per_batch": args.groups_per_batch, "learning_rate": args.learning_rate,
                "explicit_negatives": MIXED_NEGATIVES, "in_batch_negatives": True, "max_grad_norm": 1.0,
                "training_source_sha256": training_hashes}
    if (not prior["scale_pass"] or prior["split"] != project.split_id or settings["train_groups"] != 2000
            or prior["frozen_colbert_sha256"] != frozen_hash
            or any(settings.get(key) != value for key, value in expected.items())):
        raise ValueError("Use the passed 2,000-group pilot and its exact training recipe")
    return prior


def run(project, args):
    from . import late_interaction, neural

    torch = neural.torch
    if not torch.cuda.is_available():
        raise SystemExit("Run the mixed-negative ColBERT pilot on the course NVIDIA GPU.")
    started = perf_counter()
    manifest = read_json(args.feature_run / "candidates.json")
    selection = read_json(args.retrieval_selection)
    if (manifest["inputs"] != project.hashes or manifest["split"] != project.split_id or manifest["seed"] != SEED
            or selection["inputs"] != project.hashes or selection["split"] != project.split_id
            or tuple(manifest["retrieval_weights"]) != FIXED_COLBERT_BLEND
            or tuple(selection["selected_weights"]) != FIXED_COLBERT_BLEND
            or manifest["dev_sources"] != selection["source_sha256"]):
        raise ValueError("Use the matching full-training candidate manifest and Stage 2 selection")

    train = project.rows("train")
    dev = project.rows("dev")
    if manifest["train_ids"] != digest([row["query_id"] for row in train]):
        raise ValueError("Use the 16,000-group feature run whose cached ranks cover the full training split")
    required = (COLBERT, VARIANT, BM25_RUN)
    training_hashes = {name: manifest["train_sources"][name] for name in required}
    train_sources = cached_sources(project, train, training_hashes, split="train")
    dev_sources = cached_sources(project, dev, manifest["dev_sources"], split="dev")
    if ranking_hash(pool(dev_sources, FIXED_COLBERT_BLEND)) != selection["selected_dev_sha256"]:
        raise ValueError("Cached sources do not reproduce the incumbent 4:2:1 ranking")
    device = torch.device("cuda")
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    initialization = {"model": late_interaction.MODEL, "revision": late_interaction.REVISION,
                      "initial_weights_sha256": late_interaction.WEIGHT_SHA, "precision": str(precision)}
    full_training = args.train_groups == 16000
    frozen_hash = ranking_hash(dev_sources[COLBERT])
    prior = (checked_pilot(args.pilot_run, project, args, initialization, training_hashes, frozen_hash)
             if full_training else None)
    if full_training and len(train) != args.train_groups:
        raise ValueError("The full training split must contain 16,000 query groups")
    examples, mining = mixed_examples(project, train, [train_sources[name] for name in required], args.train_groups)
    steps = math.ceil(len(examples) / args.groups_per_batch)
    settings = {
        **initialization, "inputs": project.hashes, "split": project.split_id,
        "seed": SEED, "epochs": 1, "steps": steps, "warmup_steps": min(steps - 1, math.ceil(0.05 * steps)),
        "train_groups": len(examples), "groups_per_batch": args.groups_per_batch, "learning_rate": args.learning_rate,
        "explicit_negatives": MIXED_NEGATIVES, "in_batch_negatives": True, "max_grad_norm": 1.0,
        "training_source_sha256": training_hashes, "training_examples_sha256": digest(examples),
        "mining": mining,
        "objective": "one-positive cross-entropy over five-review MaxSim",
        "runtime": {"torch": str(torch.__version__), "transformers": neural.transformers.__version__,
                    "numpy": np.__version__, "gpu": torch.cuda.get_device_name(device)},
    }
    directory = project.out / STUDY / "colbert-mixed-v1" / digest(settings)[:20]
    training, encoder = fit(project, train, examples, settings, directory, device, precision)
    encoded = None
    weights = directory / "weights.pt"
    eval_config = {
        "model": late_interaction.MODEL, "revision": late_interaction.REVISION,
        "weights": training["weights_sha256"], "training": digest(settings), "precision": "fp16",
        "doc_tokens": late_interaction.DOC_LEN, "review_tokens": late_interaction.REVIEW_LEN,
        "runtime": settings["runtime"],
    }

    def score_cached(indices):
        subset = [dev[i] for i in indices]

        def score(depth):
            nonlocal encoder, encoded
            if encoder is None:
                encoder = late_interaction.ColBERT(device)
                encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
            if encoded is None:
                encoded = encoder.encode_catalog(project.catalog)
            return encoder.rank_encoded(encoded, subset, depth)

        return cached_rank(project, "colbert-mixed-tuned", subset, eval_config, score)

    def evaluate(indices, split, weights=None):
        tuned = score_cached(indices)
        sources = {name: ranks[indices] for name, ranks in dev_sources.items()}
        if full_training:
            previous = prior[split]
            previous_ranks = cached_sources(project, [dev[i] for i in indices],
                                            {"tuned_2k": previous["tuned_ranking_sha256"]},
                                            split=split, allow_missing=True).get("tuned_2k")
            metrics, weights = compare_full_training(sources, tuned, gold[indices], previous, previous_ranks,
                                                     chosen=weights)
        else:
            metrics = compare_mixed_colbert(sources, tuned, gold[indices])
        metrics["tuned_ranking_sha256"] = ranking_hash(tuned)
        return metrics, weights

    pilot, remaining = pilot_indices(project, dev)
    gold = np.asarray([project.items[row["item_id"]] for row in dev])
    evaluation = perf_counter()
    primary, chosen = evaluate(pilot, "pilot")
    if full_training:
        print(f"Pilot selected three-source weights {chosen}. Scoring the 1,500-query dev confirmation split.", flush=True)
        confirmation, _ = evaluate(remaining, "confirmation", chosen)
    elif primary["gate"]["pass"]:
        print("ColBERT mixed pilot passed. Scoring the 1,500-query dev confirmation split.", flush=True)
        confirmation, _ = evaluate(remaining, "confirmation")
    else:
        print("ColBERT mixed pilot did not pass. Confirmation scoring skipped.", flush=True)
        confirmation = None
    report = {
        "folder": str(directory), "split": project.split_id,
        "three_source_weights_bm25_variants_colbert": list(chosen) if full_training else [1, 2, 1],
        "frozen_colbert_sha256": frozen_hash, "training": training,
        "pilot": primary, "confirmation": confirmation,
        "evaluation_seconds": round(perf_counter() - evaluation, 2),
        "total_seconds": round(perf_counter() - started, 2),
    }
    if full_training:
        report.update(pilot_2k_weights_sha256=prior["training"]["weights_sha256"],
                      weight_selection_depth_order=list(SELECTION_DEPTHS))
    else:
        report["scale_pass"] = bool(confirmation and confirmation["gate"]["pass"])
    write_json(directory / "comparison.json", report)
    compact = {**report, "training": {k: value for k, value in training.items() if k != "history"}}
    label = "ColBERT mixed full training:" if full_training else "ColBERT mixed pilot:"
    print(label, json.dumps(compact), flush=True)
