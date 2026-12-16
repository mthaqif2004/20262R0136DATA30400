"""CPU evidence audit for the frozen four-retriever Wave 3C pivot decision."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from candidate_audit import ranking_hash
from reranking_upgrade import order

from .data import atomic_write, file_hash, read_json, write_json
from .deberta_benchmark import TEST_QUERIES
from .miss_audit import gold_positions
from .product_clues import title_words
from .wave3a import require
from .wave3b import NEW_BUDGET
from .wave3c_audit import FILLER, item_metric, load_inputs, md_escape, recall, short, split_indices, variant_differences
from .wave3c_promotion import attrs


DEPTHS = (10, 20, 50, 100, 200)
FIELDS = ("title", "store", "features", "description")
COLBERT = "colbert"
V3 = "contriever-v3"
SOURCES = {"bm25-w2": "bm25-w2", V3: V3, COLBERT: "colbert-4k", "variants": "variants"}


def terms(text):
    return title_words(text) - FILLER


def identifiers(text):
    return {(key, value) for key, values in attrs(text).items() for value in values}


def prefix(text, encoding, n):
    spans = encoding.offsets
    if len(spans) <= n:
        return text, ""
    at = spans[n - 1][1]
    return text[:at], text[at:]


def match_at(positions, depth):
    return (positions > 0) & (positions <= depth)


def splits(ctx, values):
    return {label: recall(values[idx]) for label, idx in split_indices(ctx).items()}


def retriever_report(ctx, positions):
    standalone = {SOURCES[name]: {str(depth): splits(ctx, match_at(values, depth)) for depth in DEPTHS}
                  for name, values in positions.items()}
    overlap = {}
    for depth in (10, 50):
        hit = {name: match_at(pos, depth) for name, pos in positions.items()}
        counts = np.sum(np.stack(tuple(hit.values())), 0)
        overlap[str(depth)] = {"union": splits(ctx, counts > 0),
                               "unique": {SOURCES[name]: splits(ctx, x & (counts == 1)) for name, x in hit.items()},
                               "colbert_vs_v3": {label: splits(ctx, result) for label, result in {
                                   "both": hit[COLBERT] & hit[V3], "colbert_only": hit[COLBERT] & ~hit[V3],
                                   "v3_only": hit[V3] & ~hit[COLBERT], "neither": ~(hit[COLBERT] | hit[V3])}.items()}}
    return standalone, overlap


def query_profiles(ctx, tokenizer):
    result = []
    for row in ctx.dev:
        texts = [review["text"] for review in row["reviews"]]
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        head = [prefix(text, enc, 32)[0] for enc, text in zip(encoded, texts, strict=True)]
        result.append({"texts": texts, "lengths": [len(enc.ids) for enc in encoded], "prefix": head,
                       "terms": [terms(t) for t in texts], "prefix_terms": set().union(*(terms(t) for t in head)),
                       "attrs": [identifiers(t) for t in texts], "prefix_attrs": set().union(*(identifiers(t) for t in head))})
    return result


def colbert_evidence(ctx, positions, profiles):
    repeated, multi, matches = [], [], []
    for row, target in zip(profiles, ctx.gold, strict=True):
        item = ctx.catalog[target]
        head_terms = terms(f'{item["title"]} {item["features"]}')
        match = [len(terms(head) & head_terms) for head in row["prefix"]]
        repeated.append(sum(n > 0 for n in match) >= 2)
        multi.append(max(match) >= 2)
        matches.append(len(row["prefix_terms"] & head_terms))
    lengths = np.asarray([row["lengths"] for row in profiles])
    evidence = {}
    groups = (("colbert_only", COLBERT, V3), ("v3_only", V3, COLBERT))
    for depth in (10, 50):
        evidence[str(depth)] = {}
        for group, a, b in groups:
            select = match_at(positions[a], depth) & ~match_at(positions[b], depth)
            n = int(select.sum())
            def signal(values):
                return recall(np.asarray(values, dtype=bool)[select])
            evidence[str(depth)][group] = {"queries": n,
                "median_review_tokens": float(np.median(lengths[select])) if n else None,
                "query_with_review_above_94_tokens": signal((lengths > 94).any(1)),
                "at_least_two_gold_listing_terms_in_one_review_prefix": signal(multi),
                "gold_term_occurs_in_two_or_more_review_prefixes": signal(repeated),
                "mean_distinct_gold_listing_terms_in_prefixes": float(np.asarray(matches)[select].mean()) if n else None}
    return evidence


def evidence_case(ctx, tokenizer, i, profile, rare, ranked, positions):
    item = ctx.catalog[ctx.gold[i]]
    decoy = next(int(pid) for pid in ranked[i, :10] if pid != ctx.gold[i])
    wrong = ctx.catalog[decoy]
    listing = " ".join(item[key] for key in FIELDS)
    wrong_listing = " ".join(wrong[key] for key in FIELDS)
    distinct = terms(listing) - terms(wrong_listing)
    distinct_attrs = identifiers(listing) - identifiers(wrong_listing)
    full = set().union(*profile["terms"])
    full_attrs = set().union(*profile["attrs"])
    supported = full & distinct
    supported_attrs = full_attrs & distinct_attrs
    late = supported - profile["prefix_terms"]
    late_attrs = supported_attrs - profile["prefix_attrs"]
    support_reviews = [j for j, (words, keys) in enumerate(zip(profile["terms"], profile["attrs"], strict=True))
                       if words & supported or keys & supported_attrs]
    decisive = (supported & rare)
    decisive_reviews = [j for j, (words, keys) in enumerate(zip(profile["terms"], profile["attrs"], strict=True))
                        if words & decisive or keys & supported_attrs]
    visible, tails = [], []
    for field, enc in zip(FIELDS, tokenizer.encode_batch([item[k] for k in FIELDS], add_special_tokens=False), strict=True):
        head, tail = prefix(item[field], enc, NEW_BUDGET["listing_fields"][field])
        visible.append(head)
        if field in ("features", "description"):
            tails.append((field, tail))
    listing_vis = " ".join(visible)
    key_listing = {}
    for field, tail in tails:
        words = (terms(tail) & profile["prefix_terms"] & distinct) - terms(listing_vis)
        keys = (identifiers(tail) & profile["prefix_attrs"] & distinct_attrs) - identifiers(listing_vis)
        key_listing[field] = {"terms": sorted(words), "rare_terms": sorted(words & rare),
                              "attributes": sorted((key, str(val)) for key, val in keys)}

    three_families = (match_at(positions["bm25-w2"], 20)[i] and match_at(positions[COLBERT], 20)[i]
                      and (match_at(positions[V3], 20)[i] or match_at(positions["variants"], 20)[i]))
    variants = []
    for pid in ranked[i, :10]:
        if pid == ctx.gold[i]:
            continue
        diff = variant_differences(item, ctx.catalog[pid])
        if diff:
            variants.append((short(ctx.catalog[pid]["title"], 105), diff))
    review_late = bool(late or late_attrs)
    review_decisive_late = bool(late & rare or late_attrs)
    one = len(decisive_reviews) == 1
    has_listing_tail = any(v["terms"] or v["attributes"] for v in key_listing.values())
    has_decisive_listing_tail = any(v["rare_terms"] or v["attributes"] for v in key_listing.values())
    flags = {"tail_discriminative_term_or_attribute": review_late,
             "tail_rare_distinctive_term_or_attribute": review_decisive_late,
             "supported_in_exactly_one_review": len(support_reviews) == 1,
             "rare_or_attribute_in_exactly_one_review": one,
             "review_late_or_single_review": review_decisive_late or one,
             "listing_tail_matching_visible_query": has_listing_tail,
             "listing_tail_rare_or_attribute_matching_visible_query": has_decisive_listing_tail,
             "bm25_colbert_and_contriever_family_agree_at20": three_families,
             "variant_conflict_in_top10_decoy": bool(variants),
             "visible_rare_term_or_attribute_contrast": bool((decisive & profile["prefix_terms"]) or (supported_attrs & profile["prefix_attrs"])),
             "retrieval_or_variant_context_signal": bool(three_families or variants)}
    index = (decisive_reviews or support_reviews or [0])[0]
    for j, (words, keys) in enumerate(zip(profile["terms"], profile["attrs"], strict=True)):
        if words & late & rare or keys & late_attrs:
            index = j
            break
    text = profile["texts"][index]
    past = text[len(profile["prefix"][index]):]
    return {"query_id": ctx.dev[i]["query_id"], "flags": {name: bool(x) for name, x in flags.items()},
            "gold_title": short(item["title"], 140), "top_deberta_decoy": short(wrong["title"], 140),
            "review_excerpt": short(past if review_decisive_late and past else text, 255),
            "review_example_number": index + 1, "review_lengths": profile["lengths"],
            "tail_terms": sorted(late), "rare_tail_terms": sorted(late & rare),
            "tail_attrs": sorted((name, str(value)) for name, value in late_attrs),
            "listing_tail": key_listing, "variant_decoys": variants[:2]}


def cohort_counts(ctx, mask, evidence):
    output = {}
    for label, idx in split_indices(ctx).items():
        cases = [evidence[i] for i in idx if mask[i]]
        output[label] = {"n": len(cases), "flag_counts": dict(Counter(k for case in cases for k, hit in case["flags"].items() if hit))}
    return output


def miss_report(ctx, tokenizer, positions, profiles):
    rrf = gold_positions(ctx.ranking, ctx.gold)
    lgbm = gold_positions(order(ctx.slots, ctx.scores["baseline"]["lightgbm"]), ctx.gold)
    orders = order(ctx.slots, ctx.scores["wave3b"]["deberta"])
    bert = gold_positions(orders, ctx.gold)
    colbert = positions[COLBERT]
    review_misses = (match_at(rrf, 10) | match_at(lgbm, 10)) & ~match_at(bert, 10)
    source5 = match_at(rrf, 5) | match_at(colbert, 5)
    scored_failures = source5 & (bert > 15)
    scored_successes = source5 & match_at(bert, 10)
    counts = Counter()
    for product in ctx.catalog:
        counts.update(terms(" ".join(product[k] for k in FIELDS)))
    rare = {word for word, n in counts.items() if n <= len(ctx.catalog) * .01}
    evidence = {i: evidence_case(ctx, tokenizer, i, profiles[i], rare, orders, positions)
                for i in np.flatnonzero(review_misses | scored_failures | scored_successes)}
    chosen = np.random.default_rng(42).permutation(ctx.pilot[scored_failures[ctx.pilot]])[:15]
    require(len(chosen) == 15, "Fewer than 15 pilot scored misses for the audit")
    details = []
    for i in chosen:
        details.append({**evidence[i], "rrf_gold_rank": int(rrf[i]) or None, "colbert_gold_rank": int(colbert[i]) or None,
                        "wave3b_gold_rank": int(bert[i]), "lightgbm_gold_rank": int(lgbm[i]) or None})
    flags = Counter(key for case in details for key, hit in case["flags"].items() if hit)
    return {"rrf_or_lgbm_hit_wave3b_miss": cohort_counts(ctx, review_misses, evidence),
            "rrf_hit_wave3b_miss": cohort_counts(ctx, match_at(rrf, 10) & ~match_at(bert, 10), evidence),
            "lightgbm_hit_wave3b_miss": cohort_counts(ctx, match_at(lgbm, 10) & ~match_at(bert, 10), evidence),
            "source5_wave3b_scored_after15": cohort_counts(ctx, scored_failures, evidence),
            "source5_wave3b_also_hit_at10": cohort_counts(ctx, scored_successes, evidence),
            "source5_gold_absent_from_wave3b_pool": splits(ctx, source5 & (bert == 0)),
            "sample_15_pilot_examples": details, "sample_flag_counts": dict(flags),
            "sample_method": "Seed-42 uniform sample of the scored pilot misses. Cases without a DeBERTa score are counted separately."}


def verify_training(ctx, path):
    saved = read_json(path)
    settings = saved["settings"]
    a2 = ctx.a["arms"]["A2"]
    history = saved["history"]
    chosen = a2["selected_updates"]
    require(saved["weights_sha256"] == a2["snapshot_sha256"]["8000"]
            and abs(saved["seconds"] - a2["training_seconds_recorded"]) < .02
            and settings["steps"] == 8000 and settings["epochs"] == 1
            and settings["train_groups"] == settings["groups_per_batch"] * settings["steps"] == 16000
            and [row["step"] for row in history] == [1, *range(50, 8001, 50)]
            and chosen == 4000, "Downloaded loss history does not match the frozen Wave 3A run")
    return {"artifact_sha256": file_hash(path), "settings": settings, "history": history,
            "current_checkpoint_updates": chosen, "current_checkpoint_groups": chosen * settings["groups_per_batch"],
            "current_checkpoint_epoch_fraction": chosen / settings["steps"], "snapshot_hash": a2["snapshot_sha256"]["4000"],
            "snapshot_wall_seconds_from_training_start": next(h["seconds"] for h in history if h["step"] == chosen),
            "full_schedule_wall_seconds": saved["seconds"], "full_run_weight_sha256": saved["weights_sha256"],
            "pilot_checkpoints": a2["pilot"]}


def provenance():
    models = (
        ("colbert-ir/colbertv2.0", "Use for A. The audited revision is c1e84128e85ef755c096a95bdb06b47793b13acf. The publisher documents MS MARCO Passage Ranking. The course continuation used only train groups."),
        ("facebook/contriever-msmarco", "Eligible A comparator under the current audit. The pinned revision is abe8c1493371369031bcb1e02acb754cf4e162fa. The publisher documents MS MARCO fine-tuning."),
        ("intfloat/e5-base-v2", "Public. The E5 paper documents weakly supervised CCPairs and named supervised datasets. The exact v2 release evidence does not establish exclusion of Amazon training pairs, so its throughput scenario is planning only."),
        ("intfloat/e5-large-v2", "Public. Keep behind the same checkpoint-specific training-data provenance gate as E5-base-v2."),
        ("BAAI/bge-base-en-v1.5", "Public. The release links general embedding training data. The exact English v1.5 checkpoint's exclusion of Amazon QA/retrieval training remains unverified."),
        ("cross-encoder/ms-marco-electra-base", "Public files and publisher-documented MS MARCO Passage Ranking. Candidate revision f876dccd180e7bb441073e835feb4dc782a2c7de has published safetensors SHA-256 d13cb549da5498feba1295402742e50f7e4452f043dffdc38066fdb8fb499a6b. Verify the actual bytes before a future run."),
        ("microsoft/deberta-v3-large", "Explicitly ungated. The released weights are a fill-mask backbone. Course-only relevance training would require a new scoring head."),
        ("xpmir/cross-encoder-DeBERTav3-BCE", "Existing audited B control at 75eefc17b67a56ea2991fce8114d8ad1ade53b5f with documented MS MARCO Passage BCE supervision."),
        ("cross-encoder/ms-marco-MiniLM-L6-v2", "Existing audited B speed control at 233902d25c440f23af6f7d6e94d2946bac0bee0a with documented MS MARCO Passage supervision."),
    )
    return {"scope": "Public files were inspected without account access. Provenance checks the documented retrieval/QA supervision. General web pretraining does not establish product-page exclusion. No new weights were downloaded or run.",
            "e5_primary_paper": "https://arxiv.org/html/2212.03533", "checkpoints": [
                {"model": name, "model_card": f"https://huggingface.co/{name}", "availability_and_provenance": status}
                for name, status in models]}


def runtime(ctx, probe_report, cpu_promotion, colbert):
    archives = Path("runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb")
    bench = read_json(archives / "depth-bench-z_1_1-50-confirmation-384-vs-512.json")
    a, b, p = ctx.a["stages"], ctx.b, probe_report
    scoring = p["stage3"]["scoring"]
    d384 = b["wave3b"]["scoring"]["projected_test_at50_seconds"] / 60
    training384 = b["stages"]["training.deberta_4000_updates"]["seconds"] / 60
    ratio = bench["runs"]["512"]["runtime"]["seconds"] / bench["runs"]["384"]["runtime"]["seconds"]
    small, large = a["A2.pilot_updates_4000"]["seconds"], a["A2.selected_confirmation"]["seconds"]
    rate = (large - small) / (1500 - 500)
    catalog = small - 500 * rate
    colbert_scenarios = {str(cap): {"test_query_score_projection_minutes": rate * TEST_QUERIES * cap / 32 / 60,
                                    "catalog_encode_fit_minutes": catalog / 60,
                                    "cold_colbert_total_projection_minutes": (catalog + rate * TEST_QUERIES * cap / 32) / 60}
                        for cap in (32, 64, 96)}
    l4_before = 5.15
    debit = p["l4_minutes"] / 60
    remaining = l4_before - debit
    cpu = cpu_promotion["cpu_timing"]["projected_test_at200_cpu_total_seconds"] / 60
    # CPU lexical end-to-end extrapolation scales the fixed index too, an intentionally conservative proxy.
    bm25 = cpu_promotion["determinism"]["bm25_w2_dev_cpu_replay"]["index_and_rank_cpu_seconds"] * TEST_QUERIES / 2000 / 60
    warm_dense = 10.522
    dense_catalog_proxy_minutes = (a["A1.full.dev_evaluation"]["seconds"] - warm_dense) / 60
    dense_test_query_proxy_minutes = warm_dense * TEST_QUERIES / 2000 / 60
    dense_proxy = dense_catalog_proxy_minutes + dense_test_query_proxy_minutes
    fixed_other = cpu + bm25 + 2 * dense_proxy
    mini_gpu = scoring["scoring_seconds"] * (TEST_QUERIES * 50 * 5) / scoring["pairs"] / 60
    mini_cold = scoring["projected_test_at150_seconds"] * 5 / 3 / 60
    same_geom = a["A1.full.train320"]["seconds"] / 60
    cite_ranking = colbert["pilot_checkpoints"]
    return {"experiment_budget": {"prior_usable_hours_approx": l4_before, "probe_debit_minutes": p["l4_minutes"],
                 "remaining_hours_approx": remaining, "protected_stage4_hours": 8, "mandatory_buffer_hours": .4,
                 "max_new_experiment_hours_approx": remaining - .4, "hybrid_proposed_hours": 4.5,
                 "hybrid_residual_hours_approx": remaining - 4.5, "rounded_budget_residual_at_4_89_hours": 4.89 - 4.5},
            "full_repro": {"cap_minutes": 150, "test_queries": TEST_QUERIES,
                "cpu_promotion_projected_minutes": cpu, "bm25_projected_laptop_index_and_rank_minutes": bm25,
                "one_dense_catalog_proxy_minutes": dense_catalog_proxy_minutes,
                "one_dense_query_test_proxy_minutes": dense_test_query_proxy_minutes,
                "two_dense_bm25_and_cpu_sum_proxy_minutes": fixed_other,
                "measured_wave3b_training_minutes": training384,
                "scope": "GPU_RUN.md specifies a training/build pipeline and a separate infer mode that loads published SHA-verified weights. Current run_gpu.sh does not wire either mode. Cold totals below exclude unmeasured downloads, loading and CSV export. They describe saved-weight inference."},
            "option_a": {"unchanged_depth_colbert_full_16k_training_minutes": colbert["full_schedule_wall_seconds"] / 60,
                "colbert_test_projections_by_review_cap": colbert_scenarios,
                "fit_formula": "Selected checkpoint on 500 and 1,500 queries, each with catalog re-encode. Fit constant + per-query seconds. Scale only query work by review cap. Longer-length kernel behavior has not been measured.",
                "longer_64_full_16k_train_minutes_sensitivity": [colbert["full_schedule_wall_seconds"] / 60 * v for v in (1.1, 2.0)],
                "unchanged_4k_vs_8k_pilot_standalone_at50_hits": [cite_ranking[str(k)]["standalone_vs_original16k"]["50"]["hits"] for k in (4000, 8000)],
                "alternative_dense_scenarios": {
                    "bert_base_e5_or_bge_or_contriever": {"train_minutes_at_1x_to_2x_v3": [same_geom, same_geom * 2],
                        "catalog_minutes_at_1x_to_2x_v3": [dense_catalog_proxy_minutes, dense_catalog_proxy_minutes * 2],
                        "test_query_minutes_at_1x_to_2x_v3": [dense_test_query_proxy_minutes, dense_test_query_proxy_minutes * 2]},
                    "e5_large_3_to_4x_compute_sensitivity": {"train_minutes": [same_geom * 3, same_geom * 4],
                        "catalog_minutes": [dense_catalog_proxy_minutes * 3, dense_catalog_proxy_minutes * 4],
                        "test_query_minutes": [dense_test_query_proxy_minutes * 3, dense_test_query_proxy_minutes * 4]},
                    "scope": "Architectural sensitivity scenarios using the measured Contriever-v3 cold dev stage, its training time and the earlier warm variants timing. They are not E5 or BGE benchmarks. E5/BGE are excluded from this sprint pending provenance."},
                "suggested_timebox_minutes": 60, "test_pipeline_proxy_minutes": fixed_other + colbert_scenarios["64"]["cold_colbert_total_projection_minutes"]},
            "option_b": {"deberta_384_test_at50_minutes": d384, "older_measured_512_vs_384_ratio": ratio,
                "older_512_test_at50_projection_minutes": bench["runs"]["512"]["estimated_test_scoring_hours"] * 60,
                "wave3b_sorted_512_scenario_test_at50_minutes": d384 * ratio,
                "wave3b_sorted_512_same_epoch_training_sensitivity_minutes": training384 * ratio,
                "wave3b_sorted_512_2k_group_training_sensitivity_minutes": training384 * ratio / 8,
                "large_deberta_dense_attention_work_ratio_scenario": 24 * 1024**2 / (12 * 768**2),
                "electra_same_width_sensitivity": {"assumed_deberta_time_ratio": [.7, 1.1],
                    "test_at50_minutes": [d384 * .7, d384 * 1.1], "full_16k_train_minutes": [training384 * .7, training384 * 1.1],
                    "status": "Scenario only; no ELECTRA timing was measured on L4."},
                "minilm_five_review_gpu_minutes_at_same_pair_rate": mini_gpu,
                "minilm_five_review_full_packing_and_scoring_minutes_at_same_pair_rate": mini_cold,
                "minilm_16k_one_epoch_probe_training_minutes": p["stages"]["stage2.train_minilm"]["seconds"] / 60,
                "minilm_five_review_training_if_pair_work_multiplied_by_5_minutes": p["stages"]["stage2.train_minilm"]["seconds"] / 60 * 5,
                "fast_test_pipeline_proxy_minutes": fixed_other + colbert_scenarios["32"]["cold_colbert_total_projection_minutes"] + mini_cold,
                "suggested_first_pilot_timebox_minutes": 25},
            "option_c": {"nominal_hours": 4.5, "passes_training_buffer": remaining - 4.5 >= .4,
                "long_colbert_plus_384_deberta_and_cpu_other_test_proxy_minutes": fixed_other + colbert_scenarios["64"]["cold_colbert_total_projection_minutes"] + d384,
                "long_colbert_plus_5review_minilm_and_cpu_other_test_proxy_minutes": fixed_other + colbert_scenarios["64"]["cold_colbert_total_projection_minutes"] + mini_cold}}


def recall_scenarios(probe_report):
    baseline = 1442 / 2000
    pooled = probe_report["stage3"]["evaluation"]["minilm_lightgbm_rrf"]["pooled_dev"]
    a_conv = pooled["10"]["hits"] / pooled["50"]["hits"]
    b_conv = baseline / .883
    return {"strict_target_hits": 1601, "remaining_hits_over_1442": 159,
            "current_reference_conversion_if_using_883_ceiling": b_conv,
            "current_minilm_cpu_conversion": a_conv,
            "needed_conversion_at_current_8915_ceiling": 1601 / pooled["50"]["hits"],
            "needed_conversion_at_91_and_93_percent_shortlist": [1601 / 1820, 1601 / 1860],
            "a_at_91_to_93_if_fast_pipeline_conversion_holds": [.91 * a_conv, .93 * a_conv],
            "b_at_883_if_conversion_reaches_85_to_88": [.883 * .85, .883 * .88],
            "c_joint_91_x_86_to_93_x_89_sensitivity": [.91 * .86, .93 * .89],
            "status": "Conversion scenarios are planning arithmetic. The audit does not establish a future recall gain."}


def pct(value):
    return f"{100 * value:.2f}%"


def flags_text(value, key):
    return f"{value['flag_counts'].get(key, 0)}/{value['n']}"


def markdown(report):
    rt, rec, fail = (report[key] for key in ("runtime", "recall_scenarios", "miss_audit"))
    budget, a, b, c = (rt[key] for key in ("experiment_budget", "option_a", "option_b", "option_c"))
    col = report["colbert_training"]
    gap = fail["rrf_or_lgbm_hit_wave3b_miss"]["pooled"]
    stored = fail["source5_wave3b_scored_after15"]["pooled"]
    control = fail["source5_wave3b_also_hit_at10"]["pooled"]
    sample = fail["sample_flag_counts"]
    output = ["# Wave 3C CPU pivot audit", "",
              "**Order for further work: A, B, C.** Longer-review retrieval is the first option to test. The current evidence supports a bounded pilot and does not establish an >80% solution. Strictly exceeding 80% requires 1,601 dev hits, 159 more than the 72.10% record.",
              "", "All results use cached development artifacts or CPU text analysis. No holdout record was decoded and no L4 time was used for this audit. Rates in this report are recall unless marked otherwise.",
              "", "## 1. Standalone retrieval and complementarity", "",
              "| Retriever | Dev split | @10 | @20 | @50 | @100 | @200 |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, values in report["retriever_metrics"].items():
        for split in ("pilot", "confirmation", "pooled"):
            row = [item_metric(values[str(k)][split]) for k in DEPTHS]
            output.append(f"| {name} | {split} | " + " | ".join(row) + " |")
    output.extend(["", "| Gold recovered by this retriever alone | Pilot @10 / @50 | Confirmation @10 / @50 | Pooled @10 / @50 |",
                   "|---|---:|---:|---:|"])
    overlap = report["complementarity"]
    for model in report["retriever_metrics"]:
        counts = [" / ".join(str(overlap[str(k)]["unique"][model][split]["hits"]) for k in (10, 50))
                  for split in ("pilot", "confirmation", "pooled")]
        output.append(f"| {model} | " + " | ".join(counts) + " |")
    paired = overlap["50"]["colbert_vs_v3"]
    evidence = report["colbert_vs_contriever_text_proxies"]["50"]
    output.extend(["", f"At @50, ColBERT recovered **{paired['colbert_only']['pooled']['hits']}** golds that v3 missed. v3 recovered **{paired['v3_only']['pooled']['hits']}** that ColBERT missed. ColBERT runs token-level MaxSim over five truncated reviews. The configured 32 query slots leave at most 29 content tokens per review with its BERT specials and query marker. Contriever encodes up to 96 input tokens per review and pools each review and then the group. The current ColBERT coverage is therefore evidence about late interaction with short prefixes. Full-review gains require a changed-length pilot.",
                   "", "| @50 discordant cohort | Median review length | ≥2 gold listing terms in one review prefix | Gold term in ≥2 review prefixes |",
                   "|---|---:|---:|---:|"])
    for key, row in evidence.items():
        output.append(f"| {key} ({row['queries']}) | {row['median_review_tokens']:.0f} | {item_metric(row['at_least_two_gold_listing_terms_in_one_review_prefix'])} | {item_metric(row['gold_term_occurs_in_two_or_more_review_prefixes'])} |")
    output.extend(["", "The text comparison uses the Wave 3B tokenizer's 32-token prefixes as a common proxy across the two retrievers. It is an observational comparison of different checkpoints and training paths.",
                   "", f"On the **{gap['n']}** queries where RRF or Wave 3A LightGBM hit @10 and Wave 3B DeBERTa missed, **{flags_text(gap, 'tail_rare_distinctive_term_or_attribute')}** had a rare gold-distinguishing term or exact attribute present only after token 32 across the five reviews. The broader lexical-or-attribute flag was **{flags_text(gap, 'tail_discriminative_term_or_attribute')}**. A rare term appears in at most 1% of catalog listings, and distinguishing evidence is absent from the top DeBERTa decoy's listing.",
                   "", "## 2. Why the cross-encoder misses", "",
                   f"There were **{stored['n']}** scored dev cases where RRF or ColBERT placed the gold in top five and DeBERTa ranked it after 15. Another **{fail['source5_gold_absent_from_wave3b_pool']['pooled']['hits']}** top-five golds were outside DeBERTa's scoring pool. The examples are a seeded sample of 15 scored pilot cases.",
                   "", "| Evidence proxy | 15 examples | All scored failures | Source @5 and DeBERTa @10 control |", "|---|---:|---:|---:|"])
    flags = (("Rare term or exact attribute entirely beyond the five review prefixes", "tail_rare_distinctive_term_or_attribute"),
             ("Rare term or exact attribute supported by only one review", "rare_or_attribute_in_exactly_one_review"),
             ("Either review signal", "review_late_or_single_review"),
             ("Gold-distinguishing rare term/spec beyond listing caps matches a visible query prefix", "listing_tail_rare_or_attribute_matching_visible_query"),
             ("BM25, ColBERT and Contriever-family agreement at @20", "bm25_colbert_and_contriever_family_agree_at20"),
             ("Variant conflict among the top-ten DeBERTa decoys", "variant_conflict_in_top10_decoy"),
             ("Either retrieval or sibling-variant context signal", "retrieval_or_variant_context_signal"))
    for label, key in flags:
        output.append(f"| {label} | {sample.get(key, 0)}/15 | {flags_text(stored, key)} | {flags_text(control, key)} |")
    output.extend(["", "Flags overlap. Single-review evidence can still be visible. The listing-tail check requires evidence in a visible query prefix and absent from the visible listing. Rare tail evidence and truncated listing specs are more common in failures than in the retrieval-success control. Three-family agreement is more common in that control. DeBERTa receives the pair text and no retriever agreement, catalog IDF, sibling rank, or popularity feature. The course catalog contains no observed product popularity measure, and cached scores cannot isolate the causal effect of any flag.",
                   "", "| Pilot ID and review excerpt | Gold rank RRF / ColBERT / Wave 3B | Top DeBERTa decoy → gold title | Case evidence |", "|---|---|---|---|"])
    for ex in fail["sample_15_pilot_examples"]:
        flag = ex["flags"]
        bullets = []
        if flag["tail_rare_distinctive_term_or_attribute"]:
            words = ex["rare_tail_terms"][:3] + [f"{k} {v}" for k, v in ex["tail_attrs"][:2]]
            bullets.append("Late query evidence includes " + ", ".join(words))
        if flag["rare_or_attribute_in_exactly_one_review"]:
            bullets.append("Distinguishing evidence in one review")
        if flag["listing_tail_rare_or_attribute_matching_visible_query"]:
            tail = [f"{k} {v}" for value in ex["listing_tail"].values() for k, v in value["attributes"]]
            tail.extend(w for value in ex["listing_tail"].values() for w in value["rare_terms"])
            bullets.append("Truncated listing evidence includes " + ", ".join(tail[:4]))
        if flag["variant_conflict_in_top10_decoy"]:
            bullets.append("Variant conflicts include " + ", ".join(ex["variant_decoys"][0][1]))
        if flag["bm25_colbert_and_contriever_family_agree_at20"]:
            bullets.append("Three retrieval families agree")
        columns = (f"{ex['query_id']} · {ex['review_excerpt']}",
                   f"{ex['rrf_gold_rank'] or 'outside 200'} / {ex['colbert_gold_rank'] or 'outside 200'} / {ex['wave3b_gold_rank']}",
                   f"{ex['top_deberta_decoy']} → {ex['gold_title']}", ". ".join(bullets) or "No strong flag in this audit")
        output.append("| " + " | ".join(md_escape(t) for t in columns) + " |")
    output.extend(["", "## 3. L4 budget, exact ColBERT curve and Stage 4", "",
                   f"The probe debited **{budget['probe_debit_minutes']:.6f} min**. From the approximate 5.15h balance, that leaves **~{budget['remaining_hours_approx']:.2f}h** usable. The 24-minute buffer leaves at most **~{budget['max_new_experiment_hours_approx']:.2f}h** for additional experiments. The separate 8.00h Stage 4 reserve remains protected.",
                   "", f"`colbert-4k` is the midpoint snapshot of the full **one-epoch, 8,000-update, 16,000-group** BF16 run at two groups per update. It saw **8,000 groups** and reached the snapshot at **{col['snapshot_wall_seconds_from_training_start']:.2f}s**. The full run used **{col['full_schedule_wall_seconds']:.2f}s**. LR peaked at **3e-6**, warmed up across **400 updates**, and decayed linearly. At pilot @50, standalone hits were **337 at 4K** and **326 at 8K**. Extra steps with the unchanged recipe have already been tested.",
                   "", "| Update | Exact logged window loss | Positive top-1 | Next LR | Elapsed s |", "|---|---:|---:|---:|---:|"])
    for row in col["history"]:
        if row["step"] in (1, 1000, 2000, 3000, 4000, 6000, 8000):
            output.append(f"| {row['step']} | {row['loss']:.9f} | {row['positive_top1']:.2%} | {row['next_lr']:.7g} | {row['seconds']:.2f} |")
    output.extend(["", f"All **{len(col['history'])}** exact logged loss windows and the verified training receipt are in the JSON.", "",
                   "| ColBERT review cap | Catalog encode proxy | Test query score proxy | Total test proxy |", "|---|---:|---:|---:|"])
    for cap, row in a["colbert_test_projections_by_review_cap"].items():
        output.append(f"| {cap} | {row['catalog_encode_fit_minutes']:.2f}m | {row['test_query_score_projection_minutes']:.2f}m | {row['cold_colbert_total_projection_minutes']:.2f}m |")
    dense = a["alternative_dense_scenarios"]
    base, large = dense["bert_base_e5_or_bge_or_contriever"], dense["e5_large_3_to_4x_compute_sensitivity"]
    pair = lambda x: f"{x[0]:.1f}–{x[1]:.1f}m"
    output.extend(["", f"The ColBERT timing fit uses the 500- and 1,500-query runs of the same 4K checkpoint. The 64/96-token scenarios scale the query term only. The 16K training sensitivity at 64 tokens is **{pair(a['longer_64_full_16k_train_minutes_sensitivity'])}**. Catalog shape stays at 180 tokens per product. The new query shapes need an L4 pilot.",
                   f"Contriever-v3 is the measured bi-encoder anchor. With a 1–2× workload multiplier, E5-base-v2 or BGE-base have a planning scenario of **{pair(base['train_minutes_at_1x_to_2x_v3'])} training**, **{pair(base['catalog_minutes_at_1x_to_2x_v3'])} catalog encoding** and **{pair(base['test_query_minutes_at_1x_to_2x_v3'])} query scoring**. E5-large at 3–4× gives **{pair(large['train_minutes'])} / {pair(large['catalog_minutes'])} / {pair(large['test_query_minutes'])}**. These are cost sensitivities from a different measured model. E5/BGE require provenance clearance before a run.",
                   "", "| Reranker scenario | L4 training planning | Test @50 scoring projection |", "|---|---|---:|"])
    output.append(f"| Current DeBERTa base 384 | {rt['full_repro']['measured_wave3b_training_minutes']:.2f}m measured, full epoch | {b['deberta_384_test_at50_minutes']:.2f}m |")
    output.append(f"| DeBERTa base 512 | {b['wave3b_sorted_512_2k_group_training_sensitivity_minutes']:.1f}m for 2K groups, {b['wave3b_sorted_512_same_epoch_training_sensitivity_minutes']:.1f}m for 16K if timing ratio transfers | {b['wave3b_sorted_512_scenario_test_at50_minutes']:.2f}m using the same 1.400× ratio |")
    output.append(f"| MS MARCO ELECTRA base | {pair(b['electra_same_width_sensitivity']['full_16k_train_minutes'])} at 0.7–1.1× current timing | {pair(b['electra_same_width_sensitivity']['test_at50_minutes'])} under the same assumption |")
    output.append(f"| DeBERTa-v3-large | New head and unmeasured training. About {b['large_deberta_dense_attention_work_ratio_scenario']:.2f}× encoder dense work by depth and hidden width at comparable token lengths | Beyond the cap under that compute scenario |")
    output.append(f"| MiniLM five independent reviews | Frozen pilot needs zero training. A 5× pair-work sensitivity gives {b['minilm_five_review_training_if_pair_work_multiplied_by_5_minutes']:.1f}m per 16K epoch | {b['minilm_five_review_gpu_minutes_at_same_pair_rate']:.2f}m GPU only, {b['minilm_five_review_full_packing_and_scoring_minutes_at_same_pair_rate']:.2f}m with packing at Probe pair rate |")
    output.extend(["", f"The archived same-checkpoint 512 vs. 384 benchmark measured **{b['older_measured_512_vs_384_ratio']:.3f}×** scoring time at depth 50. The older 512 path projected **{b['older_512_test_at50_projection_minutes']:.2f}m** before other stages. The MiniLM estimate scales the completed Probe across five review pairs and needs timing with the new packing and pooling.",
                   "", f"The unchanged CPU promotion alone projects to **{rt['full_repro']['cpu_promotion_projected_minutes']:.2f}m**. Including BM25 and two Contriever passes gives a **{rt['full_repro']['two_dense_bm25_and_cpu_sum_proxy_minutes']:.2f}m** planning proxy. The Stage 4 alternatives below add the selected ColBERT and reranker costs. {rt['full_repro']['scope']}",
                   "", "### Provenance of candidate weights", "", report["checkpoint_provenance"]["scope"], ""])
    for row in report["checkpoint_provenance"]["checkpoints"]:
        output.append(f"- **{row['model']}**. {row['availability_and_provenance']} [Model card]({row['model_card']}).")
    output.append(f"\n[CCPairs and supervised fine-tuning paper]({report['checkpoint_provenance']['e5_primary_paper']}) · [BGE English training-data disclosure](https://huggingface.co/BAAI/bge-base-en-v1.5/blob/6221169f04cebe20db3cbb3ca8d90fbd712770b6/README.md) · [Official ELECTRA weight fingerprint](https://huggingface.co/cross-encoder/ms-marco-electra-base/blob/f876dccd180e7bb441073e835feb4dc782a2c7de/model.safetensors).")
    output.extend(["", "## 4. Recommendation", "",
                   "| Rank | Option | Recall@10 sensitivity | New L4 experiment cost | Stage 4 test subtotal |",
                   "|---|---|---|---|---:|"])
    ra, rb, rc = (rec[k] for k in ("a_at_91_to_93_if_fast_pipeline_conversion_holds", "b_at_883_if_conversion_reaches_85_to_88", "c_joint_91_x_86_to_93_x_89_sensitivity"))
    output.append(f"| 1 | A · longer ColBERT plus CPU | {pct(ra[0])}–{pct(ra[1])} if @50 rises to 91–93% and current fast conversion holds | 60m proposed pilot and one ablation timebox | {a['test_pipeline_proxy_minutes']:.2f}m |")
    output.append(f"| 2 | B · frozen per-review MiniLM pilot | {pct(rb[0])}–{pct(rb[1])} if current @50 holds and conversion rises to 85–88% | Up to 25m first pilot, then decide on training separately | {b['fast_test_pipeline_proxy_minutes']:.2f}m |")
    output.append(f"| 3 | C · combined | {pct(rc[0])}–{pct(rc[1])} if both changes work. Neither gain has been measured | 4.50h leaves {budget['hybrid_residual_hours_approx']*60:.2f}m, below the 24m buffer | {c['long_colbert_plus_384_deberta_and_cpu_other_test_proxy_minutes']:.2f}m with base DeBERTa, {c['long_colbert_plus_5review_minilm_and_cpu_other_test_proxy_minutes']:.2f}m with faster unverified pooling |")
    output.extend(["", "Run a matched **32 vs. 64-token ColBERT pilot** with the 4K checkpoint and frozen fusion first. Use the exact cached 32-token ranks as the correctness reference, then test whether 64 improves complementary golds and pilot @50. The current pilot RRF has 453/500 golds at @50. A 92% pilot target is 460/500. Promote a changed recipe only after the pilot gain and a defensible cold timing projection. Confirmation remains evaluation only.",
                   "", f"A 91–93% shortlist still needs **{pct(rec['needed_conversion_at_91_and_93_percent_shortlist'][1])}–{pct(rec['needed_conversion_at_91_and_93_percent_shortlist'][0])}** conversion to exceed 80% Recall@10. The current MiniLM/CPU promotion converts **{pct(rec['current_minilm_cpu_conversion'])}**. A faster stage creates room to test ranking quality. Higher retrieval coverage alone does not close the observed gap."])
    return "\n".join(output) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "tokenizer", "colbert-training", "probe-report", "cpu-promotion", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    ctx = load_inputs(args.archive)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    probe = read_json(args.probe_report)
    cpu = read_json(args.cpu_promotion)
    require(probe["status"] == "complete" and probe["holdout_records_decoded"] == 0
            and cpu["gpu_hours"] == 0 and cpu["holdout_records_decoded"] == 0
            and cpu["input_archive_sha256"] == file_hash(args.archive), "Expected completed, aligned dev reports")
    require(probe["stage3"]["scoring"]["pairs"] == 300000 and probe["dev_shortlist_sha256"] == ranking_hash(ctx.ranking)
            and probe["stage3"]["evaluation"]["archived_rrf_control"]["pooled_dev"]["50"]["hits"] == 1766,
            "Probe does not match the known Wave 3C evaluation")
    positions = {name: gold_positions(cache.ranks, ctx.gold) for name, (_, cache) in ctx.native.items()}
    metrics, overlap = retriever_report(ctx, positions)
    colbert = verify_training(ctx, args.colbert_training)
    profiles = query_profiles(ctx, tokenizer)
    result = {"gpu_hours": 0, "holdout_records_decoded": 0,
              "archive_sha256": file_hash(args.archive), "probe_report_sha256": file_hash(args.probe_report),
              "retriever_metrics": metrics, "complementarity": overlap,
              "colbert_vs_contriever_text_proxies": colbert_evidence(ctx, positions, profiles),
              "miss_audit": miss_report(ctx, tokenizer, positions, profiles), "colbert_training": colbert,
              "checkpoint_provenance": provenance(), "runtime": runtime(ctx, probe, cpu, colbert),
              "recall_scenarios": recall_scenarios(probe), "recommendation_order": ["A", "B", "C"]}
    write_json(args.out / "data304-wave3c-pivot-audit.json", result)
    atomic_write(args.out / "data304-wave3c-pivot-audit.md", lambda f: f.write(markdown(result).encode("utf-8")))


if __name__ == "__main__":
    main()
