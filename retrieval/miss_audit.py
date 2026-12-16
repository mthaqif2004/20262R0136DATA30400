"""Audit exact dev misses using cached arrays and local catalog text."""

from collections import Counter
from functools import lru_cache

import numpy as np

from candidate_audit import check_ranking, ranking_hash
from retrieval_upgrade import DEPTH

from .lexical import tokens
from .product_clues import clues, overlap, title_words


PROXY_STOP = {"unknown", "generic", "brand", "store", "official", "amazon", "unbranded", "shop", "visit"}
SIGNAL_DEFINITIONS = {
    "variant_lookalike": "A wrong top-ten title shares at least two content words and half of the smaller title "
                         "word set with the gold title, with a conflicting extracted model or measurement.",
    "exact_model_clue": "A letter-and-number identifier is shared by the reviews and the gold title or features.",
    "store_name_clue": "A distinctive normalized store phrase appears in the reviews. Store is a brand proxy.",
    "description_field_gap": "Up to one review/title-or-store content word matches, while at least two "
                             "review content words match the gold features or description.",
    "low_lexical_overlap": "Fewer than two content-word matches between the reviews and all gold listing fields.",
}


def cached_sources(project, rows, expected, *, split, allow_missing=False):
    ids = [row["query_id"] for row in rows]
    found = {}
    outstanding = set(expected.values())
    paths = sorted((project.out / "retrieval-upgrade-v1").rglob("*.npz"))
    if split == "dev":
        paths = sorted((project.out / "candidate-audit-v1").glob("top-200-*.npz")) + paths
    for path in paths:
        if not outstanding:
            break
        with np.load(path, allow_pickle=False) as saved:
            if not {"sha256", "ids", "ranking"} <= set(saved.files):
                continue
            sha = str(saved["sha256"])
            if sha not in outstanding or saved["ids"].tolist() != ids:
                continue
            ranking = saved["ranking"]
            check_ranking(ranking, len(ids), DEPTH, len(project.catalog))
            if ranking_hash(ranking) != sha:
                raise ValueError(f"Cached retrieval ranking checksum failed at {path}")
            found[sha] = ranking
            outstanding.remove(sha)
    missing = [name for name, sha in expected.items() if sha not in found]
    if missing and not allow_missing:
        raise ValueError(f"Missing fingerprint-matched {split} retrieval arrays: {', '.join(missing)}. "
                         "Copy the candidate-audit-v1 and retrieval-upgrade-v1 NPZ caches.")
    return {name: found[sha] for name, sha in expected.items() if sha in found}


def gold_positions(ranking, gold):
    matches = ranking == gold[:, None]
    return np.where(matches.any(axis=1), matches.argmax(axis=1) + 1, 0)


def audit_details(project, rows, gold, deep, sources, final, lightgbm, neural, pilot):
    raw_pos = gold_positions(deep, gold)
    final_pos = gold_positions(final, gold)
    lgb_pos = gold_positions(lightgbm, gold)
    neural_pos = gold_positions(neural, gold)
    source_pos = {name: gold_positions(ranking, gold) for name, ranking in sources.items()}
    retrieval = (raw_pos == 0) | (raw_pos > 50)
    rerank = ~retrieval & (final_pos > 10)
    if not np.array_equal(final_pos == 0, retrieval):
        raise ValueError("Audit final orders do not use the exact depth-50 retrieval pool")
    pilot_set = set(pilot)

    @lru_cache(maxsize=None)
    def listing(index):
        item = project.catalog[index]
        title = title_words(item["title"])
        store = tokens(item["store"])
        visible = title | title_words(item["store"])
        body = title_words(" ".join((item["features"], item["description"])))
        identifiers = clues(f'{item["title"]} {item["features"]}')
        return title, store, visible, body, identifiers

    details = []
    for i in np.flatnonzero(retrieval | rerank):
        target = int(gold[i])
        title, store, visible, body, identifiers = listing(target)
        text = " ".join(review["text"] for review in rows[i]["reviews"])
        review_words, review_clues = title_words(text), clues(text)
        phrase = " ".join(store)
        store_match = bool(set(store) - PROXY_STOP) and len(phrase) >= 3 and (
            f" {phrase} " in f" {' '.join(tokens(text))} "
        )
        variants = []
        for candidate in final[i, :10]:
            other, _, _, _, candidate_clues = listing(int(candidate))
            shared = len(title & other)
            if shared >= 2 and 2 * shared >= min(len(title), len(other)) and overlap(identifiers, candidate_clues)[1]:
                variants.append(project.catalog[candidate]["item_id"])
        visible_overlap, body_overlap = len(review_words & visible), len(review_words & body)
        flags = {
            "variant_lookalike": bool(variants),
            "exact_model_clue": bool(review_clues.get("model", set()) & identifiers.get("model", set())),
            "store_name_clue": store_match,
            "description_field_gap": visible_overlap <= 1 and body_overlap >= 2,
            "low_lexical_overlap": len(review_words & (visible | body)) < 2,
        }
        source_ranks = {name: int(pos[i]) or None for name, pos in source_pos.items()}
        hits = (1 <= lgb_pos[i] <= 10, 1 <= neural_pos[i] <= 10)
        agreement = {(True, True): "both_top10", (True, False): "lightgbm_only_top10",
                     (False, True): "deberta_only_top10", (False, False): "neither_top10"}[hits]
        details.append({
            "query_id": rows[i]["query_id"], "gold_item_id": project.catalog[target]["item_id"],
            "category": rows[i]["category_path"], "split": "pilot" if i in pilot_set else "confirmation",
            "stage": "retrieval" if retrieval[i] else "reranking",
            "fused_retrieval_gold_rank": int(raw_pos[i]) or None, "final_gold_rank": int(final_pos[i]) or None,
            "lightgbm_gold_rank": int(lgb_pos[i]) or None, "deberta_gold_rank": int(neural_pos[i]) or None,
            "top10_agreement": agreement if rerank[i] else None, "source_gold_ranks": source_ranks,
            "primary_signal": next((name for name, matched in flags.items() if matched), "other_or_unclear"),
            "signals": [name for name, matched in flags.items() if matched],
            "variant_top10_item_ids": variants, "top1_item_id": project.catalog[final[i, 0]]["item_id"],
            "visible_term_matches": visible_overlap, "body_term_matches": body_overlap,
        })

    groups = {}
    for stage in ("retrieval", "reranking"):
        miss = [row for row in details if row["stage"] == stage]
        groups[stage] = {
            "queries": len(miss), "primary_signals": dict(Counter(row["primary_signal"] for row in miss)),
            "overlapping_signals": {name: sum(name in row["signals"] for row in miss) for name in SIGNAL_DEFINITIONS},
        }
    by_agreement = groups["reranking"]["standalone_top10"] = dict(Counter(
        row["top10_agreement"] for row in details if row["stage"] == "reranking"))
    groups["reranking"]["variant_by_standalone_top10"] = {
        name: sum(row["top10_agreement"] == name and "variant_lookalike" in row["signals"] for row in details)
        for name in by_agreement
    }
    groups["retrieval"]["ranks_51_to_100"] = int(((raw_pos > 50) & (raw_pos <= 100)).sum())
    groups["retrieval"]["ranks_101_to_200"] = int((raw_pos > 100).sum())
    groups["retrieval"]["absent_from_fused_top200"] = int((raw_pos == 0).sum())
    groups["retrieval"]["absent_from_fused_top100"] = int(((raw_pos == 0) | (raw_pos > 100)).sum())
    groups["retrieval"]["source_recoveries_among_misses"] = {
        str(depth): {name: int((retrieval & (pos > 0) & (pos <= depth)).sum()) for name, pos in source_pos.items()}
        for depth in (35, 50, 100, DEPTH)
    }
    groups["retrieval"]["any_source_recovers_among_misses"] = {
        str(depth): int((retrieval & np.logical_or.reduce([(pos > 0) & (pos <= depth)
                                                         for pos in source_pos.values()])).sum())
        for depth in (35, 50, 100, DEPTH)
    }
    groups["retrieval"]["source_top50_recovers_among_outside_fused_top100"] = {
        name: int((((raw_pos == 0) | (raw_pos > 100)) & (pos > 0) & (pos <= 50)).sum())
        for name, pos in source_pos.items()
    }
    return groups, details
