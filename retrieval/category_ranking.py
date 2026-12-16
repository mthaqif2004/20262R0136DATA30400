"""Rerank the fixed lexical/dense union and choose bonus weights using pilot hits only."""

from dataclasses import asdict, dataclass

import numpy as np


WEIGHTS = (0.5, 1.0)  # A missing signal has weight zero.
K = 60


@dataclass(frozen=True)
class Blend:
    category: str = "none"
    category_weight: float = 0.0
    review_weight: float = 0.0

    def simplicity(self):
        signals = int(bool(self.category_weight)) + int(bool(self.review_weight))
        return (signals, ("none", "flat", "graph").index(self.category),
                self.category_weight + self.review_weight, self.category_weight)


def union_scores(lexical, dense):
    ids = np.union1d(lexical, dense)
    base = np.zeros(len(ids), dtype=np.float64)
    for ranked, weight in ((lexical, 1), (dense, 2)):
        base[np.searchsorted(ids, ranked)] += weight / (K + np.arange(1, len(ranked) + 1))
    return ids, base


def rank_bonus(values):
    """Reciprocal rank, assigning the average rank to tied signal scores."""
    if not np.isfinite(values).all():
        raise ValueError("Non-finite candidate score")
    _, inverse, counts = np.unique(-values, return_inverse=True, return_counts=True)
    midrank = np.cumsum(counts) - (counts - 1) / 2
    return 1 / (K + midrank[inverse])


def review_signal(products, reviews):
    cosine = np.einsum("pd,rd->pr", products, reviews)
    return np.partition(cosine, -2, axis=1)[:, -2:].mean(1)


@dataclass
class Evidence:
    ids: np.ndarray
    base: np.ndarray
    bonuses: dict

    def ranking(self, blend, depth):
        scores = self.base
        if blend.category_weight:
            scores = scores + blend.category_weight * self.bonuses[blend.category]
        if blend.review_weight:
            scores = scores + blend.review_weight * self.bonuses["reviews"]
        return self.ids[np.lexsort((self.ids, -scores))[:depth]]


def make_evidence(indices, pools, posteriors, products, reviews, use_reviews):
    evidence = []
    for i in indices:
        ids, base = pools[i]
        bonuses = {}
        for name, (query_prob, item_prob) in posteriors.items():
            agree = np.einsum("pc,c->p", item_prob[ids], query_prob[i])
            bonuses[name] = rank_bonus(agree)
        if use_reviews:
            bonuses["reviews"] = rank_bonus(review_signal(products[ids], reviews[i]))
        evidence.append(Evidence(ids, base, bonuses))
    return evidence


def top10_hits(evidence, targets, blend):
    return np.array([target in row.ranking(blend, 10)
                     for row, target in zip(evidence, targets, strict=True)])


def comparison(hits, baseline):
    return {"queries": len(hits), "hits": int(hits.sum()), "recall@10": float(hits.mean()),
            "baseline_hits": int(baseline.sum()), "baseline_recall@10": float(baseline.mean()),
            "gained": int((hits & ~baseline).sum()), "lost": int((baseline & ~hits).sum())}


def select_pilot(evidence, targets):
    baseline = top10_hits(evidence, targets, Blend())
    results = {Blend(): comparison(baseline, baseline)}

    def evaluate(blend):
        results[blend] = comparison(top10_hits(evidence, targets, blend), baseline)

    def preference(blend):
        return (-results[blend]["hits"], blend.simplicity())

    categories = [Blend(name, w) for name in ("flat", "graph") for w in WEIGHTS]
    for blend in categories:
        evaluate(blend)
    family = min(categories, key=preference).category
    for review_weight in WEIGHTS:
        evaluate(Blend(review_weight=review_weight))
        for cat_weight in WEIGHTS:
            evaluate(Blend(family, cat_weight, review_weight))
    winner = min(results, key=preference)
    table = [{"blend": asdict(b), **result} for b, result in results.items()]
    return winner, results[winner], table
