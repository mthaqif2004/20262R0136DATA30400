"""Inverted-index BM25 for review-to-catalog retrieval and hard negatives."""

import html
import re
from array import array
from collections import Counter
from time import perf_counter

import numpy as np

from .data import TOP_K, atomic_write, save_run, top_indices


TOKEN = re.compile(r"[^\W_]+(?:[.,][0-9]+)?", re.UNICODE)
TAG = re.compile(r"<[A-Za-z/][^>]*>")
K1, B, K3 = 1.2, 0.75, 1.2


def tokens(text):
    return TOKEN.findall(TAG.sub(" ", html.unescape(text)).casefold())


class BM25:
    def __init__(self, catalog, title_weight=2):
        self.size = len(catalog)
        lengths = []
        postings = {}
        for i, item in enumerate(catalog):
            title = tokens(item["title"])
            counts = Counter(title * title_weight)
            counts.update(tokens(" ".join(item[k] for k in ("store", "features", "description"))))
            lengths.append(sum(counts.values()))
            for term, freq in counts.items():
                if term not in postings:
                    postings[term] = (array("i"), array("f"))
                docs, freqs = postings[term]
                docs.append(i)
                freqs.append(freq)
        lengths = np.asarray(lengths, dtype=np.float32)
        normalizer = K1 * (1 - B + B * lengths / max(lengths.mean(), 1))
        self.index = {}
        for term, (docs, freqs) in postings.items():
            indices = np.frombuffer(docs, dtype=np.int32)
            tf = np.frombuffer(freqs, dtype=np.float32)
            idf = np.log1p((self.size - len(tf) + 0.5) / (len(tf) + 0.5))
            weights = (idf * (K1 + 1) * tf / (tf + normalizer[indices])).astype(np.float32)
            self.index[term] = (indices, weights)

    def scores(self, reviews):
        query = Counter(term for review in reviews for term in tokens(review["text"]))
        scores = np.zeros(self.size, dtype=np.float32)
        for term, freq in query.items():
            posting = self.index.get(term)
            if posting is not None:
                docs, weights = posting
                scores[docs] += weights * ((K3 + 1) * freq / (K3 + freq))
        return scores

    def search(self, reviews, k, exclude=None):
        scores = self.scores(reviews)
        if exclude is not None:
            scores[exclude] = -np.inf
            k = min(k, self.size - 1)
        return top_indices(scores, k)


def run(project, args):
    start = perf_counter()
    index = BM25(project.catalog, args.title_weight)
    rows = project.rows(args.split)
    mining = args.command == "mine"
    print(f"BM25 indexed {index.size:,} products. Scoring {len(rows):,} queries.", flush=True)
    ranking = []
    for i, row in enumerate(rows, 1):
        exclude = project.items[row["item_id"]] if mining else None
        ranking.append(index.search(row["reviews"], 8 if mining else TOP_K, exclude))
        if i % 2000 == 0:
            print(f"Scored {i:,}/{len(rows):,}", flush=True)
    ranking = np.asarray(ranking, dtype=np.int32)
    config = {"k1": K1, "b": B, "k3": K3, "title_weight": args.title_weight,
              "token_pattern": TOKEN.pattern}
    if mining:
        path = project.out / f"negatives-{args.split}-w{args.title_weight}.npz"
        atomic_write(path, lambda f: np.savez_compressed(
            f, ids=[r["query_id"] for r in rows], negatives=ranking,
            catalog=project.hashes["catalog"], gold=project.hashes["gold"], split_id=project.split_id))
        print(f"Saved {path} ({perf_counter()-start:.1f}s)", flush=True)
    else:
        save_run(project, f"bm25-w{args.title_weight}", args.split, rows, ranking,
                 config, perf_counter() - start)
