import tempfile
import unittest
from pathlib import Path

import numpy as np

from retrieval.category_ranking import (Blend, Evidence, comparison, make_evidence, rank_bonus,
                                        review_signal, select_pilot, top10_hits, union_scores)
from retrieval.fusion import fuse


class CategoryRankingTests(unittest.TestCase):
    def test_full_union_ties_and_two_reviews(self):
        a = np.arange(100)
        b = np.arange(50, 150)
        ids, base = union_scores(a, b)
        self.assertEqual(len(ids), 150)
        row = Evidence(ids, base, {})
        self.assertEqual(row.ranking(Blend(), 150).tolist(), fuse(a, b, 150, weights=(1, 2)))
        np.testing.assert_allclose(rank_bonus(np.array([0.1, 0.1, 0.7])), 1 / np.array([62.5, 62.5, 61]))
        docs = np.eye(2, dtype=np.float32)
        reviews = np.array([[1, 0], [0.8, 0.6], [0, 1], [0, 1], [0, 1]], dtype=np.float32)
        np.testing.assert_allclose(review_signal(docs, reviews), [0.9, 1])
        post = {"flat": (np.array([[0.9, 0.1]]), np.array([[0.2, 0.8], [0.9, 0.1]]))}
        evidence = make_evidence([0], [(np.arange(2), np.zeros(2))], post, docs, reviews[None], True)
        self.assertGreater(evidence[0].bonuses["flat"][1], evidence[0].bonuses["flat"][0])
        self.assertGreater(evidence[0].bonuses["reviews"][1], evidence[0].bonuses["reviews"][0])

    def test_pilot_selection_tie_and_reversal(self):
        ids = np.arange(11)
        # One rank just outside the top ten. A bonus can promote it at the tenth item's expense.
        base = np.array([2.0] * 9 + [1.0, 0.99995])
        helpful = rank_bonus((ids == 10).astype(float))
        tied = np.full(11, 1 / 66)
        row = Evidence(ids, base, {"flat": helpful, "graph": helpful, "reviews": tied})
        winner, result, _ = select_pilot([row], [10])
        self.assertEqual(winner, Blend("flat", 0.5))
        self.assertEqual(result["gained"], 1)
        confirm = comparison(top10_hits([row], [9], winner), top10_hits([row], [9], Blend()))
        self.assertEqual(confirm["lost"], 1)
        self.assertEqual(select_pilot([row], [0])[0], Blend())

    def test_taxonomy_edges_and_self_only_control(self):
        try:
            from retrieval.category import CategoryHeads, Taxonomy
            import torch
        except ImportError:
            self.skipTest("PyTorch and Transformers required for the category-head test")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "taxonomy.txt"
            path.write_text("A > Same\nB > Same\nA > Other\n", encoding="utf8")
            tax = Taxonomy.read(path)
        self.assertEqual(len(tax.nodes), 5)
        np.testing.assert_allclose(tax.adjacency, tax.adjacency.T)
        i = tax.nodes.index("A > Same")
        self.assertEqual(tax.adjacency[i, tax.nodes.index("B")], 0)
        names = torch.eye(5)
        torch.manual_seed(42)
        flat = CategoryHeads(names, tax, False)
        torch.manual_seed(42)
        graph = CategoryHeads(names, tax, True)
        for a, b in zip(flat.parameters(), graph.parameters(), strict=True):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(flat.neighbors, flat.names)
        self.assertFalse(torch.equal(flat.neighbors, graph.neighbors))
