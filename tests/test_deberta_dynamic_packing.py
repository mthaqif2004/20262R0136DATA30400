import unittest

from retrieval.deberta_benchmark import dynamic_pair_ids


class IntegerTokenizer:
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens, truncation):
        assert not add_special_tokens and not truncation
        return list(map(int, text.split()))


def pack(reviews, title="", store="", features="", description=""):
    row = {"reviews": [{"text": text} for text in reviews]}
    item = {"title": title, "store": store, "features": features, "description": description}
    return dynamic_pair_ids(IntegerTokenizer(), row, item)


class DynamicPackingTests(unittest.TestCase):
    def test_standard_pair_and_no_interior_structural_tokens(self):
        ids, counts = pack(["10 2 11", "12"], title="20 1", store="21", features="22 0", description="23")
        self.assertEqual(ids, [1, 10, 11, 12, 2, 20, 21, 22, 23, 2])
        self.assertEqual(counts, {"title": 1, "store": 1, "features": 1, "description": 1})

    def test_short_reviews_and_title_free_tail_space(self):
        ids, counts = pack(["10 11"] * 5, title="20", store="21",
                           features="22 " * 400, description="23 " * 400)
        self.assertEqual(len(ids), 384)
        self.assertEqual(counts, {"title": 1, "store": 1, "features": 252, "description": 117})

    def test_each_full_review_and_listing_prefix_keep_their_caps(self):
        ids, counts = pack(["10 " * 80] * 5, title="20 " * 100, store="21 " * 30,
                           features="22 " * 400, description="23 " * 400)
        self.assertEqual(ids.index(2), 226)
        self.assertEqual(len(ids), 384)
        self.assertEqual(counts, {"title": 64, "store": 16, "features": 56, "description": 20})

    def test_unused_tail_space_spills_in_either_direction(self):
        for long_field, short_field in (("features", "description"), ("description", "features")):
            with self.subTest(long_field=long_field):
                ids, counts = pack(["10"] * 5, **{long_field: "22 " * 400, short_field: "23"})
                self.assertEqual(len(ids), 384)
                self.assertEqual(counts[short_field], 1)
                self.assertEqual(counts[long_field], 375)


if __name__ == "__main__":
    unittest.main()
