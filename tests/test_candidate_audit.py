import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from candidate_audit import audit_rows, ensemble, hit_vector
from retrieval.data import read_json, write_json
from retrieval.deberta_benchmark import MAX_LENGTH, REVISION, pair_ids, pin_model
from retrieval.fusion import fuse


class CandidateAuditTests(unittest.TestCase):
    def test_model_pin_uses_audited_revision_and_rejects_different_manifest(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = folder / "deberta-model.json"
            record = pin_model(folder)
            self.assertEqual(record["revision"], REVISION)
            self.assertEqual(read_json(manifest), record)
            self.assertEqual(pin_model(folder), record)
            write_json(manifest, {**record, "revision": "0" * 40})
            with self.assertRaisesRegex(ValueError, "differs from audited"):
                pin_model(folder)

    def test_union_depth_is_per_source_and_shortlist_depth_is_total(self):
        lexical = np.array([[0, 1, 2], [4, 3, 5]])
        parent = np.array([[2, 1, 0], [4, 3, 5]])
        mixed = np.array([[0, 1, 2], [3, 4, 5]])
        deep = {"lexical": lexical, "parent": parent, "mixed": mixed}
        gold = np.array([2, 3])
        wider = ensemble(deep.values(), 3)
        expected = [fuse(m, fuse(a, b, k=3), k=3, weights=(4, 1))
                    for a, b, m in zip(lexical, parent, mixed, strict=True)]
        np.testing.assert_array_equal(wider, expected)
        baseline = hit_vector(mixed, gold, 1)
        report = audit_rows(deep, wider, gold, baseline, (1, 3))
        self.assertEqual(report["1"]["union_recall_per_source_depth"], 1.0)
        self.assertEqual(report["1"]["extended_ensemble_recall"], 0.5)
        self.assertEqual(report["1"]["mean_unique_union_candidates"], 2.0)
        self.assertEqual(report["3"]["baseline_misses_recovered"], 1)

    def test_both_layouts_keep_five_reviews_and_smart_recovers_tail_clues(self):
        class WordTokenizer:
            cls_token_id, sep_token_id = 1, 2

            def encode(self, text, *, add_special_tokens, truncation, max_length):
                return [7 if word == "XL-900" else 3 for word in text.split()[:max_length]]

        text = "regular " * 70 + "the actual model is XL-900 and measures 22 cm"
        row = {"reviews": [{"text": text}] * 5}
        item = {"title": "XL-900 tray", "store": "", "features": "22 cm",
                "description": "tray " * 600}
        prefix = pair_ids(WordTokenizer(), row, item, "prefix")
        smart = pair_ids(WordTokenizer(), row, item, "smart")
        self.assertLessEqual(max(map(len, (smart, prefix))), MAX_LENGTH)
        self.assertEqual(prefix.count(2), 9)
        self.assertEqual(smart.count(2), 9)
        self.assertEqual(prefix.count(7), 1)
        self.assertEqual(smart.count(7), 6)
