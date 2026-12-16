"""Pilot regressions using only invented text and local random model weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rerank_pilot import evaluate, fit_epoch, prepare_tokens, score_query, shortlist
from retrieval.data import atomic_write
from retrieval.fusion import fuse


class RerankTests(unittest.TestCase):
    def test_group_training_resumes_with_identical_weights(self):
        try:
            import torch
            from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        except ImportError:
            self.skipTest("The training smoke test requires PyTorch and Transformers")
        torch.set_num_threads(1)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list("abcdef")
        tok = BertTokenizer(vocab={v: i for i, v in enumerate(vocab)})
        cfg = BertConfig(vocab_size=len(vocab), hidden_size=12, intermediate_size=20,
                         num_hidden_layers=1, num_attention_heads=2, num_labels=1)
        device = torch.device("cpu")
        docs = {i: [5 + i] for i in range(6)}
        queries = [docs[i] for i in range(6)]
        pools = np.array([[(i + k) % 6 for k in range(5)] for i in range(6)])

        def initial_model():
            torch.manual_seed(42)
            return BertForSequenceClassification(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            complete = initial_model()
            before = complete.classifier.weight.detach().clone()
            expected = fit_epoch(complete, tok, device, queries, docs, pools, 2, Path(tmp)/"full", "fixture", 1)
            self.assertEqual(expected["steps"], 3)
            self.assertFalse(torch.equal(before, complete.classifier.weight))
            interrupted = initial_model()
            location = Path(tmp)/"restart"

            def interrupt_after_save(path, writer):
                atomic_write(path, writer)
                raise InterruptedError("Simulated stop after an optimizer update")

            with patch("rerank_pilot.atomic_write", side_effect=interrupt_after_save):
                with self.assertRaises(InterruptedError):
                    fit_epoch(interrupted, tok, device, queries, docs, pools, 2, location, "fixture", 1)
            resumed = initial_model()
            actual = fit_epoch(resumed, tok, device, queries, docs, pools, 2, location, "fixture", 1)
            self.assertEqual(expected, actual)
            for key, value in complete.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)

    def test_shortlist_and_paired_counts(self):
        rng = np.random.default_rng(42)
        a, b = [rng.choice(180, 100, replace=False) for _ in range(2)]
        expected = set(fuse(a, b, k=50)) | set(fuse(a, b, k=50, weights=(1, 2)))
        pool = shortlist(a, b)
        self.assertEqual(set(pool), expected)
        self.assertEqual(pool[:10].tolist(), fuse(a, b, k=10, weights=(1, 2)))
        pools = [np.arange(11)] * 3
        values = np.array([list(range(10, 0, -1)) + [11.0]] * 3)
        summary, top = evaluate([{}, {}, {}], pools, [10, 9, 99], values)
        self.assertEqual(summary["baseline"]["hits"], 1)
        for method in ("cross_encoder_only", "hybrid_plus_cross_encoder"):
            self.assertEqual((summary[method]["gained"], summary[method]["lost"]), (1, 1))
        self.assertEqual(len(set(top[0])), 10)

    def test_five_review_segments_and_local_pair_scoring(self):
        try:
            import torch
            from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertConfig,
                                      BertForSequenceClassification, BertTokenizer)
        except ImportError:
            self.skipTest("The neural smoke test requires the project's GPU packages")
        torch.set_num_threads(1)
        torch.manual_seed(42)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "tile", "box", "red", "green"]
        catalog = [dict(title=t, store="", features="tile tile", description="") for t in
                   ("tile " * 100, "box", "red green")]
        rows = [{"reviews": [{"text": "red " * 120} for _ in range(5)]}]
        pool = np.array([2, 0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            BertTokenizer(vocab={v: i for i, v in enumerate(vocab)}).save_pretrained(tmp)
            cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=24,
                             num_hidden_layers=1, num_attention_heads=2, num_labels=1)
            BertForSequenceClassification(cfg).save_pretrained(tmp)
            tok = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(tmp, use_safetensors=True,
                                                                       local_files_only=True).eval()
            queries, docs = prepare_tokens(tok, rows, catalog, [pool])
            self.assertEqual(len(queries[0]), 5 * 48 + 4)
            self.assertEqual(queries[0].count(tok.sep_token_id), 4)
            self.assertEqual(len(docs[0]), 64 + 1 + 2)
            with torch.inference_mode():
                batched = score_query(model, tok, torch.device("cpu"), queries[0], docs, pool, 2)
                singles = [score_query(model, tok, torch.device("cpu"), queries[0], docs, [i], 1)[0]
                           for i in pool]
            np.testing.assert_allclose(batched, singles, atol=1e-6)
