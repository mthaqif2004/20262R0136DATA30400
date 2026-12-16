"""Regression checks on invented products only. No model or dataset downloads."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from retrieval.data import Project, metrics, read_json, stratified_split, top_indices
from retrieval.fusion import fuse
from retrieval.lexical import BM25, run as lexical_run


def fixture(root, category_prefix=""):
    catalog = []
    gold = []
    for i in range(40):
        word = ("red", "blue", "green", "white")[i % 4]
        catalog.append({"item_id": f"p{i}", "title": f"{word} tile {i}", "features": "tile",
                        "store": "", "description": ""})
        gold.append({"query_id": f"q{i}", "item_id": f"p{i}", "category_path": category_prefix + word,
                     "reviews": [{"text": f"{word} tile {i}"} for _ in range(5)]})
    for name, rows in [("catalog", catalog), ("train_gold", gold)]:
        (root / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    return Project(root, root / "runs")


class RetrievalTests(unittest.TestCase):
    def test_cutoffs_and_ties(self):
        ranking = np.tile(np.arange(100), (4, 1))
        self.assertEqual(metrics(ranking, [0, 9, 10, 100]),
                         {"recall@10": 0.5, "recall@50": 0.75, "recall@100": 0.75})
        self.assertEqual(top_indices(np.array([1, 2, 2, 2, 3]), 3).tolist(), [4, 1, 2])
        self.assertEqual(fuse([2, 1, 0], [1, 2, 3], 2), [1, 2])
        self.assertEqual(fuse([2, 1, 0], [1, 2, 3], 2, weights=(2, 1)), [2, 1])

    def test_split_and_negative_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = fixture(Path(tmp))
            self.assertEqual({k: len(v) for k, v in p.split.items()}, {"dev": 4, "holdout": 4, "train": 32})
            self.assertEqual(len(set(sum(p.split.values(), []))), 40)
            self.assertEqual(stratified_split(p.gold[::-1]), p.split)
            index = BM25(p.catalog)
            first = p.gold[0]
            self.assertEqual(index.search(first["reviews"], 1).tolist(), [0])
            self.assertNotIn(0, index.search(first["reviews"], 8, exclude=0))

    def test_local_neural_workflow(self):
        try:
            import torch
            from transformers import BertConfig, BertModel, BertTokenizer
        except ImportError:
            self.skipTest("PyTorch and Transformers required for the neural smoke test")
        from retrieval import neural, fusion
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = fixture(root, category_prefix="Tiles > ")
            seed_dir = root / "tiny-bert"
            seed_dir.mkdir()
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "tile",
                     "red", "blue", "green", "white"] + [str(i) for i in range(40)]
            tokenizer = BertTokenizer(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
            tokenizer.save_pretrained(seed_dir)
            neural.seed_all(42)
            tiny = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=24,
                                        num_hidden_layers=1, num_attention_heads=2),
                             add_pooling_layer=False)
            tiny.config.save_pretrained(seed_dir)
            torch.save(tiny.state_dict(), seed_dir / "pytorch_model.bin")
            encoder = neural.Encoder(torch.device("cpu"), str(seed_dir), None)
            args = SimpleNamespace(command="bm25", split="dev", title_weight=2, batch_size=8,
                                   model="frozen", trained_on="train", epochs=1, weights=(1, 1))
            lexical_run(p, args)
            neural.evaluate(p, args, encoder)
            frozen = read_json(p.out / "dense-frozen/dev/metrics.json")["ranking_sha256"]
            neural.evaluate(p, args, encoder)
            self.assertEqual(frozen, read_json(p.out / "dense-frozen/dev/metrics.json")["ranking_sha256"])
            training = copy.copy(args)
            training.command, training.split = "mine", "train"
            lexical_run(p, training)
            neural.train(p, training, encoder)
            neural.train(p, training, encoder)  # completed-run reuse
            args.model = "tuned"
            neural.evaluate(p, args, encoder)
            fusion.run(p, args)
            self.assertTrue((p.out / "rrf-bm25-w2-dense-tuned-train/dev/metrics.json").is_file())
            self.assertEqual(len(list((p.out / "embeddings").glob("*.npy"))), 2)

            from hard_negatives import STUDY, mixed_pool, study
            lexical = np.arange(8, dtype=np.int32)[None, :]
            ranked = np.array([[8, 2, 9, 7, 10, 6, 11, 12]])
            self.assertEqual(mixed_pool(lexical, ranked, [8]).tolist(), [[0, 1, 2, 3, 9, 10, 11, 12]])
            parent = read_json(p.out / "trained-train/model.json")
            result = study(p, encoder)
            self.assertEqual(study(p, encoder), result)
            a, b = [read_json(p.out / STUDY / arm / "checkpoint/model.json")
                    for arm in ("bm25", "mixed")]
            for key in ("parent_weights_sha256", "seed", "learning_rate", "batch_size", "epochs"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["parent_weights_sha256"], parent["weights_sha256"])
            self.assertNotEqual(a["weights_sha256"], b["weights_sha256"])
            self.assertEqual(read_json(p.out / "trained-train/model.json"), parent)
            comparison = result["mixed_vs_bm25_control"]
            self.assertEqual(comparison["gained"] - comparison["lost"],
                             comparison["hits"] - result["bm25"]["hybrid_vs_parent"]["hits"])
            self.assertFalse(list((p.out / STUDY).rglob("holdout")))

            import category_relations as relations
            from unittest.mock import patch
            from retrieval.data import file_hash
            (root / "category_taxonomy.txt").write_text(
                "\n".join(sorted({r["category_path"] for r in p.rows("train")})), encoding="utf8")
            original_rows = p.rows
            def train_or_dev(subset):
                self.assertIn(subset, ("train", "dev"))
                return original_rows(subset)

            checked = relations.check_inputs(p, pilot_size=2)
            with patch.object(p, "rows", side_effect=train_or_dev):
                study_result = relations.study(p, encoder, checked)
                self.assertEqual(relations.study(p, encoder, checked), study_result)
            self.assertEqual(file_hash(p.out / "trained-train/weights.pt"), parent["weights_sha256"])
            study_dir = p.out / relations.STUDY / study_result["run_id"]
            self.assertTrue((study_dir / "flat.pt").is_file() and (study_dir / "graph.pt").is_file())
            self.assertFalse(any(t.requires_grad for t in encoder.model.parameters()))
            chosen = read_json(study_dir / "pilot-selection.json")
            self.assertEqual(len(chosen["variants"]), 11)
            self.assertEqual(chosen["winner"], study_result["winner"])
            hold = study_result["remaining_dev"]
            self.assertEqual(hold["hits"] - hold["baseline_hits"], hold["gained"] - hold["lost"])


if __name__ == "__main__":
    unittest.main()
