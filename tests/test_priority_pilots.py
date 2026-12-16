import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from reranking_upgrade import (checkpoint_token_length, order, score_depth_replay, score_logits,
                               shortlist_recall, train_pairs)
from retrieval.candidate_promotion import PRIMARY, feature_columns, listing_features, rule_ranks, source_union, union_features
from retrieval.colbert_mixed import (WEIGHT_SWEEP, compare_full_training, compare_mixed_colbert,
                                    fusion_replay_costs, replay_options, three_source_order)
from retrieval.colbert_tuning import add_in_batch_scores, grouped_maxsim, mixed_examples, training_groups
from retrieval.deberta_benchmark import pair_ids, token_budget_config
from retrieval.deberta_recovery import (blended_orders, check_loading_info, grouped_loss,
                                       grouped_pairs, microbatches, separation)
from retrieval.miss_audit import audit_details
from retrieval.product_clues import clues, negative_pools, overlap
from retrieval.variant_reranking import cross_fitted_scores, mine_variant_pairs
from retrieval_upgrade import (BM25_RUN, COLBERT, FIXED_COLBERT_BLEND, ORIGINAL, VARIANT,
                               combine, coverage, paired_improvement, pool, tuned_colbert_comparison)


class PriorityPilotTests(unittest.TestCase):
    def test_variant_reranking_mines_conflicting_products_before_plain_negatives(self):
        catalog = [dict(title=f"Other product {i}", features="") for i in range(12)]
        catalog[8]["title"] = "Acme portable filter ZX-100 4 pack"
        catalog[10]["title"] = "Acme portable filter ZX-200 8 pack"
        catalog[11]["title"] = "Acme portable filter ZX-300 2 pack"
        examples, verified = mine_variant_pairs(SimpleNamespace(catalog=catalog, items={"x": 8}),
                                                [{"item_id": "x"}], np.arange(12)[None, :], 1)
        self.assertEqual(verified, 2)
        self.assertEqual(examples, [(0, [8, 10, 11, 0, 1, 2, 3, 4])])

    def test_variant_lightgbm_scores_use_disjoint_query_folds(self):
        x = np.arange(18, dtype=np.float32).reshape(9, 2, 1)
        y = np.tile([True, False], (9, 1))
        pilot, conf = np.arange(7), np.arange(7, 9)
        fitted = []

        def fit(train_x, train_y, arrays, destination, **kwargs):
            used, predicted = set(train_x[:, 0, 0]), set(arrays[0][:, 0, 0])
            self.assertFalse(used & predicted)
            self.assertTrue(used <= set(x[pilot, 0, 0]))
            fitted.append((len(used), destination))
            return [arrays[0][..., 0]], {}

        with patch("reranking_upgrade.lightgbm_rank", side_effect=fit):
            scores = cross_fitted_scores(x, y, pilot, conf, "model.txt")
        np.testing.assert_array_equal(scores, x[..., 0])
        self.assertEqual(len(fitted), 6)
        self.assertEqual(fitted[-1], (7, "model.txt"))
        self.assertTrue(all(dest is None for _, dest in fitted[:-1]))

    def test_variant_mining_prefers_labeled_variants_and_excludes_gold(self):
        catalog = [{"title": f"Unrelated listing {i}", "features": ""} for i in range(12)]
        catalog[0]["title"] = "Acme filter ZX-100 4-pack"
        catalog[9]["title"] = "Acme filter ZX-200 pack of 8"
        catalog[10]["title"] = "Acme filter ZX-400 pack of 2"
        rows = [{"item_id": "a", "category_path": "Filters"}, {"item_id": "b", "category_path": "Filters"},
                {"item_id": "c", "category_path": "Other"}]
        dense = np.tile(np.arange(12), (len(rows), 1))
        control, variants, stats = negative_pools(rows, catalog, {"a": 0, "b": 9, "c": 10}, dense, dense[:, :8])
        self.assertNotIn(9, control[0])
        self.assertEqual(variants[0][0], 9)
        self.assertNotIn(10, variants[0])
        for i, gold in enumerate((0, 9, 10)):
            self.assertEqual(len(set(variants[i])), 8)
            self.assertNotIn(gold, variants[i])
        self.assertEqual(stats["with_labeled_same_category_variant"], 2)
        self.assertEqual(overlap(clues("ZX-200, pack of 8"), clues("ZX200 8ct")), (2, 0))

    def test_fusion_and_pruning_keep_fixed_size_with_stable_ties(self):
        base = np.array([[0, 1, 2, 3], [0, 1, 2, 3]])
        added = np.array([[4, 5, 6, 7], [3, 2, 1, 0]])
        blended = combine(base, (None, added, None), (0, 4, 0))
        np.testing.assert_array_equal(blended, [[0, 4, 1, 5], [0, 3, 1, 2]])
        ordered = order(blended, np.array([[2., 3., 1., 1.], [0., 0., 0., 0.]]))
        np.testing.assert_array_equal(ordered, [[4, 0, 1, 5], [0, 3, 1, 2]])
        counts = coverage(ordered, np.array([4, 0]), base, depths=(1,))
        self.assertEqual(counts["1"], {"hits": 2, "recall": 1., "gained": 1, "lost": 0})

    def test_both_layouts_share_pairs_with_retrieved_mistakes(self):
        project = SimpleNamespace(items={"a": 0, "b": 1})
        rows = [{"item_id": "a"}, {"item_id": "b"}]
        pool = np.array([[0, 2, 3, 4], [2, 3, 4, 0]])
        pairs = train_pairs(project, rows, pool, 2)
        self.assertEqual(pairs, train_pairs(project, rows, pool, 2))
        self.assertEqual({p for p in pairs if p[2]}, {(0, 0, 1), (1, 1, 1)})
        self.assertEqual({(i, item) for i, item, y in pairs if not y},
                         {(i, item) for i in (0, 1) for item in (2, 3, 4)})

    def test_checked_head_rejects_load_issues(self):
        self.assertFalse(any(check_loading_info({"missing_keys": set()}).values()))
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "conversion_errors"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "classifier.weight"):
                check_loading_info({key: {"classifier.weight"}})

    def test_listwise_groups_use_distinct_hard_negatives(self):
        project = SimpleNamespace(items={"a": 0, "b": 1})
        rows = [{"item_id": "a"}, {"item_id": "b"}]
        candidates = np.array([[0, 2, 2, 3, 4], [3, 1, 2, 4, 3]])
        groups = dict(grouped_pairs(project, rows, candidates, 2, 3))
        self.assertEqual(groups, {0: [0, 2, 3, 4], 1: [1, 3, 2, 4]})
        with self.assertRaisesRegex(ValueError, "distinct"):
            grouped_pairs(project, rows, candidates, 2, 4)

    def test_listwise_uniform_loss_and_positive_gradient(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required for the listwise loss test")
        scores = torch.zeros(16, requires_grad=True)
        loss, _ = grouped_loss(scores, 2, 8)
        torch.testing.assert_close(loss, torch.log(torch.tensor(8.0)))
        loss.backward()
        self.assertTrue((scores.grad.reshape(2, 8)[:, 0] < 0).all())
        self.assertTrue((scores.grad.reshape(2, 8)[:, 1:] > 0).all())
        better = torch.tensor([3., 0., 0., 0., 0., 0., 0., 0.]).repeat(2)
        self.assertLess(grouped_loss(better, 2, 8)[0].item(), loss.item())

    def test_accumulation_weights_partial_microbatch_by_group_count(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required to compare gradients")
        values = torch.tensor([1., 5., 10.])
        param = torch.tensor(2., requires_grad=True)
        for batch, fraction in microbatches(values, 2):
            ((param * batch).square().mean() * fraction).backward()
        expected = torch.tensor(2., requires_grad=True)
        (expected * values).square().mean().backward()
        torch.testing.assert_close(param.grad, expected.grad)

    def test_pair_budget_preserves_all_nine_sections(self):
        def encode(value, *, max_length, **kwargs):
            return list(value.encode())[:max_length]

        tokenizer = SimpleNamespace(encode=encode, cls_token_id=0, sep_token_id=1)
        symbols = "abcdefghi"
        row = {"reviews": [{"text": char * 200} for char in symbols[:5]]}
        fields = ("title", "store", "features", "description")
        listing = {field: char * 200 for field, char in zip(fields, symbols[5:], strict=True)}
        for expected, limits in ((512, [59] * 5 + [64, 16, 80, 47]),
                                 (384, [45] * 5 + [64, 16, 52, 17])):
            with self.subTest(max_length=expected):
                tokens = pair_ids(tokenizer, row, listing, "prefix", max_length=expected)
                expected_tokens = [0]
                for char, limit in zip(symbols, limits, strict=True):
                    expected_tokens.extend([ord(char)] * limit + [1])
                self.assertEqual(len(tokens), expected)
                self.assertEqual(tokens, expected_tokens)
        short_row = {"reviews": [{"text": char} for char in symbols[:5]]}
        short_listing = dict(zip(fields, symbols[5:], strict=True))
        self.assertEqual(pair_ids(tokenizer, short_row, short_listing, "prefix"),
                         pair_ids(tokenizer, short_row, short_listing, "prefix", max_length=384))

    def test_checkpoint_length_reads_legacy_runs_and_rejects_changed_budgets(self):
        stored = {"inputs": {}, "training": {"settings": {}}}
        self.assertEqual(checkpoint_token_length(stored), 512)
        budget = token_budget_config(384)
        stored["inputs"].update(max_length=384, token_budget=budget)
        with self.assertRaisesRegex(ValueError, "different checkpoint token lengths"):
            checkpoint_token_length(stored)
        stored["training"]["settings"].update(max_length=384, token_budget=budget)
        self.assertEqual(checkpoint_token_length(stored), 384)
        stored["inputs"]["token_budget"] = {**budget, "each_review": 46}
        with self.assertRaisesRegex(ValueError, "token budget differs"):
            checkpoint_token_length(stored)

    def test_fast_inference_restores_scores_to_original_pair_order(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required for scoring")

        def encode(text, *, max_length, **kwargs):
            return list(text.encode())[:max_length]

        def batches(rows, size):
            return (rows[i:i + size] for i in range(0, len(rows), size))

        def fake_logits(model, tokenizer, device, dtype, pairs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(sorted(map(len, pairs)), list(map(len, pairs)))
            return torch.tensor([sum(pair) for pair in pairs])

        tokenizer = SimpleNamespace(encode=encode, cls_token_id=0, sep_token_id=1)
        state = (tokenizer, object(), torch.device("cpu"), torch.float32)
        catalog = [dict(title=title, features="", store="", description="") for title in ("abc", "q", "zy")]
        rows = [{"reviews": [{"text": "a" * i}] * 5} for i in range(9)]
        candidates = np.tile([2, 0, 1], (len(rows), 1))
        args = (SimpleNamespace(catalog=catalog), rows, candidates, np.arange(len(rows)), "prefix", state)
        with patch.dict("sys.modules", {"retrieval.neural": SimpleNamespace(batches=batches)}):
            with patch("reranking_upgrade.logits", side_effect=fake_logits):
                reference, _ = score_logits(*args, 2)
                fast, _ = score_logits(*args, 8, fast=True)
                compact, runtime = score_logits(*args, 8, max_length=384, count_tokens=True)
        np.testing.assert_array_equal(reference, fast)
        np.testing.assert_array_equal(reference, compact)
        self.assertGreaterEqual(runtime["mean_padded_tokens"], runtime["mean_input_tokens"])
        self.assertLessEqual(runtime["mean_padded_tokens"], 384)

    def test_lightgbm_cutoffs_preserve_pair_alignment_and_report_gold_losses(self):
        raw = np.tile(np.arange(50), (3, 1))
        lightgbm = raw[:, ::-1]
        gold = np.array([10, 17, 48])
        scores = (raw == gold[:, None]).astype(float)
        results = shortlist_recall(raw, scores, lightgbm, gold, "deberta")
        self.assertEqual([results[str(k)]["recall_at_10"]["hits"] for k in (30, 35, 50)], [1, 2, 3])
        self.assertEqual(results["30"]["shortlist_coverage"]["lost_vs_full50"], 2)
        self.assertEqual(results["35"]["recall_at_10"]["lost"], 1)

    def test_z_score_depth_replay_uses_the_lightgbm_cutoffs_and_depth_50_reference(self):
        raw = np.tile(np.arange(50), (4, 1))
        lightgbm_scores = raw.astype(float)
        lightgbm = order(raw, lightgbm_scores)
        gold = np.array([10, 17, 22, 48])
        neural = 100.0 * (raw == gold[:, None])
        splits = (("pilot", np.array([2, 3])), ("confirmation_exploratory", np.array([0, 1])))
        results = score_depth_replay(raw, lightgbm_scores, neural, lightgbm, gold, splits, "z_1_1",
                                     {"seconds": 870, "pairs": 75000})
        self.assertEqual([results[str(k)]["dev_hits"] for k in (25, 30, 35, 50)], [1, 2, 3, 4])
        pilot25 = results["25"]["splits"]["pilot"]
        self.assertEqual(pilot25["recall_at_10"]["lost"], 1)
        self.assertEqual(pilot25["shortlist_coverage"]["lost"], 1)
        self.assertEqual(results["25"]["estimated_test_scoring_hours"] * 2,
                         results["50"]["estimated_test_scoring_hours"])

    def test_miss_audit_distinguishes_depth_from_ranker_disagreement(self):
        catalog = [dict(item_id=str(i), title="Unrelated", features="", store="", description="")
                   for i in range(203)]
        catalog[0]["title"] = "Acme filter ZX-200 8 pack"
        catalog[25]["title"] = "Acme filter ZX-100 4 pack"
        rows = [dict(query_id=str(i), category_path="Filters", reviews=[{"text": "Acme ZX-100 filter"}] * 5)
                for i in range(4)]
        deep = np.tile(np.arange(200), (4, 1))
        raw = deep[:, :50].copy()
        lightgbm, neural, source = raw.copy(), raw.copy(), deep.copy()
        lightgbm[2, [0, 25]] = [25, 0]
        neural[3, [0, 24]] = [24, 0]
        source[1, 0] = 202
        report, examples = audit_details(SimpleNamespace(catalog=catalog), rows, np.array([51, 202, 25, 24]),
                                         deep, {"sparse": source}, raw, lightgbm, neural, np.array([0, 2]))
        self.assertEqual(report["retrieval"]["ranks_51_to_100"], 1)
        self.assertEqual(report["retrieval"]["absent_from_fused_top200"], 1)
        self.assertEqual(report["retrieval"]["source_top50_recovers_among_outside_fused_top100"], {"sparse": 1})
        self.assertEqual(report["reranking"]["standalone_top10"],
                         {"lightgbm_only_top10": 1, "deberta_only_top10": 1})
        self.assertEqual(report["reranking"]["overlapping_signals"]["variant_lookalike"], 1)
        self.assertEqual(examples[2]["final_gold_rank"], 26)

    def test_cpu_quota_and_promoter_features_use_only_visible_candidate_evidence(self):
        rankings = [np.arange(200), np.arange(200, 400), np.arange(400, 600)]
        promoted = rule_ranks([rank[None, :] for rank in rankings], "capped_quota8")[0]
        self.assertEqual(len(set(promoted)), 100)
        self.assertIn(0, promoted[:8])
        self.assertIn(400, promoted[:8])
        ids, ranks, scores = source_union([np.array([0, 1]), np.array([0, 2]), np.array([1, 2])])
        self.assertEqual(ranks[0].tolist(), [1, 1, 0])
        catalog = [dict(title="Acme filter ZX-100 4 pack", store="Acme", features="", description=""),
                   dict(title="Acme filter ZX-200 8 pack", store="Acme", features="", description=""),
                   dict(title="Replacement", store="", features="", description="carbon filter")]
        row = {"reviews": [{"text": "Acme carbon filter ZX-100 4 pack"}]}
        matrix = union_features(row, ids, ranks, scores, listing_features(catalog))
        columns = feature_columns(PRIMARY)
        self.assertEqual(matrix.shape, (3, len(columns)))
        self.assertEqual(matrix[:, columns.index("pack_conflict")].tolist(), [0, 1, 0])
        self.assertEqual(matrix[:, columns.index("model_matches")].tolist(), [1, 0, 0])
        self.assertEqual(matrix[:, columns.index("store_phrase_match")].tolist(), [1, 1, 0])
        self.assertEqual(matrix[:, columns.index("description_field_gap")].tolist(), [0, 0, 1])

    def test_logit_diagnostics_and_blends_use_identical_candidates(self):
        candidates = np.array([[2, 5, 3], [7, 8, 9], [1, 2, 3]])
        scores = np.array([[0.5, 2., 0.], [0., 0., 0.], [1., 0., 4.]])
        diagnostics = separation(candidates, scores, np.array([5, 9, 4]))
        self.assertEqual(diagnostics["queries_with_gold_in_pool"], 2)
        self.assertEqual(diagnostics["constant_logit_queries"], 1)
        self.assertEqual(diagnostics["positive_pairwise_win_rate"], 0.75)
        neural = order(candidates, scores)
        fused = blended_orders(candidates, neural)
        np.testing.assert_array_equal(fused["rrf_4_1"], candidates)
        np.testing.assert_array_equal(fused["deberta"], neural)
        with self.assertRaisesRegex(ValueError, "same candidates"):
            blended_orders(candidates, neural + 1)

    def test_colbert_samples_fixed_groups_with_the_four_refreshed_negatives(self):
        rows = [{"item_id": "a"}, {"item_id": "b"}]
        negatives = np.array([[2, 3, 4, 5, 6], [7, 6, 5, 4, 3]])
        args = (rows, {"a": 0, "b": 1}, negatives, 2)
        sampled = training_groups(*args)
        self.assertEqual(sampled, training_groups(*args))
        self.assertEqual(dict(sampled), {0: [0, 2, 3, 4, 5], 1: [1, 7, 6, 5, 4]})
        negatives[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "distinct refreshed negatives"):
            training_groups(*args)

    def test_colbert_mixed_negatives_are_distinct_and_track_variant_fallbacks(self):
        catalog = [dict(title=f"Unrelated item {i}", features="") for i in range(20)]
        for i, model in [(0, "ZX-100"), (3, "ZX-200"), (4, "ZX-300")]:
            catalog[i]["title"] = f"Acme portable filter {model}"
        project = SimpleNamespace(catalog=catalog, items={"gold": 0})
        rows = [{"item_id": "gold"}]
        ranks = [np.array([[0, 1, 2, 8]]), np.array([[3, 4, 5, 8]]), np.array([[0, 6, 7, 8]])]
        examples, counts = mixed_examples(project, rows, ranks, 1)
        products = examples[0][1]
        self.assertEqual(products[:5], [0, 1, 2, 3, 4])
        self.assertTrue(set(products[5:]).isdisjoint(range(9)))
        self.assertEqual(counts, {"verified_variant_slots": 2, "variant_slots_filled_by_other_ranked_negatives": 0})
        catalog[4]["title"] = "Unrelated listing"
        _, counts = mixed_examples(project, rows, ranks, 1)
        self.assertEqual(counts["variant_slots_filled_by_other_ranked_negatives"], 1)

    def test_colbert_mixed_in_batch_scores_mask_duplicates(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required for MaxSim")
        documents = torch.ones(2, 2, 2, 2, requires_grad=True)
        queries = torch.ones(2, 3, 2)
        mask = torch.ones(2, 2, 2, dtype=torch.bool)
        local = grouped_maxsim(documents, mask, queries)
        mixed = add_in_batch_scores(local, documents, mask, queries, torch.tensor([[1, 2], [2, 3]]))
        self.assertEqual(torch.isfinite(mixed[:, 2:]).tolist(), [[False, False], [True, False]])
        loss = torch.nn.functional.cross_entropy(mixed, torch.zeros(2, dtype=torch.long))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(documents.grad).all())

    def test_colbert_mixed_gate_requires_both_standalone_and_fusion_improvement(self):
        row = np.arange(200)

        def move(item, index):
            return np.insert(row[row != item], index, item)[None, :]

        raw = row[None, :]
        sources = {name: raw for name in (*ORIGINAL, COLBERT)}
        sources.update({BM25_RUN: move(150, 52), VARIANT: move(150, 52)})
        self.assertFalse(compare_mixed_colbert(sources, raw, np.array([150]))["gate"]["pass"])
        result = compare_mixed_colbert(sources, move(150, 0), np.array([150]))
        self.assertTrue(result["gate"]["pass"])
        self.assertEqual(result["standalone"]["tuned_vs_frozen"]["100"]["gained"], 1)
        self.assertEqual(result["fusion"]["three_source_tuned_vs_incumbent"]["40"]["gained"], 1)

    def test_colbert_full_training_locks_the_pilot_weights_for_confirmation(self):
        raw = np.arange(200)[None, :]
        tuned = np.roll(raw, 12, axis=1)
        sources = {name: raw for name in (*ORIGINAL, COLBERT, BM25_RUN, VARIANT)}
        gold = np.array([195])
        previous = compare_mixed_colbert(sources, raw, gold)
        result, winner = compare_full_training(sources, tuned, gold, previous, raw)
        self.assertEqual(len(result["fusion"]["three_source"]), 4)
        self.assertEqual(result["standalone"]["net_hits_16k_vs_2k"]["10"], 1)
        self.assertEqual(result["standalone"]["tuned_16k_vs_2k_paired"]["10"]["gained"], 1)
        np.testing.assert_array_equal(three_source_order(sources, tuned, (1, 2, 1)),
                                      rule_ranks([raw, raw, tuned], "flat_rrf"))
        locked = next(weights for weights in WEIGHT_SWEEP if weights != winner)
        checked, selected = compare_full_training(sources, tuned, gold, previous, chosen=locked)
        self.assertEqual(selected, locked)
        self.assertEqual(list(checked["fusion"]["three_source"]), [":".join(map(str, locked))])
        self.assertIsNone(checked["standalone"]["tuned_16k_vs_2k_paired"])

    def test_colbert_fusion_replay_keeps_source_counts_separate(self):
        raw = np.arange(200)[None, :]
        small, full = np.roll(raw, 9, axis=1), np.roll(raw, 12, axis=1)
        sources = {name: raw for name in (*ORIGINAL, COLBERT, BM25_RUN, VARIANT)}
        variants = replay_options(sources, {"2k": small, "16k": full})
        np.testing.assert_array_equal(variants["three_2k"], three_source_order(sources, small, (1, 2, 1)))
        np.testing.assert_array_equal(variants["five_16k"], rule_ranks([raw, raw, full, raw, raw], "flat_rrf"))
        costs = fusion_replay_costs({"training": {"seconds": 134.17}, "evaluation_seconds": 157.95},
                                    {"training": {"seconds": 1045.96}, "evaluation_seconds": 159.75},
                                    {"confirmation": {"seconds": 614.98, "pairs": 75_000}})
        self.assertEqual(costs["measured_colbert_training_seconds"]["extra_16k_vs_2k"], 911.79)
        self.assertIsNone(costs["extra_legacy_contriever_cold_inference_seconds"])
        self.assertAlmostEqual(costs["inference_budget_by_depth"]["40"]["seconds_left_for_all_other_steps"],
                               2486.79, places=2)

    def test_colbert_grouped_maxsim_uses_masks_and_has_gradients(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch required for the ColBERT MaxSim gradient test")

        docs = torch.tensor([[[[1., 0.], [0., 3.]], [[2., 0.], [0., 1.]]],
                             [[[1., 2.], [0., 5.]], [[3., 0.], [1., 1.]]]], requires_grad=True)
        mask = torch.tensor([[[True, False], [True, True]], [[True, False], [True, True]]])
        queries = torch.tensor([[[1., 1.], [0., 1.]], [[1., 0.], [0., -1.]]], requires_grad=True)
        scores = grouped_maxsim(docs, mask, queries)
        expected = torch.tensor([[1., 3.], [-1., 3.]]) / 5
        torch.testing.assert_close(scores, expected)
        torch.nn.functional.cross_entropy(scores, torch.zeros(2, dtype=torch.long)).backward()
        self.assertGreater(queries.grad.abs().sum().item(), 0)
        self.assertEqual(docs.grad[0, 0, 1].count_nonzero().item(), 0)

    def test_colbert_keeps_fixed_weights_and_limits_a_triggered_sweep_to_pilot(self):
        frozen = np.tile(np.arange(200), (16, 1))
        tuned = frozen[:, [55, *range(55), *range(56, 200)]]
        sources = {k: frozen for k in (BM25_RUN, *ORIGINAL, VARIANT, COLBERT)}
        fixed = pool(sources, FIXED_COLBERT_BLEND)
        gold, pilot, confirmation = np.full(16, 55), np.arange(8), np.arange(8, 16)
        report = tuned_colbert_comparison(sources, fixed, tuned, gold, pilot, confirmation)
        self.assertTrue(report["advance"])
        self.assertEqual(report["fixed_blend"]["confirmation"]["tuned"]["50"]["hits"], 8)
        self.assertEqual(report["fixed_weights_baseline_variant_colbert"], [4, 2, 1])
        self.assertEqual(set(report["pilot_weight_check"]), {"4:2:1", "4:2:2", "4:2:4"})
        self.assertEqual(report["standalone_pilot_p_value_one_sided"], 1 / 256)
        self.assertEqual(paired_improvement(0, 0), 1.)
        unchanged = tuned_colbert_comparison(sources, fixed, frozen, gold, pilot, confirmation)
        self.assertFalse(unchanged["advance"])
        self.assertIsNone(unchanged["pilot_weight_check"])


if __name__ == "__main__":
    unittest.main()
