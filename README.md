# DATA304 final project · Match five reviews to a product

The task is to identify which of **50,000 catalog products** a group of five reviews describes. We return ten distinct product IDs per query. **Recall@10** is the share of queries whose correct product appears anywhere in those ten results.

The final **Wave 4B** submission reached **76.684% public Kaggle Recall@10** (reported leaderboard score `0.76684`). The locked @30 cascade scored **73.85%** in all-dev 5-fold CV (1,477/2,000). Run #1 generated and validated the 19,858-row submission on an NVIDIA L4 in **2h 11m 19s** notebook wall time. The inference report recorded **7,869.84 seconds** and **zero holdout records decoded**. [Run #1 report](docs/results/stage4-wave4b-run1.json)

## Reproduce the Wave 4B submission

Use a fresh checkout on the course SageMaker NVIDIA L4 image with Python 3.10. Run #1 used PyTorch 2.10.0+cu128, CUDA 12.8, Transformers 5.8.0, LightGBM 4.6.0 and NumPy 2.2.6. Start with the image's matching CUDA-enabled PyTorch installation. [Requirements](requirements-gpu.txt)

1. Place `catalog.json` and `test_queries.json` from the LMS course release in `project_release/project_release/`. The test exporter uses these two files and restores the original test query order.
2. Download the six `.pt` checkpoint files and place them in `stage4_artifacts/`. Verify their SHA-256 values against [the checkpoint manifest](stage4_artifacts/wave4b-checkpoints.sha256). The repository includes the feature tokenizer, the five-fold CPU model archive and its checksum. [Wave 4B checkpoint downloads](https://github.com/mthaqif2004/20262R0136DATA30400/releases/tag/wave4b) · [Checkpoint staging instructions](GPU_RUN.md#stage-the-wave-4b-assets)
3. Run the CPU smoke check and then reproduce the CSV on the L4. The first full run fetches the pinned public model configs and tokenizers if they are absent from the cache.

```bash
python -m pip install -r requirements-gpu.txt
bash run_gpu.sh infer --smoke
bash run_gpu.sh infer --preflight
bash run_gpu.sh infer --expected-sha256 34157e1b44a44b9d77e9847e05bb995e7d2dcfca0c498c4d57ac5216de101911
```

The output is `submissions/stage4_test_submission.csv`, with `stage4_report.json` beside it. Rename a copy to `studentID_final.csv` for upload. The expected hash is the validated Run #1 CSV hash. Run #2 reproduced the same CSV SHA-256 and all six ranking hashes on the same NVIDIA L4 software environment. Its runner elapsed time was 7,658.76 seconds (2h 7m 39s), and it decoded zero holdout records. [Run #2 report](docs/results/stage4-wave4b-run2.json)

## Wave 4B results

| Recall@10 evaluation | Hits | Score |
| --- | ---: | ---: |
| Pilot out-of-fold | 379 / 500 | 75.80% |
| Confirmation | 1,082 / 1,500 | 72.13% |
| Pooled development | 1,461 / 2,000 | 73.05% |
| All-dev 5-fold CV | 1,477 / 2,000 | 73.85% |
| Public Kaggle leaderboard | | 76.684% |

The 500-query pilot informed configuration selection. The 1,500-query confirmation and all-dev CV report evaluation results. Each of the five deployed LightGBM fold models was fit on 1,600 development queries. The sealed 2,000-query holdout remained unopened. [Model provenance](MODEL_PROVENANCE.md)

## Earlier experiments and planning

The original 4:1 ensemble reached **64.115% public Kaggle Recall@10** and **60.15% development Recall@10**. Its experiment notes follow. The historical run caches and official handouts are stored separately from the source repository.

The table records the original 43-hour allocation for the project priorities.

| Priority | Work | L4 budget |
| --- | --- | ---: |
| 1. Audit candidate coverage | Completed on the L4. Measured development coverage through depth 200 and benchmarked both DeBERTa layouts. Use 50 candidates for the initial reranking pilot. | 2 hours allocated |
| 2. Improve retrieval | Refresh size, pack-count, and model-number hard negatives and pilot `colbert-ir/colbertv2.0`. Aim for about 90% fixed-size coverage at depth 50 and track depth 100 alongside it. | 16 hours, split equally between refreshed negatives and ColBERT |
| 3. Improve reranking | Compare prefix and smart DeBERTa at depth 50 using identical candidates and training pairs. Pilot LightGBM on the same depth-50 shortlist and test a separate depth-100 LightGBM model as a funnel to 40 or 50 candidates. | 14 hours, including 6–10 hours for the neural reranker |
| 3. Optional pseudo-labeling | Score the 19,858 unlabeled test groups with the supervised ensemble. Require a large rank-1 versus rank-2 margin and agreement with a separate retriever. Calibrate for about 95% top-1 precision on labeled development examples. Compare one short continuation with pseudo-labels against the supervised checkpoint and an equally long gold-only continuation. Advance only if Recall@10 improves on the 1,500-query development confirmation set. | Up to 3 hours |
| 4. Verify and reproduce the selected system | Freeze the configuration, evaluate the sealed holdout once, export the original test CSV, and run both reproduction checks from a clean checkout by December 18 KST. | 8 hours total, including 3 hours for reproduction |
| **Total** | | **43 hours** |

### Candidate coverage and L4 timing

The SageMaker audit reproduced the **1,203/2,000 (60.15%)** saved 4:1 baseline. All three retrievers reproduced their saved top-100 rankings for all 2,000 development queries. Widening the inputs to 200 raised the fused top-10 result to **60.25%**, with 20 gains and 18 losses. Coverage results from the SageMaker console (`runs/candidate-audit-v1/coverage.json`)

| Depth | Measured fixed-size shortlist coverage | Measured union coverage at depth per retriever | Estimated test scoring per pass, prefix | Estimated test scoring per pass, smart |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 60.25% | 72.30% | 0.52 h | 0.43 h |
| 20 | 70.40% | 81.70% | 1.04 h | 0.86 h |
| 30 | 75.85% | 86.15% | 1.56 h | 1.29 h |
| 50 | 82.75% | 91.10% | 2.61 h | 2.15 h |
| 100 | 90.05% | 96.15% | 5.22 h | 4.30 h |
| 200 | 94.40% | 98.25% | 10.44 h | 8.61 h |

The L4 measured **105.72 pairs/s** for prefix and **128.15 pairs/s** for smart, including token preparation, over 1,200 development pairs per layout. Both used batch size 16 and bfloat16. The throughput estimates extrapolate from 40 development queries at depth 30 to all 19,858 test queries. Full-run timing will also include retrieval, artifact loading, and export. Timing results from the SageMaker console (`runs/candidate-audit-v1/deberta-throughput.json`) · [Model provenance](MODEL_PROVENANCE.md)

Start the reranking pilot with **50 total candidates** for both layouts. This shortlist contains **1,655** correct products, including all 1,203 saved baseline hits. Achieving 80% Recall@10 on this development set would require ranking **96.68%** of those 1,655 correct candidates in the top ten. Keep depth 100 in the retrieval coverage comparison and use depth 50 to measure new hits from refreshed hard negatives and ColBERT. The 80% calculation uses development coverage. Kaggle measures a separate set of queries.

### Priority 2 retrieval results

The 500-query pilot selected weights **4:2:1** for the widened baseline, refreshed-variant Contriever, and ColBERTv2.0. At depth 50, the blend scored **88.20%** on the pilot and **84.87%** on the other 1,500 queries. The confirmation baseline was **82.73%**, and the selected blend gained 42 hits and lost 10, so it advances to Priority 3. Saved retrieval comparison (`runs/retrieval-upgrade-v1/comparison-variants-colbert.json`)

| Depth | Widened baseline dev | Selected blend dev | Net change over 2,000 queries |
| ---: | ---: | ---: | ---: |
| 10 | 60.25% | **62.70%** | +49 hits |
| 50 | 82.75% | **85.70%** | +59 hits |
| 100 | 90.05% | **91.90%** | +37 hits |

ColBERT retrieved nine correct products outside the widened baseline's top 50 on the pilot. Adding it at weight 1 to the weight-2 variant blend increased pilot coverage at 50 from 436 to 441 hits. The selected depth-50 shortlist remains 4.30 percentage points below the 90% development coverage target. Reaching 80% development Recall@10 would require converting **93.35%** of the correct products available at depth 50 or **87.05%** of those available at depth 100.

### Priority 3 LightGBM results

LightGBM on the direct top 50 raised development Recall@10 from **62.70% to 64.45%**, a net gain of 35 hits over 2,000 queries. It scored **331/500** on the pilot and **958/1,500** on confirmation. Feature generation took **37.59 seconds** after retrieval inputs were available. Fitting and scoring the direct and funnel rankers took **0.58** and **1.09 seconds**, respectively. Saved LightGBM pilot (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/lightgbm.json`)

| LightGBM candidate set | Dev shortlist coverage | Dev Recall@10 | Net shortlist hits versus direct 50 |
| --- | ---: | ---: | ---: |
| Direct top 50 | **85.70%** | **64.45%** | 0 |
| Top 100 pruned to 40 | 83.25% | 64.40% | −49 |
| Top 100 pruned to 50 | 85.75% | 64.40% | +1 |

The DeBERTa pilot used the direct top 50 for the identical-candidate comparison. The 100-to-50 funnel retained 93.31% of the correct products available at depth 100 and added one net candidate hit at the same scoring depth. The 100-to-40 funnel lost 49 net candidate hits. [SageMaker reranking commands](GPU_RUN.md#priority-3-feature-ranker-and-layout-pilots)

### Priority 3 DeBERTa layout results

Both layouts fine-tuned the audited checkpoint on 768 identical training groups and scored the same 50 candidates per query. Prefix won the layout comparison with 191/500 pilot hits and then scored 520/1,500 on confirmation. Its combined Recall@10 was **35.55%**, 543 hits below raw retrieval and 578 below direct LightGBM. Smart was evaluated on the pilot. Saved DeBERTa layout pilot (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/layouts-618bf2c4fd536f67/comparison.json`)

| Ranking | Pilot Recall@10 | Confirmation Recall@10 | Full dev Recall@10 |
| --- | ---: | ---: | ---: |
| Raw 4:2:1 retrieval | 63.60% | 62.40% | 62.70% |
| Direct LightGBM | **66.20%** | **63.87%** | **64.45%** |
| DeBERTa prefix | 38.20% | 34.67% | 35.55% |
| DeBERTa smart | 29.80% | — | — |

The three evaluation passes scored 125,000 pairs in **23 minutes 17 seconds**. Smart measured **106.55 pairs/s** on the pilot and prefix measured **86.20 pairs/s** on confirmation. Those rates project about **2.59** and **3.20 hours**, respectively, for DeBERTa scoring at depth 50 on the test set. Training and end-to-end retrieval time are outside these measurements.

Keep direct LightGBM as the leading development configuration. The reported BCE losses stayed around **0.555–0.562**, close to the **0.56234** loss of a constant 0.25 prediction at the 1:3 training ratio. The archive used AdamW at `1e-5` throughout, with BF16 autocast when supported and FP16 with gradient scaling as a fallback. It printed loss every 50 steps, so batch 350 was the last printed batch of an expected 384 updates. There was no warmup schedule and the original loader did not programmatically verify the classifier tensors.

The frozen prefix check verified the audit digest, all four classifier and pooler tensors, and a clean Transformers load with FP32 parameters and BF16 autocast. On the same 500 queries and direct top-50 pool, frozen DeBERTa scored **125/500 (25.00%)** and reversing the logits scored **48/500 (9.60%)**. The correct product outscored **58.81%** of its candidate negatives on queries with the correct product available, with half credit for ties. The pointwise-trained prefix model had scored **191/500 (38.20%)**, an improvement of 66 hits over the frozen model. The batch losses supported checking for collapse, and the frozen comparison shows the fine-tuned model picked up a ranking signal. Saved frozen diagnostic (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/deberta-zero-shot-f5354d7a8beff07d/comparison.json`)

The best frozen DeBERTa blend scored **330/500**, compared with **331/500** for direct LightGBM and **329/500** for the matched LightGBM plus raw-retrieval blend. Frozen scoring took **290.22 seconds** for 25,000 pairs.

### Priority 3 listwise DeBERTa results

The listwise prefix pilot trained on 768 groups, with one positive and seven hard negatives per group, peak learning rate `1e-5`, and 39 warmup steps. The final training window averaged **1.690** loss against the uniform reference of **2.079**. The mean positive-to-negative logit gap reached **1.006** in that window. Standalone pilot Recall@10 reached **54.60%**, up from **38.20%** for the pointwise-trained prefix model. Saved listwise pilot (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/deberta-listwise-fb6a81041b2ebea9/comparison.json`)

| Ranking | Pilot hits / 500 | Confirmation hits / 1,500 | Full dev Recall@10 |
| --- | ---: | ---: | ---: |
| Direct LightGBM | 331 | 958 | 64.45% |
| LightGBM + 768-group listwise DeBERTa, 2:1 RRF | 343 | 989 | 66.60% |
| LightGBM + 1,536-group listwise DeBERTa, 4:1 RRF | 344 | 978 | 66.10% |
| LightGBM + 4,096-group listwise DeBERTa, 2:1 RRF | 347 | 999 | 67.30% |
| LightGBM + 16,000-group listwise DeBERTa, 1:1 RRF | **360** | **1,027** | **69.35%** |

The 768-group model gained 62 hits and lost 31 on confirmation. It led the original pilots with **1,332/2,000** hits, 43 more than direct LightGBM. The 1,536-group model used the same top-50 shortlist and peak learning rate. Its standalone pilot rose from **54.60% to 58.80%**. Its pilot selected the 4:1 LightGBM-to-DeBERTa blend, which gained 20 confirmation hits over LightGBM and finished 10 hits behind the 768-group blend across development. Saved 1,536-group pilot (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/deberta-listwise-203d96c2cb856d1e/comparison.json`)

The exploratory replay of the 1,536-group scores found a higher development result. **2:1 LightGBM-to-DeBERTa z-score fusion** scored **346/500** on the pilot and **1,005/1,500** on the reused confirmation split, for **67.55% Recall@10** overall. That is 19 more hits than the original 768-group leader. The same checkpoint with 2:1 RRF scored **342/500** and **992/1,500**, or **66.70%** overall. The five-fold logistic blend scored **342/500** on the pilot. The holdout stays sealed. Saved blend replay (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/deberta-listwise-203d96c2cb856d1e/blend-replay.json`)

The 4,096-group run used the same direct-50 pool, LightGBM checkpoint, and peak learning rate. Four-step gradient accumulation gave 1,024 optimizer updates with zero skipped updates and clipping at norm 1.0. Standalone pilot Recall@10 reached **62.80%** and the fixed 2:1 RRF comparison gained **12 dev hits** over the 1,536-group replay. Saved 4,096-group comparison (`runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb/comparison.json`)

For the 4,096-group checkpoint, the exploratory score replay selected **1:1 z-score fusion** with **351/500** pilot hits. It reached **1,020/1,500** on the reused confirmation split and **68.55% Recall@10** across development. It gained **20 hits** over the 1,536-group z-score blend and **25 hits** over the 4,096-group 2:1 RRF result. Saved 4,096-group blend replay (`runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb/blend-replay.json`)

| 4,096-group z-score replay depth | Dev shortlist coverage | Dev Recall@10 | Projected DeBERTa test scoring |
| ---: | ---: | ---: | ---: |
| 25 | 78.00% | 67.95% (1,359 hits) | 1.60 h |
| 30 | 80.15% | 68.00% (1,360 hits) | 1.92 h |
| 35 | 81.70% | 68.10% (1,362 hits) | 2.24 h |
| 50 | 85.70% | 68.55% (1,371 hits) | 3.20 h |

Top-25 lost 12 net hits relative to depth 50 in the saved-logit simulation. The projected times in the table use the depth-50 confirmation throughput and cover DeBERTa scoring alone. Saved depth replay (`runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb/depth-replay-z_1_1.json`)

Fresh top-25 scoring on the L4 took **135.02 seconds** for 12,500 pilot pairs at batch 16. It recovered the same **343/500** hits as the simulation and matched the ordered top ten on **470/500** queries. The measured rate projects **1.49 hours** for DeBERTa test scoring. Top-25 remains a timing fallback with **78.00%** dev shortlist coverage. Saved top-25 benchmark (`runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb/depth-bench-z_1_1-25-pilot.json`)

At depth 50, the 384-token layout with the 4,096-group checkpoint scored **354/500** pilot hits and **1,016/1,500** confirmation hits. Across development it scored **68.50%** versus **68.55%** at 512 tokens, a one-hit difference. The shorter layout took **575.96 seconds** for confirmation scoring versus **806.10 seconds**, a reduction of **28.55%**. The measured rate projects **2.12 hours** of DeBERTa test scoring and leaves about **23 minutes** of the 2.5-hour inference reproduction block for downloads, retrieval, and export. Clean end-to-end timing is still pending. Saved pilot benchmark (`runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb/depth-bench-z_1_1-50-pilot-384-vs-512.json`) · Saved confirmation benchmark (`runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb/depth-bench-z_1_1-50-confirmation-384-vs-512.json`)

The 16,000-group run trained and scored at 384 tokens and completed **4,000 optimizer updates** without skipped steps. Its exploratory replay selected the **logistic blend** on the pilot using five query-level folds. It scored **368/500** out of fold and **1,038/1,500** on the reused confirmation set, for **70.30% dev Recall@10**. This is **36 hits** above the 4,096-group 384-token blend and **19 hits** above 1:1 RRF on the same full-training checkpoint. The deployed logistic coefficients come from a fit on the full pilot and are stored in the replay. Saved training comparison (`runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56/comparison.json`) · Saved logistic replay (`runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56/blend-replay.json`)

The CPU audit accounts for **594 misses**. Among **286 retrieval misses**, **124** gold products ranked 51–100, **89** ranked 101–200, and **73** were outside the fused top 200. At least one existing source had the gold product in its own top 50 for **166** misses and in its own top 200 for **266**. Variant look-alike signals appeared in **107** retrieval misses. Among **308 reranking misses**, variants appeared in **171**. Neither standalone ranker reached the top ten for **205**, while LightGBM alone did for **53** and DeBERTa alone did for **50**. The lexical and variant flags are heuristic. Saved CPU audit (`runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56/miss-audit.json`)

The **96.83-second CPU promotion pilot** compared capped and quota fusion with LightGBM on the cached source unions. The following figures are coverage on the same **1,500 confirmation queries**.

| Candidate ranking | Depth 35 | Depth 40 | Depth 50 | Depth 100 |
| --- | ---: | ---: | ---: | ---: |
| Incumbent 4:2:1 | 79.93% | 81.87% | 84.87% | 91.80% |
| Three-source capped rule selected on pilot | 78.87% | 81.40% | 85.27% | 91.73% |
| Three-source LightGBM | 81.20% | 83.20% | 85.27% | 90.53% |
| Five-source capped rule selected on pilot | 79.40% | 82.07% | 85.60% | 92.27% |
| Five-source LightGBM | **81.73%** | 83.07% | 85.20% | 91.40% |
| Five-source flat RRF control | 81.60% | **83.20%** | **86.47%** | **92.80%** |

Adding both older Contrievers under the same capped rule yielded **8, 10, 5, and 8** additional confirmation hits at depths 35, 40, 50, and 100. The LightGBM ablation changed those counts by **+8, −2, −1, and +13**. The five-source flat RRF control is the broadest improvement observed on confirmation and remains a candidate for the next retrieval comparison. The result is still below the intended 88–90% depth-35 or depth-40 coverage. The holdout stays sealed. Saved console summary (`runs/candidate-promotion-v1/cca420da6c7a4289/console-summary.json`)

The **2,000-group mixed-negative ColBERTv2 pilot** finished in **305.91 seconds** on the L4 and passed the scale gate on both dev splits. Standalone full-catalog confirmation Recall@50 improved from **50.00% to 65.00%**, and Recall@100 from **59.80% to 73.73%**. The three-source tuned fusion gained **27** confirmation hits at depth 40 and **16** at depth 50 over the incumbent. Against five-source flat RRF it gained **7** at depth 40 and lost **8** at depth 50. Across both dev splits, the tuned three-source fusion reached **82.50% / 84.25% / 86.65% / 92.10%** coverage at depths **35 / 40 / 50 / 100**. This supports scaling the negative mix while keeping the five-source flat comparator and the holdout sealed. Saved mixed-negative comparison (`runs/retrieval-upgrade-v1/colbert-mixed-v1/d1c6cba9b59016588c83/comparison.json`)

The **16,000-group mixed-negative ColBERTv2 run** finished in **1,224.22 seconds**. Standalone confirmation Recall@50 reached **62.67%** and Recall@100 reached **71.47%**, below the 2,000-group result by **35 and 34 hits**, respectively. The **1:2:1** three-source weights won the pilot. On confirmation the tuned five-source flat fusion had the highest coverage of the tested blends at depths 35, 40, and 50. The following counts summarize the two dev splits together. Saved full-training comparison (`runs/retrieval-upgrade-v1/colbert-mixed-v1/ca9c2ce20fe14572b32f/comparison.json`)

| Full-development retrieval | @35 | @40 | @50 | @100 |
| --- | ---: | ---: | ---: | ---: |
| Incumbent 4:2:1 | 80.50% | 82.35% | 85.70% | 91.90% |
| Three-source 16K ColBERT, 1:2:1 | 82.80% | 84.50% | 86.75% | 92.80% |
| Five-source flat RRF, frozen ColBERT | 81.95% | 83.85% | 87.10% | **92.90%** |
| Five-source flat RRF, 16K ColBERT | **83.20%** | **84.90%** | **87.30%** | 92.50% |

The matched CPU replay selected **three-source 1:2:1 with 16K ColBERT** on the 500-query pilot. Its full-dev coverage was **84.50% at depth 40** and **86.75% at depth 50**. The five-source 16K alternative added **8 and 11** net full-dev hits at those depths and requires two additional retrieval contributions. The five-source 2K variant reached **84.55% and 87.25%**, only **7 and 1** full-dev hits behind five-source 16K. The simpler pilot-selected shortlist is the input for the next reranker comparison. Cold inference timing is still pending. Saved CPU fusion replay (`runs/retrieval-upgrade-v1/colbert-fusion-replay-v1/cbf13413b87efab5fb70/console-summary.json`)

The variant-aware LightGBM fit on the selected top-50 shortlist took **34.27 seconds**. It scored **331/500** out of fold on the pilot and **989/1,500** on confirmation, for **66.00% dev Recall@10**. This is **31 more hits** than the earlier standalone LightGBM pipeline across dev. The comparison changes both the shortlist and the feature set. The two-epoch DeBERTa and stacker results are pending. Saved variant LightGBM result (`runs/variant-reranking-v1/725e871de720fb348fc8/lightgbm.json`)

The 768-group L4 benchmark reproduced the saved pilot rankings at batch 16. Batch 64 took **279.36 s** versus **290.36 s** at batch 16 and matched the ordered top ten for **346/500** queries. Batch 128 took **282.48 s** and matched **271/500**. Neither larger batch passed exact ranking parity. The 768-group 2:1 RRF pruning simulation gave **342/500** hits at both depths 30 and 35 versus **343/500** at depth 50. Projected DeBERTa-only test scoring times were **1.92 h**, **2.24 h**, and **3.20 h**. The reduced depths still need measurement with the selected score blend. Saved inference benchmark (`runs/reranking-upgrade-v1/89351e2ad5f73f606be1/deberta-listwise-fb6a81041b2ebea9/inference-benchmark.json`)

### ColBERTv2 fine-tuning results

The pilot fine-tuned the audited ColBERTv2 checkpoint on 2,000 course training groups, using four refreshed negatives per group. Training finished with no skipped updates, and the last reporting window's mean loss was **1.077** versus a uniform-score loss of **1.609**. The complete run took **308.90 seconds** on the L4. Saved fine-tuning comparison (`runs/retrieval-upgrade-v1/colbert-tuning-v1/4538b99194e36e72b7df/comparison.json`)

| Fixed 4:2:1 blend | Frozen ColBERT | Tuned ColBERT | Net change across 2,000 dev queries |
| --- | ---: | ---: | ---: |
| Recall@10 | 62.70% | **64.20%** | +30 hits |
| Coverage@50 | 85.70% | **85.80%** | +2 hits |
| Coverage@100 | **91.90%** | 91.80% | −2 hits |

The depth-50 pilot tied at **441/500**, and confirmation gained two hits (**1,273 → 1,275**). The trial therefore missed its requirement to improve depth-50 coverage on both portions. Standalone pilot Recall@10 rose from **29.80% to 31.40%** with a one-sided paired **p = 0.281**, so the weight check did not trigger. Keep frozen ColBERT in the current shortlist generator. Direct LightGBM scored **64.45% Recall@10** on that shortlist. The tuned checkpoint's top-10 gain makes it a candidate for a controlled ranking-feature comparison using out-of-fold scores or disjoint LightGBM training groups.

### Priority 4 reproducibility budget

| Work | Planned L4 time |
| --- | ---: |
| Freeze the winner, evaluate the sealed holdout once, and generate and export the original Kaggle CSV. | 5 hours |
| Run the full train-to-export smoke test with seed 42 and bounded inputs. | 0.5 hours |
| Download the published artifacts in a clean checkout and rerun full test inference and export. Compare the CSV against the SHA-256 recorded for the file submitted to Kaggle. | 2.5 hours |
| **Total** | **8 hours** |

The 3-hour reproduction reserve covers the smoke test and clean inference. Use the measured inference rate to plan for **two** full test scoring passes, one for the original export and one for reproduction. The reproduction target is **December 18, 2026 KST**, ahead of the December 19 deadline. [Final shell entry point and acceptance checks](GPU_RUN.md#priority-4-clean-reproduction)

The 16,000-group checkpoint scored **75,000 pairs in 614.98 seconds** at 384 tokens and depth 50, projecting **2.26 hours** of DeBERTa test scoring. The 2.5-hour inference block would leave about **14 minutes** for downloads, retrieval, features, and export at that rate. Measure all steps together with the selected checkpoint before freezing the configuration.

## Data and evaluation

| Data | How we use it |
| --- | --- |
| 50,000 catalog products | Index the title, store, features, and description. The first-stage retrievers search the full catalog. |
| 20,000 labeled review groups | Use 16,000 for training and mining, 2,000 for development, and 2,000 for a sealed holdout. The category-stratified split uses seed 42. |
| 19,858 unlabeled test groups | Score with the selected configuration and export predictions for Kaggle. |
| 500 category paths | Use the provided taxonomy in the category experiments. |

We reused the same 500-query development pilot to choose among later variants and checked the selected variant on the other 1,500. Kaggle's public score covers approximately half of the test queries. All review processing happened on the project machine or the course SageMaker GPU, with zero external LLM API calls. Split manifest (`runs/split.json`) · See the official project brief on the LMS.

## Course requirements and regulations

The deadline is **December 19, 2026 at 23:59 KST** for both **Kaggle and LMS**. Grading is **50% retrieval performance** on the private Kaggle leaderboard, which the course uses internally, and **50% report quality**. At least **10 GitHub commits** qualify for **2% extra credit**. Commits after the deadline do not count. The course directs assignment questions to the LMS Q&A board and policy questions to the TA. See the official project brief on the LMS.

### Data, models, and AI use

- Use only the provided project data. The course explicitly allows training on the supplied unlabeled test reviews. Collecting external data or trying to obtain hidden test labels violates the honor code. The stated penalty for misconduct is a score of zero.
- Public pretrained models are permitted when they have **not been fine-tuned on Amazon product data**. Verify each checkpoint's training history and record its exact revision before use. [Model provenance](MODEL_PROVENANCE.md)
- Submit your own code and report. Use the course example solutions to understand the workflow and implement the pipeline independently. The supplied dummy baseline illustrates the required submission format.
- For code-related external LLM API use, the course allows only **GPT-4o mini**, with a limit of **1,000 calls total**. If used, submit all input prompts and generated outputs as separate files for verification. Our workflow uses **zero external LLM API calls**.
- Keep review text, including summaries and rewritten versions, out of external LLM services. The course allows language assistance with the report, including grammar, drafting, and clarity. The student must review the material and take responsibility for the final report.

### What to submit

| Where | Deliverable | Course requirement |
| --- | --- | --- |
| Kaggle | `studentID_final.csv` | Predict ten distinct product IDs from the full catalog for each of the 19,858 queries, ranked most to least likely. Use the assigned **User ID** from `User_IDs.xlsx` as the Kaggle team name to receive credit. The course sets no submission limit. |
| LMS | Report PDF | Use the supplied template, write in English, and stay within **8 pages**. |
| LMS and GitHub | GitHub repository link on LMS | Name the repository `20262R0136DATA30400`. Include the code and everything needed to reproduce the configuration behind your best Kaggle score. The course recommends keeping the repository private until the deadline and making it public after submission. |

### Report checklist

1. Explain the model and prediction method, why each component is used, and how the pieces combine. Include a figure from the five reviews and product metadata to the final ten product IDs.
2. Explain data preparation, how the model uses all five reviews, and any training objectives, fine-tuning, or advanced training techniques.
3. Include a results table with **Kaggle Recall@10** for **BM25**, **dense retrieval**, and **fine-tuning with learning to rank**, plus the final method, best result, and other meaningful experiments or ablations.
4. Discuss at least **one success and one failure**. Identify which review details helped the match or caused confusion and explain the likely limitations.

### Reproducibility checklist

- The graders must be able to clone the repository and reproduce the best submission without editing the code. Document the environment, inputs, and commands in the README.
- Explicitly fix the random seeds for Python, NumPy, and PyTorch, including CUDA. The brief uses seed **42**.
- Include a single shell script that runs the full pipeline when reproduction requires multiple steps. Include accessible download links in the README for required model weights or intermediate artifacts that are too large for GitHub.

## How Wave 4B works

```mermaid
flowchart LR
    Input["Five reviews and product catalog"] --> Retrieval["Five retrievers and weighted RRF"]
    Retrieval --> MiniLM["Per-review MiniLM on top 50"]
    MiniLM --> First["Five-fold LightGBM shortlist"]
    First --> DeBERTa["Wave 3B DeBERTa on top 30"]
    DeBERTa --> Second["Five-fold LightGBM reranking"]
    Second --> Output["Top 10 catalog IDs per test query"]
```

1. **Retrieve and fuse.** BM25 with double title weight, multi-review Contriever-v3, ColBERT-4K, variants Contriever, and RoBERTa-large each return up to 200 products. Weighted RRF with `k=60` keeps 50 candidates. The weights in source order are `1.5, 2.0, 1.5, 2.0, 1.5`. Contriever-v3 and RoBERTa use mean similarity plus `0.25` times maximum individual-review similarity.
2. **Select the shortlist for DeBERTa.** MiniLM scores the five reviews individually against each candidate. Five LightGBM models combine the resulting features with retrieval and listing features to select 30 products.
3. **Rerank and export.** DeBERTa scores those 30 products per query. Five LightGBM models average their margins to choose the final ten candidates. The validator checks every row against course query order and catalog IDs before hashing the CSV.

## Earlier 4:1 ensemble architecture

```mermaid
flowchart LR
    Input["Five reviews + full product catalog"]
    Input --> BM25["BM25 with double title weight"]
    Input --> Parent["Original fine-tuned Contriever"]
    Input --> Mixed["Mixed-negative Contriever"]
    BM25 --> Early["RRF at 1:1"]
    Parent --> Early
    Early --> Final["RRF at 4:1 in favor of mixed dense"]
    Mixed --> Final
    Final --> Output["Top 10 product IDs per query → Kaggle CSV"]
```

1. **BM25 scores exact term matches.** It combines words from all five reviews into a query and doubles title term counts in the product index. This makes distinctive listing terms such as brands, model numbers, and dimensions more influential.
2. **Contriever scores semantic matches.** It encodes each review separately with up to 96 tokens, normalizes the five embeddings, averages them, and normalizes the result. It encodes each product with up to 256 tokens and uses cosine similarity to search the cached catalog embeddings. Both tuned checkpoints started from `facebook/contriever-msmarco` at revision `abe8c1493371369031bcb1e02acb754cf4e162fa`.
3. **Two rounds of reciprocal-rank fusion (RRF) merge the results.** First, fuse the BM25 and original tuned top-100 lists with equal weights and keep 100 candidates. Then give the mixed-negative top-100 list weight 4 and that earlier hybrid list weight 1. In each round, a list contributes its weight divided by `60 + rank` for a product it retrieved. Ranks start at 1. Sort the resulting scores, breaking ties by catalog order.
4. **Export ten candidates per test query.** The exporter checks that all 19,858 query IDs match the source rankings and that each row has ten distinct valid product IDs. The CSV contains `query_id` followed by `item_id_1` through `item_id_10`.

## Experiment history

| Step | What we tried | Result and decision |
| --- | --- | --- |
| 1. Establish a lexical baseline | Compare BM25 with standard and doubled title term counts on CPU. | Development Recall@10 rose from **24.00% to 24.85%**. BM25 with double title weight scored **25.893%** on public Kaggle and became the lexical baseline. |
| 2. Test pretrained retrieval | Run frozen Contriever on SageMaker. Compare dense retrieval alone with equal-weight BM25 fusion. | **37.35%** on development for dense alone and **39.35%** with BM25. |
| 3. Fine-tune and blend | Train Contriever for two epochs on 16,000 pairs with contrastive ranking loss. For each query, sample one of eight high-ranking incorrect BM25 products and use other batch products as further negatives. | The tuned encoder reached **45.10%** on development. Equal-weight BM25 fusion reached **52.90% dev / 55.463% public**. Giving Contriever twice BM25's weight raised development to **55.35%**. |
| 4. Test reranking | Try a smaller RRF rank constant and test frozen and fine-tuned MiniLM cross-encoders on shortlisted products. The fine-tuned pilot used 4,000 labeled review groups. | On the 500-query pilot, reducing the rank constant from 60 to 20 scored **53.40%**. Adding frozen or fine-tuned MiniLM scored **52.20%** or **47.60%**. The existing **55.80%** pilot baseline remained ahead. |
| 5. Mine the retriever's own mistakes | Start both continuations from the same tuned checkpoint and train each for one more epoch. Compare the original eight BM25 negatives with a pool of four BM25 negatives and four additional incorrect products retrieved by Contriever. | On development, the BM25-only continuation scored **47.35%** and the mixed continuation scored **57.15%** as dense retrievers. The mixed model with the earlier 1:2 BM25-to-dense weights scored **56.05%**. Dense alone scored **61.667%** on public Kaggle. |
| 6. Test category relationships | On the older 1:2 hybrid, test agreement between predicted review and product categories, a category graph, and the two strongest individual review matches. | Zero bonus won with **279/500** hits. Only that setting was checked on the other 1,500 queries. We set these variants aside for the current submission. |
| 7. Combine complementary rankings | Compare mixed dense alone with blends that add BM25 or the earlier equal-weight hybrid. Select on 500 queries and check the same blend on the remaining 1,500. | The **4:1** blend with the earlier hybrid gained **13** net hits on the pilot and **47** on the remaining queries. It reached **1,203/2,000 (60.15%)** on development and **64.115%** on public Kaggle. |

The equal-weight earlier hybrid found **196** correct products in its top ten that mixed dense alone missed. The final blend recovered **96** previously missed matches and lost **36** existing hits across development. That was a gain of **3.00 percentage points** on development and **2.448 points** on the public leaderboard over mixed dense alone. Fusion weight comparison (`runs/fusion-weight-comparison.json`) · Rank-constant pilot (`runs/fusion-rank-constant-pilot.json`) · Frozen reranker pilot (`runs/rerank-pilot/reported-result.json`) · Fine-tuned reranker pilot (`runs/rerank-tuned-4k/batch-4/pilot/reported-result.json`)

## Reproduce the historical 4:1 baseline

On the existing SageMaker project, run the following from the project directory with the saved development and test rankings:

```bash
python -u mixed_ensemble.pyz
```

The ensemble stage runs on CPU. It reconstructs the earlier hybrid, chooses a blend on the pilot, and exports a CSV only if the blend improves on both development groups. The output prints the CSV path after `Ready for Kaggle`. Use `--dev-only` to run the comparison without an export. The matching run directory stores the source ranking hashes, pilot selection, comparison, and test ranking.

To reproduce from the course data and pretrained weights, use a fresh project copy with the current source files, the course CUDA environment, and the release files under `project_release/project_release/`. A clean `runs/` directory lets the scripts generate their own checkpoint manifests and rankings. The original SageMaker run used an NVIDIA L4.

```bash
export HF_HOME=/home/ec2-user/SageMaker/hf
python -m pip install -r requirements-gpu.txt
bash run_gpu.sh train
python -u hard_negatives.py
python -u make_kaggle_submission.py
python -u make_kaggle_submission.py --mixed-dense
python -u mixed_ensemble.py
```

The first export prepares BM25 and the original tuned test rankings. The second prepares the mixed-dense test ranking. The ensemble uses those three sources to produce its own submission. The pretrained checkpoint must be available in the Hugging Face cache by the mixed-dense export, which runs offline. See the GPU guide for the frozen baseline, caching, and the category experiment. [SageMaker setup and experiment commands](GPU_RUN.md)
