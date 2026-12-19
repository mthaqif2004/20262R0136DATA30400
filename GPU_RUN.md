# Run the DATA304 experiments on the course GPU

## Priority 4 clean reproduction

`bash run_gpu.sh infer` runs the Wave 4B five-way cascade. It scores the top 50 products with per-review MiniLM, averages five LightGBM margins to select the top 30, scores those candidates with Wave 3B DeBERTa, and averages five final LightGBM margins. The development replay reproduced 1,477/2,000 all-dev out-of-fold hits and 1,082/1,500 confirmation hits. The frozen seed is 42. The five-way `--deberta-depth 20` fallback has its own set of LightGBM heads.

The CLI accepts `--assets`, `--data`, `--output`, and `--expected-sha256`. The default CSV path is `submissions/stage4_test_submission.csv`. The runner writes `stage4_report.json` next to the CSV. Use the primary @30 configuration to reproduce the submitted file. [Run #1 report](docs/results/stage4-wave4b-run1.json)

### Stage the Wave 4B assets

Place the course-provided `catalog.json` and `test_queries.json` in `project_release/project_release/`. Stage the six trained checkpoints below in `stage4_artifacts/`. The repository includes `feature-tokenizer.json`, `data304-stage4-wave4b-cpu-bagged.zip`, and the CPU archive checksum. [Checkpoint SHA-256 manifest](stage4_artifacts/wave4b-checkpoints.sha256)

| Staged file | Source in the experiment workspace |
| --- | --- |
| `contriever-v3.pt` | `runs/wave3a-v1/20261206T010700Z-dbdf31-fix1/a1-contriever-v3-320/weights.pt` |
| `colbert-4k.pt` | `runs/wave3a-v1/20261206T010700Z-dbdf31-fix1/a2-colbert-schedule/updates-4000.pt` |
| `variants.pt` | `runs/retrieval-upgrade-v1/variants/checkpoint/weights.pt` |
| `roberta-large.pt` | Google Drive `MyDrive/data304_wave4b/run/weights.pt` |
| `perreview-minilm.pt` | `runs/wave3c-perreview-minilm-v1/20261206T125030Z-96918/perreview_minilm/weights.pt` |
| `wave3b-deberta.pt` | `runs/wave3b-v1/20261206T062848Z/wave3b/weights.pt` |

All six files are available as individual `.pt` assets on GitHub. Download them into `stage4_artifacts/` and run preflight as described below. The SageMaker project used for Run #1 also has the same six files staged. This CPU-only notebook cell packages those staged files and follows their symlinks. [Wave 4B checkpoint downloads](https://github.com/mthaqif2004/20262R0136DATA30400/releases/tag/wave4b)

```bash
%%bash
set -euo pipefail
PROJECT=/home/ec2-user/SageMaker/data304_project
ASSETS="$PROJECT/stage4_artifacts"
OUT="$PROJECT/runs/stage4-wave4b/wave4b-checkpoints.tar"
cd "$ASSETS"
tar --dereference --create --file "$OUT" -- \
    contriever-v3.pt colbert-4k.pt variants.pt roberta-large.pt \
    perreview-minilm.pt wave3b-deberta.pt
sha256sum "$OUT"
```

If you use the tar archive, extract it into `stage4_artifacts/`. Once the six `.pt` files are in place, run `bash run_gpu.sh infer --preflight` from the repository root. Preflight checks the six checkpoints, the CPU archive, the feature tokenizer and the two course inputs on CPU.

### Reproduce and verify the CSV

Use the NVIDIA L4 environment recorded in the run report. ColBERT uses query batches of 8, catalog batches of 64, document blocks of 128, final-batch padding and catalog-row tie-breaking. RoBERTa uses BF16 and the Contriever B1 scorer uses FP16. Both use mean similarity plus 0.25 times maximum review similarity. The final CPU models use one thread. The runner releases each model and its CUDA allocator cache between GPU stages.

Run `bash run_gpu.sh infer --smoke` to exercise the real CPU heads and deterministic CSV validation on synthetic scores. Run the full submission reproduction with the recorded CSV hash.

```bash
EXPECTED_SHA=34157e1b44a44b9d77e9847e05bb995e7d2dcfca0c498c4d57ac5216de101911
bash run_gpu.sh infer --expected-sha256 "$EXPECTED_SHA"
bash run_gpu.sh verify-export submissions/stage4_test_submission.csv "$EXPECTED_SHA"
```

The default run uses the catalog and unlabeled test queries. The optional `--eval-holdout` mode runs after the validated test export. Omit that flag for submission reproduction.

---

The remaining sections archive historical SageMaker commands from earlier pilots, where locally built `.pyz` archives were used.

The first GPU experiment measures frozen Contriever on the 2,000 development queries. The second fine-tunes the same checkpoint on 16,000 labeled products and compares it with BM25 and rank fusion. All experiments search the complete 50,000-product catalog. The sealed 2,000-query holdout is reserved for the selected method.

## Start on AWS

Upload the local `course_gpu.zip` to your private course environment. In the GPU terminal, use a CUDA-enabled PyTorch environment with Python 3.10+ and run the commands below. The archive includes the release data, experiment code, fixed split, CPU development results, and mined negatives. Keep the extracted folder and the Hugging Face cache on persistent storage between GPU sessions.

```bash
unzip course_gpu.zip -d data304_project
cd data304_project
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -m pip install -r requirements-gpu.txt
bash run_gpu.sh frozen
```

The CUDA check should end in `True`. The first dense run downloads the public weights and tokenizer from Hugging Face. Only the model name, configuration and revision are requested. Reviews and product matching stay on the instance. A JupyterLab terminal supports these same commands.

Then run the supervised experiment from the same directory and environment.

```bash
bash run_gpu.sh train
```

Both stages can also run in sequence with `bash run_gpu.sh dev`. Each prints development metrics and saves ranked candidates plus a JSON summary. To share results for the next decision, send the development `metrics.json` files under `runs/dense-frozen`, `runs/dense-tuned-train`, and `runs/rrf-*`. They contain configuration, scores, timing and fingerprints.

## Compute and recovery

Priority 4 originally reserved 8 L4 hours. See the measured Run #1 timing and the frozen command in the README. [Wave 4B reproduction](README.md#reproduce-the-wave-4b-submission)

Training uses two epochs, 12 review groups per batch, AdamW at 2e-5, one mined negative per group, and the other products in the batch as additional negatives. It records progress every 100 batches and resumes from completed epochs when rerun with the same settings. Catalog embeddings are cached separately by checkpoint, catalog and encoding settings. A completed training run is reused when its configuration and stored weight hash match.

If training runs out of GPU memory before the first checkpoint, retry with `TRAIN_BATCH_SIZE=6 bash run_gpu.sh train`. To try a different training configuration after an epoch has been saved, use a separate output directory with `python experiment.py --out NEW_DIRECTORY ...` for the corresponding CPU and GPU stages. For inference memory pressure, run `python experiment.py dense --model frozen --batch-size 24` or the corresponding tuned command, then run its fuse command separately.

## Experiment definitions

| Run | Configuration |
|---|---|
| BM25 | Score terms across all five reviews. Index title, store, features and description. Compare title weight 1 and 2. Use k1 1.2, b 0.75 and query term saturation k3 1.2. |
| Frozen Contriever | Encode each review separately with 96 tokens. Mean-pool tokens using the attention mask, normalize each review, average the five vectors and normalize again. Encode up to 256 tokens per product, prioritizing title and store, then features and description. Search by exact cosine similarity. |
| Fine-tuned Contriever | Start from the frozen checkpoint. Train with a temperature-scaled cross-entropy ranking loss. Mine eight non-gold BM25 products per training group. Sample one per group each epoch. |
| Hybrid | Combine each retriever's top 100 with equal-weight reciprocal-rank fusion using a rank constant of 60. Compare Recall@10 with each parent run. |

The pinned checkpoint is `facebook/contriever-msmarco` revision `abe8c1493371369031bcb1e02acb754cf4e162fa`. Meta documents pretraining on CCNet and Wikipedia and supervised retrieval fine-tuning on MS MARCO. [Model revision](https://huggingface.co/facebook/contriever-msmarco/tree/abe8c1493371369031bcb1e02acb754cf4e162fa) · [Meta training documentation](https://github.com/facebookresearch/contriever#pre-trained-models)

## Local results and verification

| Configuration | Recall@10 | Recall@50 | Recall@100 |
|---|---:|---:|---:|
| BM25, title weight 1 | 24.00% | 44.05% | 52.75% |
| BM25, title weight 2 | 24.85% | 44.90% | 53.80% |

Doubling the title weight recovered 23 previously missed top-10 matches and lost 6, for a net gain of 17 out of 2,000. Weight 2 is the lexical configuration for mining and fusion. Each ranking artifact stores ordered query IDs and zero-based product row indices into the fingerprinted catalog. The seed is 42. For a clean CPU reproduction, use the commands below.

```bash
python experiment.py --out reproduce bm25 --title-weight 1
python experiment.py --out reproduce bm25 --title-weight 2
python experiment.py --out reproduce mine --title-weight 2
python -m unittest discover -s tests -v
```

Only NumPy is needed for CPU retrieval. The full smoke test uses PyTorch and Transformers with a tiny locally constructed encoder and invented data. It checks recall cutoffs, ties, the split, negative exclusion, cache reuse, training, checkpoint reload and fusion.

Use development Recall@10 to choose the next experiment. Recall@50 measures the maximum Recall@10 attainable by reranking that candidate set. The explicit `--split holdout` option is for a single evaluation after selection. A later all-label refit has separate checkpoints and can score only `--split test`. The GPU commands above run development experiments only.

## Category relationships and individual reviews

Upload `category_relations.pyz` beside `experiment.py` in the existing SageMaker project.
Use the same PyTorch environment and Hugging Face cache as the original fine-tuned run.
From the project directory, run:

```bash
HF_HOME=/home/ec2-user/SageMaker/hf python -u category_relations.pyz
```

The archive includes the study code. It loads the original train checkpoint, the BM25 and dense development rankings, and the supplied taxonomy. The optional `--check-inputs` flag checks the ranking and pilot on CPU. The study uses the cached Contriever offline. Frozen features and completed category heads are reused on subsequent runs with matching inputs and settings.

The flat and graph classifiers share the same architecture and initialization. Both learn separate review and product projections and a shared category representation using the 16,000 labeled training pairs. The graph model additionally averages category-name features over parent, child and self edges with symmetric degree normalization. Both models predict leaf probabilities for every catalog product. Category agreement uses the dot product between the query and product probability distributions. The individual-review signal averages the two highest review-to-product cosine scores.

The 500-query pilot compares the original hybrid, each category model alone, individual reviews alone, and reviews combined with the better category family. Each bonus contributes its weight divided by 60 plus its rank within the candidate union. Equal signal scores share the average rank. Ties in pilot hits favor fewer signals, then review-only over a category head, then the flat head over the graph head, then lower weights. Only the selected blend is checked against the baseline on the other 1,500 queries.

The last output line begins with `Category comparison:`. The full pilot table and confirmation totals are in `runs/category-relations-v1/comparison.json`. The run-specific folder contains the configuration, frozen pilot selection, model weights and development ranking. An `advance` value of `true` means the winner improved on both portions of development.

## Priority 1 candidate coverage and L4 throughput

The first L4 run completed and reproduced the saved baseline. Its console summaries are archived in `runs/candidate-audit-v1/`. The initial reranking pilot uses 50 total candidates. [Results and depth decision](docs/EXPERIMENTS.md#candidate-coverage-and-l4-timing)

Upload the current `candidate_audit.pyz` beside `experiment.py` in the existing SageMaker project. The current archive pins the audited DeBERTa revision. Run the following from the project directory in the course CUDA environment. [Model provenance](MODEL_PROVENANCE.md)

```bash
python -m pip install -q sentencepiece
python -u candidate_audit.pyz
```

The script uses the saved BM25 and two Contriever development rankings to reconstruct the 4:1 baseline, which should print **1,203/2,000 (60.15%)**. It then retrieves 200 candidates per source using the existing checkpoints and measures Recall@10/20/30/50/100/200 on development. The union column combines up to three lists of length k. The shortlist column measures the k total candidates after widening both stages of the ensemble to 200. The JSON records how many saved top-100 lists reproduce exactly when scoring deeper.

The DeBERTa test times token preparation and batched inference on 40 fixed development queries and their top 30 candidates, once per layout. It reports pairs per second, peak allocated GPU memory, and projected test scoring hours at each depth. The exact checkpoint revision and training references are saved before the tokenizer and model are loaded from the pinned revision.

Share the lines beginning with `Candidate coverage:` and `L4 throughput:`, or download `runs/candidate-audit-v1/coverage.json` and `runs/candidate-audit-v1/deberta-throughput.json`. Repeat with `--batch-size 8` if the default inference batch size of 16 runs out of memory. The deeper rankings are cached and `--coverage-only` runs the audit without timing DeBERTa.

## Priority 2 retrieval upgrade

Upload `priority_pilots.pyz` to the existing SageMaker project beside `experiment.py`. The pilot uses the saved Priority 1 top-200 rankings, the existing mixed-negative checkpoint, and the original BM25 mining file. Run these commands from the project directory in the course CUDA environment, one stage at a time.

```bash
python -u priority_pilots.pyz retrieve refresh --arms variants
python -u priority_pilots.pyz retrieve colbert
python -u priority_pilots.pyz retrieve compare --include variants colbert
```

The refreshed arm starts from the mixed checkpoint, mines incorrect products from its training rankings and BM25 negatives, and puts up to four close variants in the eight-negative pool. Known category labels come from the training split. Products without labels must share more title terms to qualify as variants. Run `retrieve refresh --arms control` for the matched one-epoch continuation on ordinary current retrieval mistakes if the remaining time in the 8-hour negatives block permits it. Include `control` in the comparison after that arm completes.

The ColBERT pilot checks the audited safetensors digest, encodes each review separately, averages its five MaxSim scores, and searches all catalog products in GPU blocks. It emits progress every 200 development queries so the elapsed rate can be checked against the 8-hour allocation. The comparison reports standalone and fused hits at depths 10, 50 and 100, with gains and losses relative to the widened baseline. It selects by pilot coverage at 50, uses 100 and then 10 to break ties, and requires an improvement at 50 on both development portions to advance. The default two-arm command writes `runs/retrieval-upgrade-v1/comparison-variants-colbert.json`.

### ColBERTv2 fine-tuning pilot

The 2,000-group trial is complete. At fixed 4:2:1 weights, depth-50 coverage tied on the pilot and gained two hits on confirmation. The frozen checkpoint remains the shortlist input. To reproduce the trial, upload the updated `priority_pilots.pyz` and run it from the same SageMaker project and GPU kernel. The runner checks the frozen Stage 2 ranking fingerprints and reuses the cached ranks and refreshed negative recipe. [Fine-tuning results](docs/EXPERIMENTS.md#colbertv2-fine-tuning-results)

```bash
python -u priority_pilots.pyz retrieve colbert-tune --retrieval-selection runs/retrieval-upgrade-v1/comparison-variants-colbert.json
```

The default draws 2,000 training groups with seed 42. Each group contributes the correct product and four distinct refreshed negatives. The runner updates the audited encoder and projection for one epoch with a grouped MaxSim loss, AdamW at peak `5e-6`, and 5% warmup. It scores both models with the same five-review MaxSim retrieval configuration and compares shortlist coverage at 50 and 100 within the frozen 4:2:1 blend. A paired one-sided exact test at `p ≤ 0.05` on standalone pilot Recall@10 triggers a 4:2:2 and 4:2:4 check on the 500 pilot queries. The 1,500-query confirmation always keeps 4:2:1 fixed.

Share the `ColBERT fine-tune pilot:` summary. Its `advance` flag requires more depth-50 hits on both development portions. The training checkpoint and report go under `runs/retrieval-upgrade-v1/colbert-tuning-v1/`. A rerun reuses a completed checkpoint and ranking. If training runs out of memory, retry with `--groups-per-batch 1` to create a separate configuration.

## Priority 3 feature ranker and layout pilots

The feature and layout pilots are complete. Direct LightGBM leads on development with 64.45% Recall@10. The commands below reproduce them on the direct top 50 from the confirmed 4:2:1 blend. Pass the same saved retrieval selection to reuse the candidate rankings for the fixed sample of 2,000 training queries. [LightGBM results](docs/EXPERIMENTS.md#priority-3-lightgbm-results) · [DeBERTa results](docs/EXPERIMENTS.md#priority-3-deberta-layout-results)

```bash
python -m pip install -q lightgbm==4.6.0 sentencepiece
selection=runs/retrieval-upgrade-v1/comparison-variants-colbert.json
python -u priority_pilots.pyz rerank features --retrieval-selection "$selection"
python -u priority_pilots.pyz rerank layouts --shortlist direct50 --retrieval-selection "$selection"
```

LightGBM is fit on CPU using reciprocal-rank contributions, max/mean/min per-review Contriever similarity, exact size and pack clues, model codes, and title overlap. Feature generation uses the mixed Contriever on GPU. The separate top-100 ranker reports retained coverage when pruned to 40 or 50. Both DeBERTa layouts initialize from the same audited revision, use the same 768 training groups and pair order, and score the exact same 50 candidates on the fixed 500-query pilot. A training group contributes its correct product and three retrieved mistakes. Only the selected layout is run on the other 1,500 development queries. Smart wins an exact pilot hit tie.

The `DeBERTa layout pilot:` summary reports an `advance` flag based on the raw retrieval order. For model selection, compare its hit counts with the stronger direct LightGBM benchmark of **331/500** on the pilot and **958/1,500** on confirmation. The runners operate on training and development queries and store results below their respective `runs/` directories.

### DeBERTa diagnostics

The frozen prefix run finished with a clean checkpoint load and 125/500 standalone hits. Its best blend scored 330/500, one hit behind direct LightGBM. These reproduction commands use the same 500 pilot queries and 50 candidates per query. The runner replays the saved LightGBM model and checks its recorded hit counts. [Frozen diagnostic results](docs/EXPERIMENTS.md#priority-3-deberta-layout-results)

```bash
selection=runs/retrieval-upgrade-v1/comparison-variants-colbert.json
python -u priority_pilots.pyz rerank zero-shot --layout prefix --retrieval-selection "$selection"
```

Review the `DeBERTa checkpoint load:` and `DeBERTa zero-shot:` lines before training. The checkpoint check verifies the Hub weight digest and exact classifier and pooler tensors. The frozen pilot reports standalone Recall@10, matched LightGBM and raw-retrieval fusion controls, reversed-logit Recall@10, and logit spread and separation. The reversed scores are diagnostic. Higher logits are the author's relevance convention. The previous prefix pilot took about five minutes for 25,000 pairs, with additional time for model loading and the first LightGBM replay. [Authors' training objective](https://arxiv.org/html/2603.03010v2#S4.SS3.SSS1)

The 768-group listwise pilot selected the 2:1 LightGBM-to-DeBERTa blend and leads with 989/1,500 confirmation hits. The 1,536-group run selected the 4:1 blend and scored 978/1,500 on confirmation. The command below reproduces the 1,536-group run using the same 2,000-group LightGBM artifacts. Omit `--layout-groups 1536` to reproduce the 768-group run. [Listwise results](docs/EXPERIMENTS.md#priority-3-listwise-deberta-results)

```bash
python -u priority_pilots.pyz rerank listwise --layout prefix --hard-negatives 7 --layout-groups 1536 --learning-rate 1e-5 --retrieval-selection "$selection"
```

Each training group has its known product and seven distinct high-ranked mistakes. Defaults use the same 768 sampled training groups, one group per update, and a peak learning rate of `1e-5` with 5% linear warmup followed by linear decay. The pilot compares LightGBM, standalone DeBERTa, and LightGBM-to-DeBERTa RRF at 4:1, 2:1 and 1:1. A pilot winner advances to confirmation only after exceeding LightGBM on the 500 queries. The `advance` flag for the listwise run then requires beating LightGBM on the 1,500 confirmation queries. Both the frozen and listwise paths preserve the sealed holdout.

### DeBERTa inference benchmark and scaled training

The completed L4 benchmark used the original 768-group leader and verified batch 16. Batches 64 and 128 changed ordered rankings. To reproduce the benchmark, use the command below. To benchmark the 1,536-group checkpoint, set `checkpoint="$feature_run/deberta-listwise-203d96c2cb856d1e"`.

```bash
feature_run=runs/reranking-upgrade-v1/89351e2ad5f73f606be1
checkpoint="$feature_run/deberta-listwise-fb6a81041b2ebea9"
python -u priority_pilots.pyz rerank inference-bench --checkpoint-run "$checkpoint"
```

The benchmark scores the same 25,000 pairs in BF16 at batch 16 and at batches 64 and 128 with length-sorted 64-query windows and dynamic padding. It records elapsed time, peak VRAM, Recall@10 and exact ordered rankings in `inference-benchmark.json` in the checkpoint directory. A batch qualifies only if the reference reproduces the saved pilot rankings and the fast batch exactly matches all standalone and selected blend rankings. Use `--fast-inference --batch-size N` for subsequent pilot scoring if `fastest_verified_batch_size` reports a qualifying value. The top-30 and top-35 results simulate LightGBM pruning from the same full-depth logits. The report gives recall and projected test scoring time for these cutoffs. The time projection covers DeBERTa scoring alone.

### Replay the 1,536-group score blends

```bash
feature_run=runs/reranking-upgrade-v1/89351e2ad5f73f606be1
checkpoint="$feature_run/deberta-listwise-203d96c2cb856d1e"
python -u priority_pilots.pyz rerank blend-replay --checkpoint-run "$checkpoint"
```

The replay uses the saved pilot and confirmation DeBERTa logits. It compares 2:1 RRF with the original 4:1 RRF, sweeps fixed weights on per-query z-scores and tries a regularized logistic blend with five query-wise pilot folds. The score blend is selected using pilot Recall@10. Logistic coefficients for confirmation are fit on all pilot queries. The comparison on the already used 1,500-query split is exploratory. The holdout stays sealed. The report is `blend-replay.json` in the checkpoint directory.

A run with `--rrf-only` can use the original rank cache on CPU. When that cache lacks raw LightGBM margins, the full replay runs the saved LightGBM model over the original dev features and caches the scores. This first feature replay can use the GPU for the mixed Contriever encoder. Neither replay runs DeBERTa again.

### Scale listwise training after the replay

The following example keeps the same saved LightGBM ranker for 4,096 DeBERTa groups. It accumulates four one-group microbatches and clips the accumulated gradient to a maximum norm of 1.0 before each optimizer update. Use `--accumulation-steps 8` for eight groups per update. The 5% warmup and linear decay count optimizer updates. The reported norm is measured before clipping.

```bash
feature_run=runs/reranking-upgrade-v1/89351e2ad5f73f606be1
selection=runs/retrieval-upgrade-v1/comparison-variants-colbert.json
python -u priority_pilots.pyz rerank listwise --layout prefix --train-groups 4096 --layout-groups 4096 --groups-per-batch 1 --accumulation-steps 4 --learning-rate 1e-5 --batch-size 16 --retrieval-selection "$selection" --feature-run "$feature_run"
```

At four groups per update this run has 1,024 optimizer updates and 52 warmup updates. Use the verified batch-16 path. Run `blend-replay` with the completed listwise run directory. It evaluates `z_2_1` and `z_1_1` on the 500-query pilot and checks the pilot-selected score blend on the 1,500-query confirmation set. The replay requires both logit files. The listwise run scores confirmation when a DeBERTa method wins the pilot.

The 4,096-group run completed and saved both logit files. Its 2:1 RRF blend reached 67.30% full dev Recall@10.

```bash
checkpoint=runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb
python -u priority_pilots.pyz rerank blend-replay --checkpoint-run "$checkpoint"
```

### Test inference headroom

The 4,096-group replay selected the 1:1 z-score blend at 68.55% dev Recall@10. Use depth 50 with the 512-token layout as the reference. Run the depth replay with the updated archive and the existing LightGBM score cache.

```bash
checkpoint=runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb
python -u priority_pilots.pyz rerank blend-replay --checkpoint-run "$checkpoint" --depth-blend z_1_1
```

The command writes `depth-replay-z_1_1.json` next to the score replay. It uses saved logits and checks the depth-50 result against the original z-score replay. With the LightGBM scores already cached, it runs on CPU.

1. The saved-logit replay scored 67.95%, 68.00%, and 68.10% Recall@10 at depths 25, 30, and 35. At the measured depth-50 rate, top 25 projects about 1.60 hours of DeBERTa scoring and leaves about 54 minutes of the 2.5-hour reproduction block for other steps. Time top 25 first. The change in shortlist width can affect which pairs share a batch.
2. Test a 384-token layout at the same depth as the 512-token reference. Keep all five reviews and the title, store, features, and description fields in the input. Use explicit per-field budgets so the product text is represented even when the review text reaches its budget. Compare Recall@10 and elapsed scoring time before combining a shorter layout with pruning.
3. Confirm the pilot-selected candidate on the remaining development queries. Measure artifact downloads, retrieval, scoring, and CSV export together from a clean checkout before freezing. Use the sealed holdout only for final evaluation.

```bash
checkpoint=runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb
python -u priority_pilots.pyz rerank depth-bench --checkpoint-run "$checkpoint" --depth-blend z_1_1 --depth 25
```

The completed top-25 run scored its 12,500 pilot pairs in 135.02 seconds at batch 16. It matched the simulated 343 hits and reproduced the ordered top ten on 470 of 500 queries. The measured rate projects 1.49 hours of DeBERTa test scoring. Add `--dev-split confirmation` to time and score the other 1,500 development queries if top-25 is needed as a fallback. The measured scoring time excludes model loading, retrieval, and export.

#### Compare 384 and 512 tokens at the same depth

Top-50 retains 85.70% of dev labels and gives the most headroom for the above-80% goal. It is the first depth to benchmark with both layouts. The comparison uses the same checkpoint, candidates, LightGBM scores, 1:1 z-score weights, BF16 precision, and batch size 16. Each arm is measured using fresh DeBERTa scores and dynamic padding.

| Input section | 512-token budget | 384-token budget |
| --- | ---: | ---: |
| Each of five reviews | 59 | 45 |
| Title | 64 | 64 |
| Store | 16 | 16 |
| Features | 80 | 52 |
| Description | 47 | 17 |
| Classification and separators | 10 | 10 |

```bash
checkpoint=runs/reranking-upgrade-v1/0cb15db683842362d286/deberta-listwise-5e4ed305aeb76ceb
python -u priority_pilots.pyz rerank depth-bench --checkpoint-run "$checkpoint" --depth-blend z_1_1 --depth 50 --compare-lengths
```

The benchmark records mean input and padded length, Recall@10, ordered top-ten agreement, and the speedup. The 500-query pilot scored **354/500** in **192.81 seconds** at 384 tokens, compared with **351/500** in **270.12 seconds** at 512 tokens. The completed `--dev-split confirmation` benchmark scored **1,016/1,500** in **575.96 seconds** at 384 tokens and **1,020/1,500** in **806.10 seconds** at 512 tokens. The two splits combined differ by one hit. The shorter layout projects **2.12 hours** for DeBERTa test scoring. Time the full pipeline before freezing the layout.

### Train listwise on all 16,000 groups at 384 tokens

The matched benchmark supports this training trial. It uses the audited DeBERTa starting weights, the frozen top-50 retrieval recipe, and the existing direct-50 LightGBM checkpoint. It builds or reuses the retrieval cache for the full training split. The command uses the 384-token budget for training, pilot scoring, and confirmation scoring. The run and training manifests both record the exact limits.

```bash
feature_run=runs/reranking-upgrade-v1/89351e2ad5f73f606be1
selection=runs/retrieval-upgrade-v1/comparison-variants-colbert.json
python -u priority_pilots.pyz rerank listwise --layout prefix --max-length 384 --train-groups 16000 --layout-groups 16000 --hard-negatives 7 --groups-per-batch 1 --accumulation-steps 4 --learning-rate 1e-5 --batch-size 16 --retrieval-selection "$selection" --feature-run "$feature_run"
```

One epoch covers 128,000 query–product training pairs and schedules 4,000 optimizer updates with 200 warmup steps. After the listwise run, pass its new folder to `blend-replay` to compare the z-score blends on the saved logits. The sealed holdout is reserved for the frozen configuration.

The completed run in `runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56` reached 69.35% dev Recall@10 with 1:1 RRF. The replay selected the logistic blend at 70.30%. The confirmation DeBERTa pass took 614.98 seconds for 75,000 pairs, projecting 2.26 hours for DeBERTa scoring on the test set. Use that checkpoint's timing for the current reproduction budget.

### Audit remaining development misses on CPU

```bash
checkpoint=runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56
python -u priority_pilots.pyz rerank audit-misses --checkpoint-run "$checkpoint"
```

Use a CPU session with the course release and the saved run files. The command requires the two `*-logits.npz` files, the feature run's `lightgbm-direct50-dev.npz`, the checkpoint and candidate manifests, and the saved top-200 retrieval NPZ files in `runs/candidate-audit-v1` and `runs/retrieval-upgrade-v1`. It checks their digests and reproduces the out-of-fold pilot and fixed confirmation logistic results from the saved scores. It writes group counts in `miss-audit.json` and query IDs, ranks, and text signals in `miss-audit-queries.json`. The signals are heuristics for review, with store name as a proxy for brand. The audit runs without loading model weights and uses dev queries only.

### Compare CPU shortlist promotion

```bash
python -u priority_pilots.pyz rerank promote-cpu --feature-run runs/reranking-upgrade-v1/89351e2ad5f73f606be1
```

Run with NumPy and LightGBM on a CPU machine with the course release. For a local copy, preserve these relative paths.

- `runs/reranking-upgrade-v1/89351e2ad5f73f606be1/candidates.json`
- `runs/candidate-audit-v1/top-200-*.npz`
- `runs/retrieval-upgrade-v1/**/*.npz`, including the training caches nested under `hard-negatives-v1/mixed`

The pilot runs BM25, variant Contriever, and frozen ColBERT first, then adds the two older Contriever checkpoints for a separate comparison. It checks the incumbent ranked list against the feature-run manifest. The capped and quota rules are selected on the 500-query pilot at depth 40, with depths 35, 50, and 100 used to break ties. The 1,500-query confirmation includes both the pilot-selected five-source rule and the three-source rule with the two older sources added under the same settings.

Both LightGBM models train on the same 2,000 cached course training groups. Features include source ranks, reciprocal-rank scores and per-query z-scores, agreement counts, review-to-listing measurement, pack and model matches or conflicts, store phrase matches, and description overlap. The saved retrieval caches provide ranks, so the score features are rank-derived. The comparison writes coverage and paired changes at depths 35, 40, 50, and 100, source-union oracle coverage, both fitted promoters, and per-query development rankings under `runs/candidate-promotion-v1/`. The holdout stays sealed.

### Mixed-negative ColBERTv2 pilot

Start with 2,000 seeded training groups from the existing 16,000-group rank cache. The two global hard negatives come from exact frozen ColBERT full-catalog ranks. Each group also has two variant slots and two random products outside the top-200 mining lists. A variant slot uses a ranked hard negative when the title and specification checks provide too few variants. The run reports those fallbacks. Another group's positive serves as an in-batch negative when it is distinct from the current group's explicit products.

```bash
python -u priority_pilots.pyz retrieve colbert-mixed --feature-run runs/reranking-upgrade-v1/98498822fceb19930300 --retrieval-selection runs/retrieval-upgrade-v1/comparison-variants-colbert.json --train-groups 2000 --groups-per-batch 2 --learning-rate 3e-6
```

The runner starts from the audited ColBERTv2 safetensors and uses a single epoch, AdamW, 5% linear warmup, linear decay, and gradient clipping at norm 1.0. It scores all 50,000 products for each of the 500 pilot queries. The remaining 1,500 development queries are scored only if the pilot improves standalone recall at both depths 50 and 100 and the fixed 1:2:1 BM25–variant Contriever–tuned ColBERT fusion beats the incumbent at depths 40 and 50. Both splits share the tuned catalog encoding. The report also compares against the matching frozen three-source rule and the five-source flat RRF comparator. A full-scale run is warranted only when confirmation passes the same requirements. The holdout stays sealed.

The command saves `comparison.json` and checkpoint weights under `runs/retrieval-upgrade-v1/colbert-mixed-v1/`. It reuses completed artifacts on rerun. The completed 2,000-group run took **305.91 seconds** and passed both gates. The three-source tuned fusion beat the five-source flat comparator at depth 40 by **7** confirmation hits and trailed it at depth 50 by **8**. Saved mixed-negative comparison (`runs/retrieval-upgrade-v1/colbert-mixed-v1/d1c6cba9b59016588c83/comparison.json`)

#### Train mixed-negative ColBERTv2 on all 16,000 groups

```bash
python -u priority_pilots.pyz retrieve colbert-mixed --feature-run runs/reranking-upgrade-v1/98498822fceb19930300 --retrieval-selection runs/retrieval-upgrade-v1/comparison-variants-colbert.json --pilot-run runs/retrieval-upgrade-v1/colbert-mixed-v1/d1c6cba9b59016588c83 --train-groups 16000 --groups-per-batch 2 --learning-rate 3e-6
```

The command verifies the passed pilot's recipe and starts a fresh one-epoch run from the same audited initialization. It schedules 8,000 optimizer steps and 400 warmup steps. The 500-query pilot compares weights `1:2:1`, `1:2:2`, `1:1:1`, and `2:4:3` in BM25–variant Contriever–tuned ColBERT order. It selects by coverage at depth 40, with depths 50, 35, and 100 used to break ties, then checks the selected weights on the 1,500-query confirmation split. Each dev split includes full-catalog standalone comparison with frozen and 2,000-group ColBERT, plus the five-source flat RRF comparison with the 16,000-group model swapped in. Both splits reuse the tuned catalog encoding. The saved 2,000-group results provide the absolute comparison and the cached ranks provide paired counts when available.

The completed run took **20 minutes 24 seconds**. The 16,000-group checkpoint trailed the 2,000-group checkpoint on standalone confirmation recall at all five depths. Swapping the 16,000-group checkpoint into five-source flat RRF gained **17** confirmation hits at depth 40 and **5** at depth 50 over the frozen-ColBERT flat fusion. Saved full run (`runs/retrieval-upgrade-v1/colbert-mixed-v1/ca9c2ce20fe14572b32f/comparison.json`)

#### Compare both ColBERT checkpoints in the same fusions on CPU

```bash
python -u priority_pilots.pyz retrieve compare-colbert-fusion --pilot-run runs/retrieval-upgrade-v1/colbert-mixed-v1/d1c6cba9b59016588c83 --full-run runs/retrieval-upgrade-v1/colbert-mixed-v1/ca9c2ce20fe14572b32f --reranker-run runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56
```

Run from the project root on a CPU instance with the two ColBERT summaries, the Stage 2 retrieval selection, and the fingerprint-matched dev ranking caches under `runs/candidate-audit-v1` and `runs/retrieval-upgrade-v1`. The optional reranker timing reference adds the 384-token batch-16 scoring projection. The runner uses saved rankings and compares both tuned checkpoints in the fixed three-source 1:2:1 and five-source flat rules. The 500-query pilot selects by coverage at 40, 50, 35, then 100. A tie keeps the earlier option, with three sources listed first. The report shows paired results on both development splits and writes the pilot-selected top-100 ranking for downstream work. The holdout stays sealed.

Measured ColBERT training took **134.17 seconds** for 2K and **1,045.96 seconds** for 16K, an extra **15 min 12 sec** from the audited initialization. Catalog encoding and all-dev evaluation took **157.95 and 159.75 seconds** on the L4. These are dev timings. Clean inference uses the published weights. Starting entirely from scratch, the original and mixed Contrievers are already upstream of the variant Contriever. Five-source inference adds their retrieval contributions, including any additional downloads, encoding and ranking after feature reuse. Measure that increment from cold test artifacts before asserting a 2.5-hour fit.

### Rerank the selected shortlist with variant features

```bash
shortlist=runs/retrieval-upgrade-v1/colbert-fusion-replay-v1/cbf13413b87efab5fb70
colbert=runs/retrieval-upgrade-v1/colbert-mixed-v1/ca9c2ce20fe14572b32f
python -u priority_pilots.pyz rerank variant-features --shortlist-run "$shortlist" --colbert-run "$colbert"
```

The CPU stage checks the saved three-source shortlist. It fits a direct top-50 LightGBM ranker with tuned ColBERT rank and reciprocal-rank features, query-relative scores, explicit pack, model and measurement conflicts, store-name matches, and description overlap. The 16K ColBERT model saw the entire course training split. The LightGBM fit therefore uses the 500 pilot groups with five query-level folds for out-of-fold scores. The other 1,500 dev queries are reserved for comparison. The original LightGBM model is preserved as a comparison in the archived audit.

The completed CPU fit took **34.27 seconds** and scored **331/500** pilot hits and **989/1,500** confirmation hits. It stores the feature matrix, predictions, and model in `runs/variant-reranking-v1/725e871de720fb348fc8/` for the next command. Saved LightGBM report (`runs/variant-reranking-v1/725e871de720fb348fc8/lightgbm.json`)

```bash
baseline=runs/reranking-upgrade-v1/98498822fceb19930300/deberta-listwise-eb25ff008826db56
python -u priority_pilots.pyz rerank variant-listwise --shortlist-run "$shortlist" --colbert-run "$colbert" --feature-run runs/reranking-upgrade-v1/98498822fceb19930300 --baseline-audit "$baseline" --train-groups 16000 --max-length 384 --hard-negatives 7 --groups-per-batch 1 --accumulation-steps 4 --learning-rate 1e-5 --batch-size 16
```

The GPU stage starts from the audited DeBERTa weights and mines up to four verified variants among seven hard negatives per group. Mining reuses the training-only BM25, variant Contriever, and frozen ColBERT rank caches. It trains two epochs and scores the tuned-ColBERT dev shortlist at batch 16. The CPU meta-stacker fits the pilot on out-of-fold LightGBM scores, DeBERTa scores, and variant features. The report compares standalone rankers, logistic fusion, and the stacker only on the other 1,500 dev queries. When the archived per-query audit is supplied, it reports which previous variant and blend-disagreement misses each method recovered. The holdout stays sealed.

### Direct LightGBM test CSV

```bash
feature_run=runs/reranking-upgrade-v1/89351e2ad5f73f606be1
python -u priority_pilots.pyz rerank export-lightgbm --feature-run "$feature_run" --student-id 2024320360
```

The export reuses the saved direct-50 ranker and generates the frozen 4:2:1 retrieval sources for all 19,858 test groups. The first run includes full-catalog BM25, Contriever and ColBERT retrieval. Subsequent exports can reuse the test retrieval caches. The command prints the `2024320360_final.csv` path and SHA-256. Upload the CSV separately to Kaggle.
