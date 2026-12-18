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

## Data and evaluation

| Data | How we use it |
| --- | --- |
| 50,000 catalog products | Index the title, store, features, and description. The first-stage retrievers search the full catalog. |
| 20,000 labeled review groups | Use 16,000 for training and mining, 2,000 for development, and 2,000 for a sealed holdout. The category-stratified split uses seed 42. |
| 19,858 unlabeled test groups | Score with the selected configuration and export predictions for Kaggle. |
| 500 category paths | Use the provided taxonomy in the category experiments. |

We reused the same 500-query development pilot to choose among later variants and checked the selected variant on the other 1,500. Kaggle's public score covers approximately half of the test queries. All review processing happened on the project machine or the course SageMaker GPU, with zero external LLM API calls. Split manifest (`runs/split.json`) · See the official project brief on the LMS.

For historical experiments and the earlier 4:1 baseline, see [Experiment history and reproduction](docs/EXPERIMENTS.md).
