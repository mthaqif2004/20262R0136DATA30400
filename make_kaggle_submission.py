"""Export the original hybrid or the mixed-negative dense retriever on the course GPU."""

import csv
import io
import os
import subprocess
import sys
from pathlib import Path

from retrieval.data import DEFAULT_DATA, Project, atomic_write
from retrieval.fusion import load_run


def export_test_csv(project, method, destination):
    rows = project.rows("test")
    ranking, _ = load_run(project, method, "test", rows)
    if len(rows) != 19_858 or ranking.shape != (len(rows), 100):
        raise ValueError("Expected the full set of 19,858 test queries and top-100 rankings")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["query_id", *[f"item_id_{i}" for i in range(1, 11)]])
    for query, indices in zip(rows, ranking[:, :10], strict=True):
        if min(indices) < 0 or max(indices) >= len(project.catalog) or len(set(indices)) != 10:
            raise ValueError(f"Invalid top-ten ranking for {query['query_id']}")
        writer.writerow([query["query_id"], *[project.catalog[i]["item_id"] for i in indices]])
    atomic_write(destination, lambda f: f.write(buffer.getvalue().encode("utf-8")))


def mixed_dense(root):
    os.environ.setdefault("HF_HOME", str(root.parent / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from hard_negatives import STUDY, ranked
    from retrieval import neural
    from retrieval.data import SEED, read_json

    project = Project(root / "project_release/project_release", root / "runs")
    arm = f"{STUDY}/mixed"
    method = f"{arm}/dense"
    checkpoint = project.out / arm / "checkpoint"
    manifest = read_json(checkpoint / "model.json")
    if manifest.get("negative_source") != "mixed":
        raise ValueError("Expected the checkpoint trained with mixed hard negatives")
    # The measured development ranking must belong to this exact continuation.
    dev, _ = load_run(project, method, "dev", project.rows("dev"))
    dev_info = read_json(project.out / method / "dev/metrics.json")
    config = dev_info["config"]
    if (config["weights"] != manifest["weights_sha256"]
            or config["training_config_id"] != manifest["config_id"]):
        raise ValueError("Development ranking and mixed checkpoint do not match")
    print(f"Mixed dense development Recall@10: {dev_info['metrics']['recall@10']:.2%} "
          f"({len(dev):,} queries)", flush=True)
    encoder = None
    if not (project.out / method / "test/metrics.json").is_file():
        if not neural.torch.cuda.is_available():
            raise SystemExit("Use the course CUDA kernel for test inference.")
        neural.seed_all(SEED)
        encoder = neural.Encoder(neural.torch.device("cuda"))
        print("Scoring test queries with the saved mixed checkpoint", flush=True)
    ranked(project, encoder, checkpoint, method, "test")
    destination = root / "kaggle_mixed_dense" / "2024320360_final.csv"
    export_test_csv(project, method, destination)
    print(f"Ready for Kaggle: {destination}", flush=True)
    return destination


def main():
    root = Path(__file__).resolve().parent
    if sys.argv[1:] == ["--mixed-dense"]:
        mixed_dense(root)
        return
    out = root / "runs"
    for file in ("weights.pt", "model.json"):
        if not (out / "trained-train" / file).is_file():
            raise SystemExit(f"Missing runs/trained-train/{file}. Run this beside experiment.py on the GPU where training finished.")
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(root.parent / "hf"))

    def experiment(*args):
        print("Running:", " ".join(args), flush=True)
        subprocess.run([sys.executable, "-u", "experiment.py", *args], cwd=root, env=env, check=True)

    bm25 = out / "bm25-w2" / "test"
    if not all((bm25 / name).is_file() for name in ("ranking.npz", "metrics.json")):
        experiment("bm25", "--split", "test", "--title-weight", "2")
    experiment("dense", "--split", "test", "--model", "tuned", "--trained-on", "train")
    experiment("fuse", "--split", "test", "--model", "tuned", "--trained-on", "train", "--title-weight", "2")
    destination = root / "kaggle_hybrid" / "2024320360_final.csv"
    export_test_csv(Project(DEFAULT_DATA, out), "rrf-bm25-w2-dense-tuned-train", destination)
    print(f"Ready for Kaggle: {destination}", flush=True)


if __name__ == "__main__":
    main()
