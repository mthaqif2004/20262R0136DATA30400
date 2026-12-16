"""Local Contriever inference and supervised training. Only model files use the Hub."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import random
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, BertModel

from .data import (MODEL, REVISION, SEED, TOP_K, atomic_write, dense_name, digest, file_hash,
                   read_json, save_run, top_indices, write_json)


REVIEW_LENGTH = 96
PRODUCT_LENGTH = 256
LR = 2e-5
TEMPERATURE = 0.05
ENCODING = {"model": MODEL, "revision": REVISION, "review_tokens_each": REVIEW_LENGTH,
            "product_tokens": PRODUCT_LENGTH, "fields": ["title", "store", "features", "description"],
            "pool": "masked mean, normalize each review, mean five, L2 normalize",
            "product_pool": "masked mean, L2 normalize", "separator": " [SEP] "}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def document(item):
    return ENCODING["separator"].join(item[k].strip() for k in ENCODING["fields"] if item[k].strip())


def batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


class Encoder:
    def __init__(self, device, source=MODEL, revision=REVISION):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        self.model, info = BertModel.from_pretrained(
            source, revision=revision, use_safetensors=False, weights_only=True,
            add_pooling_layer=False, output_loading_info=True)
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError(f"Checkpoint is missing expected BERT weights: {info['missing_keys']}")
        self.model.to(device)
        self.use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def texts(self, texts, max_length):
        encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                                 return_tensors="pt").to(self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            hidden = self.model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1)
        mean = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(mean, dim=-1)

    def review_vectors(self, rows):
        texts = [r["text"] for row in rows for r in row["reviews"]]
        return self.texts(texts, REVIEW_LENGTH).reshape(len(rows), 5, -1)

    def queries(self, rows):
        return F.normalize(self.review_vectors(rows).mean(dim=1), dim=-1)

    def products(self, items):
        return self.texts([document(item) for item in items], PRODUCT_LENGTH)


def runtime(encoder):
    return {"torch": str(torch.__version__), "transformers": transformers.__version__,
            "numpy": np.__version__, "device": str(encoder.device),
            "gpu": torch.cuda.get_device_name(encoder.device) if encoder.device.type == "cuda" else None,
            "precision": "bf16" if encoder.use_bf16 else "fp32"}


def checkpoint_dir(project, subset):
    return project.out / f"trained-{subset}"


def load_checkpoint(project, directory, subset, encoder):
    manifest = read_json(directory / "model.json")
    weights = directory / "weights.pt"
    if (manifest["inputs"] != project.hashes or manifest["split_id"] != project.split_id
            or manifest["subset"] != subset or manifest["encoding"] != ENCODING
            or file_hash(weights) != manifest["weights_sha256"]):
        raise ValueError("Trained checkpoint or training inputs do not match the manifest")
    encoder.model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return manifest


@torch.inference_mode()
def catalog_embeddings(project, encoder, config):
    key = digest({"catalog": project.hashes["catalog"], "config": config})
    path = project.out / "embeddings" / f"{key}.npy"
    if not path.exists():
        print(f"Encoding {len(project.catalog):,} catalog products", flush=True)
        embeddings = np.empty((len(project.catalog), encoder.model.config.hidden_size), dtype=np.float32)
        offset = 0
        for group in batches(project.catalog, config["batch_size"]):
            embeddings[offset:offset + len(group)] = encoder.products(group).cpu().numpy()
            offset += len(group)
        atomic_write(path, lambda f: np.save(f, embeddings, allow_pickle=False))
    else:
        print("Reusing catalog embeddings", flush=True)
        embeddings = np.load(path, allow_pickle=False)
    if embeddings.shape != (len(project.catalog), encoder.model.config.hidden_size):
        raise ValueError("Invalid catalog embedding cache")
    return embeddings


@torch.inference_mode()
def rank_queries(rows, encoder, matrix, batch_size, depth):
    ranking = []
    # Bound the number of review texts per device batch.
    for group in batches(rows, max(1, batch_size // 5)):
        scores = (encoder.queries(group) @ matrix.T).float().cpu().numpy()
        ranking.extend(top_indices(s, depth) for s in scores)
    return np.asarray(ranking, dtype=np.int32)


@torch.inference_mode()
def evaluate(project, args, encoder, *, directory=None, method=None):
    start = perf_counter()
    config = {**ENCODING, **runtime(encoder), "batch_size": args.batch_size,
              "weights": REVISION}
    if args.model == "tuned":
        directory = directory or checkpoint_dir(project, args.trained_on)
        manifest = load_checkpoint(project, directory, args.trained_on, encoder)
        config["weights"] = manifest["weights_sha256"]
        config["training_config_id"] = manifest["config_id"]
    encoder.model.eval()
    matrix = torch.from_numpy(catalog_embeddings(project, encoder, config)).to(encoder.device)
    rows = project.rows(args.split)
    ranking = rank_queries(rows, encoder, matrix, args.batch_size, TOP_K)
    save_run(project, method or dense_name(args.model, args.trained_on), args.split, rows, ranking,
             config, perf_counter() - start)


def load_negatives(project, args, rows):
    path = project.out / f"negatives-{args.split}-w{args.title_weight}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Run the mine command for {args.split} with title weight {args.title_weight}")
    with np.load(path, allow_pickle=False) as data:
        if (str(data["catalog"]) != project.hashes["catalog"] or str(data["gold"]) != project.hashes["gold"]
                or str(data["split_id"]) != project.split_id
                or data["ids"].tolist() != [r["query_id"] for r in rows]):
            raise ValueError("Mined negatives are for different inputs or queries")
        negatives = data["negatives"]
    targets = np.array([project.items[row["item_id"]] for row in rows])
    if (negatives.ndim != 2 or negatives.shape[0] != len(rows) or negatives.shape[1] < 1
            or negatives.min() < 0 or negatives.max() >= len(project.catalog)
            or np.any(negatives == targets[:, None])):
        raise ValueError("Invalid negative IDs or a positive was mined as its own negative")
    return negatives, file_hash(path)


def train(project, args, encoder, *, directory=None, parent=None, negative_pool=None,
          negative_source=None, learning_rate=LR, training_rows=None, encoding=None, before_batch=None):
    start = perf_counter()
    rows = project.rows(args.split) if training_rows is None else training_rows
    if training_rows is not None and negative_pool is None:
        raise ValueError("An explicit training subset needs an aligned negative pool")
    negatives, negative_hash = (load_negatives(project, args, rows) if negative_pool is None
                                else negative_pool)
    directory = directory or checkpoint_dir(project, args.split)
    seed = SEED
    config = {"encoding": ENCODING if encoding is None else encoding, "inputs": project.hashes,
              "split_id": project.split_id,
              "subset": args.split, "seed": SEED, "epochs": args.epochs,
              "batch_size": args.batch_size, "learning_rate": learning_rate, "temperature": TEMPERATURE,
              "weight_decay": 0.01, "max_grad_norm": 1.0, "optimizer": "AdamW",
              "hard_negative_pool_sha256": negative_hash, "runtime": runtime(encoder)}
    if training_rows is not None:
        config["training_ids_sha256"] = digest([row["query_id"] for row in rows])
    if parent is not None:
        if directory.resolve() == parent.resolve():
            raise ValueError("Continuation requires a separate output directory")
        previous = load_checkpoint(project, parent, args.split, encoder)
        seed = previous["seed"] + previous["epochs"]
        config.update(seed=seed, parent_weights_sha256=previous["weights_sha256"],
                      parent_config_id=previous["config_id"], optimizer_restart=True)
    if negative_source is not None:
        config["negative_source"] = negative_source
    config_id = digest(config)
    completed = directory / "model.json"
    weights = directory / "weights.pt"
    if completed.exists():
        meta = read_json(completed)
        if meta["config_id"] != config_id or file_hash(weights) != meta["weights_sha256"]:
            raise ValueError("Different training configuration or damaged checkpoint. Use a new --out.")
        encoder.model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        print("Training already completed for this configuration.", flush=True)
        return
    optimizer = torch.optim.AdamW(encoder.model.parameters(), lr=learning_rate, weight_decay=0.01)
    resume = directory / "resume.pt"
    first_epoch = 0
    history = []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config_id"] != config_id:
            raise ValueError("Resume configuration differs. Use a new --out.")
        encoder.model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch = state["epochs_done"]
        history = state["history"]
        del state
    for epoch in range(first_epoch, args.epochs):
        seed_all(seed + epoch)
        rng = random.Random(seed + epoch)
        order = list(range(len(rows)))
        rng.shuffle(order)
        encoder.model.train()
        epoch_start = perf_counter()
        total = 0.0
        for step, indices in enumerate(batches(order, args.batch_size), 1):
            if before_batch is not None:
                before_batch()
            group = [rows[i] for i in indices]
            positive = [project.items[row["item_id"]] for row in group]
            hard = [int(rng.choice(negatives[i])) for i in indices]
            # Each product occupies one logit column, even when several queries mined it.
            product_ids = list(dict.fromkeys(positive + hard))
            positions = {pid: j for j, pid in enumerate(product_ids)}
            target = torch.tensor([positions[pid] for pid in positive], device=encoder.device)
            optimizer.zero_grad(set_to_none=True)
            queries = encoder.queries(group)
            docs = encoder.products([project.catalog[i] for i in product_ids])
            loss = F.cross_entropy((queries @ docs.T) / TEMPERATURE, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * len(indices)
            if step % 100 == 0:
                print(f"Epoch {epoch+1}, batch {step}, {perf_counter()-epoch_start:.0f}s", flush=True)
        history.append({"epoch": epoch + 1, "mean_loss": total / len(rows),
                        "seconds": round(perf_counter() - epoch_start, 2)})
        state = {"model": encoder.model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epochs_done": epoch + 1, "config_id": config_id, "history": history}
        atomic_write(resume, lambda f: torch.save(state, f))
        print(history[-1], flush=True)
    atomic_write(weights, lambda f: torch.save(encoder.model.state_dict(), f))
    write_json(completed, {**config, "config_id": config_id, "history": history,
                           "weights_sha256": file_hash(weights)})
    resume.unlink(missing_ok=True)
    print(f"Saved {weights} ({perf_counter()-start:.1f}s this invocation)", flush=True)


def run(project, args):
    if not torch.cuda.is_available():
        raise SystemExit("The dense and train commands require the course CUDA GPU.")
    seed_all(SEED)
    encoder = Encoder(torch.device("cuda"))
    if args.command == "train":
        train(project, args, encoder)
    else:
        evaluate(project, args, encoder)
