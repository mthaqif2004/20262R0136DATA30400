"""Category heads for frozen Contriever features, with matched self-only and graph controls."""

from dataclasses import dataclass

import numpy as np

from . import neural
import torch
from torch import nn
from torch.nn import functional as F

from .data import SEED, atomic_write


TRAINING = {"width": 128, "epochs": 20, "batch_size": 256, "lr": 0.001,
            "weight_decay": 0.01, "temperature": 0.05, "seed": SEED}


@dataclass
class Taxonomy:
    nodes: list
    leaves: list
    leaf_nodes: np.ndarray
    adjacency: np.ndarray

    @classmethod
    def read(cls, path):
        paths = [tuple(part.strip() for part in line.split(">"))
                 for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not paths or len(set(paths)) != len(paths) or any(not all(p) for p in paths):
            raise ValueError("The taxonomy requires nonempty unique paths")
        paths.sort()
        nodes = sorted({p[:i] for p in paths for i in range(1, len(p) + 1)})
        index = {p: i for i, p in enumerate(nodes)}
        adj = np.eye(len(nodes), dtype=np.float32)
        for node, i in index.items():
            if len(node) > 1:
                parent = index[node[:-1]]
                adj[i, parent] = adj[parent, i] = 1
        inv = 1 / np.sqrt(adj.sum(axis=1))
        return cls([" > ".join(p) for p in nodes], [" > ".join(p) for p in paths],
                   np.array([index[p] for p in paths]), adj * inv[:, None] * inv[None, :])


class CategoryHeads(nn.Module):
    def __init__(self, names, taxonomy, graph):
        super().__init__()
        leaf = torch.as_tensor(taxonomy.leaf_nodes, device=names.device)
        neighbors = names
        if graph:
            adj = torch.as_tensor(taxonomy.adjacency, device=names.device)
            neighbors = adj @ names
        # With fixed node inputs, the normalized neighbor average can be computed once.
        self.register_buffer("names", names[leaf], persistent=False)
        self.register_buffer("neighbors", neighbors[leaf], persistent=False)
        dim = names.shape[1]
        width = TRAINING["width"]
        self.skip = nn.Linear(dim, width, bias=False)
        self.message = nn.Linear(dim, width, bias=False)
        self.query = nn.Linear(dim, width)
        self.product = nn.Linear(dim, width)

    def prototypes(self):
        return F.normalize(self.skip(self.names) + F.gelu(self.message(self.neighbors)), dim=-1)

    def logits(self, x, head, labels):
        return (F.normalize(head(x), dim=-1) @ labels.T) / TRAINING["temperature"]


def fit_heads(names, taxonomy, graph, train_queries, train_products, targets, path):
    neural.seed_all(SEED)
    model = CategoryHeads(names, taxonomy, graph).to(names.device)
    if path.is_file():
        model.load_state_dict(torch.load(path, weights_only=True, map_location=names.device))
        return model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["lr"],
                                  weight_decay=TRAINING["weight_decay"])
    for epoch in range(TRAINING["epochs"]):
        order = torch.randperm(len(targets), generator=torch.Generator().manual_seed(SEED + epoch))
        for idx in order.to(names.device).split(TRAINING["batch_size"]):
            labels = model.prototypes()
            reviews = model.logits(train_queries[idx], model.query, labels)
            metadata = model.logits(train_products[idx], model.product, labels)
            loss = (F.cross_entropy(reviews, targets[idx]) + F.cross_entropy(metadata, targets[idx])) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
    atomic_write(path, lambda f: torch.save(model.state_dict(), f))
    return model.eval()


@torch.inference_mode()
def probabilities(model, vectors, head):
    labels = model.prototypes()
    parts = [model.logits(part, head, labels).softmax(dim=1).cpu().numpy()
             for part in vectors.split(1024)]
    return np.concatenate(parts)


def frozen_features(path, rows, batch_size, shape, encode):
    if not path.is_file():
        with torch.inference_mode():
            result = np.concatenate([encode(group).cpu().numpy()
                                     for group in neural.batches(rows, batch_size)])
        atomic_write(path, lambda f: np.save(f, result, allow_pickle=False))
    result = np.load(path, allow_pickle=False)
    if result.shape != shape or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError(f"Invalid feature cache: {path}")
    return result
