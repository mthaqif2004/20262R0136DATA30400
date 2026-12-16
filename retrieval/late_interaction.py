"""Pinned ColBERTv2 exact MaxSim over the full catalog, without an index dependency."""

import string

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, BertConfig, BertModel

from .data import file_hash, top_indices
from .neural import batches, document


MODEL = "colbert-ir/colbertv2.0"
REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"
WEIGHT_SHA = "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017"
DOC_LEN, REVIEW_LEN, DIM = 180, 32, 128


def maxsim(docs, mask, queries):
    """Return [query, document] scores. Query groups hold five 32-token reviews."""
    q, tokens, dim = queries.shape
    similarities = docs.flatten(0, 1) @ queries.reshape(q * tokens, dim).T.contiguous()
    similarities = similarities.reshape(len(docs), docs.shape[1], q * tokens)
    similarities.masked_fill_(~mask[:, :, None], float("-inf"))
    return similarities.amax(1).reshape(len(docs), q, tokens).sum(-1, dtype=torch.float32).T / 5


class ColBERT(torch.nn.Module):
    def __init__(self, device, *, local_files_only=False, snapshot=None, tuned_state=None):
        from pathlib import Path

        super().__init__()
        folder = Path(snapshot) if snapshot is not None else Path(snapshot_download(
            MODEL, revision=REVISION, token=False, local_files_only=local_files_only,
            allow_patterns=["config.json", "model.safetensors", "*token*", "vocab.txt"]))
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        self.model = BertModel(BertConfig.from_pretrained(folder), add_pooling_layer=False)
        if tuned_state is None:
            weights = folder / "model.safetensors"
            if file_hash(weights) != WEIGHT_SHA:
                raise ValueError("ColBERT weights differ from the audited safetensors digest")
            with safe_open(weights, framework="pt", device="cpu") as state:
                self.linear = torch.nn.Parameter(state.get_tensor("linear.weight").to(device))
                self.model.load_state_dict({key.removeprefix("bert."): state.get_tensor(key)
                                            for key in state.keys() if key.startswith("bert.") and
                                            not key.startswith("bert.pooler.") and
                                            key != "bert.embeddings.position_ids"})
        else:
            self.linear = torch.nn.Parameter(torch.empty((DIM, self.model.config.hidden_size)))
            self.load_state_dict(tuned_state, strict=True)
        self.model.to(device)
        punctuation = [self.tokenizer.encode(ch, add_special_tokens=False)[0] for ch in string.punctuation]
        self.register_buffer("punctuation", torch.tensor(punctuation, device=device), persistent=False)
        self.eval()

    @torch.inference_mode()
    def encode(self, texts, *, query):
        return self.token_vectors(texts, query=query, precision=self.dtype)

    def token_vectors(self, texts, *, query, precision, review_length=REVIEW_LEN):
        t = self.tokenizer
        length = review_length if query else DOC_LEN
        batch = t(texts, padding="max_length", truncation=True, max_length=length - 1,
                  return_tensors="pt").to(self.device)
        ids, attention = batch.input_ids, batch.attention_mask
        marker = t.convert_tokens_to_ids("[unused0]" if query else "[unused1]")
        ids = torch.cat([ids[:, :1], torch.full_like(ids[:, :1], marker), ids[:, 1:]], dim=1)
        attention = torch.cat([attention[:, :1], torch.ones_like(attention[:, :1]), attention[:, 1:]], dim=1)
        if query:
            ids.masked_fill_(ids == t.pad_token_id, t.mask_token_id)
            active = torch.ones_like(ids, dtype=torch.bool)
        else:
            active = (ids != t.pad_token_id) & ~torch.isin(ids, self.punctuation)
        with torch.autocast(self.device.type, dtype=precision, enabled=precision != torch.float32):
            hidden = self.model(ids, attention_mask=attention).last_hidden_state
            projected = F.linear(hidden, self.linear)
        return F.normalize(projected.float(), dim=-1).to(precision), active

    @torch.inference_mode()
    def encode_catalog(self, catalog, *, check=None):
        print(f"Encoding {len(catalog):,} products for ColBERTv2", flush=True)
        docs = torch.empty((len(catalog), DOC_LEN, DIM), device=self.device, dtype=self.dtype)
        masks = torch.empty((len(catalog), DOC_LEN), device=self.device, dtype=torch.bool)
        for start in range(0, len(catalog), 64):
            if check is not None:
                check()
            items = catalog[start:start + 64]
            docs[start:start + len(items)], masks[start:start + len(items)] = self.encode(
                [document(item) for item in items], query=False)
        return docs, masks

    @torch.inference_mode()
    def rank_encoded(self, encoded_catalog, rows, depth, *, query_batch=8, doc_block=128):
        docs, masks = encoded_catalog
        result = []
        for group in batches(rows, query_batch):
            embeddings, _ = self.encode([r["text"] for row in group for r in row["reviews"]], query=True)
            queries = embeddings.reshape(len(group), 5 * REVIEW_LEN, DIM)
            blocks = [maxsim(docs[i:i + doc_block], masks[i:i + doc_block], queries)
                      for i in range(0, len(docs), doc_block)]
            scores = torch.cat(blocks, 1).cpu().numpy()
            result.extend(top_indices(row, depth) for row in scores)
            if len(result) % 200 == 0 or len(result) == len(rows):
                print(f"ColBERTv2 ranked {len(result):,}/{len(rows):,}", flush=True)
        return np.asarray(result, dtype=np.int32)

    @torch.inference_mode()
    def rank(self, catalog, rows, depth, *, query_batch=8, doc_block=128):
        return self.rank_encoded(self.encode_catalog(catalog), rows, depth, query_batch=query_batch,
                                 doc_block=doc_block)
