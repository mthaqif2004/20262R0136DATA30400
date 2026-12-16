"""Fixed-budget candidate-conditioned text packing, shared by scoring and training."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from .deberta_benchmark import COMPACT_LENGTH, encode_text
from .wave3a import require
from .wave3b import NEW_BUDGET


FORMATS = ("static_32", "snippet_32", "snippet_64")
QUERY_BUDGET = 160


def window_scores(weights, cap):
    """Return best score and first best start for every row, with stable ties."""
    if weights.shape[1] <= cap:
        return weights.sum(1), np.zeros(weights.shape[0], dtype=np.int32)
    total = np.pad(weights.cumsum(1), ((0, 0), (1, 0)))
    windows = total[:, cap:] - total[:, :-cap]
    starts = windows.argmax(1)
    return windows[np.arange(len(starts)), starts], starts


class PairPacker:
    def __init__(self, tokenizer, catalog):
        self.tokenizer = tokenizer
        self.catalog = catalog
        self.listing = lru_cache(maxsize=None)(self.listing)
        ignored = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id}
        for word in "the and for this that is you are was have with to in a it of on from as".split():
            ids = tokenizer.encode(word, add_special_tokens=False)
            if len(ids) == 1:
                ignored.add(ids[0])
        self.ignored = ignored
        self.lookup = np.full(len(tokenizer), -1, dtype=np.int32)

    def listing(self, pid):
        item = self.catalog[pid]
        fields = [encode_text(self.tokenizer, item[field], cap) for field, cap in NEW_BUDGET["listing_fields"].items()]
        # Title, store and specifications receive more weight than the description.
        terms = sorted(set().union(*fields) - self.ignored)
        foreground = set().union(*fields[:3])
        scores = np.asarray([2 if token in foreground else 1 for token in terms], dtype=np.float32)
        flat = [token for field in fields for token in [*field, self.tokenizer.sep_token_id]]
        return np.asarray(terms, dtype=np.int32), scores, flat

    def query_parts(self, reviews, listings, layout):
        if layout == "static_32":
            return [[review[:32] for review in reviews]] * len(listings)
        cutoff = 32 if layout == "snippet_32" else 64
        vocabulary, freq = np.unique(np.concatenate(reviews), return_counts=True)
        self.lookup[vocabulary] = np.arange(len(vocabulary))
        candidates = np.zeros((len(listings), len(vocabulary)), dtype=np.float32)
        for i, (tokens, scores, _) in enumerate(listings):
            columns = self.lookup[tokens]
            used = columns >= 0
            candidates[i, columns[used]] = scores[used]
        candidates /= np.log2(2 + freq).astype(np.float32)
        importance, starts = [], []
        for review in reviews:
            score, start = window_scores(candidates[:, self.lookup[review]], cutoff)
            importance.append(score)
            starts.append(start)
        self.lookup[vocabulary] = -1
        if cutoff == 32:
            return [[review[start[i]:start[i] + cutoff] for review, start in zip(reviews, starts, strict=True)]
                    for i in range(len(listings))]
        result = []
        for i in range(len(listings)):
            left = QUERY_BUDGET
            parts = [[] for _ in reviews]
            for j in sorted(range(len(reviews)), key=lambda j: -importance[j][i]):
                remaining = min(cutoff, left)
                start = starts[j][i]
                if 0 < remaining < cutoff:
                    local = candidates[i, np.searchsorted(vocabulary, reviews[j][start:start + cutoff])][None, :]
                    _, sub_start = window_scores(local, remaining)
                    start += sub_start[0]
                part = reviews[j][start:start + remaining]
                parts[j] = part
                left -= len(part)
                if not left:
                    break
            result.append(parts)
        return result

    def pack(self, rows, candidates, layout, check=lambda: None):
        require(layout in FORMATS and len(rows) == len(candidates), "Invalid packing format or query alignment")
        n = candidates.size
        ids = np.full((n, COMPACT_LENGTH), self.tokenizer.pad_token_id, dtype=np.int32)
        lengths = np.empty(n, dtype=np.int16)
        ends = np.empty_like(lengths)
        for i, (row, products) in enumerate(zip(rows, candidates, strict=True)):
            check()
            require(len(row["reviews"]) == 5, "Expected five inference-visible reviews")
            reviews = [np.asarray(self.tokenizer.encode(r["text"], add_special_tokens=False), dtype=np.int32)
                       for r in row["reviews"]]
            listings = [self.listing(int(pid)) for pid in products]
            slots = self.query_parts(reviews, listings, layout)
            for k, (query, (_, _, listing)) in enumerate(zip(slots, listings, strict=True), i * len(products)):
                head = [self.tokenizer.cls_token_id]
                for review in query:
                    head.extend(review)
                    head.append(self.tokenizer.sep_token_id)
                end = len(head) + len(listing)
                require(end <= COMPACT_LENGTH, "Packed pair exceeds 384 tokens")
                ids[k, :len(head)] = head
                ids[k, len(head):end] = listing
                lengths[k], ends[k] = end, len(head)
        require(n > 0, "Cannot score an empty pair set")
        return PackedPairs(ids, lengths, ends)


@dataclass
class PackedPairs:
    ids: np.ndarray
    lengths: np.ndarray
    query_ends: np.ndarray

    def forward(self, torch, model, device, dtype, slots, segments):
        lengths = self.lengths[slots].astype(np.int64)
        rounded = (int(lengths.max()) + 7) // 8 * 8
        position = np.arange(rounded)
        x = torch.as_tensor(self.ids[slots, :rounded], device=device, dtype=torch.long)
        mask = torch.as_tensor(position < lengths[:, None], device=device, dtype=torch.long)
        kwargs = {"input_ids": x, "attention_mask": mask}
        if segments:
            kwargs["token_type_ids"] = torch.as_tensor((position >= self.query_ends[slots, None]) &
                                                       (position < lengths[:, None]), device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            result = model(**kwargs).logits
        require(tuple(result.shape) == (len(slots), 1), "Expected one MiniLM/DeBERTa logit per pair")
        return result[:, 0].float()


def packed_inference(torch, model, device, dtype, packed, batch_size, check, *, segments):
    model.eval()
    order = np.argsort(packed.lengths, kind="stable")
    output = np.empty(len(order), dtype=np.float32)
    padded = 0
    torch.cuda.synchronize(device)
    started = perf_counter()
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype):
        for start in range(0, len(order), batch_size):
            check()
            slots = order[start:start + batch_size]
            output[slots] = packed.forward(torch, model, device, dtype, slots, segments).cpu().numpy()
            padded += len(slots) * ((int(packed.lengths[slots[-1]]) + 7) // 8 * 8)
            if start and start // 50000 != (start - batch_size) // 50000:
                print("Scored", start, "/", len(order), "pairs", flush=True)
    torch.cuda.synchronize(device)
    require(np.isfinite(output).all(), "Non-finite model scores")
    return output, {"pairs": len(order), "batch_size": batch_size, "global_sort": True,
                    "scoring_seconds": perf_counter() - started, "mean_padded_tokens": padded / len(order)}
