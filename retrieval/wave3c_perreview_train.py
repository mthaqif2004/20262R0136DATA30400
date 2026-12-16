"""Token packing and differentiable five-review pooling for frozen split groups."""

import gc
import json
from dataclasses import dataclass
from functools import cached_property
from time import perf_counter

import numpy as np

from .deberta_benchmark import COMPACT_LENGTH, encode_text, listing_ids
from .wave3a import require
from .wave3b import NEW_BUDGET
from .wave3c_dual_reviews import CAP, NUM_REVIEWS
from .wave3c_probe_pack import PackedPairs
from .wave3c_probe_train import MAX_GRAD_NORM, WIDTH


PAIRS_PER_GROUP = WIDTH * NUM_REVIEWS
POOL_FORMULA = "logsumexp(review_logits / 1.0), across five reviews"
LR = 3e-5
SAVE_EVERY = 250
TRAIN_CHOICES = ((16, 4), (16, 2), (16, 1), (8, 4), (8, 2), (8, 1))


def top50_negatives(ranks, gold, is_variant, _rng):
    candidates = [int(pid) for pid in ranks[:50] if pid != gold]
    require(len(candidates) == len(set(candidates)), "Duplicate candidate in archived training top-50")
    variants, hard = [], []
    for pid in candidates:
        (variants if is_variant(pid) else hard).append(pid)
    chosen_variants = variants[:2]
    wrong = chosen_variants + hard[:7 - len(chosen_variants)]
    require(wrong, "Archived training top-50 has no eligible negative")
    # Repeat the positive as a padding sentinel. These slots never enter the loss.
    wrong.extend([gold] * (WIDTH - 1 - len(wrong)))
    return wrong, len(chosen_variants), 0


@dataclass
class PerReviewPairs:
    reviews: np.ndarray
    review_lengths: np.ndarray
    listings: np.ndarray
    listing_lengths: np.ndarray
    candidates: np.ndarray
    pad_id: int

    @cached_property
    def candidate_valid(self):
        valid = self.candidates != self.candidates[:, :1]
        valid[:, 0] = True
        return valid

    @cached_property
    def lengths(self):
        return (self.review_lengths[:, None, :] + self.listing_lengths[self.candidates, None]).reshape(-1)

    def batch(self, slots):
        width = self.candidates.shape[1]
        groups, candidate = np.divmod(slots // NUM_REVIEWS, width)
        review = slots % NUM_REVIEWS
        listing = self.candidates[groups, candidate]
        ends = self.review_lengths[groups, review]
        lengths = ends + self.listing_lengths[listing]
        positions = np.arange((int(lengths.max()) + 7) // 8 * 8)
        head = self.reviews[groups[:, None], review[:, None], positions.clip(max=self.reviews.shape[-1] - 1)]
        tail = self.listings[listing[:, None], (positions - ends[:, None]).clip(0, self.listings.shape[-1] - 1)]
        ids = np.where(positions < ends[:, None], head, np.where(positions < lengths[:, None], tail, self.pad_id))
        return PackedPairs(ids, lengths, ends)

    def forward(self, torch, model, device, dtype, slots, segments):
        pair = self.batch(slots)
        return pair.forward(torch, model, device, dtype, np.arange(len(slots)), segments)


def pretokenize(tokenizer, rows, catalog, candidates, check):
    require(candidates.ndim == 2 and len(rows) == len(candidates) > 0, "Mismatched query layouts")
    require(np.all((candidates >= 0) & (candidates < len(catalog))), "Candidate outside catalog")
    unique, index = np.unique(candidates, return_inverse=True)
    cuts = NEW_BUDGET["listing_fields"]
    listing_size = sum(cuts.values()) + len(cuts)
    require(CAP + 2 + listing_size <= COMPACT_LENGTH, "Per-review token budget exceeds 384 tokens")
    listings = np.full((len(unique), listing_size), tokenizer.pad_token_id, dtype=np.int32)
    listing_lengths = np.empty(len(unique), dtype=np.int16)
    for position, product in enumerate(unique):
        check()
        tail = listing_ids(tokenizer, catalog[product], field_limits=cuts)
        listings[position, :len(tail)] = tail
        listing_lengths[position] = len(tail)
    reviews = np.full((len(rows), NUM_REVIEWS, CAP + 2), tokenizer.pad_token_id, dtype=np.int32)
    review_lengths = np.empty((len(rows), NUM_REVIEWS), dtype=np.int16)
    clipped, clipped_queries = 0, 0
    for i, row in enumerate(rows):
        check()
        require(len(row["reviews"]) == NUM_REVIEWS, "Exactly five inference-visible reviews are required")
        n_clipped = 0
        for j, review in enumerate(row["reviews"]):
            review_ids = encode_text(tokenizer, review["text"], CAP + 1)
            n_clipped += len(review_ids) > CAP
            head = [tokenizer.cls_token_id, *review_ids[:CAP], tokenizer.sep_token_id]
            reviews[i, j, :len(head)] = head
            review_lengths[i, j] = len(head)
        clipped += n_clipped
        clipped_queries += n_clipped > 0
    packed = PerReviewPairs(reviews, review_lengths, listings, listing_lengths, index.reshape(candidates.shape),
                            tokenizer.pad_token_id)
    return packed, {"pairs": candidates.size * NUM_REVIEWS, "reviews_truncated_at_160": clipped,
                    "queries_with_any_review_truncated": clipped_queries, "unique_listings": len(unique)}


def pooled_loss(torch, raw, groups, candidate_valid=None):
    candidates = torch.logsumexp(raw.reshape(groups, WIDTH, NUM_REVIEWS).float(), dim=-1)
    if candidate_valid is not None:
        candidates = candidates.masked_fill(~candidate_valid, float("-inf"))
    target = torch.zeros(groups, device=raw.device, dtype=torch.long)
    return torch.nn.functional.cross_entropy(candidates, target), candidates


def accumulate(torch, model, device, dtype, packed, start, count, micro):
    total = torch.zeros((), device=device)
    wins = torch.zeros((), device=device)
    valid = getattr(packed, "candidate_valid", None)
    for offset in range(start, start + count, micro):
        n = min(micro, start + count - offset)
        slots = np.arange(offset * PAIRS_PER_GROUP, (offset + n) * PAIRS_PER_GROUP)
        mask = None if valid is None else torch.as_tensor(valid[offset:offset + n], device=device)
        loss, scores = pooled_loss(torch, packed.forward(torch, model, device, dtype, slots, True), n, mask)
        (loss * (n / count)).backward()
        total += loss.detach() * n
        wins += (scores[:, 0].detach() > scores[:, 1:].detach().amax(1)).sum()
    return total, wins


def probe_training(torch, model, device, tokenizer, check):
    pairs = 16 * PAIRS_PER_GROUP
    inputs = np.full((pairs, COMPACT_LENGTH), tokenizer.unk_token_id, dtype=np.int32)
    inputs[:, 0], inputs[:, -1] = tokenizer.cls_token_id, tokenizer.sep_token_id
    packed = PackedPairs(inputs, np.full(pairs, COMPACT_LENGTH, dtype=np.int16), np.full(pairs, CAP + 2, dtype=np.int16))
    trial_optimizer = torch.optim.AdamW(model.parameters(), lr=0, foreach=False)
    limit = min(18.0, torch.cuda.get_device_properties(device).total_memory / 2**30 - 2)
    model.train()
    results = []
    for effective, micro in TRAIN_CHOICES:
        check()
        trial_optimizer.zero_grad(set_to_none=True)
        trial_optimizer.state.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        entry = {"effective_groups": effective, "groups_per_batch": micro, "accumulation_steps": effective // micro}
        try:
            timings = []
            for _ in range(2):
                check()
                trial_optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)
                start = perf_counter()
                accumulate(torch, model, device, torch.bfloat16, packed, 0, effective, micro)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                trial_optimizer.step()
                torch.cuda.synchronize(device)
                timings.append(perf_counter() - start)
            reserved = torch.cuda.max_memory_reserved(device) / 2**30
            entry.update(status="fit" if reserved <= limit else "above_reserved_limit", peak_reserved_gib=reserved,
                         peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                         seconds_per_update=timings[-1], groups_per_second=effective / timings[-1])
        except torch.cuda.OutOfMemoryError:
            entry["status"] = "oom"
            gc.collect()
        results.append(entry)
        print("Per-review MiniLM train probe", json.dumps(entry), flush=True)
    del trial_optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    fits = [entry for entry in results if entry["status"] == "fit"]
    require(fits, f"No per-review configuration fit under {limit:.2f} GiB reserved")
    return {"selected": max(fits, key=lambda x: x["groups_per_second"]), "trials": results,
            "reserved_limit_gib": limit, "sequence_tokens": COMPACT_LENGTH}
