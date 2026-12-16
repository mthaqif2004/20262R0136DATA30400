"""Score only the candidate pairs missing from the archived dev logits."""

import numpy as np

from .wave3b import NEW_BUDGET, PrefixTokens
from .wave3c_perreview_train import pretokenize
from .wave3c_probe_pack import packed_inference


def missing_scores(torch, state, rows, catalog, candidates, known, name, check):
    row_ids, cols = np.where(~known)
    if not len(row_ids):
        return np.empty((0, 5) if name == "minilm" else (0,), np.float32)
    tokenizer, model = state
    device = torch.device("cuda")
    model.to(device).eval()
    if name == "minilm":
        from .stage4_gpu import MINILM_BATCH

        # Encode each query review once; padded row slots are excluded from the scoring order.
        unique, inverse, counts = np.unique(row_ids, return_inverse=True, return_counts=True)
        width = int(counts.max())
        local_cols = np.arange(len(row_ids)) - np.repeat(np.cumsum(counts) - counts, counts)
        ragged = np.repeat(candidates[unique, :1], width, axis=1)
        ragged[inverse, local_cols] = candidates[row_ids, cols]
        packed, _ = pretokenize(tokenizer, [rows[q] for q in unique], catalog, ragged, check)
        slots = ((inverse * width + local_cols)[:, None] * 5 + np.arange(5)).ravel()

        class SelectedPairs:
            lengths = packed.lengths[slots]

            def forward(self, torch, model, device, dtype, indices, segments):
                return packed.forward(torch, model, device, dtype, slots[indices], segments)

        result, _ = packed_inference(torch, model, device, torch.bfloat16, SelectedPairs(), MINILM_BATCH, check, segments=True)
        return result.reshape(-1, 5)

    from .deberta_recovery import logits

    cache = PrefixTokens(tokenizer, rows, catalog, NEW_BUDGET)
    items = candidates[row_ids, cols]
    lengths = [len(cache.review(int(q))) + len(cache.listing(int(pid))) for q, pid in zip(row_ids, items, strict=True)]
    order = np.argsort(lengths, kind="stable")
    result = np.empty(len(order), np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 16):
            check()
            idx = order[start:start+16]
            texts = [cache.pair(int(row_ids[i]), int(items[i])) for i in idx]
            result[idx] = logits(model, tokenizer, device, torch.bfloat16, texts).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Non-finite new DeBERTa scores")
    return result
