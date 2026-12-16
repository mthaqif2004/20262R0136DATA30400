"""Train the pinned ColBERT encoder with one positive and refreshed hard negatives."""

import json
import math
import random
from time import perf_counter

from .data import SEED, atomic_write, file_hash, read_json, write_json
from .product_clues import clues, overlap, title_words


HARD_NEGATIVES = 4
MIXED_NEGATIVES = {"global": 2, "variant": 2, "random": 2}


def training_groups(rows, item_indices, negatives, count):
    if len(rows) != len(negatives) or not 1 <= count <= len(rows):
        raise ValueError("Training groups must be sampled from the supplied training negative pool")
    result = []
    for index in random.Random(SEED).sample(range(len(rows)), count):
        positive = item_indices[rows[index]["item_id"]]
        hard = [int(pid) for pid in negatives[index, :HARD_NEGATIVES]]
        if len(set(hard)) != HARD_NEGATIVES or positive in hard:
            raise ValueError("Expected four distinct refreshed negatives per group")
        result.append((index, [positive, *hard]))
    return result


def grouped_maxsim(documents, mask, queries):
    """Score each query's own positive and negatives using the inference MaxSim reduction."""
    import torch

    groups, candidates, tokens, dim = documents.shape
    similarities = documents.reshape(groups, candidates * tokens, dim) @ queries.transpose(1, 2)
    similarities = similarities.reshape(groups, candidates, tokens, queries.shape[1])
    return similarities.masked_fill(~mask[..., None], float("-inf")).amax(2).sum(-1, dtype=torch.float32) / 5


def mixed_examples(project, rows, ranks, count):
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def listing(pid):
        product = project.catalog[pid]
        return title_words(product["title"]), clues(f'{product["title"]} {product["features"]}')

    rng = random.Random(SEED + 1)
    examples, genuine = [], 0
    for i in random.Random(SEED).sample(range(len(rows)), count):
        positive = project.items[rows[i]["item_id"]]
        global_ids, variant_ids, lexical_ids = (r[i] for r in ranks)
        global_hard = [int(pid) for pid in global_ids if pid != positive][:MIXED_NEGATIVES["global"]]
        chosen = {positive, *global_hard}
        title, identifiers = listing(positive)
        nearby = list(dict.fromkeys(int(pid) for pid in (*variant_ids, *lexical_ids, *global_ids) if pid not in chosen))
        variants = []
        for pid in nearby:
            other_title, other_identifiers = listing(pid)
            shared = len(title & other_title)
            if shared >= 2 and 2 * shared >= min(len(title), len(other_title)) and overlap(identifiers, other_identifiers)[1]:
                variants.append(pid)
                if len(variants) == MIXED_NEGATIVES["variant"]:
                    break
        genuine += len(variants)
        if len(variants) < MIXED_NEGATIVES["variant"]:
            fallback = [pid for pid in nearby if pid not in variants]
            variants.extend(fallback[:MIXED_NEGATIVES["variant"] - len(variants)])
        forbidden = set(nearby) | chosen
        if len(forbidden) + MIXED_NEGATIVES["random"] > len(project.catalog):
            raise ValueError("Catalog is too small to draw disjoint random negatives")
        random_catalog = []
        while len(random_catalog) < MIXED_NEGATIVES["random"]:
            pid = rng.randrange(len(project.catalog))
            if pid not in forbidden:
                forbidden.add(pid)
                random_catalog.append(pid)
        products = [positive, *global_hard, *variants, *random_catalog]
        if len(set(products)) != 1 + sum(MIXED_NEGATIVES.values()):
            raise ValueError("Expected six distinct mixed negatives outside the gold product")
        examples.append((i, products))
    return examples, {"verified_variant_slots": genuine,
                      "variant_slots_filled_by_other_ranked_negatives": count * MIXED_NEGATIVES["variant"] - genuine}


def add_in_batch_scores(scores, documents, mask, queries, product_ids):
    import torch

    groups = product_ids.shape[0]
    other_positives = grouped_maxsim(documents[:, 0].unsqueeze(0).expand(groups, -1, -1, -1),
                                    mask[:, 0].unsqueeze(0).expand(groups, -1, -1), queries)
    duplicates = (product_ids[:, :, None] == product_ids[:, 0][None, None, :]).any(1)
    return torch.cat((scores, other_positives.masked_fill(duplicates, float("-inf"))), dim=1)


def fit(project, rows, examples, settings, directory, device, precision, *, before_batch=None, on_update=None):
    import torch
    import torch.nn.functional as F
    from transformers import get_linear_schedule_with_warmup

    from .late_interaction import ColBERT, DIM, DOC_LEN, REVIEW_LEN
    from .neural import batches, document, seed_all

    manifest = directory / "training.json"
    weights = directory / "weights.pt"
    if manifest.is_file():
        previous = read_json(manifest)
        if previous["settings"] != settings or file_hash(weights) != previous["weights_sha256"]:
            raise ValueError("Saved ColBERT pilot checkpoint or training settings differ")
        print("Reusing the completed ColBERT fine-tuning checkpoint", flush=True)
        return previous, None

    started = perf_counter()
    seed_all(SEED)
    model = ColBERT(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, settings["warmup_steps"], settings["steps"])
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    history = []
    width = len(examples[0][1])
    mixed = settings.get("in_batch_negatives", False)
    loss_sum = margin_sum = wins = seen = skipped = 0
    print("ColBERT fine-tune settings:", json.dumps(settings), flush=True)
    for step, batch in enumerate(batches(examples, settings["groups_per_batch"]), 1):
        if before_batch is not None:
            before_batch()
        optimizer.zero_grad(set_to_none=True)
        reviews = [review["text"] for index, _ in batch for review in rows[index]["reviews"]]
        products = [document(project.catalog[pid]) for _, pids in batch for pid in pids]
        queries, _ = model.token_vectors(reviews, query=True, precision=precision)
        docs, mask = model.token_vectors(products, query=False, precision=precision)
        shape = (len(batch), width, DOC_LEN)
        docs = docs.reshape(*shape, DIM)
        mask = mask.reshape(shape)
        queries = queries.reshape(len(batch), 5 * REVIEW_LEN, DIM)
        scores = grouped_maxsim(docs, mask, queries)
        if mixed and len(batch) > 1:
            product_ids = torch.tensor([pids for _, pids in batch], dtype=torch.long, device=device)
            scores = add_in_batch_scores(scores, docs, mask, queries, product_ids)
        target = torch.zeros(len(batch), dtype=torch.long, device=device)
        loss = F.cross_entropy(scores, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            schedule.step()
        else:
            skipped += 1
        if on_update is not None:
            on_update(step, model)

        scores = scores.detach()
        loss_sum += loss.detach().item() * len(batch)
        negatives = scores[:, 1:]
        if mixed:
            available = torch.isfinite(negatives)
            mean_negative = negatives.masked_fill(~available, 0).sum(1) / available.sum(1)
        else:
            mean_negative = negatives.mean(1)
        margin_sum += (scores[:, 0] - mean_negative).sum().item()
        wins += (scores[:, 0] > scores[:, 1:].amax(1)).sum().item()
        seen += len(batch)
        if step == 1 or step % 50 == 0 or step == settings["steps"]:
            gradient = norm.item()
            entry = {"step": step, "loss": loss_sum / seen, "mean_positive_margin": margin_sum / seen,
                     "positive_top1": wins / seen, "next_lr": schedule.get_last_lr()[0],
                     "grad_norm": gradient if math.isfinite(gradient) else None,
                     "skipped_updates": skipped, "seconds": round(perf_counter() - started, 2)}
            print("ColBERT fine-tune training:", json.dumps(entry), flush=True)
            history.append(entry)
            loss_sum = margin_sum = wins = seen = 0

    atomic_write(weights, lambda output: torch.save(model.state_dict(), output))
    result = {"settings": settings, "weights_sha256": file_hash(weights), "history": history,
              "seconds": round(perf_counter() - started, 2)}
    write_json(manifest, result)
    return result, model.eval()
