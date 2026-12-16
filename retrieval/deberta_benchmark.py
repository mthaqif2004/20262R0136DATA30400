"""Pack paired review and listing inputs and time the reranker on development."""

import json
import random
import re
from time import perf_counter

from .data import SEED, read_json, write_json


MODEL = "xpmir/cross-encoder-DeBERTav3-BCE"
REVISION = "75eefc17b67a56ea2991fce8114d8ad1ade53b5f"
PROVENANCE = {
    "model": MODEL,
    "revision": REVISION,
    "backbone": "microsoft/deberta-v3-base",
    "documented_supervised_training": "MS MARCO Passage, binary cross-entropy",
    "model_card": f"https://huggingface.co/{MODEL}",
    "training_paper": "https://arxiv.org/html/2603.03010v2",
}
REVIEW_TOKENS = 59
FIELD_TOKENS = {"title": 64, "store": 16, "features": 80, "description": 47}
MAX_LENGTH = 512
COMPACT_LENGTH = 384
TOKEN_BUDGETS = {
    MAX_LENGTH: (REVIEW_TOKENS, FIELD_TOKENS),
    COMPACT_LENGTH: (45, {"title": 64, "store": 16, "features": 52, "description": 17}),
}
TEST_QUERIES = 19_858
WORD = re.compile(r"[^\W_]+(?:[./-][^\W_]+)*")
MEASUREMENT = re.compile(
    r"""\d+(?:[.,]\d+)?\s*(?:mm|cm|inches|inch|in|ft|ml|oz|lbs?|kg|watts?|v|pack|count)\b|\d\s*["″]""",
    re.IGNORECASE,
)
COMMON = set("and are but can for from has have the this that they their was were with you your".split())


def token_budget_config(max_length):
    review_limit, field_limits = TOKEN_BUDGETS[max_length]
    return {"each_review": review_limit, "listing_fields": dict(field_limits), "special_tokens": 10}


def encode_text(tokenizer, text, limit):
    return tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=limit)


def match_words(text):
    return {w for w in WORD.findall(text.casefold()) if len(w) >= 3 and w not in COMMON}


def informative_span(text, listing_words):
    words = text.split()
    window = 24
    if len(words) <= window:
        return text
    # Overlapping windows let clues near a boundary appear with their context.
    starts = sorted(set(range(0, len(words) - window + 1, window // 2)) | {len(words) - window})
    best, best_score = text, 0
    for start in starts:
        span = " ".join(words[start:start + window])
        terms = match_words(span)
        codes = {term for term in terms if any(c.isdigit() for c in term)
                 and any(c.isalpha() for c in term)}
        numeric = any(c.isdigit() for c in span)
        score = 2 * len(terms & listing_words) + 3 * bool(MEASUREMENT.search(span))
        score += 2 * min(len(codes), 2) + numeric
        if score > best_score:
            best, best_score = span, score
    return best


def review_ids(tokenizer, row, listing_words=None, *, limit=REVIEW_TOKENS):
    separator = tokenizer.sep_token_id
    ids = [tokenizer.cls_token_id]
    for review in row["reviews"]:
        text = review["text"]
        tokens = encode_text(tokenizer, text, limit + 1)
        if listing_words is not None and len(tokens) > limit:
            tokens = encode_text(tokenizer, informative_span(text, listing_words), limit)
        ids.extend(tokens[:limit])
        ids.append(separator)
    return ids


def listing_ids(tokenizer, item, *, field_limits=FIELD_TOKENS):
    ids = []
    for field, limit in field_limits.items():
        ids.extend(encode_text(tokenizer, item[field], limit))
        ids.append(tokenizer.sep_token_id)
    return ids


def join_pair(query, listing, *, max_length=MAX_LENGTH):
    if len(query) + len(listing) > max_length:
        raise ValueError(f"A query/product pair exceeded the {max_length}-token budget")
    return query + listing


def pair_ids(tokenizer, row, item, layout, *, max_length=MAX_LENGTH):
    review_limit, field_limits = TOKEN_BUDGETS[max_length]
    listing_words = match_words(item["title"] + " " + item["features"]) if layout == "smart" else None
    return join_pair(review_ids(tokenizer, row, listing_words, limit=review_limit),
                     listing_ids(tokenizer, item, field_limits=field_limits), max_length=max_length)


def dynamic_pair_ids(tokenizer, row, item):
    """Prototype a 384-token pair and report the retained token count for each listing field."""
    review_limit, field_limits = TOKEN_BUDGETS[COMPACT_LENGTH]
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    structural = {cls, sep, tokenizer.pad_token_id}

    def content(text):
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        return [token for token in ids if token not in structural]

    query = [token for review in row["reviews"] for token in content(review["text"])[:review_limit]]
    query = query[:5 * review_limit]
    title = content(item["title"])[:field_limits["title"]]
    store = content(item["store"])[:field_limits["store"]]
    features = content(item["features"])
    description = content(item["description"])

    tail_budget = COMPACT_LENGTH - 3 - len(query) - len(title) - len(store)
    feature_count = min(len(features), field_limits["features"])
    description_count = min(len(description), field_limits["description"])
    spare = tail_budget - feature_count - description_count
    # Reserve the original caps first. Share the remaining room 2:1 and spill unused room.
    feature_count += min(len(features) - feature_count, 2 * spare // 3)
    description_count += min(len(description) - description_count, tail_budget - feature_count - description_count)
    feature_count += min(len(features) - feature_count, tail_budget - feature_count - description_count)

    listing = title + store + features[:feature_count] + description[:description_count] + [sep]
    counts = {"title": len(title), "store": len(store), "features": feature_count,
              "description": description_count}
    return join_pair([cls, *query, sep], listing, max_length=COMPACT_LENGTH), counts


def pin_model(folder):
    manifest = folder / "deberta-model.json"
    if manifest.is_file():
        record = read_json(manifest)
        if any(record.get(key) != value for key, value in PROVENANCE.items()):
            raise ValueError(f"Saved benchmark provenance differs from audited {MODEL} at {REVISION}")
        return record
    write_json(manifest, PROVENANCE)
    return PROVENANCE.copy()


def measure(torch, model, tokenizer, inputs, batch_size):
    device = next(model.parameters()).device
    groups = [inputs[i:i + batch_size] for i in range(0, len(inputs), batch_size)]

    def forward(group):
        features = tokenizer.pad({"input_ids": group}, padding=True, pad_to_multiple_of=8,
                                 return_attention_mask=True, return_tensors="pt").to(device)
        return model(**features).logits

    with torch.inference_mode():
        for group in groups[-3:]:
            forward(group)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        logits = torch.cat([forward(group) for group in groups])
        torch.cuda.synchronize()
        seconds = perf_counter() - started
        if logits.shape != (len(inputs), 1) or not torch.isfinite(logits).all():
            raise ValueError("Expected one finite score per query/product pair")
    return seconds, round(torch.cuda.max_memory_allocated() / 2**30, 3)


def benchmark(catalog, rows, shortlist, coverage, folder, batch_size):
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise SystemExit("Use the course CUDA environment for the DeBERTa benchmark.")
    record = pin_model(folder)
    print(f"Loading {record['model']} at {record['revision']}", flush=True)
    args = {"revision": record["revision"], "trust_remote_code": False, "token": False}
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, **args)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        MODEL, dtype=dtype, use_safetensors=True, **args).to("cuda").eval()
    chosen = sorted(random.Random(SEED).sample(range(len(rows)), min(40, len(rows))))
    candidate_count = min(30, shortlist.shape[1])
    results = {"model": record, "gpu": torch.cuda.get_device_name(), "dtype": str(dtype),
               "batch_size": batch_size, "torch": str(torch.__version__),
               "transformers": transformers.__version__, "sample_queries": len(chosen),
               "dev_sample_indices": chosen, "audit_source_hashes": coverage["deep_source_hashes"],
               "candidates_per_query": candidate_count, "results": {}}
    for layout in ("prefix", "smart"):
        print(f"Timing the {layout} layout", flush=True)
        started = perf_counter()
        pairs = [pair_ids(tokenizer, rows[i], catalog[j], layout)
                 for i in chosen for j in shortlist[i, :candidate_count]]
        pairs.sort(key=len)
        preparation = perf_counter() - started
        forward, vram = measure(torch, model, tokenizer, pairs, batch_size)
        pairs_per_second = len(pairs) / (preparation + forward)
        tradeoff = {}
        for depth, entry in coverage["depths"].items():
            recall = entry["extended_ensemble_recall"]
            tradeoff[depth] = {
                "dev_shortlist_recall": recall,
                "required_conversion_for_80_percent": 0.8 / recall if recall else None,
                "estimated_test_hours": round(TEST_QUERIES * int(depth) / pairs_per_second / 3600, 3),
            }
        results["results"][layout] = {
            "pairs": len(pairs), "pair_preparation_seconds": round(preparation, 3),
            "forward_seconds": round(forward, 3), "pairs_per_second": round(pairs_per_second, 2),
            "max_tokens": max(map(len, pairs)), "peak_allocated_gib": vram, "depth_tradeoff": tradeoff,
        }
    write_json(folder / "deberta-throughput.json", results)
    print("L4 throughput:", json.dumps(results), flush=True)
