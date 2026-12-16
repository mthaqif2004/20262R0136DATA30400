"""Fixed-shape ColBERT replay and catalog caching for the frozen length pilot."""

from shutil import disk_usage
from time import perf_counter

import numpy as np

from candidate_audit import ranking_hash

from .data import atomic_write, digest, file_hash, read_json, top_indices, write_json
from .deberta_benchmark import TEST_QUERIES
from .wave3a import require


QUERY_BATCH = 8
DOC_BLOCK = 128
CATALOG_BATCH = 64
REVIEW_COUNT = 5


def safe_length(request, positions):
    length = min(request, positions // REVIEW_COUNT)
    require(length >= 32, "ColBERT position limit cannot hold the archived control")
    return length


def fixed_groups(rows, width):
    zero = {"reviews": [{"text": ""}] * REVIEW_COUNT}
    for start in range(0, len(rows), width):
        group = list(rows[start:start + width])
        count = len(group)
        yield group + [zero] * (width - count), count


def pad_catalog(catalog):
    padded = (-len(catalog)) % DOC_BLOCK
    return [*catalog, *([catalog[-1]] * padded)] if padded else catalog


def rank_fixed(torch, model, encoded, rows, actual_catalog_size, review_length, check, *, native_scores=False):
    from .late_interaction import DIM, maxsim

    docs, masks = encoded
    require(len(docs) % DOC_BLOCK == 0 and actual_catalog_size <= len(docs), "ColBERT blocks must be padded")
    result = []
    native = []
    with torch.inference_mode():
        for group, real in fixed_groups(rows, QUERY_BATCH):
            check()
            tokens, _ = model.token_vectors([r["text"] for row in group for r in row["reviews"]], query=True,
                                             precision=model.dtype, review_length=review_length)
            query = tokens.reshape(QUERY_BATCH, REVIEW_COUNT * review_length, DIM)
            blocks = [maxsim(docs[i:i + DOC_BLOCK], masks[i:i + DOC_BLOCK], query)
                      for i in range(0, len(docs), DOC_BLOCK)]
            scores = torch.cat(blocks, 1)[:real, :actual_catalog_size].cpu().numpy()
            require(np.isfinite(scores).all(), "Non-finite ColBERT scores for a real catalog row")
            for row in scores:
                ids = top_indices(row, 200)
                result.append(ids)
                if native_scores:
                    native.append(row[ids])
            if native_scores and (len(result) % 2000 == 0 or len(result) == len(rows)):
                print(f"ColBERT ranked {len(result):,}/{len(rows):,}", flush=True)
    ranking = np.asarray(result, dtype=np.int32)
    return (ranking, np.asarray(native, dtype=np.float32)) if native_scores else ranking


def catalog_embeddings(torch, model, ctx, sprint, weights, cache_root):
    import transformers
    from .late_interaction import DIM, DOC_LEN

    catalog = ctx.catalog
    padded = pad_catalog(catalog)
    footprint = len(padded) * DOC_LEN * (DIM * 2 + 1)
    identity = {"catalog_sha256": ctx.catalog_sha256, "checkpoint_sha256": weights, "version": 1,
                "torch": str(torch.__version__), "transformers": transformers.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(model.device), "dtype": str(model.dtype),
                "doc_tokens": DOC_LEN, "encode_batch": CATALOG_BATCH, "padded_rows": len(padded), "doc_block": DOC_BLOCK}
    cache_root.mkdir(parents=True, exist_ok=True)
    path = cache_root / f"catalog-{digest(identity)[:24]}.pt"
    receipt = path.with_suffix(".json")
    start = perf_counter()
    if path.is_file() and receipt.is_file():
        record = read_json(receipt)
        require(record["identity"] == identity and record["sha256"] == file_hash(path), "ColBERT catalog cache fingerprint differs")
        raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        docs, masks = raw["docs"].to(model.device), raw["masks"].to(model.device)
        del raw
        torch.cuda.synchronize(model.device)
        encode = record["cold_encode_seconds"]
        cached, persisted = True, True
        disk_seconds = 0.0
    else:
        # Use the archived document encoding kernel and full 64-row batches.
        docs, masks = model.encode_catalog(padded, check=sprint.check)
        torch.cuda.synchronize(model.device)
        encode = perf_counter() - start
        cached, persisted = False, False
        disk_start = perf_counter()
        sprint.check()
        if disk_usage(cache_root).free >= footprint * 1.2:
            raw = {"docs": docs.cpu(), "masks": masks.cpu()}
            atomic_write(path, lambda stream: torch.save(raw, stream))
            del raw
            write_json(receipt, {"identity": identity, "sha256": file_hash(path), "cold_encode_seconds": encode})
            persisted = True
        disk_seconds = perf_counter() - disk_start
    require(tuple(docs.shape) == (len(padded), DOC_LEN, DIM) and tuple(masks.shape) == (len(padded), DOC_LEN)
            and docs.dtype == model.dtype and masks.dtype == torch.bool, "ColBERT cache tensor shape or dtype differs")
    # Repeated padding documents are cropped off before ranking, so their finite values are harmless.
    return (docs, masks), {"cache_hit": cached, "persisted": persisted, "cache_path": str(path),
                            "stage_seconds": perf_counter() - start, "cold_encode_seconds": encode,
                            "cache_write_seconds": disk_seconds, "expected_binary_bytes": footprint,
                            "identity": identity}


def parity(current, archived, repeat):
    changes = np.any(current != archived, axis=1)
    return {"matches_archive_exactly": not bool(changes.any()), "archive_rank_rows_changed": int(changes.sum()),
            "current_sha256": ranking_hash(current), "archived_sha256": ranking_hash(archived),
            "repeat_sha256": ranking_hash(repeat), "fixed_batch_repeat_exact": bool(np.array_equal(current, repeat))}


def cold_projection(seconds, n, catalog, loading):
    return {"test_queries": TEST_QUERIES, "query_score_seconds": seconds * TEST_QUERIES / n,
            "catalog_encode_seconds": catalog, "checkpoint_load_seconds": loading,
            "total_seconds": seconds * TEST_QUERIES / n + catalog + loading,
            "projection_basis": "Scale timed exact query encoding and MaxSim from the pilot and add one cold catalog encode and local checkpoint load."}
