"""Nested routing, sparse ELECTRA scoring, and fixed-depth cascade comparisons."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from reranking_upgrade import order
from .data import atomic_write, digest, file_hash
from .score_blend import query_zscore
from .stage4_cpu import head_features
from .wave3a import require
from .wave3b_cache import fold_indices
from .wave3c_probe import count_hits
from .wave3c_shipping_audit import fit_rank, relative
from .wave4c_text import CONTEXT_DEPTH


ROUTES = {"electra20": (0, 20), "electra25": (0, 25), "deberta15_electra12": (15, 12),
          "deberta20_electra10": (20, 10)}
SHARD = 8192
TEST_N = 19858
TIME_CAP = 138.
REFERENCE = {"pilot_oof": (379, 379), "confirmation": (1082, 1062),
             "pooled_dev": (1461, 1441), "all_dev_5fold_cv": (1477, 1453)}


@dataclass
class Route:
    name: str
    rows: np.ndarray
    fit_size: int
    chosen: np.ndarray
    margins: np.ndarray


def build_routes(ctx, x, slots, *, fit=fit_rank):
    labels = slots == ctx.gold[:, None]
    require(x.shape[:2] == slots.shape and np.array_equal(np.sort(np.r_[ctx.pilot, ctx.confirmation]), np.arange(len(x))),
            "Mismatched dev split or stage-one features")
    output, pilot_predictions = [], np.empty(labels.shape)

    def create(name, train, held, fit_scores, held_scores):
        require(not np.intersect1d(train, held).size, "Stage-one fit and held groups overlap")
        merged = np.concatenate((fit_scores, held_scores))
        chosen = np.argsort(-merged, axis=1, kind="stable")[:, :25]
        output.append(Route(name, np.r_[train, held], len(train), chosen, np.take_along_axis(merged, chosen, axis=1)))

    for mode, rows in (("pilot", ctx.pilot), ("all_dev", np.arange(len(x)))):
        for fold, (train, held) in enumerate(fold_indices(rows, 5), 1):
            nested = np.empty(labels.shape)
            for inner_train, inner_held in fold_indices(train, 5):
                require(not np.intersect1d(np.r_[inner_train, inner_held], held).size, "Outer-held query entered Stage-1 fitting")
                nested[inner_held] = fit(x, labels, inner_train, inner_held)
            pred = fit(x, labels, train, held)
            create(f"{mode}_{fold}", train, held, nested[train], pred)
            if mode == "pilot":
                pilot_predictions[held] = pred
            print(f"Stage 1 route {mode} {fold}/5", flush=True)
    create("confirmation", ctx.pilot, ctx.confirmation, pilot_predictions[ctx.pilot],
           fit(x, labels, ctx.pilot, ctx.confirmation))
    return output


def routing_receipt(path, ctx, x, slots, identity, resume):
    token = digest(identity)
    if resume and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            require(str(saved["identity"]) == token, "Saved routing uses different inputs")
            return [Route(str(name), saved[f"r{i}"], int(saved[f"n{i}"]), saved[f"c{i}"], saved[f"s{i}"])
                    for i, name in enumerate(saved["routes"])]
    routes = build_routes(ctx, x, slots)
    entries = {}
    for i, route in enumerate(routes):
        entries.update({f"r{i}": route.rows, f"n{i}": route.fit_size, f"c{i}": route.chosen, f"s{i}": route.margins})
    atomic_write(path, lambda f: np.savez_compressed(f, identity=token, routes=[r.name for r in routes], **entries))
    return routes


def requests(packer, rows, slots, routes):
    """Deduplicate only when query, product and encoded DIFF header are identical."""
    queries = [packer.query(row) for row in rows]
    keys, lookup, mappings = [], {}, []
    for route in routes:
        alignment = np.empty(route.chosen.shape, np.int32)
        for i, (q, products) in enumerate(zip(route.rows, slots[route.rows[:, None], route.chosen], strict=True)):
            headers = packer.headers(products, products[:CONTEXT_DEPTH])
            for j, (product, header) in enumerate(zip(products, headers, strict=True)):
                key = (int(q), int(product), header)
                if key not in lookup:
                    lookup[key] = len(keys)
                    keys.append(key)
                alignment[i, j] = lookup[key]
        mappings.append(alignment)
    return queries, keys, mappings


def score(torch, model, packer, queries, keys, output, identity, resume):
    device = next(model.parameters()).device
    total = len(keys)
    token = digest({"identity": identity, "score_keys": digest(keys)})
    result = np.empty(total, dtype=np.float32)
    timing = {"packing_seconds": 0., "scoring_seconds": 0., "pairs": total, "padded_tokens": 0}
    model.eval()
    for start in range(0, total, SHARD):
        end = min(total, start + SHARD)
        path = output / "score_shards" / f"{start:07d}.npz"
        if resume and path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                values = saved["logits"]
                require(str(saved["identity"]) == token and values.shape == (end - start,) and np.isfinite(values).all(),
                        "Saved ELECTRA score shard uses different inputs")
                result[start:end] = values
                for key in ("packing_seconds", "scoring_seconds", "padded_tokens"):
                    timing[key] += float(saved[key])
        else:
            started = perf_counter()
            block = packer.packed([(queries[q], p, header) for q, p, header in keys[start:end]])
            packing = perf_counter() - started
            batches = np.argsort(block.lengths, kind="stable")
            width, padded = 16, 0
            torch.cuda.synchronize(device)
            started = perf_counter()
            with torch.inference_mode():
                for offset in range(0, len(batches), width):
                    batch = batches[offset:offset + width]
                    result[start + batch] = block.forward(torch, model, device, torch.float16, batch, segments=True).cpu().numpy()
                    padded += len(batch) * ((int(block.lengths[batch[-1]]) + 7) // 8 * 8)
            torch.cuda.synchronize(device)
            scoring = perf_counter() - started
            require(np.isfinite(result[start:end]).all(), "Non-finite ELECTRA dev scores")
            values = {"packing_seconds": packing, "scoring_seconds": scoring, "padded_tokens": padded}
            atomic_write(path, lambda f: np.savez_compressed(f, identity=token, logits=result[start:end], **values))
            for key, v in values.items():
                timing[key] += v
        print(f"ELECTRA dev inputs {end:,}/{total:,}", flush=True)
    timing.update(batch_size=16, mean_padded_tokens=timing["padded_tokens"] / total,
                  pairs_per_second=total / timing["scoring_seconds"])
    return result, timing


def masked_columns(raw, depth, width):
    available = raw[:, :depth]
    parts = np.stack((available, *relative(available), query_zscore(available)), axis=-1)
    filled = np.full((len(raw), width, parts.shape[-1]), np.nan)
    filled[:, :depth] = parts
    presence = np.broadcast_to(np.arange(width) < depth, filled.shape[:2])[..., None]
    return np.concatenate((filled, presence), axis=-1)


def evaluate(ctx, x, slots, db, routes, electra, *, fit=fit_rank):
    methods = {name: {mode: np.full((len(slots), 10), -1, dtype=np.int32) for mode in ("pilot", "all_dev")}
               for name in ROUTES}
    for route, e in zip(routes, electra, strict=True):
        split = route.fit_size
        rows, selected = route.rows, route.chosen
        require(len(rows) == len(set(rows)) and e.shape == selected.shape and np.isfinite(e).all(), "Misaligned fold logits")
        mode = "all_dev" if route.name.startswith("all_dev") else "pilot"
        for name, (d_depth, e_depth) in ROUTES.items():
            width = max(d_depth, e_depth)
            picks = selected[:, :width]
            products = slots[rows[:, None], picks]
            base = x[rows[:, None], picks]
            s1 = route.margins[:, :width]
            if d_depth:
                d = db[rows[:, None], picks]
                design = np.concatenate((base, s1[..., None], np.stack(relative(s1), axis=-1),
                                         masked_columns(d, d_depth, width), masked_columns(e, e_depth, width)), axis=-1)
            else:
                design = head_features(base, s1, e[:, :e_depth])
            labels = products == ctx.gold[rows, None]
            held = rows[split:]
            margins = fit(design, labels, np.arange(split), np.arange(split, len(rows)))
            dest = methods[name][mode]
            require((dest[held] == -1).all(), "Duplicate held query in cascade evaluation")
            dest[held] = order(products[split:], margins)[:, :10]
        print(f"Evaluated {route.name}", flush=True)
    result = {}
    for name, split in methods.items():
        require(all((value >= 0).all() for value in split.values()), "Missing held predictions")
        result[name] = {key: count_hits(split[mode][ix], ctx.gold[ix], (10,))["10"]
                        for key, mode, ix in (("pilot_oof", "pilot", ctx.pilot),
                        ("confirmation", "pilot", ctx.confirmation), ("pooled_dev", "pilot", slice(None)),
                        ("all_dev_5fold_cv", "all_dev", slice(None)))}
        for key, entry in result[name].items():
            b, locked = REFERENCE[key]
            entry.update(delta_hits_vs_wave4b=entry["hits"] - b, delta_hits_vs_locked=entry["hits"] - locked)
    return result


def runtime(timing, inherited_seconds, diff_build_seconds, routed_pairs):
    # Same-rate T4 proxy for ELECTRA and Wave 4B retrieval. DeBERTa uses measured L4 scaling.
    upstream = 57.83 + inherited_seconds / 60
    e_per_depth = TEST_N / timing["pairs"] * (timing["packing_seconds"] + timing["scoring_seconds"]) / 60
    diff = TEST_N / routed_pairs * diff_build_seconds * 25 / 60
    return {name: {"projected_minutes": upstream + 2.038 * d + e_per_depth * e + diff,
                   "projected_electra_minutes": e_per_depth * e, "diff_preparation_minutes": diff,
                   "within_138_min": upstream + 2.038 * d + e_per_depth * e + diff <= TIME_CAP}
            for name, (d, e) in ROUTES.items()}


def export_logits(path, ids, slots, routes, scores, weights_sha):
    width, n = routes[0].chosen.shape[1], len(ids)
    content = {"ids": ids, "weights_sha256": weights_sha}
    for mode in ("all_dev", "pilot"):
        chosen = np.full((n, width), -1, dtype=np.int32)
        raw = np.full((n, width), np.nan, dtype=np.float32)
        for route, logits in zip(routes, scores, strict=True):
            if route.name.startswith("all_dev") != (mode == "all_dev"):
                continue
            rows = route.rows[route.fit_size:]
            chosen[rows] = slots[rows[:, None], route.chosen[route.fit_size:]]
            raw[rows] = logits[route.fit_size:]
        require(np.isfinite(raw).all() and (chosen >= 0).all(), "Incomplete distillation teacher logits")
        if mode == "all_dev":
            content.update(candidates=chosen, logits=raw)
        else:
            content.update(pilot_confirmation_candidates=chosen, pilot_confirmation_logits=raw)
    for route, logits in zip(routes, scores, strict=True):
        content[f"{route.name}_query_rows"] = route.rows
        content[f"{route.name}_fit_size"] = route.fit_size
        content[f"{route.name}_logits"] = logits
        content[f"{route.name}_candidates"] = slots[route.rows[:, None], route.chosen]
    atomic_write(path, lambda f: np.savez_compressed(f, **content))
    return file_hash(path)
