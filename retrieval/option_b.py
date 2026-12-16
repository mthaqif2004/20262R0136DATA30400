"""Bounded BGE experiment on the existing training/dev allowlists."""

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from candidate_audit import ranking_hash
from .data import SEED, atomic_write, file_hash, read_json, top_indices
from .deberta_benchmark import TEST_QUERIES
from .stage4_assets import LOCKED_FILES, checked_files
from .wave3a import BudgetReached, Native, require, utc_now, weighted_rrf
from .wave3b import NAMES, WEIGHTS, NEGATIVES, VARIANTS
from .wave3b_cache import mining_identity, restore_groups
from .wave3b_checkpoint import Wave3BSprint
from .wave3c_perreview_electra import MINILM_RUN, minilm_cache
from .wave3c_probe import A, B, cache_inputs, count_hits
from .wave3c_shipping_audit import evaluate, neural_features, relative


MODEL = "BAAI/bge-large-en-v1.5"
REVISION = "d4532f2586b716fbde44bc9fb1c5f4e4e0f590cb"
SHA = "45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7"
# The English training-source disclosure for this exact release is incomplete.
PROVENANCE_CLEARED = False
DEPTH = 200
TEMPERATURE = .05
REVIEW_TOKENS, LISTING_TOKENS = 96, 320
DOC_BATCH, QUERY_BATCH = 32, 8
BASELINE_SECONDS = 7123.961422072


class Sprint(Wave3BSprint):
    run_name = "Option B BGE"


def review_pool(torch, vectors):
    return torch.nn.functional.normalize(vectors.reshape(-1, 5, vectors.shape[-1]).mean(1), dim=-1)


def contrastive(torch, queries, docs, positive):
    return torch.nn.functional.cross_entropy((queries.float() @ docs.float().T) / TEMPERATURE, positive)


def load_encoder(torch, offline):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    path = Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=offline,
        allow_patterns=["config.json", "*token*.json", "vocab.txt", "model.safetensors"]))
    require(file_hash(path / "model.safetensors") == SHA, "BGE checkpoint SHA-256 differs")
    model, report = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
        use_safetensors=True, add_pooling_layer=False, output_loading_info=True, dtype=torch.float32)
    require(model.config.model_type == "bert" and model.config.hidden_size == 1024
            and model.config.max_position_embeddings >= LISTING_TOKENS and not any(report.get(k) for k in
             ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors")), "Unexpected BGE backbone load/schema")
    harmless = {"embeddings.position_ids", "pooler.dense.weight", "pooler.dense.bias"}
    require(set(report.get("unexpected_keys") or ()) <= harmless, "Unexpected BGE weight tensors")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    print("BGE weights verified", REVISION, SHA, flush=True)
    return model.to("cuda"), tokenizer


def encode(torch, model, tokens):
    device = next(model.parameters()).device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        hidden = model(**tokens.to(device)).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(hidden.float(), dim=-1)


def text_tokens(tokenizer, texts, cap, *, fixed):
    return tokenizer(texts, padding="max_length" if fixed else True, truncation=True, max_length=cap, return_tensors="pt")


def train_batch(torch, model, tokenizer, ctx, groups, *, fixed=False):
    from .neural import document

    pool = list(dict.fromkeys(pid for _, pids in groups for pid in pids))
    positions = {pid: i for i, pid in enumerate(pool)}
    reviews = [r["text"] for i, _ in groups for r in ctx.train[i]["reviews"]]
    q = review_pool(torch, encode(torch, model, text_tokens(tokenizer, reviews, REVIEW_TOKENS, fixed=fixed)))
    d = encode(torch, model, text_tokens(tokenizer, [document(ctx.project.catalog[pid]) for pid in pool], LISTING_TOKENS, fixed=fixed))
    positive = torch.as_tensor([positions[pids[0]] for _, pids in groups], device=q.device)
    return contrastive(torch, q, d, positive)


def clear_cuda(torch):
    gc.collect()
    torch.cuda.empty_cache()


def train_epoch(torch, model, tokenizer, ctx, groups, sprint):
    from transformers import get_linear_schedule_with_warmup
    from .neural import seed_all

    # Include AdamW state in the probe. The zero-LR updates leave model parameters unchanged.
    model.train()
    trials = []
    for ckpt in (False, True):
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for batch in (8, 12, 16):
            sprint.check()
            opt = torch.optim.AdamW(model.parameters(), lr=0, fused=True)
            torch.cuda.reset_peak_memory_stats()
            result = {"batch_size": batch, "gradient_checkpointing": ckpt}
            try:
                for _ in range(2):
                    sprint.check()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    started = perf_counter()
                    train_batch(torch, model, tokenizer, ctx, groups[:batch], fixed=True).backward()
                    opt.step()
                    torch.cuda.synchronize()
                seconds = perf_counter() - started
                gib = torch.cuda.max_memory_reserved() / 2**30
                result.update(status="fit" if gib < 18 else "over_limit", peak_reserved_gib=gib,
                              groups_per_second=batch / seconds)
            except torch.cuda.OutOfMemoryError:
                result["status"] = "oom"
            finally:
                del opt
                model.zero_grad(set_to_none=True)
                clear_cuda(torch)
            trials.append(result)
            print("BGE training probe", json.dumps(result), flush=True)
        if any(t["status"] == "fit" for t in trials):
            break
    fits = [t for t in trials if t["status"] == "fit"]
    require(fits, "No BGE training probe fit under 18 GiB")
    choice = max(fits, key=lambda t: t["groups_per_second"])
    sprint.report["training_probe"] = {"selected": choice, "trials": trials}
    if not choice["gradient_checkpointing"]:
        model.gradient_checkpointing_disable()
    batch = choice["batch_size"]
    estimate = len(groups) / choice["groups_per_second"]
    if estimate + 20 * 60 > sprint.deadline - perf_counter():
        raise BudgetReached(f"Fixed-length throughput projects {estimate / 60:.1f} minutes for training; 20 minutes are reserved for dev")
    seed_all(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    updates = (len(groups) + batch - 1) // batch
    schedule = get_linear_schedule_with_warmup(opt, updates // 20, updates)
    first = perf_counter()
    for step, offset in enumerate(range(0, len(groups), batch), 1):
        sprint.check()
        if step > 20 and perf_counter() + 20 * 60 >= sprint.deadline:
            raise BudgetReached("BGE epoch did not finish within the training timebox")
        opt.zero_grad(set_to_none=True)
        loss = train_batch(torch, model, tokenizer, ctx, groups[offset:offset + batch])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 50 == 0 or step == updates:
            print(f"BGE update {step}/{updates} loss={float(loss.detach()):.4f} seconds/update={(perf_counter()-first)/step:.3f}", flush=True)
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    return {"updates": updates, "groups": len(groups), "learning_rate": 1e-5, "temperature": TEMPERATURE}


def padded_batches(rows, width):
    for offset in range(0, len(rows), width):
        values = rows[offset:offset + width]
        live = len(values)
        yield values + [values[-1]] * (width - live), live


def rank_dev(torch, model, tokenizer, catalog, dev, check):
    from .neural import document

    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        start = perf_counter()
        docs = torch.empty((len(catalog), model.config.hidden_size), dtype=torch.float32, device=device)
        offset = 0
        for group, real in padded_batches(catalog, DOC_BATCH):
            check()
            docs[offset:offset + real] = encode(torch, model, text_tokens(tokenizer, [document(p) for p in group], LISTING_TOKENS, fixed=True))[:real]
            offset += real
            if offset % 3200 == 0:
                print(f"BGE catalog {offset:,}/{len(catalog):,}", flush=True)
        torch.cuda.synchronize()
        catalog_seconds = perf_counter() - start
        start = perf_counter()
        order = sorted(range(len(dev)), key=lambda i: dev[i]["query_id"])
        ranks, scores = [], []
        for group, real in padded_batches([dev[i] for i in order], QUERY_BATCH):
            check()
            texts = [r["text"] for row in group for r in row["reviews"]]
            q = review_pool(torch, encode(torch, model, text_tokens(tokenizer, texts, REVIEW_TOKENS, fixed=True)))
            values = (q @ docs.T)[:real].cpu().numpy()
            for row in values:
                rank = top_indices(row, DEPTH)
                ranks.append(rank)
                scores.append(row[rank])
        elapsed = perf_counter() - start
    reverse = np.argsort(order)
    return Native(np.asarray(ranks, np.int32)[reverse], np.asarray(scores, np.float32)[reverse]), {
        "catalog_seconds": catalog_seconds, "dev_query_seconds": elapsed,
        "projected_test_seconds": catalog_seconds + elapsed * TEST_QUERIES / len(dev)}


def fusion_choice(sources, bge, incumbent, pilot, gold):
    old = tuple(sources[name].ranks for name in NAMES)
    trials = [(tuple(WEIGHTS), 0.)] + [(tuple(WEIGHTS), w) for w in (.5, 1., 1.5, 2., 3.)]
    for i in range(len(WEIGHTS)):
        scaled = tuple(w * (.75 if j == i else 1.) for j, w in enumerate(WEIGHTS))
        trials.extend((scaled, w) for w in (1., 2.))
    pilot_ranks = (*[x[pilot] for x in old], bge.ranks[pilot])
    records = []
    for weights, bge_w in trials:
        rows = weighted_rrf(pilot_ranks, (*weights, bge_w), depth=100) if bge_w else incumbent[pilot, :100]
        hits = count_hits(rows, gold[pilot], (50, 100))
        records.append((hits["50"]["hits"], hits["100"]["hits"], -bge_w, weights, bge_w))
    _, _, _, weights, w = max(records)
    fused = weighted_rrf((*old, bge.ranks), (*weights, w), depth=100) if w else incumbent[:, :100]
    return fused, (*weights, w), count_hits(fused[pilot], gold[pilot], (50,))["50"]["hits"] > count_hits(incumbent[pilot], gold[pilot], (50,))["50"]["hits"]


def aligned_cache(old, values, new):
    result = np.zeros((*new.shape, *values.shape[2:]), dtype=values.dtype)
    known = np.zeros(new.shape, dtype=bool)
    for i, ranks in enumerate(old):
        lookup = {int(pid): j for j, pid in enumerate(ranks)}
        cols = [(j, lookup[int(pid)]) for j, pid in enumerate(new[i]) if int(pid) in lookup]
        for dest, source in cols:
            known[i, dest], result[i, dest] = True, values[i, source]
    return result, known


def cascade_delta(ctx, slots, bge, static, mini, deberta, check):
    rank, known = aligned_cache(bge.ranks, np.broadcast_to(np.arange(1, bge.ranks.shape[1]+1), bge.ranks.shape), slots)
    raw, _ = aligned_cache(bge.ranks, bge.scores, slots)
    z, _ = aligned_cache(bge.ranks, (bge.scores - bge.scores.mean(1, keepdims=True)) /
                         np.maximum(bge.scores.std(1, keepdims=True), 1e-12), slots)
    features = np.concatenate((static, neural_features(mini), rank[..., None], raw[..., None], z[..., None], known[..., None]), axis=-1)
    return evaluate(ctx, features, slots, deberta=deberta, depths=(30,), check=check)["lightgbm@30"]


def split_metrics(ctx, orders, depths):
    return {name: count_hits(orders[indices], ctx.gold[indices], depths) for name, indices in
            (("pilot", ctx.pilot), ("confirmation", ctx.confirmation), ("pooled_dev", slice(None)))}


def run(args, sprint):
    import torch
    from .neural import seed_all

    with sprint.stage("preflight.approved_checkpoint_and_cached_groups"):
        require(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported(), "Expected an NVIDIA L4 with BF16")
        ctx, _, b, incumbent, sources, old_deberta, _, _, pool = cache_inputs()
        ctx.conf = ctx.confirmation
        receipt = b["mining"]
        groups = restore_groups(B, receipt, ctx, mining_identity(ctx, WEIGHTS, NEGATIVES, VARIANTS))
        require(groups is not None and len(groups) == 16000, "The saved Wave 3B mining-pairs.npz is required; no re-mining")
        require(receipt["training_pool_sha256"] == ranking_hash(pool), "Training ranks disagree with saved groups")
        del pool
        minilm_cache(ctx, incumbent, MINILM_RUN)
        with np.load(MINILM_RUN / "perreview_minilm/dev-per-review-scores-at100.npz", allow_pickle=False) as pack:
            old_mini = pack["logits"]
        seed_all(SEED)
        started = perf_counter()
        model, tokenizer = load_encoder(torch, args.offline)
        torch.cuda.synchronize()
        model_load_seconds = perf_counter() - started
    with sprint.stage("train_bge"):
        training = train_epoch(torch, model, tokenizer, ctx, groups, sprint)
        target = sprint.output / "bge/weights.pt"
        atomic_write(target, lambda f: torch.save(model.state_dict(), f))
        model.config.save_pretrained(target.parent)
        tokenizer.save_pretrained(target.parent)
        sprint.report["training"] = {**training, "path": str(target), "sha256": file_hash(target), "pinned_base_sha256": SHA}
    with sprint.stage("score_dev_top200"):
        bge, timing = rank_dev(torch, model, tokenizer, ctx.project.catalog, ctx.dev, sprint.check)
        del model, tokenizer
        clear_cuda(torch)
        ids = [row["query_id"] for row in ctx.dev]
        atomic_write(sprint.output / "bge/dev-ranks.npz", lambda f: np.savez_compressed(f, ids=ids, ranking=bge.ranks,
                     native_scores=bge.scores, ranking_sha256=ranking_hash(bge.ranks)))
        sprint.report["retrieval"] = {"bge": split_metrics(ctx, bge.ranks, (10, 50)), "contriever_v3": split_metrics(ctx, sources[NAMES[1]].ranks, (10, 50)), **timing}
    with sprint.stage("pilot_fusion_gate"):
        fused, weights, passed = fusion_choice(sources, bge, incumbent, ctx.pilot, ctx.gold)
        sprint.report["fusion"] = {"weights": weights, "pilot_at50_improved": passed,
            "incumbent": split_metrics(ctx, incumbent, (50, 100)), "trial": split_metrics(ctx, fused, (50, 100))}
        print("BGE pilot fusion gate", json.dumps(sprint.report["fusion"]), flush=True)
    if passed:
        score_delta(torch, ctx, incumbent, fused, sources, bge, old_mini, old_deberta, args, sprint)
    projected = BASELINE_SECONDS + model_load_seconds + timing["projected_test_seconds"]
    if passed:
        projected += max(0., sprint.report["cascade"]["feature_seconds"] * TEST_QUERIES / len(ctx.dev) - 303.853)
    sprint.report["stage4_projection"] = {"seconds": projected, "within_135_minutes": projected <= 8100,
        "bge_checkpoint_load_seconds": model_load_seconds,
        "scope": "Measured Run 1 baseline plus BGE loading, encoding, retrieval and any positive CPU feature delta. Fresh test inference scores all required neural pairs. Downloads and CPU head deltas are unmeasured."}


def score_delta(torch, ctx, incumbent, fused, sources, bge, old_mini, old_deberta, args, sprint):
    from .option_b_delta import missing_scores
    from .stage4_gpu import model_snapshots, classifier
    from .wave3c_promotion import build_features
    from tokenizers import Tokenizer

    with sprint.stage("cascade_delta"):
        assets = args.assets
        checked_files(assets, {name: LOCKED_FILES[name] for name in ("perreview-minilm.pt", "wave3b-deberta.pt", "feature-tokenizer.json")})
        slots, catalog = fused[:, :50], ctx.project.catalog
        mini, mk = aligned_cache(incumbent[:, :100], old_mini, slots)
        db, dk = aligned_cache(incumbent[:, :50], old_deberta, slots)
        snapshots = model_snapshots(args.offline)
        for name, values, known, filename in (("minilm", mini, mk, "perreview-minilm.pt"), ("deberta", db, dk, "wave3b-deberta.pt")):
            state = classifier(torch, snapshots[name], assets / filename)
            values[~known] = missing_scores(torch, state, ctx.dev, catalog, slots, known, name, sprint.check)
            del state
            clear_cuda(torch)
            print(f"{name} reused {int(known.sum()):,} pairs, scored {int((~known).sum()):,} new pairs", flush=True)
        tokenizer = Tokenizer.from_file(str(assets / "feature-tokenizer.json"))
        tokenizer.no_truncation()
        start = perf_counter()
        static, _, _, _ = build_features(ctx.dev, slots, sources, catalog, tokenizer, check=sprint.check, allow_outside_union=True)
        elapsed = perf_counter() - start
        result = cascade_delta(ctx, slots, bge, static, mini, db, sprint.check)
        sprint.report["cascade"] = {"recall_at10": result, "baseline_all_dev_hits": 1453, "feature_seconds": elapsed,
            "all_dev_delta_hits": result["all_dev_5fold_cv"]["10"]["hits"] - 1453,
            "minilm_pairs_rescored": int((~mk).sum()), "deberta_pairs_rescored": int((~dk).sum())}


def main(started=None, started_at=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--minutes", type=float, default=90)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--assets", type=Path, default=Path("stage4_artifacts"))
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    if not 1 <= args.minutes <= 90:
        cli.error("Choose --minutes from 1 to 90")
    if args.dry_run:
        print(json.dumps(dict(cpu_only=True, minutes=args.minutes, model=MODEL, revision=REVISION,
                              sha256=SHA, provenance_cleared=PROVENANCE_CLEARED, holdout_records_decoded=0)))
        return 0
    if not PROVENANCE_CLEARED:
        cli.error("BGE English training provenance is unverified for the project’s zero-Amazon-supervision requirement")
    if args.out is None:
        cli.error("--out is required")
    args.out.mkdir(parents=True, exist_ok=False)
    sprint = Sprint(args.out, args.minutes, perf_counter() if started is None else started, started_at or utc_now())
    sprint.report.update(status="running", holdout_records_decoded=0)
    print("L4_START", sprint.report["start_utc"], flush=True)
    with sprint.stop_signals():
        try:
            run(args, sprint)
            sprint.report["status"] = "complete"
        except (BudgetReached, KeyboardInterrupt) as err:
            sprint.report.update(status="stopped", reason=str(err))
            return 2
        except Exception as err:
            sprint.report.update(status="failed", reason=str(err))
            raise
        finally:
            sprint.finish()
    return 0
