"""Train and evaluate a variant-aware ELECTRA-large on Colab T4."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from candidate_audit import ranking_hash
from .data import SEED, atomic_write, digest, file_hash, read_json, write_json
from .stage4_assets import LOCKED_FILES, checked_files
from .wave3a import require
from .wave3b import NEGATIVES, VARIANTS, WEIGHTS
from .wave3b_cache import mining_identity, restore_groups
from .wave3c_audit import B
from .wave3c_shipping_audit import neural_features
from .wave4b_cascade_eval import cpu_features, frozen_b3, ready_dev
from .wave4b_colab import now, stage
from .wave4c_eval import REFERENCE, evaluate, export_logits, requests, routing_receipt, runtime, score
from .wave4c_text import DiffPacker
from .wave4c_train import fit, load_model, provenance


ARCHIVED_MINING_SHA = "2032521cb753fffe9360f26fb3cddb6cbbe7b1397eecb592799f586adbbe5a1d"
CACHE_SHAS = {"minilm-dev-scores-at50.npz": "1b8d11ea7eb7db6402bcb2e1d7aa6e39af700d7a35a7a8a63be0497459237148",
              "deberta-dev-scores-at50.npz": "3f11d74c4b986bab20cd112d3403f063c7f27247b4e6cb01f20ac728063eba98"}
ASSETS = ("perreview-minilm.pt", "wave3b-deberta.pt")


def prepare(root):
    data = ready_dev(root)
    slots, retrieval, sources = frozen_b3(root / "run", data)
    archived = read_json(root / "cascade_eval/report.json")
    require(archived["status"] == "complete" and archived["holdout_records_decoded"] == 0
            and archived["input_fingerprints"]["candidates"] == ranking_hash(slots)
            and {key: archived["recall_at10"][key]["hits"] for key in REFERENCE}
            == {key: pair[0] for key, pair in REFERENCE.items()}, "Expected the completed 73.85% Wave 4B cascade")
    checked_files(root / "cascade_eval", CACHE_SHAS)
    result = []
    for (name, sha), asset, trailing in zip(CACHE_SHAS.items(), ASSETS, ((5,), ()), strict=True):
        with np.load(root / "cascade_eval" / name, allow_pickle=False) as pack:
            values = pack["logits"]
            require(pack["ids"].tolist() == data.ids and np.array_equal(pack["candidates"], slots)
                    and str(pack["candidates_sha256"]) == ranking_hash(slots)
                    and str(pack["weights_sha256"]) == LOCKED_FILES[asset] and values.shape == (*slots.shape, *trailing)
                    and np.isfinite(values).all(), f"Invalid Wave 4B cache: {name}")
            result.append(values)
    mining = file_hash(root / "mining-pairs.npz")
    require(mining == ARCHIVED_MINING_SHA, "Expected the original archived Wave 3B mining file")
    with ZipFile(root / "data304-dev-audit-inputs.zip") as archive:
        receipt = json.loads(archive.read(f"{B}/report.json"))["mining"]
    groups = restore_groups(root, receipt, data.ctx, mining_identity(data.ctx, WEIGHTS, NEGATIVES, VARIANTS))
    require(groups is not None and len(groups) == 16000, "Expected 16,000 verified training groups")
    identity = {**data.ctx.input_hashes, **sources, **CACHE_SHAS, "groups": mining, "shortlist": ranking_hash(slots)}
    return data, slots, result, groups, identity, retrieval


def require_t4(torch):
    require(os.environ.get("PYTHONHASHSEED") == str(SEED), "Use the launch cell with PYTHONHASHSEED=42")
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
            and torch.cuda.get_device_capability(0) == (7, 5), "Select an NVIDIA T4 Colab runtime")
    return torch.device("cuda:0")


def completed_model(torch, output, receipt, device):
    from transformers import AutoTokenizer, ElectraConfig, ElectraForSequenceClassification

    path = output / "weights.pt"
    require(receipt["weights_sha256"] == file_hash(path) and receipt["progress"]["step"] == 1000,
            "Completed ELECTRA weights failed integrity check")
    config = ElectraConfig.from_pretrained(output / "encoder", local_files_only=True)
    model = ElectraForSequenceClassification(config)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokenizer = AutoTokenizer.from_pretrained(output / "encoder", local_files_only=True, trust_remote_code=False)
    return model.to(device), tokenizer


def cached_features(output, data, slots, mini, identity, resume):
    path = output / "stage1-features.npz"
    token = digest(identity)
    if resume and path.is_file():
        with np.load(path, allow_pickle=False) as pack:
            x = pack["features"]
            require(str(pack["identity"]) == token and x.shape[:2] == slots.shape, "Saved Stage 1 features differ")
        return x
    static, _, _ = cpu_features(data, slots)
    x = np.concatenate((static, neural_features(mini)), axis=-1)
    atomic_write(path, lambda f: np.savez_compressed(f, identity=token, features=x))
    return x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Check all input hashes and stop on CPU")
    parser.add_argument("--offline", action="store_true", help="Use cached public model files")
    args = parser.parse_args(argv)
    output = args.out or args.root / "wave4c_electra_large"
    report = {"status": "running", "start_utc": now(), "holdout_records_decoded": 0, "stages": {},
              "provenance": provenance(), "selection": "Highest Pilot OOF Recall@10 among routes projected <=138 min; "
              "ties favor lower projected runtime. Confirmation, pooled dev and all-dev CV are evaluation only.",
              "projection": "Wave 4B retrieval and ELECTRA use T4 same-throughput proxies for L4. "
                            "DeBERTa uses measured Stage 4 L4 time. Clean-checkout L4 time is unverified."}
    print("PROVENANCE", json.dumps(report["provenance"]), flush=True)
    begin = perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        with stage(report, "cpu_validate_wave4b"):
            data, slots, (mini, db), groups, identity, report["five_way_retrieval"] = prepare(args.root)
            report["input_identity"] = identity
        if args.verify:
            print("CPU_VERIFY", json.dumps({"training_groups": len(groups), "dev_queries": len(slots),
                                          "holdout_records_decoded": 0}), flush=True)
            return 0
        require(args.resume or not (output / "checkpoint.pt").exists(), "Use --resume for the existing Drive run")
        import torch
        import transformers
        import lightgbm
        from .neural import seed_all

        device = require_t4(torch)
        seed_all(SEED)
        output.mkdir(parents=True, exist_ok=True)
        report["runtime"] = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
                             "transformers": transformers.__version__, "lightgbm": lightgbm.__version__}
        with stage(report, "electra_train"):
            finished = output / "training.json"
            if args.resume and finished.is_file():
                report["training"] = read_json(finished)
                require(report["training"]["recipe"]["mining_sha256"] == identity["groups"]
                        and report["training"]["recipe"]["starting_sha256"] == report["provenance"]["published_weights_sha256"],
                        "Completed training used different cached groups or pretrained weights")
                model, tokenizer = completed_model(torch, output, report["training"], device)
                print("Reused completed ELECTRA-large weights", flush=True)
            else:
                model, tokenizer, initialization = load_model(torch, device, args.offline)
                packer = DiffPacker(tokenizer, data.ctx.catalog)
                report["training"] = fit(torch, model, packer, data.ctx, groups, output, identity["groups"], args.resume)
                report["training"]["initialization"] = initialization
                write_json(finished, report["training"])
        with stage(report, "cpu_stage1_nested_routing"):
            features = cached_features(output, data, slots, mini, identity, args.resume)
            routes = routing_receipt(output / "routes.npz", data.ctx, features, slots,
                                     {**identity, "lightgbm": lightgbm.__version__}, args.resume)
        with stage(report, "electra_dev_scoring"):
            weights_sha = report["training"]["weights_sha256"]
            packer = DiffPacker(tokenizer, data.ctx.catalog)
            start = perf_counter()
            queries, keys, mappings = requests(packer, data.ctx.dev, slots, routes)
            build = perf_counter() - start
            routed_pairs = sum(mapping.size for mapping in mappings)
            print(f"ELECTRA {routed_pairs:,} routed pairs, {len(keys):,} distinct encoded inputs", flush=True)
            values, timing = score(torch, model, packer, queries, keys, output,
                                   {**identity, "weights_sha256": weights_sha, "precision": "FP16",
                                    "device_runtime": report["runtime"]}, args.resume)
            aligned = [values[ix] for ix in mappings]
            path = output / "electra-dev-logits-at25.npz"
            report["dev_logits"] = {"path": str(path), "sha256": export_logits(path, data.ids, slots, routes, aligned, weights_sha),
                                    "distinct_encoded_pairs": len(keys), "routed_pairs": routed_pairs}
            report["throughput"] = {**timing, "diff_preparation_seconds": build}
            added = read_json(args.root / "run/report.json")["ship_gate"]["added_l4_seconds"]
            report["projected_l4"] = runtime(timing, added, build, routed_pairs)
            del model, packer, keys, queries
            torch.cuda.empty_cache()
        with stage(report, "cpu_stage2_nested_cv"):
            report["recall_at10"] = evaluate(data.ctx, features, slots, db, routes, aligned)
            eligible = [name for name, projection in report["projected_l4"].items() if projection["within_138_min"]]
            report["pilot_selected"] = max(eligible, default=None, key=lambda name: (
                report["recall_at10"][name]["pilot_oof"]["hits"], -report["projected_l4"][name]["projected_minutes"]))
            report["reference_hits"] = {key: {"wave4b": b, "locked": old} for key, (b, old) in REFERENCE.items()}
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if not args.verify:
            report.update(end_utc=now(), elapsed_seconds=perf_counter() - begin)
            write_json(output / "report.json", report)
    print("WAVE4C_RESULT", json.dumps({key: report[key] for key in (
        "recall_at10", "pilot_selected", "projected_l4", "throughput", "elapsed_seconds", "holdout_records_decoded")}), flush=True)
    print(f"Report {output / 'report.json'}", flush=True)
    return 0
