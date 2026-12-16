"""Distill the cached Wave 3B DeBERTa teacher into the locked Wave 4B MiniLM."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import file_hash, write_json
from .stage4_assets import LOCKED_FILES
from .wave3a import require
from .wave3c_probe_train import MINILM, REVISION, SHA
from .wave4b_colab import now, stage
from .wave4c_electra_large import prepare, require_t4
from .wave4c2_distill import DB_FILE, run_student
from .wave4c2_train import TEMPERATURE, active_slots, teacher_distribution, teacher_zscores


TEACHER_FILE = "teacher-deberta-train.npz"
TEACHER_CACHE_SHA = "31f39ba4e849b540cc6d9e6f79dae625034f934e49b95e116392e79d70709259"
MIN_TEACHER_TOP1 = .45


def load_teacher(path, ids, products, valid):
    actual = file_hash(path)
    require(actual == TEACHER_CACHE_SHA, "DeBERTa cache SHA-256 differs from the completed Wave 4C-2 run")
    with np.load(path, allow_pickle=False) as data:
        require(str(data["weights_sha256"]) == LOCKED_FILES[DB_FILE]
                and data["query_ids"].tolist() == ids and np.array_equal(data["products"], products)
                and data["active"].dtype == np.bool_ and np.array_equal(data["active"], valid),
                "DeBERTa cache rows, products or masks differ from the archived training groups")
        logits = data["logits"]
    normalized = teacher_zscores(logits, valid)
    hits = int((np.where(valid, logits, -np.inf).argmax(1) == 0).sum())
    accuracy = hits / len(ids)
    require(accuracy >= MIN_TEACHER_TOP1,
            f"Cached DeBERTa train top-1 {accuracy:.2%} is below {MIN_TEACHER_TOP1:.2%}")
    return teacher_distribution(normalized, valid), {
        "path": str(path), "sha256": actual, "weights_sha256": LOCKED_FILES[DB_FILE],
        "train_groups": len(ids), "cached_pairs": int(valid.sum()), "train_top1_hits": hits,
        "train_top1_accuracy": accuracy, "minimum_train_top1_accuracy": MIN_TEACHER_TOP1,
        "temperature": TEMPERATURE, "normalization": "Active-slot group z-score", "scored_pairs_this_run": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Validate the dev and training inputs on CPU and exit")
    parser.add_argument("--offline", action="store_true", help="Use a cached copy of the pinned MiniLM initialization")
    args = parser.parse_args(argv)
    source = args.root / "wave4c2_distill"
    output = args.root / "wave4c2b_deberta_distill"
    require(output.resolve() == args.root.resolve() / output.name and output.resolve() != source.resolve(),
            "The DeBERTa-only output must be a separate directory under the Drive root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    report = {"status": "running", "start_utc": now(), "holdout_records_decoded": 0, "stages": {},
              "provenance": {"student": MINILM, "revision": REVISION, "initial_weights_sha256": SHA,
                             "teacher_deberta_sha256": LOCKED_FILES[DB_FILE], "teacher_cache_sha256": TEACHER_CACHE_SHA},
              "selection": "Fixed student recipe and cascade depth. Pilot OOF and all-dev CV determine the fixed ship gate. "
                           "Confirmation and pooled dev are reported as evaluation.",
              "stage4_added_l4_minutes": 0.,
              "latency_basis": "Same MiniLM architecture, packing, pooling and forward count. L4 latency is unmeasured."}
    print("PROVENANCE", json.dumps(report["provenance"]), flush=True)
    started = perf_counter()
    try:
        with stage(report, "cpu_preflight"):
            data, slots, (old, db), groups, identity, report["five_way_retrieval"] = prepare(args.root)
            ordered = np.asarray([[q, *items] for q, items in groups], np.int32)
            rows, products = ordered[:, 0], ordered[:, 1:]
            valid = active_slots(products)
            ids = [data.ctx.train[i]["query_id"] for i in rows]
            probs, report["teacher"] = load_teacher(source / TEACHER_FILE, ids, products, valid)
            report["input_identity"] = identity
            print("TEACHER_CACHE_VERIFIED", json.dumps(report["teacher"]), flush=True)
        if args.verify:
            print("CPU_VERIFY", json.dumps({"training_groups": len(rows), "dev_queries": len(slots),
                                           "holdout_records_decoded": 0}), flush=True)
            return 0

        import lightgbm
        import torch
        import transformers

        device = require_t4(torch)
        output.mkdir(parents=True, exist_ok=True)
        require(args.resume or not (output / "checkpoint.pt").exists(), "Use --resume for the existing Drive run")
        runtime = {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "transformers": transformers.__version__}
        report["runtime"] = {**runtime, "lightgbm": lightgbm.__version__}
        student_identity = {"dataset": identity["wave4b-dev-train.zip"], "groups": identity["groups"],
                            "deberta": report["teacher"]["sha256"]}
        run_student(torch, device, args, output, data, slots, old, db, rows, products, valid, probs,
                    identity, student_identity, runtime, report)
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if not args.verify:
            report.update(end_utc=now(), elapsed_seconds=perf_counter() - started)
            write_json(output / "report.json", report)
    print("WAVE4C2B_RESULT", json.dumps({key: report[key] for key in (
        "teacher", "standalone", "recall_at10", "shipping", "elapsed_seconds", "holdout_records_decoded")}), flush=True)
    print(f"Report {output / 'report.json'}", flush=True)
    return 0
