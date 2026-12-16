"""Export the frozen all-dev nested fold estimators for Stage 4 inference."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from candidate_audit import ranking_hash
from reranking_upgrade import lightgbm_rank, order

from .data import SEED, atomic_write, digest, file_hash
from .score_blend import fit_logistic, query_zscore
from .stage4_assets import LOCKED_FILES, cpu_assets
from .stage4_cpu import THREADS, head_features
from .wave3a import require
from .wave3b_cache import fold_indices
from .wave3c_audit import load_inputs
from .wave3c_probe import count_hits
from .wave3c_shipping_audit import BOOSTER, ROUNDS, neural_features


def export_bag(dev_archive, features_file, minilm_file, assets, output):
    manifest, _ = cpu_assets(assets)
    require(file_hash(minilm_file) == manifest["dev_mini_logits_sha256"], "Frozen development logits digest differs")
    ctx = load_inputs(dev_archive)
    ids = [row["query_id"] for row in ctx.dev]
    slots = ctx.slots
    require(len(ids) == 2000 and ranking_hash(slots) == manifest["shortlist_sha256"], "Wrong development shortlist")
    with np.load(features_file, allow_pickle=False) as pack:
        require(pack["ids"].tolist() == ids and np.array_equal(pack["candidates"], slots)
                and pack["columns"].tolist() == manifest["retrieval_features"], "Cached feature schema differs")
        static = pack["features"]
    with np.load(minilm_file, allow_pickle=False) as pack:
        require(pack["ids"].tolist() == ids and np.array_equal(pack["candidates"][:, :50], slots)
                and str(pack["weights_sha256"]) == LOCKED_FILES["perreview-minilm.pt"], "Cached MiniLM scores differ")
        x = np.concatenate((static, neural_features(pack["logits"][:, :50])), axis=-1)
    deberta = ctx.scores["wave3b"]["deberta"]
    target = slots == ctx.gold[:, None]
    params = {**BOOSTER, "num_threads": THREADS, "deterministic": True, "seed": SEED}
    members, files = [], {}
    oof = {depth: np.empty((len(ids), 10), np.int32) for depth in (20, 30)}
    with TemporaryDirectory(prefix="data304-bag-") as tmp:
        def fit(features, labels, train, held, name=None):
            require(not np.intersect1d(train, held).size, "Train and validation query groups overlap")
            model = Path(tmp) / name if name else None
            (margins,), _ = lightgbm_rank(features[train], labels[train], (features[held],), model, overrides=params, rounds=ROUNDS)
            if model is not None:
                files[name] = model.read_bytes()
            return margins

        for fold, (train, held) in enumerate(fold_indices(np.arange(len(ids)), 5), start=1):
            member = {"fold": fold, "train_queries": len(train), "held_queries": len(held),
                      "held_ids_sha256": digest([ids[i] for i in held]), "training_ids_sha256": digest([ids[i] for i in train]),
                      "stage1": f"fold-{fold}-stage1.txt", "stage2": f"fold-{fold}-primary.txt", "linear": f"fold-{fold}-fallback.json"}
            base = np.empty(slots.shape, np.float64)
            for inner_train, inner_held in fold_indices(train, 5):
                base[inner_held] = fit(x, target, inner_train, inner_held)
            base[held] = fit(x, target, train, held, member["stage1"])
            ranked = np.argsort(-base, axis=1, kind="stable")
            for depth in oof:
                selected = ranked[:, :depth]
                candidates = np.take_along_axis(slots, selected, axis=1)
                s1, s2 = (np.take_along_axis(scores, selected, axis=1) for scores in (base, deberta))
                labels = candidates == ctx.gold[:, None]
                if depth == 30:
                    matrix = head_features(x[np.arange(len(x))[:, None], selected], s1, s2)
                    scores = fit(matrix, labels, train, held, member["stage2"])
                else:
                    z = np.stack((query_zscore(s1), query_zscore(s2)), axis=-1)
                    coef = fit_logistic(z[train], labels[train])
                    files[member["linear"]] = json.dumps({"features": ["stage1_head_score_zscore", "deberta_head_logit_zscore"],
                        "intercept": float(coef[0]), "coefficients": coef[1:].tolist()}, sort_keys=True).encode("utf-8")
                    scores = coef[0] + z[held] @ coef[1:]
                oof[depth][held] = order(candidates[held], scores)[:, :10]
            members.append(member)
            print(f"Exported fold {fold}/5 with {len(train)} train and {len(held)} held queries", flush=True)
    receipt = {"seed": SEED, "num_threads": THREADS, "dev_queries": len(ids), "members": members,
               "pilot_archive_sha256": LOCKED_FILES["data304-stage4-cpu-models.zip"], "rounds": ROUNDS,
               "feature_file_sha256": file_hash(features_file), "dev_archive_sha256": file_hash(dev_archive),
               "holdout_records_decoded": 0, "gpu_hours": 0,
               "prediction_rule": "Average five stage-one margins, score one shared shortlist, then average five head margins.",
               "all_dev_oof": {str(k): count_hits(ranks, ctx.gold, (10,))["10"] for k, ranks in oof.items()},
               "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}

    def write(stream):
        with ZipFile(stream, "w") as pack:
            for name, data in sorted({**files, "manifest.json": json.dumps(receipt, indent=2).encode("utf-8")}.items()):
                pack.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=9)

    atomic_write(output, write)
    print(json.dumps({"path": str(output), "sha256": file_hash(output), "all_dev_oof": receipt["all_dev_oof"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev-archive", "features", "minilm", "assets", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    export_bag(args.dev_archive, args.features, args.minilm, args.assets, args.output)
