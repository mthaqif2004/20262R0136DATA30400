"""Wave 4B assets, verified CPU head export, and feature construction."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from reranking_upgrade import lightgbm_rank

from .data import SEED, atomic_write, digest, file_hash, read_json
from .stage4_assets import CATALOG_SHA, FEATURE_TOKENIZER, LOCKED_FILES, TEST_SHA, checked_files
from .wave3a import require
from .wave3b import NAMES
from .wave3b_cache import fold_indices
from .wave3c_shipping_audit import BOOSTER, ROUNDS, neural_features
from .wave4b_cascade_eval import EXTRA, NEW, STATIC_SCHEMA_SHA, WEIGHTS, extra_features
from .wave4c_eval import REFERENCE


BAG = "data304-stage4-wave4b-cpu-bagged.zip"
VARIANTS_SHA = "70eefc2191ecbd7ef9f18cb1592993b36a6a029dcf67e157d1ce7daef42eee1b"
ROBERTA_SHA = "454b6825b06c91918ea6a1a94b0a0fd9e9f4eb7f004b2c797635af00f4c341d5"
NEURAL = {k: LOCKED_FILES[k] for k in ("contriever-v3.pt", "colbert-4k.pt", "perreview-minilm.pt", "wave3b-deberta.pt")}
NEURAL.update({"variants.pt": VARIANTS_SHA, "roberta-large.pt": ROBERTA_SHA})
FIXED_RRF = {"sources": [*NAMES, NEW], "weights": list(WEIGHTS), "k": 60, "source_depth": 200,
             "shortlist_depth": 50, "contriever_alpha": .25, "roberta_alpha": .25}
EXPECTED_HITS = {name: value[0] for name, value in REFERENCE.items()}
COUNTS = {"pilot_oof": 500, "confirmation": 1500, "pooled_dev": 2000, "all_dev_5fold_cv": 2000}


def model_manifest():
    return {"seed": SEED, "num_threads": 1, "dev_queries": 2000, "rrf": FIXED_RRF, "rounds": ROUNDS,
            "holdout_records_decoded": 0, "checkpoint_sha256": NEURAL,
            "feature_tokenizer_sha256": LOCKED_FILES[FEATURE_TOKENIZER]}


def wave4b_static(rows, slots, sources, catalog, tokenizer, check):
    from .wave3c_promotion import build_features

    tokenizer.no_truncation()
    base, _, columns, timing = build_features(rows, slots, sources, catalog, tokenizer, check=check,
                                               allow_outside_union=True)
    require(digest(columns) == STATIC_SCHEMA_SHA, "Frozen Stage 4 feature order differs")
    return np.concatenate((base, extra_features(slots, sources[NEW])), axis=-1), (*columns, *EXTRA), timing


def verify_assets(assets, data, *, smoke=False):
    pin = assets / (BAG + ".sha256")
    require(pin.is_file(), f"Missing Stage 4 assets: {pin}")
    fields = pin.read_text(encoding="ascii").split()
    require(len(fields) == 2 and re.fullmatch("[0-9a-f]{64}", fields[0]) and fields[1] == BAG,
            "Invalid Wave 4B CPU archive checksum file")
    expected = {BAG: fields[0], FEATURE_TOKENIZER: LOCKED_FILES[FEATURE_TOKENIZER]}
    hashes = checked_files(assets, expected if smoke else {**expected, **NEURAL})
    if not smoke:
        hashes.update(checked_files(data, {"catalog.json": CATALOG_SHA, "test_queries.json": TEST_SHA}))
    return hashes


def load_archive(assets):
    with ZipFile(assets / BAG) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        require(all(manifest.get(k) == v for k, v in model_manifest().items()), "Wrong Wave 4B CPU archive recipe")
        cols = manifest["retrieval_features"]
        require(digest(cols[:-len(EXTRA)]) == STATIC_SCHEMA_SHA and tuple(cols[-len(EXTRA):]) == EXTRA,
                "Wrong Wave 4B archive feature schema")
        require({k: (v["hits"], v["n"]) for k, v in manifest["primary_dev"].items()}
                == {k: (v, COUNTS[k]) for k, v in EXPECTED_HITS.items()}, "Unverified Wave 4B development results")
        members = manifest["members"]
        names = [m[k] for m in members for k in ("stage1", "stage2", "fallback")]
        require([m["fold"] for m in members] == [1, 2, 3, 4, 5]
                and all(m["train_queries"] == 1600 and m["held_queries"] == 400 for m in members)
                and len(set(names)) == 15 and len(archive.namelist()) == 16
                and set(archive.namelist()) == {*names, "manifest.json"}
                and set(names) == set(manifest["sha256"]), "Invalid Wave 4B archive members")
        models = {name: archive.read(name) for name in names}
    require(all(hashlib.sha256(raw).hexdigest() == manifest["sha256"][name] for name, raw in models.items()),
            "Wave 4B CPU model checksum mismatch")
    return manifest, models


def export(root, assets, feature_cache=None):
    from .wave4b_cascade_eval import evaluate
    from .wave4c_electra_large import prepare

    data, slots, (mini, deberta), _, identity, _ = prepare(root)
    report = read_json(root / "run/report.json")
    require(report["b2"]["sha256"] == ROBERTA_SHA and float(report["b1"]["selected"]) == FIXED_RRF["contriever_alpha"]
            and float(report["b3"]["selected_alpha"]) == FIXED_RRF["roberta_alpha"]
            and report["b3"]["rrf_weights"] == FIXED_RRF["weights"], "Wrong Wave 4B retriever recipe")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(data.tokenizer.decode("utf-8"))
    rows, ranks, sources, logits = data.ctx.dev, slots, data.sources, mini
    if feature_cache:
        # Match the saved Wave 4C feature identity and reconstruct a spread of rows.
        from .wave3a import Native

        sample = np.arange(0, len(slots), 211)
        rows = [rows[i] for i in sample]
        ranks, logits = slots[sample], mini[sample]
        sources = {name: Native(src.ranks[sample], src.scores[sample]) for name, src in sources.items()}
    static, columns, _ = wave4b_static(rows, ranks, sources, data.ctx.catalog, tokenizer, lambda: None)
    features = np.concatenate((static, neural_features(logits)), axis=-1)
    if feature_cache:
        with np.load(feature_cache, allow_pickle=False) as pack:
            cached = pack["features"]
            width = len(columns)
            require(str(pack["identity"]) == digest(identity) and cached.shape == (*slots.shape, features.shape[-1])
                    and np.array_equal(cached[sample, :, :width], features[..., :width], equal_nan=True)
                    and np.allclose(cached[sample, :, width:], features[..., width:], rtol=0., atol=1e-5, equal_nan=True),
                    "Wave 4B feature cache failed parity")
        features = cached
        print(f"Verified {len(sample)} rebuilt query groups against the archived feature table", flush=True)
    files = {}
    with TemporaryDirectory(prefix="wave4b-heads-") as tmp:
        def save_fit(x, labels, train, held, name):
            require(not np.intersect1d(train, held).size, "Query fold overlap")
            path = Path(tmp) / name
            (margins,), _ = lightgbm_rank(x[train], labels[train], (x[held],), path,
                                         overrides={**BOOSTER, "num_threads": 1}, rounds=ROUNDS)
            files[name] = path.read_bytes()
            return margins

        result, _, _ = evaluate(data.ctx, features, slots, deberta, export_fit=save_fit)
    fallback = result.pop("fallback_all_dev_5fold_cv")
    require({k: (v["hits"], v["n"]) for k, v in result.items()} == {k: (v, COUNTS[k]) for k, v in EXPECTED_HITS.items()},
            f"Wave 4B CPU parity failed: {result}")
    members = [{"fold": i, "train_queries": len(train), "held_queries": len(held),
                "training_ids_sha256": digest([data.ids[j] for j in train]),
                "held_ids_sha256": digest([data.ids[j] for j in held]),
                "stage1": f"fold-{i}-stage1.txt", "stage2": f"fold-{i}-at30.txt", "fallback": f"fold-{i}-at20.txt"}
               for i, (train, held) in enumerate(fold_indices(np.arange(len(data.ids)), 5), 1)]
    manifest = {**model_manifest(), "retrieval_features": columns, "members": members, "primary_dev": result,
                "all_dev_oof": {"30": result["all_dev_5fold_cv"], "20": fallback}, "inputs": identity,
                "sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}}
    if feature_cache:
        manifest["feature_cache_sha256"] = file_hash(feature_cache)
    files["manifest.json"] = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")

    def write(stream):
        with ZipFile(stream, "w") as archive:
            for name, raw in sorted(files.items()):
                archive.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED, compresslevel=9)

    path = assets / BAG
    atomic_write(path, write)
    checksum = file_hash(path)
    atomic_write(assets / (BAG + ".sha256"), lambda stream: stream.write(f"{checksum}  {BAG}\n".encode("ascii")))
    print("WAVE4B_CPU_EXPORT", json.dumps({"path": str(path), "sha256": checksum, "primary": result,
                                         "fallback_cv": fallback, "holdout_records_decoded": 0}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=Path("stage4_artifacts"))
    parser.add_argument("--features", type=Path, help="Reuse the fingerprinted Wave 4C Stage 1 feature cache")
    args = parser.parse_args()
    export(args.root, args.assets, args.features)
