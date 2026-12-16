"""Locked inputs for saved-weight Stage 4 inference."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from .data import file_hash, read_json
from .wave3a import require


CATALOG_SHA = "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d"
TEST_SHA = "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8"
SPLIT_SHA = "395318012f609d8b28477b05eac67371daeb22ed7f6bb45b72c5fd977d2c839a"
CPU_ZIP = "data304-stage4-cpu-models.zip"
BAG_ZIP = "data304-stage4-cpu-bagged.zip"
FEATURE_TOKENIZER = "feature-tokenizer.json"
LOCKED_FILES = {
    "contriever-v3.pt": "4e32ffaa6053c48829849857e03a17c36322c8f419e6c66a03bf23a9230661ba",
    "colbert-4k.pt": "df2fbb7786e925049d4aef942d562b166ffbb6a631cfa25b01eae2f825dfc77c",
    "perreview-minilm.pt": "2e466718bd05b3578791d480a1a48ea8449a7cbdda823b5e140178dcd156409c",
    "wave3b-deberta.pt": "a6fbe6280b9025f08d2ac000ba10f8d68e56c072c6c3139d246785db61ec089d",
    CPU_ZIP: "eeb91e698a8605d50e107d1b36c9c1b1985ca7c07140430b55fe97eab96abc07",
    BAG_ZIP: "8c867009949e5ddf341f612956559f7d8296400910e54c5545403e0e8a0c4ec0",
    FEATURE_TOKENIZER: "3bd1f6a24a2c99354b5f36e826e877d92d01a80dc24c3c5b74d31aaf87637e4e",
}
STAGE1 = "stage1-rich-minilm-at50.txt"
STAGE2 = "stage2-deberta-at30-lightgbm.txt"
LINEAR = "stage2-deberta-at20-linear.json"


def checked_files(folder, expected):
    missing = [str(folder / name) for name in expected if not (folder / name).is_file()]
    require(not missing, "Missing Stage 4 assets: " + ", ".join(missing))
    result = {}
    for name, wanted in expected.items():
        actual = file_hash(folder / name)
        require(actual == wanted, f"SHA-256 mismatch for {folder / name}: expected {wanted}, got {actual}")
        result[name] = actual
    return result


def verify_assets(folder, data):
    hashes = checked_files(folder, LOCKED_FILES)
    # The four-way recipe also needs the archived variants retriever and its original training receipt.
    variant = read_json(folder / "variants-model.json")
    encoding = variant["encoding"]
    require(variant["subset"] == "train" and variant["negative_source"] == "retrieval-upgrade-v1/variants"
            and variant["split_id"] == SPLIT_SHA and variant["inputs"]["catalog"] == CATALOG_SHA
            and encoding["model"] == "facebook/contriever-msmarco"
            and encoding["revision"] == "abe8c1493371369031bcb1e02acb754cf4e162fa"
            and encoding["product_tokens"] == 256 and encoding["review_tokens_each"] == 96,
            "Variants checkpoint receipt is not the archived training-only 256-token recipe")
    hashes.update(checked_files(folder, {"variants.pt": variant["weights_sha256"]}))
    hashes["variants-model.json"] = file_hash(folder / "variants-model.json")
    hashes.update(checked_files(data, {"catalog.json": CATALOG_SHA, "test_queries.json": TEST_SHA}))
    return hashes


def cpu_assets(folder, *, bagged=False):
    digest = lambda data: hashlib.sha256(data).hexdigest()
    with ZipFile(folder / CPU_ZIP) as pack:
        require(len(pack.namelist()) == 4 and set(pack.namelist()) == {"manifest.json", STAGE1, STAGE2, LINEAR},
                "Unexpected Stage 4 CPU model archive contents")
        manifest = json.loads(pack.read("manifest.json"))
        models = {name: pack.read(name) for name in (STAGE1, STAGE2, LINEAR)}
    require(manifest["minilm_weights_sha256"] == LOCKED_FILES["perreview-minilm.pt"]
            and manifest["tokenizer_sha256"] == LOCKED_FILES[FEATURE_TOKENIZER]
            and manifest["rrf"] == {"weights": [1.5, 2, 1.5, 2], "k": 60, "source_depth": 200}
            and manifest["selected"] == {"primary": "lightgbm@30", "fallback": "linear@20"}, "Frozen CPU model recipe differs")
    expected_hashes = {STAGE1: manifest["stage1_model_sha256"], **{
        item["stage2_model_file"]: item["stage2_model_sha256"] for item in manifest["fitted_models"].values()}}
    require(set(expected_hashes) == set(models), "CPU model manifest names differ")
    for name, data in models.items():
        require(digest(data) == expected_hashes[name], f"CPU model checksum mismatch: {name}")
    if bagged:
        with ZipFile(folder / BAG_ZIP) as pack:
            bag = json.loads(pack.read("manifest.json"))
            members = bag["members"]
            names = [member[key] for member in members for key in ("stage1", "stage2", "linear")]
            require(len(pack.namelist()) == 16 and len(set(names)) == 15
                    and set(pack.namelist()) == {"manifest.json", *names} and set(bag["sha256"]) == set(names)
                    and bag["dev_queries"] == 2000 and bag["seed"] == 42 and bag["num_threads"] == 1
                    and bag["pilot_archive_sha256"] == LOCKED_FILES[CPU_ZIP]
                    and [member["fold"] for member in members] == [1, 2, 3, 4, 5]
                    and len({member["held_ids_sha256"] for member in members}) == 5
                    and all(member["train_queries"] == 1600 and member["held_queries"] == 400 for member in members),
                    "Frozen five-fold model manifest differs")
            for name in names:
                models[name] = pack.read(name)
                require(digest(models[name]) == bag["sha256"][name], f"Bagged CPU head checksum mismatch: {name}")
        manifest["bagged"] = bag
    return manifest, models
