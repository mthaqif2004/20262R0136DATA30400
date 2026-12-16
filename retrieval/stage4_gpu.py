"""Deterministic saved-weight scoring for the locked Stage 4 pipeline."""

from pathlib import Path

import numpy as np

from .data import MODEL as CONTRIEVER, REVISION as CONTRIEVER_REV, top_indices
from .deberta_benchmark import MODEL as DEBERTA, REVISION as DEBERTA_REV
from .late_interaction import MODEL as COLBERT, REVISION as COLBERT_REV, ColBERT
from .neural import Encoder, batches, document
from .wave3a import Native, require
from .wave3b import NEW_BUDGET, score_sorted
from .wave3c_dual_colbert import pad_catalog, rank_fixed
from .wave3c_perreview_train import pretokenize
from .wave3c_probe_pack import packed_inference
from .wave3c_probe_train import MINILM, REVISION as MINILM_REV


DENSE_BATCH = 48
MINILM_BATCH = 64


def model_snapshots(offline, *, wave4b=False):
    from huggingface_hub import snapshot_download
    from .wave4b_data import MODEL as ROBERTA, REVISION as ROBERTA_REV

    sources = {"dense": (CONTRIEVER, CONTRIEVER_REV), "colbert": (COLBERT, COLBERT_REV),
               "minilm": (MINILM, MINILM_REV), "deberta": (DEBERTA, DEBERTA_REV)}
    if wave4b:
        sources["roberta"] = ROBERTA, ROBERTA_REV
    paths = {}
    for name, (model, revision) in sources.items():
        print(f"Checking pinned config and tokenizer for {model} at {revision}", flush=True)
        path = snapshot_download(model, revision=revision, token=False, local_files_only=offline,
            allow_patterns=["config.json", "*token*", "vocab.txt", "vocab.json", "merges.txt", "spm.model",
                            "sentencepiece.bpe.model"])
        paths[name] = Path(path)
    return paths


def load_state(torch, weights):
    return torch.load(weights, map_location="cpu", weights_only=True)


class FrozenDense(Encoder):
    def __init__(self, torch, path, weights, tokens):
        from transformers import AutoTokenizer, BertConfig, BertModel

        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = BertModel(BertConfig.from_pretrained(path), add_pooling_layer=False)
        self.model.load_state_dict(load_state(torch, weights), strict=True)
        self.model.to(self.device).eval()
        self.use_bf16 = True
        self.product_tokens = tokens


def score_dense(torch, encoder, catalog, rows, check):
    encoder.device = torch.device("cuda")
    encoder.model.to(encoder.device)
    with torch.inference_mode():
        doc_vectors = torch.empty((len(catalog), encoder.model.config.hidden_size), dtype=torch.float32, device=encoder.device)
        for i, group in enumerate(batches(catalog, DENSE_BATCH)):
            check()
            offset = i * DENSE_BATCH
            doc_vectors[offset:offset + len(group)] = encoder.texts([document(item) for item in group], encoder.product_tokens)
            if (i + 1) % 200 == 0:
                print(f"Contriever encoded {offset + len(group):,}/{len(catalog):,}", flush=True)
        ranks = np.empty((len(rows), 200), dtype=np.int32)
        native = np.empty(ranks.shape, dtype=np.float32)
        width = DENSE_BATCH // 5
        for i, group in enumerate(batches(rows, width)):
            check()
            scores = (encoder.queries(group) @ doc_vectors.T).float().cpu().numpy()
            for j, values in enumerate(scores, i * width):
                ranks[j] = top_indices(values, 200)
                native[j] = values[ranks[j]]
        require(np.isfinite(native).all(), "Non-finite Contriever scores")
    return Native(ranks, native)


def roberta_encoder(torch, snapshot, weights):
    from transformers import AutoTokenizer, RobertaConfig, RobertaModel

    config = RobertaConfig.from_pretrained(snapshot, local_files_only=True)
    require(config.hidden_size == 1024 and config.num_hidden_layers == 24, "Wrong RoBERTa encoder architecture")
    model = RobertaModel(config, add_pooling_layer=False)
    model.load_state_dict(load_state(torch, weights), strict=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    return model.eval(), tokenizer


def score_multi_review(torch, state, catalog, rows, alpha, format_listing, check, dtype):
    from types import SimpleNamespace
    from .wave4b_colab import score

    model, tokenizer = state
    model.to("cuda").eval()
    result, timing = score(torch, model, tokenizer, SimpleNamespace(catalog=catalog, dev=rows), (alpha,),
                           format_listing, dtype=dtype, check=check)
    print("Multi-review retrieval timing", timing, flush=True)
    return result[alpha]


def score_b1(torch, encoder, catalog, rows, alpha, check):
    return score_multi_review(torch, (encoder.model, encoder.tokenizer), catalog, rows, alpha, document, check,
                              torch.float16)


def score_roberta(torch, state, catalog, rows, alpha, check):
    from functools import partial
    from .wave4b_train import listing

    return score_multi_review(torch, state, catalog, rows, alpha, partial(listing, sep=state[1].sep_token), check,
                              torch.bfloat16)


def score_colbert(torch, model, catalog, rows, check):
    model.device, model.dtype = torch.device("cuda"), torch.float16
    model.to(model.device)
    encoded = model.encode_catalog(pad_catalog(catalog), check=check)
    return Native(*rank_fixed(torch, model, encoded, rows, len(catalog), 32, check, native_scores=True))


def classifier(torch, path, weights):
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    options = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(path, **options)
    config = AutoConfig.from_pretrained(path, **options)
    model = AutoModelForSequenceClassification.from_config(config, trust_remote_code=False, dtype=torch.float32)
    require(model.config.num_labels == 1, "Expected the archived one-logit reranker head")
    model.load_state_dict(load_state(torch, weights), strict=True)
    return tokenizer, model.eval()


def prepare_models(torch, snapshots, assets):
    return {"v3": FrozenDense(torch, snapshots["dense"], assets / "contriever-v3.pt", 320),
            "variants": FrozenDense(torch, snapshots["dense"], assets / "variants.pt", 256),
            "colbert": ColBERT(torch.device("cpu"), snapshot=snapshots["colbert"],
                              tuned_state=load_state(torch, assets / "colbert-4k.pt")),
            "minilm": classifier(torch, snapshots["minilm"], assets / "perreview-minilm.pt"),
            "deberta": classifier(torch, snapshots["deberta"], assets / "wave3b-deberta.pt")}


def score_minilm(torch, state, rows, catalog, slots, check):
    tokenizer, model = state
    model.to("cuda")
    packed, _ = pretokenize(tokenizer, rows, catalog, slots, check)
    logits, timing = packed_inference(torch, model, torch.device("cuda"), torch.bfloat16,
                                     packed, MINILM_BATCH, check, segments=True)
    print("MiniLM timing", timing, flush=True)
    return logits.reshape(*slots.shape, 5)


def score_deberta(torch, state, rows, catalog, head, check):
    tokenizer, model = state
    model.to("cuda")
    logits, timing = score_sorted((tokenizer, model, torch.device("cuda"), torch.bfloat16), rows,
                                  catalog, head, NEW_BUDGET, check)
    print("DeBERTa timing", timing, flush=True)
    return logits
