"""Group-local variant differences and ELECTRA pair packing."""

from collections import Counter
from functools import lru_cache
import re
import unicodedata

import numpy as np

from .deberta_benchmark import encode_text
from .wave3a import require
from .wave3c_audit import COLORS
from .wave3c_probe_pack import PackedPairs


MAX_TOKENS = 384
DIFF_TOKENS = 24
REVIEW_CAP = 32
FIELDS = (("title", 64), ("store", 16), ("features", 82), ("description", 26))
CONTEXT_DEPTH = 20
UNITS = r"fl\s*oz|ounces?|oz|milliliters?|ml|liters?|l|kilograms?|kg|grams?|g|packs?|counts?|ct|pieces?|pcs|inches|inch|in|cm|mm|ft|gb|tb|mah|watts?|w|volts?|v"
SPEC = re.compile(rf"(?<!\w)(?:\d+(?:[.,]\d+)?\s*(?:{UNITS})(?!\w)|pack\s+of\s+\d+|\d+(?:[.,]\d+)?\s*[x×]\s*\d+(?:[.,]\d+)?)(?!\w)")
WORD = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def attributes(item):
    text = unicodedata.normalize("NFKC", f"{item['title']} {item['features']}").casefold()
    units = {re.sub(r"\s+", " ", m.group()).strip() for m in SPEC.finditer(text)}
    remainder = SPEC.sub(" ", text)
    words = set(WORD.findall(remainder))
    models = {w for w in words if any(c.isdigit() for c in w) and any(c.isalpha() for c in w)}
    numbers = {w for w in words if w.replace(".", "").isdigit()}
    return frozenset((priority, term) for priority, group in enumerate((units, words & COLORS, models, numbers)) for term in group)


def diff_parts(target, context):
    """Candidate attributes absent in at least one other member of its comparison set."""
    require(context, "Empty variant context")
    counts = Counter(a for candidate in context for a in candidate)
    return tuple(term for priority, term in sorted(target) if counts[priority, term] < len(context))


class DiffPacker:
    def __init__(self, tokenizer, catalog):
        self.tokenizer = tokenizer
        self.catalog = catalog
        self.opening = tuple(encode_text(tokenizer, "[DIFF:", DIFF_TOKENS))
        self.closing = tuple(encode_text(tokenizer, "]", DIFF_TOKENS))
        self.separator = tokenizer.sep_token_id
        self.pad = tokenizer.pad_token_id
        require(all(v is not None for v in (self.separator, self.pad, tokenizer.cls_token_id))
                and 0 < len(self.opening) + len(self.closing) < DIFF_TOKENS, "Expected ELECTRA special tokens")

    @lru_cache(maxsize=50000)
    def attrs(self, product):
        return attributes(self.catalog[product])

    @lru_cache(maxsize=50000)
    def listing(self, product):
        row = self.catalog[product]
        return tuple(t for field, limit in FIELDS
                     for t in (*encode_text(self.tokenizer, row[field], limit), self.separator))

    @lru_cache(maxsize=100000)
    def header(self, terms):
        limit = DIFF_TOKENS - len(self.opening) - len(self.closing)
        body = []
        for term in terms:
            ids = encode_text(self.tokenizer, term if not body else ", " + term, limit + 1)
            if len(body) + len(ids) <= limit:
                body.extend(ids)
        return (*self.opening, *body, *self.closing)

    def query(self, row):
        require(len(row["reviews"]) == 5, "Expected five reviews")
        return (self.tokenizer.cls_token_id, *(t for review in row["reviews"]
                 for t in (*encode_text(self.tokenizer, review["text"], REVIEW_CAP), self.separator)))

    def headers(self, products, context):
        context = tuple(dict.fromkeys(map(int, context)))
        profiles = tuple(self.attrs(p) for p in context)
        members = set(context)
        result = []
        for p in map(int, products):
            target = self.attrs(p)
            peers = profiles if p in members else (*profiles, target)
            result.append(self.header(diff_parts(target, peers)))
        return result

    def packed(self, items):
        ids = np.full((len(items), MAX_TOKENS), self.pad, np.int32)
        ends = np.empty(len(items), np.int16)
        lengths = np.empty_like(ends)
        for i, (query, p, header) in enumerate(items):
            tokens = (*query, *header, *self.listing(p))
            require(len(header) <= DIFF_TOKENS and len(tokens) <= MAX_TOKENS, "Variant pair exceeds its token budget")
            ids[i, :len(tokens)] = tokens
            ends[i], lengths[i] = len(query), len(tokens)
        return PackedPairs(ids, lengths, ends)

    def training(self, rows, groups):
        items, indices, valid = [], [], np.zeros((len(groups), 8), dtype=bool)
        for g, (row, products) in enumerate(groups):
            real = [int(p) for p in products if p >= 0]
            require(2 <= len(real) <= 8 and len(real) == len(set(real)) and products[0] == real[0],
                    "Expected one gold and distinct valid negatives")
            query = self.query(rows[row])
            headers = iter(self.headers(real, real))
            for j, p in enumerate(products):
                if p >= 0:
                    items.append((query, int(p), next(headers)))
                    indices.append(g * 8 + j)
                    valid[g, j] = True
        return self.packed(items), np.asarray(indices), valid
