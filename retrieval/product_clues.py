"""Exact listing clues shared by negative mining and feature ranking."""

import re
from collections import defaultdict

from .lexical import tokens


UNITS = {"inches": "in", "inch": "in", '"': "in", "″": "in", "packs": "count",
         "pack": "count", "pk": "count", "ct": "count", "counts": "count",
         "lbs": "lb", "watts": "w", "watt": "w"}
MEASURE = re.compile(r'(?<!\w)(\d+(?:[.,]\d+)?)\s*[- ]?\s*'
                     r'(mm|cm|inches|inch|in|ft|ml|oz|lbs?|kg|watts?|w|v|packs?|pk|counts?|ct)\b'
                     r'|(?<!\w)(\d+(?:[.,]\d+)?)\s*(["″])')
CODE = re.compile(r"(?<!\w)[a-z0-9]+(?:[-/][a-z0-9]+)*(?!\w)")
PACK_OF = re.compile(r"\b(?:pack|set|box) of (\d+)\b")
WORD_STOP = {"the", "and", "with", "for", "from", "this", "that", "are", "you", "your"}


def clues(text):
    text = text.casefold()
    values = defaultdict(set)
    spans = []
    for match in MEASURE.finditer(text):
        value, unit = match.group(1, 2) if match[1] else match.group(3, 4)
        values[UNITS.get(unit, unit)].add(float(value.replace(",", ".")))
        spans.append(match.span())
    values["count"].update(float(match[1]) for match in PACK_OF.finditer(text))
    if not values["count"]:
        del values["count"]
    for match in CODE.finditer(text):
        word = match[0].replace("-", "").replace("/", "")
        if (len(word) >= 4 and any(c.isalpha() for c in word) and any(c.isdigit() for c in word)
                and not any(start < match.end() and match.start() < end for start, end in spans)):
            values["model"].add(word)
    return values


def overlap(left, right):
    common = left.keys() & right.keys()
    matches = sum(len(left[key] & right[key]) for key in common)
    conflicts = sum(not (left[key] & right[key]) for key in common)
    return matches, conflicts


def title_words(text):
    return {word for word in tokens(text) if len(word) >= 3 and word.isalpha()} - WORD_STOP


def negative_pools(rows, catalog, item_indices, dense, lexical):
    """Use training categories when known, with title similarity for unlabeled products."""
    categories = {item_indices[row["item_id"]]: row["category_path"] for row in rows}
    titles = [title_words(item["title"]) for item in catalog]
    listing = [clues(item["title"] + " " + item["features"]) for item in catalog]
    control, variants = [], []
    with_variant = with_labeled_variant = 0
    for row, ranked, bm25 in zip(rows, dense, lexical, strict=True):
        gold = item_indices[row["item_id"]]
        candidates = list(dict.fromkeys(int(pid) for pid in [*ranked, *bm25] if pid != gold))
        if len(candidates) < 8:
            raise ValueError("Variant mining requires eight distinct incorrect products per training group")
        close = []
        for position, pid in enumerate(candidates):
            known = categories.get(pid)
            if known is not None and known != categories[gold]:
                continue
            shared = len(titles[gold] & titles[pid])
            if (shared >= (1 if known else 2) and overlap(listing[gold], listing[pid])[1]):
                close.append((known is None, -shared, position, pid))
        close.sort()
        chosen = [item[-1] for item in close[:4]]
        with_variant += bool(chosen)
        with_labeled_variant += any(pid in categories for pid in chosen)
        control.append(candidates[:8])
        variants.append((chosen + [pid for pid in candidates if pid not in chosen])[:8])
    return control, variants, {"train_queries": len(rows), "with_variant": with_variant,
                               "with_labeled_same_category_variant": with_labeled_variant}
