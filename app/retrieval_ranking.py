"""Shared ranking helpers for hybrid retrieval and evidence selection."""
import re
from collections import defaultdict


def document_key(doc):
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)


def adaptive_sparse_weight(query):
    tokens = re.findall(r"\b[\w-]+\b", query)
    anchors = sum(bool(re.search(r"\d|[-_]|[A-Z]{2,}", token)) for token in tokens)
    specificity = min(1.0, anchors / max(1, len(tokens) * 0.35)) if tokens else 0.0
    return 0.5 + 0.3 * specificity


def fuse_rankings(rankings, weights, rank_constant=60, key=document_key):
    """Weighted reciprocal rank fusion; count each item once per ranking."""
    scores, items = defaultdict(float), {}
    for ranking, weight in zip(rankings, weights):
        seen = set()
        for rank, item in enumerate(ranking, 1):
            item_key = key(item)
            if item_key in seen:
                continue
            seen.add(item_key)
            items[item_key] = item
            scores[item_key] += weight / (rank_constant + rank)
    return [items[k] for k in sorted(scores, key=scores.get, reverse=True)]


def _tokens(doc):
    return set(re.findall(r"\w+", doc.page_content.casefold()))


def _overlap(a, b):
    # Containment catches overlapping chunks of different lengths.
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def select_diverse_evidence(slot_results, max_docs=12, max_words=7000, diversity=0.35):
    """Cover available question slots, then fill with relevant, less repetitive chunks."""
    if max_docs <= 0 or max_words <= 0:
        return []
    candidates, slots = {}, []
    for ranking in slot_results:
        keys = set()
        for rank, doc in enumerate(ranking, 1):
            key = document_key(doc)
            keys.add(key)
            entry = candidates.setdefault(key, {"doc": doc, "rank": rank, "slots": set()})
            entry["rank"] = min(entry["rank"], rank)
            # A low-ranked occurrence is weak evidence of coverage for a slot.
            if rank <= 3:
                entry["slots"].add(len(slots))
        slots.append(keys)
    tokens = {key: _tokens(entry["doc"]) for key, entry in candidates.items()}
    sizes = {key: len(entry["doc"].page_content.split()) for key, entry in candidates.items()}
    selected, selected_keys, covered = [], set(), set()
    words = 0
    while len(selected) < max_docs:
        eligible = [key for key in candidates if key not in selected_keys and words + sizes[key] <= max_words]
        if not eligible:
            break

        def score(key):
            entry = candidates[key]
            new_slots = len(entry["slots"] - covered)
            redundancy = max((_overlap(tokens[key], tokens[old]) for old in selected_keys), default=0.0)
            relevance = 1.0 / entry["rank"]
            return (new_slots > 0, new_slots if new_slots else 0, relevance - diversity * redundancy)

        best = max(eligible, key=score)
        selected.append(candidates[best]["doc"])
        selected_keys.add(best)
        covered.update(candidates[best]["slots"])
        words += sizes[best]
    return selected
