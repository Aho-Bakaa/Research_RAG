"""dedup.py — Exact-hash and near-duplicate removal for candidate pools.

- Exact duplicates: SHA-256 of the normalised text.
- Near duplicates: token-set Jaccard at or above a threshold.
- ``drop_near_duplicates`` works on a ranked list and always keeps the better-ranked copy, so a pool never
  spends reranker windows or context budget on the same passage twice (boilerplate, repeated captions,
  text shared by a paper and its preprint).
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Sequence


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text for hash comparison: lowercase, strip punctuation, collapse whitespace."""
    if not text:
        return ""
    # Strip metadata headers, e.g. '[paper: ... page: ...]'
    cleaned = re.sub(r"\[(?:paper|chunk_id|page)[^\]]*\]", "", text, flags=re.IGNORECASE)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def exact_text_hash(text: str) -> str:
    """Compute deterministic SHA-256 hash of normalized text."""
    normalized = normalize_text_for_dedup(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_token_jaccard(text1: str, text2: str) -> float:
    """Calculate token-level Jaccard similarity between two texts."""
    norm1 = normalize_text_for_dedup(text1)
    norm2 = normalize_text_for_dedup(text2)
    if not norm1 or not norm2:
        return 0.0
    s1 = set(norm1.split())
    s2 = set(norm2.split())
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / float(len(s1 | s2))


def deduplicate_chunks(
    chunks: Sequence[Any],
    similarity_threshold: float = 0.90,
    text_accessor: str = "content",
) -> list[Any]:
    """Filter out exact and near-duplicate chunks from a list.

    Parameters
    ----------
    chunks : Sequence[Any]
        List of chunk objects or dictionaries.
    similarity_threshold : float
        Jaccard / near-duplicate threshold above which the later chunk is considered a duplicate.
    text_accessor : str
        Attribute or key name to extract text from chunk.

    Returns
    -------
    list[Any]
        Deduplicated list of chunks retaining the richer / earlier entries.
    """
    seen_hashes: set[str] = set()
    unique_chunks: list[Any] = []
    unique_texts: list[str] = []

    def _get_text(c: Any) -> str:
        if isinstance(c, dict):
            if text_accessor in c and c[text_accessor]:
                return str(c[text_accessor])
            if "payload" in c and isinstance(c["payload"], dict):
                return str(c["payload"].get(text_accessor, "") or "")
            return str(c.get(text_accessor, "") or "")
        return str(getattr(c, text_accessor, "") or "")

    for chunk in chunks:
        raw_text = _get_text(chunk)
        if not raw_text.strip():
            continue

        h = exact_text_hash(raw_text)
        if h in seen_hashes:
            continue

        # Check near-duplicate against already accepted chunks
        is_near_dup = False
        for ut in unique_texts:
            jaccard = compute_token_jaccard(raw_text, ut)
            if jaccard >= similarity_threshold:
                is_near_dup = True
                break

        if not is_near_dup:
            seen_hashes.add(h)
            unique_chunks.append(chunk)
            unique_texts.append(raw_text)

    return unique_chunks


_NEGATIONS = frozenset("not no never without cannot non neither nor".split())


def _facts(norm: str) -> tuple:
    """Tokens that flip the meaning of an otherwise near-identical passage: numbers (in order) and negations."""
    tokens = norm.split()
    return (tuple(t for t in tokens if any(ch.isdigit() for ch in t)),
            tuple(sorted(t for t in tokens if t in _NEGATIONS)))


def drop_near_duplicates(texts: Sequence[str], threshold: float = 0.90,
                         exact_only: Sequence[bool] | None = None) -> tuple[list[int], dict[int, int]]:
    """Positions to keep, in order, and ``{dropped_position: kept_position}``.

    ``exact_only[i]`` marks equations and tables: signs, operators and order carry their meaning, so only a copy
    identical up to case and whitespace is dropped. Prose is also near-matched, but never across differing numbers
    or negations. ``texts`` must already be ranked best-first. Token sets are built once, so a pool of a few hundred
    candidates costs a few thousand set operations, not a re-normalisation per pair.
    """
    token_sets: list[frozenset[str]] = []
    facts: list[tuple] = []
    hashes: dict[str, int] = {}
    kept: list[int] = []
    dropped: dict[int, int] = {}
    for pos, text in enumerate(texts):
        norm = normalize_text_for_dedup(text)
        tokens = frozenset(norm.split())
        token_sets.append(tokens)
        facts.append(_facts(norm))
        strict = bool(exact_only and exact_only[pos])
        # Strict chunks are hashed with their punctuation, so a flipped sign is a different text.
        key = "=" + " ".join(str(text).lower().split()) if strict else norm
        if not key.strip("= "):
            kept.append(pos)
            continue
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if digest in hashes:
            dropped[pos] = hashes[digest]
            continue
        twin = None if strict else next(
            (k for k in kept if token_sets[k] and tokens and not (exact_only and exact_only[k]) and facts[k] == facts[pos]
             and len(tokens & token_sets[k]) / len(tokens | token_sets[k]) >= threshold), None)
        if twin is not None:
            dropped[pos] = twin
            continue
        hashes[digest] = pos
        kept.append(pos)
    return kept, dropped
