"""evidence_selector.py — Paragraph-level supporting evidence selector.

Addresses Priority 2 in findings.md:
- Decouples broad reader context packing from predicted supporting evidence citations.
- Prevents multi-paragraph chunks (~8.91 source paragraphs per 5 focal chunks) from flooding
  predicted_evidence and depressing Evidence F1 (12.18% macro precision in baseline).
- Supports three explicit selection policies:
  1. 'all_focal': baseline policy returning all visible source_evidence strings from selected focal chunks.
  2. 'top_k_chunks': restricts predicted evidence to visible source_evidence from top `citation_top_k`
     reranked chunks (e.g. top-2 chunks gave +3.95 pp Evidence F1 in dev analysis).
  3. 'paragraph_calibrated': decomposes candidate chunks into atomic `source_evidence` paragraphs/floats,
     scores each individual source paragraph by combining chunk cross-encoder logit, paragraph-level
     lexical/symbol BM25 similarity to the query, and rank decay, and selects only paragraphs meeting
     both `citation_min_logit` and `citation_margin` up to `max_citation_paragraphs`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from typing import Any, Sequence

from bl_pipeline.rag.hybrid_search import SimpleBM25, tokenize_scientific_text
from bl_pipeline.rag.structured_chunker import StructuredChunk

_FLOAT_QUERY_CUE_RX = re.compile(
    r"\b(table|tab\.|figure|fig\.|plot|shown\s+in|reported\s+in|results|scores|performance|hyperparameters|dataset\s+statistics)\b",
    re.IGNORECASE,
)


@dataclass
class ScoredEvidenceParagraph:
    evidence_key: str
    clean_text: str
    chunk_id: str
    chunk_rank: int
    chunk_rerank_score: float
    paragraph_bm25_score: float
    combined_score: float
    is_float: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_evidence_visible_in_context(evidence_key: str, packed_context: str) -> bool:
    needle = evidence_key.removeprefix("FLOAT SELECTED: ").strip()
    return bool(needle and needle in packed_context)


class SupportingEvidenceSelector:
    """Selects a high-precision supporting paragraph set independent of reader context budget."""

    def __init__(
        self,
        policy: str = "all_focal",
        citation_top_k: int = 2,
        citation_min_logit: float = -1.0,
        citation_margin: float = 2.5,
        max_citation_paragraphs: int = 3,
    ):
        self.policy = policy
        self.citation_top_k = citation_top_k
        self.citation_min_logit = citation_min_logit
        self.citation_margin = citation_margin
        self.max_citation_paragraphs = max_citation_paragraphs
        self._bm25 = SimpleBM25()

    @staticmethod
    def _extract_chunk_evidence_keys(chunk: StructuredChunk) -> list[str]:
        raw = (chunk.metadata or {}).get("source_evidence", [chunk.content])
        return [e for e in dict.fromkeys(raw) if isinstance(e, str) and e.strip()]

    def select_evidence(
        self,
        query: str,
        ordered_candidates: Sequence[tuple[StructuredChunk, float]],
        selected_focal: Sequence[tuple[StructuredChunk, float]],
        packed_context: str,
        gate_abstain: bool = False,
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """Return (selected_evidence, delivered_evidence, paragraph_diagnostics)."""
        if gate_abstain or not selected_focal:
            return [], [], []

        all_focal_keys = list(
            dict.fromkeys(
                key
                for chunk, _ in selected_focal
                for key in self._extract_chunk_evidence_keys(chunk)
            )
        )

        # 1. Baseline policy: all focal chunks' source_evidence
        if self.policy == "all_focal":
            delivered = [
                e for e in all_focal_keys
                if is_evidence_visible_in_context(e, packed_context)
            ]
            return all_focal_keys, delivered, []

        # 2. Top-k chunks policy (e.g., top-2 reranked chunks)
        if self.policy == "top_k_chunks":
            top_slice = list(selected_focal)[: self.citation_top_k]
            top_keys = list(
                dict.fromkeys(
                    key
                    for chunk, _ in top_slice
                    for key in self._extract_chunk_evidence_keys(chunk)
                )
            )
            delivered = [
                e for e in top_keys
                if is_evidence_visible_in_context(e, packed_context)
            ]
            return top_keys, delivered, []

        # 3. Paragraph-calibrated policy: score individual atomic source paragraphs
        # The caller supplies all delivered sources, including dependencies outside
        # the reranked pool. Visibility and scoring, not retrieval rank, limit citations.
        candidate_slice = list(ordered_candidates)
        atomic_entries: list[dict[str, Any]] = []
        seen_keys: set[str] = set()

        for rank_idx, (chunk, c_score) in enumerate(candidate_slice, 1):
            keys = self._extract_chunk_evidence_keys(chunk)
            for key in keys:
                if key in seen_keys:
                    continue
                if not is_evidence_visible_in_context(key, packed_context):
                    continue
                seen_keys.add(key)
                clean_text = key.removeprefix("FLOAT SELECTED: ").strip()
                atomic_entries.append({
                    "evidence_key": key,
                    "content": clean_text,
                    "chunk_id": chunk.chunk_id,
                    "chunk_rank": rank_idx,
                    "chunk_score": float(c_score),
                    "is_float": key.startswith("FLOAT SELECTED: "),
                    "num_keys_in_chunk": len(keys),
                })

        if not atomic_entries:
            return [], [], []

        q_tokens = tokenize_scientific_text(query)
        bm25_scores = self._bm25.score_candidates(q_tokens, atomic_entries)
        max_bm25 = max(bm25_scores) if bm25_scores and max(bm25_scores) > 0 else 1.0
        has_float_cue = bool(_FLOAT_QUERY_CUE_RX.search(query or ""))

        scored_paragraphs: list[ScoredEvidenceParagraph] = []
        for entry, b_score in zip(atomic_entries, bm25_scores):
            norm_bm25 = float(b_score) / max_bm25 if max_bm25 > 0 else 0.0
            rank_bonus = 0.35 / math.sqrt(entry["chunk_rank"])
            float_bonus = 0.40 if (entry["is_float"] and has_float_cue) else 0.0
            # Penalize individual paragraphs inside heavily merged multi-paragraph chunks if they have zero lexical overlap
            multi_para_penalty = -0.50 if (entry["num_keys_in_chunk"] > 1 and b_score == 0.0) else 0.0
            combined = float(entry["chunk_score"]) + 1.5 * norm_bm25 + rank_bonus + float_bonus + multi_para_penalty

            scored_paragraphs.append(
                ScoredEvidenceParagraph(
                    evidence_key=entry["evidence_key"],
                    clean_text=entry["content"],
                    chunk_id=entry["chunk_id"],
                    chunk_rank=entry["chunk_rank"],
                    chunk_rerank_score=round(entry["chunk_score"], 4),
                    paragraph_bm25_score=round(float(b_score), 4),
                    combined_score=round(combined, 4),
                    is_float=entry["is_float"],
                )
            )

        scored_paragraphs.sort(key=lambda x: (-x.combined_score, x.chunk_rank))
        best_score = scored_paragraphs[0].combined_score

        # If even the best paragraph is below the minimum logit floor, predict empty evidence (unanswerable/no support)
        if scored_paragraphs[0].chunk_rerank_score < self.citation_min_logit:
            return [], [], [p.to_dict() for p in scored_paragraphs]

        chosen: list[str] = []
        for p in scored_paragraphs:
            if p.chunk_rerank_score < self.citation_min_logit:
                continue
            if (best_score - p.combined_score) > self.citation_margin:
                continue
            chosen.append(p.evidence_key)
            if len(chosen) >= self.max_citation_paragraphs:
                break

        return chosen, chosen, [p.to_dict() for p in scored_paragraphs]
