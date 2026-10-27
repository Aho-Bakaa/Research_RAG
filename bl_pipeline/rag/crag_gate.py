"""Retrieval quality gate supporting both numerical score-threshold gating (QASPER / OOD)
and physical-domain completeness verification (39-paper boundary-layer transition corpus).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence


_GRID_DECAY_QUERY_RX = re.compile(r"\b(grid|bar|mesh|biplane|solidity|d\s*=|m\s*=)\b", re.IGNORECASE)
_TU_QUERY_RX = re.compile(r"\b(tu|turbulence\s+intensity|free[- ]stream\s+turbulence|fsti)\b", re.IGNORECASE)
_ONSET_QUERY_RX = re.compile(r"\b(onset|transition|re_theta|x_t|xt)\b", re.IGNORECASE)
_DECAY_EVIDENCE_RX = re.compile(
    r"\b(decay|roach|comte[- ]bellot|corrsin|kurian|x\s*-\s*x0|x/d|x/m|power\s+law|streamwise\s+evolution)\b",
    re.IGNORECASE,
)
_ONSET_EVIDENCE_RX = re.compile(
    r"\b(onset|re_theta|163|400|abu[- ]ghannam|mayle|fransson|dhawan|narasimha|langtry|menter|walters)\b",
    re.IGNORECASE,
)


@dataclass
class CRAGVerdict:
    is_sufficient: bool | None = None
    confidence: float | None = None
    detected_gaps: list[str] = field(default_factory=list)
    suggested_rewrites: list[str] = field(default_factory=list)
    verdict: str = 'NOT_ASSESSED'
    abstain: bool = False


class RetrievalQualityGate:
    def __init__(self, threshold: float | None = None):
        if threshold is not None and not math.isfinite(threshold):
            raise ValueError('Gate threshold must be finite')
        self.threshold = threshold

    def evaluate_retrieval(
        self,
        query: str,
        retrieved_chunks: Sequence[dict[str, Any]],
        flow_conditions: dict[str, Any] | None = None,
    ) -> CRAGVerdict:
        if not retrieved_chunks:
            return CRAGVerdict(
                is_sufficient=False,
                confidence=0.0,
                detected_gaps=['No evidence'],
                verdict='NO_EVIDENCE',
                abstain=True,
            )

        # Extract numeric scores if present
        scores: list[float] = []
        for chunk in retrieved_chunks:
            if not isinstance(chunk, dict):
                continue
            for key in ('rerank_score', 'score'):
                value = chunk.get(key)
                if value is None or isinstance(value, bool):
                    continue
                try:
                    score = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(score):
                    scores.append(score)
                    break

        # Extract chunk contents if present
        texts = [
            str(c.get('content') or c.get('payload', {}).get('content', '') or c.get('text', '')).strip()
            for c in retrieved_chunks
            if isinstance(c, dict)
        ]
        nonempty_texts = [t for t in texts if t]

        # 1. Explicit threshold check when threshold is configured
        if self.threshold is not None:
            if not scores:
                return CRAGVerdict(
                    is_sufficient=False,
                    detected_gaps=['No valid retrieval scores'],
                    verdict='INVALID_SCORES',
                    abstain=True,
                )
            max_score = max(scores)
            rejected = max_score < self.threshold
            return CRAGVerdict(
                is_sufficient=not rejected,
                confidence=max_score,
                detected_gaps=['Top score below gate threshold'] if rejected else [],
                verdict='BELOW_THRESHOLD' if rejected else 'ABOVE_THRESHOLD',
                abstain=rejected,
            )

        # 2. If threshold is None and chunks only carry scores (e.g. QASPER score-only probe), return NOT_ASSESSED
        if not nonempty_texts:
            return CRAGVerdict(
                is_sufficient=None,
                confidence=max(scores) if scores else None,
                verdict='NOT_ASSESSED',
                abstain=False,
            )

        # 3. Domain completeness check when chunk texts are provided (39-paper physics track)
        q_str = query or ''
        combined_text = '\n'.join(nonempty_texts)
        gaps: list[str] = []
        rewrites: list[str] = []

        needs_grid_decay = bool(_GRID_DECAY_QUERY_RX.search(q_str) and _TU_QUERY_RX.search(q_str))
        needs_onset = bool(_ONSET_QUERY_RX.search(q_str))

        if needs_grid_decay and not _DECAY_EVIDENCE_RX.search(combined_text):
            gaps.append('Missing turbulence decay law (e.g. Roach 1987 or Kurian-Fransson 2009) for grid/bar configuration')
            rewrites.append('grid turbulence decay law Tu(x) Roach 1987 Kurian Fransson mesh bar diameter')

        if needs_onset and not _ONSET_EVIDENCE_RX.search(combined_text):
            gaps.append('Missing transition onset correlation or model formulation')
            rewrites.append('boundary layer transition onset correlation Re_theta_t Abu-Ghannam Shaw Mayle')

        if gaps:
            return CRAGVerdict(
                is_sufficient=False,
                confidence=0.4,
                detected_gaps=gaps,
                suggested_rewrites=rewrites,
                verdict='INCOMPLETE_EVIDENCE',
                abstain=False,
            )

        return CRAGVerdict(
            is_sufficient=True,
            confidence=max(scores) if scores else 1.0,
            detected_gaps=[],
            suggested_rewrites=[],
            verdict='PASS',
            abstain=False,
        )
