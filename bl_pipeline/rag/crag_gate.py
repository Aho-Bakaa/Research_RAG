"""Retrieval quality gate: numerical score-threshold gating plus optional
evidence-completeness rules supplied by a domain pack (see ``rag/domain``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

from bl_pipeline.rag.domain import DomainPack, load_domain_pack

# Used when domain checks are enabled without naming a pack, preserving the
# behaviour of earlier releases.
DEFAULT_DOMAIN_PACK = 'boundary_layer_transition'


@dataclass
class CRAGVerdict:
    is_sufficient: bool | None = None
    confidence: float | None = None
    detected_gaps: list[str] = field(default_factory=list)
    suggested_rewrites: list[str] = field(default_factory=list)
    verdict: str = 'NOT_ASSESSED'
    abstain: bool = False


class RetrievalQualityGate:
    def __init__(self, threshold: float | None = None, domain_checks: bool = False,
                 domain_pack: str | DomainPack | None = None):
        if threshold is not None and not math.isfinite(threshold):
            raise ValueError('Gate threshold must be finite')
        self.threshold = threshold
        self.domain_checks = domain_checks
        self.domain_pack = load_domain_pack(domain_pack or DEFAULT_DOMAIN_PACK) if domain_checks else None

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
            str(c.get('content') or (c.get('payload') or {}).get('content', '') or c.get('text', '') or '').strip()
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
            if rejected or not self.domain_checks or not nonempty_texts:
                return CRAGVerdict(
                    is_sufficient=False if rejected else None,
                    confidence=max_score,
                    detected_gaps=['Top score below gate threshold'] if rejected else [],
                    verdict='BELOW_THRESHOLD' if rejected else 'ABOVE_THRESHOLD',
                    abstain=rejected,
                )

        # 2. If threshold is None and chunks only carry scores (e.g. QASPER score-only probe), return NOT_ASSESSED
        if not nonempty_texts or not self.domain_checks:
            return CRAGVerdict(
                is_sufficient=None,
                confidence=max(scores) if scores else None,
                verdict='NOT_ASSESSED',
                abstain=False,
            )

        # 3. Domain completeness rules from the configured domain pack
        combined_text = '\n'.join(nonempty_texts)
        gaps: list[str] = []
        rewrites: list[str] = []
        triggered = [rule for rule in self.domain_pack.gap_rules if rule.needed(query or '')]
        for rule in triggered:
            if not rule.satisfied(combined_text):
                gaps.append(rule.gap)
                if rule.rewrite:
                    rewrites.append(rule.rewrite)

        if gaps:
            return CRAGVerdict(
                is_sufficient=False,
                confidence=None,
                detected_gaps=gaps,
                suggested_rewrites=rewrites,
                verdict='INCOMPLETE_EVIDENCE',
                abstain=False,
            )

        return CRAGVerdict(
            is_sufficient=None,
            confidence=None,
            detected_gaps=[],
            suggested_rewrites=[],
            verdict='NO_DOMAIN_GAPS_DETECTED' if triggered else 'NOT_ASSESSED',
            abstain=False,
        )
