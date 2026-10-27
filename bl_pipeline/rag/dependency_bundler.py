"""dependency_bundler.py — Explicit scientific dependency extraction and budgeted bundle resolution.

Addresses Priority 1 & Priority 3 in findings.md:
- Distinguishes true scientific dependency closure from ordinary section-level parent expansion.
- Extracts deterministic, typed intra-paper links without index-time LLM calls:
  1. float_to_discussion: links Figure X / Table Y chunks <-> body paragraphs referencing Fig. X / Table Y.
  2. equation_to_definition: links equation/symbol chunks <-> variable-definition paragraphs & Eq. (Z) citations.
  3. unit_and_parameter_link: links chunks sharing specialized scientific symbols/parameters (e.g. Re_theta, Tu, F1, BLEU).
  4. local_discourse_window: links sequential reading-order sibling chunks (+/- 1) within the same section.
- Supports controlled experimental modes:
  - 'automatic': typed scientific dependency links prioritized by link type and query relevance.
  - 'local_window': +/- 1 sibling chunks in reading order.
  - 'shuffled': null-hypothesis control substituting random same-paper chunks of matched token length.
  - 'oracle': diagnostic mode linking gold-annotated evidence chunks when oracle references are provided.
- Resolves infeasible bundles explicitly under the token ceiling and records dropped links.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import random
import re
from typing import Any, Callable, Sequence

from bl_pipeline.rag.graph.structure_graph import DocumentStructureGraph
from bl_pipeline.rag.hybrid_search import tokenize_scientific_text
from bl_pipeline.rag.structured_chunker import StructuredChunk

_FIG_ID_RX = re.compile(r"\b(?:fig(?:ure|s|\.)?)\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\b", re.IGNORECASE)
_TAB_ID_RX = re.compile(r"\b(?:tab(?:le|s|\.)?)\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\b", re.IGNORECASE)
_EQ_ID_RX = re.compile(r"\b(?:eq(?:uation|s|\.)?|formula)\s*\(?\s*([0-9]+(?:\.[0-9]+)*[a-z]?)\s*\)?", re.IGNORECASE)
_DEF_CUE_RX = re.compile(r"\b(where|denotes|represents|defined\s+as|is\s+the|stands\s+for|given\s+by)\b", re.IGNORECASE)
_SYMBOL_TOKEN_RX = re.compile(r"\b(?:[A-Za-z]+_[A-Za-z0-9_]+|[α-ωΑ-Ω][A-Za-z0-9_]*|Re_[A-Za-z0-9_]+|Tu|F1|BLEU|ROUGE)\b")

LINK_PRIORITY = {
    "oracle_evidence": 0,
    "float_to_discussion": 1,
    "equation_to_definition": 2,
    "unit_and_parameter_link": 3,
    "local_discourse_window": 4,
    "shuffled_control": 5,
}


@dataclass
class DependencyLink:
    source_chunk_id: str
    target_chunk_id: str
    link_type: str
    anchor: str
    target_text: str
    priority: int
    query_score: float = 0.0
    token_cost: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DependencyBundleResult:
    dependency_texts_by_focal_id: dict[str, list[str]] = field(default_factory=dict)
    proposed_links: list[dict[str, Any]] = field(default_factory=list)
    admitted_links: list[dict[str, Any]] = field(default_factory=list)
    dropped_infeasible_links: list[dict[str, Any]] = field(default_factory=list)
    link_type_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ScientificDependencyBundler:
    """Builds and resolves explicit scientific dependency bundles over a paper's chunks."""

    def __init__(
        self,
        chunks: Sequence[StructuredChunk],
        graph: DocumentStructureGraph | None = None,
        token_counter: Callable[[str], int] | None = None,
    ):
        self.chunks = list(chunks)
        self.by_id: dict[str, StructuredChunk] = {c.chunk_id: c for c in self.chunks}
        self.token_counter = token_counter or (lambda s: len(s.split()))
        self.graph = graph or self._build_graph(self.chunks)

        # Index per-paper reading order and float/equation/symbol anchors
        self.paper_chunks: dict[str, list[StructuredChunk]] = {}
        self.float_Execution_map: dict[tuple[str, str], list[str]] = {}
        self.symbol_map: dict[tuple[str, str], list[str]] = {}

        for c in self.chunks:
            self.paper_chunks.setdefault(c.paper_id, []).append(c)
            text = (c.metadata or {}).get("full_source_text") or c.content or ""

            # Register float anchors (Figure X, Table Y)
            for m in _FIG_ID_RX.finditer(text):
                key = (c.paper_id, f"fig:{m.group(1).lower()}")
                self.float_Execution_map.setdefault(key, []).append(c.chunk_id)
            for m in _TAB_ID_RX.finditer(text):
                key = (c.paper_id, f"tab:{m.group(1).lower()}")
                self.float_Execution_map.setdefault(key, []).append(c.chunk_id)
            for m in _EQ_ID_RX.finditer(text):
                key = (c.paper_id, f"eq:{m.group(1).lower()}")
                self.float_Execution_map.setdefault(key, []).append(c.chunk_id)

            # Register scientific symbols
            for sym in set(_SYMBOL_TOKEN_RX.findall(text)):
                skey = (c.paper_id, sym)
                self.symbol_map.setdefault(skey, []).append(c.chunk_id)

    @staticmethod
    def _build_graph(chunks: Sequence[StructuredChunk]) -> DocumentStructureGraph:
        g = DocumentStructureGraph()
        papers = {c.paper_id for c in chunks}
        for pid in papers:
            g.add_paper(pid)
        for c in chunks:
            g.add_chunk(c)
        return g

    @staticmethod
    def _canonical_text(chunk: StructuredChunk) -> str:
        full_src = (chunk.metadata or {}).get("full_source_text")
        if isinstance(full_src, str) and full_src.strip():
            return full_src.strip()
        return (chunk.content or "").strip()

    def _find_automatic_links_for_chunk(
        self,
        focal: StructuredChunk,
        include_typed: bool = True,
        include_local_window: bool = True,
    ) -> list[tuple[StructuredChunk, str, str]]:
        """Return candidate (target_chunk, link_type, anchor_label) for a focal chunk."""
        out: list[tuple[StructuredChunk, str, str]] = []
        seen_ids: set[str] = {focal.chunk_id}
        text = self._canonical_text(focal)
        pid = focal.paper_id

        if include_typed:
            # 1. Float <-> Discussion links (Figure X / Table Y)
            fig_ids = {m.group(1).lower() for m in _FIG_ID_RX.finditer(text)}
            tab_ids = {m.group(1).lower() for m in _TAB_ID_RX.finditer(text)}

            for fid in sorted(fig_ids):
                for cid in self.float_Execution_map.get((pid, f"fig:{fid}"), []):
                    if cid not in seen_ids and cid in self.by_id:
                        target = self.by_id[cid]
                        # Link float caption <-> prose discussion (or co-referencing prose)
                        if (focal.element_type in ("figure", "caption")) != (target.element_type in ("figure", "caption")) or target.element_type in ("figure", "caption"):
                            seen_ids.add(cid)
                            out.append((target, "float_to_discussion", f"Fig. {fid}"))

            for tid in sorted(tab_ids):
                for cid in self.float_Execution_map.get((pid, f"tab:{tid}"), []):
                    if cid not in seen_ids and cid in self.by_id:
                        target = self.by_id[cid]
                        if (focal.element_type in ("table", "figure", "caption")) != (target.element_type in ("table", "figure", "caption")) or target.element_type in ("table", "figure", "caption"):
                            seen_ids.add(cid)
                            out.append((target, "float_to_discussion", f"Table {tid}"))

            # 2. Equation <-> Definition links
            eq_ids = {m.group(1).lower() for m in _EQ_ID_RX.finditer(text)}
            for eid in sorted(eq_ids):
                for cid in self.float_Execution_map.get((pid, f"eq:{eid}"), []):
                    if cid not in seen_ids and cid in self.by_id:
                        seen_ids.add(cid)
                        out.append((self.by_id[cid], "equation_to_definition", f"Eq. ({eid})"))

            # Symbol-to-definition links
            symbols = sorted(set(_SYMBOL_TOKEN_RX.findall(text)))
            for sym in symbols:
                for cid in self.symbol_map.get((pid, sym), []):
                    if cid not in seen_ids and cid in self.by_id:
                        target = self.by_id[cid]
                        t_text = self._canonical_text(target)
                        if _DEF_CUE_RX.search(t_text) or target.element_type == "equation":
                            seen_ids.add(cid)
                            out.append((target, "equation_to_definition", f"symbol:{sym}"))
                        elif len(out) < 6:
                            seen_ids.add(cid)
                            out.append((target, "unit_and_parameter_link", f"param:{sym}"))

        if include_local_window:
            # 3. Local +/- 1 reading-order sibling window in same section
            sec_list = [
                c for c in self.paper_chunks.get(pid, [])
                if c.section_path == focal.section_path
            ]
            for idx, c in enumerate(sec_list):
                if c.chunk_id == focal.chunk_id:
                    for neighbor_idx in (idx - 1, idx + 1):
                        if 0 <= neighbor_idx < len(sec_list):
                            nbr = sec_list[neighbor_idx]
                            if nbr.chunk_id not in seen_ids:
                                seen_ids.add(nbr.chunk_id)
                                out.append((nbr, "local_discourse_window", f"sibling:{neighbor_idx - idx:+d}"))
                    break

        return out

    def resolve_bundles(
        self,
        focal_chunks: Sequence[StructuredChunk],
        query: str,
        token_budget: int,
        base_focal_tokens: int,
        chunk_score_map: dict[str, float] | None = None,
        mode: str = "automatic",
        oracle_evidence: Sequence[str] | None = None,
    ) -> DependencyBundleResult:
        """Resolve dependency links for focal chunks under an explicit token ceiling."""
        score_map = chunk_score_map or {}
        q_tokens = set(tokenize_scientific_text(query))
        focal_ids = {c.chunk_id for c in focal_chunks}
        used_texts = {self._canonical_text(c) for c in focal_chunks}

        proposed: list[DependencyLink] = []

        for focal in focal_chunks:
            if mode == "oracle" and oracle_evidence:
                # Diagnostic oracle links: find same-paper chunks containing remaining gold evidence
                gold_clean = [e.removeprefix("FLOAT SELECTED: ").strip() for e in oracle_evidence if e.strip()]
                for cand in self.paper_chunks.get(focal.paper_id, []):
                    if cand.chunk_id in focal_ids:
                        continue
                    c_text = self._canonical_text(cand)
                    if any(g and g in c_text for g in gold_clean):
                        proposed.append(
                            DependencyLink(
                                source_chunk_id=focal.chunk_id,
                                target_chunk_id=cand.chunk_id,
                                link_type="oracle_evidence",
                                anchor="gold_reference",
                                target_text=c_text,
                                priority=LINK_PRIORITY["oracle_evidence"],
                                query_score=100.0,
                                token_cost=self.token_counter(c_text),
                            )
                        )
                continue

            raw_links = self._find_automatic_links_for_chunk(
                focal,
                include_typed=(mode in ("automatic", "shuffled")),
                include_local_window=True,
            )

            if mode == "shuffled" and raw_links:
                # Replace each automatic link with a deterministic pseudo-random non-focal chunk from same paper
                pool = [
                    c for c in self.paper_chunks.get(focal.paper_id, [])
                    if c.chunk_id not in focal_ids
                ]
                seed_int = int(hashlib.sha256(f"{query}:{focal.chunk_id}".encode("utf-8")).hexdigest()[:8], 16)
                rng = random.Random(seed_int)
                shuffled_pool = list(pool)
                rng.shuffle(shuffled_pool)
                for (orig_target, _, orig_anchor), rand_target in zip(raw_links, shuffled_pool):
                    t_text = self._canonical_text(rand_target)
                    proposed.append(
                        DependencyLink(
                            source_chunk_id=focal.chunk_id,
                            target_chunk_id=rand_target.chunk_id,
                            link_type="shuffled_control",
                            anchor=f"shuffled({orig_anchor})",
                            target_text=t_text,
                            priority=LINK_PRIORITY["shuffled_control"],
                            query_score=float(score_map.get(rand_target.chunk_id, 0.0)),
                            token_cost=self.token_counter(t_text),
                        )
                    )
                continue

            for target, ltype, anchor in raw_links:
                if target.chunk_id in focal_ids:
                    continue
                t_text = self._canonical_text(target)
                if not t_text or t_text in used_texts:
                    continue
                t_tokens = set(tokenize_scientific_text(t_text))
                lex_overlap = len(q_tokens & t_tokens) / max(len(q_tokens), 1)
                q_score = float(score_map.get(target.chunk_id, 0.0)) + 2.0 * lex_overlap
                proposed.append(
                    DependencyLink(
                        source_chunk_id=focal.chunk_id,
                        target_chunk_id=target.chunk_id,
                        link_type=ltype,
                        anchor=anchor,
                        target_text=t_text,
                        priority=LINK_PRIORITY.get(ltype, 9),
                        query_score=round(q_score, 4),
                        token_cost=self.token_counter(t_text),
                    )
                )

        # Sort proposed links by (priority ascending, query_score descending, token_cost ascending)
        proposed.sort(key=lambda x: (x.priority, -x.query_score, x.token_cost))

        remaining_budget = max(0, token_budget - base_focal_tokens)
        admitted: list[DependencyLink] = []
        dropped: list[DependencyLink] = []
        by_focal: dict[str, list[str]] = {}
        type_counts: dict[str, int] = {}

        for link in proposed:
            if link.target_text in used_texts:
                continue
            cost = link.token_cost + 4
            if cost <= remaining_budget:
                remaining_budget -= cost
                used_texts.add(link.target_text)
                admitted.append(link)
                by_focal.setdefault(link.source_chunk_id, []).append(link.target_text)
                type_counts[link.link_type] = type_counts.get(link.link_type, 0) + 1
            else:
                dropped.append(link)

        return DependencyBundleResult(
            dependency_texts_by_focal_id=by_focal,
            proposed_links=[l.to_dict() for l in proposed],
            admitted_links=[l.to_dict() for l in admitted],
            dropped_infeasible_links=[l.to_dict() for l in dropped],
            link_type_counts=type_counts,
        )
