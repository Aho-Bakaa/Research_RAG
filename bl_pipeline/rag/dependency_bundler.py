"""dependency_bundler.py — Explicit scientific dependency extraction and budgeted bundle resolution.

Addresses Priority 1 & Priority 3 in findings.md:
- Distinguishes true scientific dependency closure from ordinary section-level parent expansion.
- Extracts deterministic, typed intra-paper links without index-time LLM calls:
  1. float_to_discussion: links Figure X / Table Y chunks <-> body paragraphs referencing Fig. X / Table Y.
  2. equation_to_definition: links equation/symbol chunks <-> variable-definition paragraphs & Eq. (Z) citations.
  3. unit_and_parameter_link: links chunks sharing specialized scientific symbols/parameters (e.g. Re_theta, Tu, F1, BLEU).
  4. local_discourse_window: links sequential reading-order sibling chunks (+/- 1) within the same section.
- Supports controlled experimental modes:
  - 'automatic': transitive typed links, seeded with focal and local-window context.
  - 'local_window': +/- 1 sibling chunks in reading order.
  - 'shuffled': null-hypothesis control substituting random same-paper chunks of matched token length.
  - 'oracle': diagnostic mode linking gold-annotated evidence chunks when oracle references are provided.
- Proposes typed closures; the serialized-context packer admits or rejects whole bundles.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import random
import re
from typing import Any, Callable, Sequence

from bl_pipeline.rag.graph.structure_graph import DocumentStructureGraph
from bl_pipeline.rag.hybrid_search import tokenize_scientific_text
from bl_pipeline.rag.structured_chunker import StructuredChunk
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter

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

    def propose_bundles(self, focal_chunks, query, chunk_score_map=None,
                        mode='automatic', oracle_evidence=None):
        """Propose transitive typed closures; budget admission belongs to the packer.

        Local discourse neighbors are one hop only. Oracle mode requires an explicit
        annotation list, including [] for no evidence. Shuffled controls match exact
        serialized standalone unit lengths, including source headers. Final joint
        rendering is still checked by the packer. Unmatched bundles are excluded.
        """
        if mode not in ('automatic', 'local_window', 'shuffled', 'oracle'):
            raise ValueError('Unknown dependency mode')
        if mode == 'oracle' and oracle_evidence is None:
            raise ValueError('Oracle dependencies require explicit diagnostic evidence')
        score_map = chunk_score_map or {}
        q_tokens = set(tokenize_scientific_text(query))
        focal_ids = {c.chunk_id for c in focal_chunks}
        def unit_cost(c):
            item = RetrievedFocalItem(c.chunk_id, c.paper_id, c.element_type,
                self._canonical_text(c), section_path=c.section_path, page=c.page)
            return self.token_counter(SemanticTokenBudgeter._render([item], {}))
        bundles = []
        for focal in focal_chunks:
            links, seen, queue = [], {focal.chunk_id}, [focal]
            if mode == 'oracle':
                gold = [e.removeprefix('FLOAT SELECTED: ').strip() for e in oracle_evidence]
                raw = [(c, 'oracle_evidence', 'gold_reference', focal.chunk_id)
                       for c in self.paper_chunks.get(focal.paper_id, [])
                       if c.chunk_id != focal.chunk_id and any(g and g in self._canonical_text(c) for g in gold)]
            else:
                raw = []
                while queue:
                    current = queue.pop(0)
                    for target, kind, anchor in self._find_automatic_links_for_chunk(
                            current, include_typed=mode != 'local_window',
                            include_local_window=current.chunk_id == focal.chunk_id):
                        if target.chunk_id in seen:
                            continue
                        seen.add(target.chunk_id)
                        raw.append((target, kind, anchor, current.chunk_id))
                        if mode != 'local_window':
                            queue.append(target)
            unmatched = []
            if mode == 'shuffled':
                rng = random.Random(hashlib.sha256(f'{query}:{focal.chunk_id}'.encode()).hexdigest())
                excluded = focal_ids | {c.chunk_id for c, _, _, _ in raw}
                pool = [c for c in self.paper_chunks.get(focal.paper_id, []) if c.chunk_id not in excluded]
                replacements = []
                used = set()
                for original, kind, anchor, source in raw:
                    cost = unit_cost(original)
                    matches = [c for c in pool if c.chunk_id not in used
                               and unit_cost(c) == cost]
                    if not matches:
                        unmatched.append(original.chunk_id)
                        continue
                    target = rng.choice(matches)
                    used.add(target.chunk_id)
                    replacements.append((target, 'shuffled_control', anchor, focal.chunk_id))
                raw = replacements
            for target, kind, anchor, source in raw:
                text = self._canonical_text(target)
                lexical = len(q_tokens & set(tokenize_scientific_text(text))) / max(1, len(q_tokens))
                links.append(DependencyLink(source, target.chunk_id, kind, anchor, text,
                             LINK_PRIORITY[kind], float(score_map.get(target.chunk_id, 0)) + 2 * lexical,
                             self.token_counter(text)).to_dict())
            bundles.append({'focal_id': focal.chunk_id, 'links': links,
                            'unmatched_control_ids': unmatched})
        return bundles
