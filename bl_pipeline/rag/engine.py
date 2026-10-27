"""Unified Scientific RAG engine supporting both:
1. Pre-parsed benchmark datasets (e.g., QASPER 281 papers, known-paper or open-corpus retrieval)
2. Layout-parsed scientific PDFs & Qdrant multi-track indices (e.g., the 39 boundary-layer transition papers)

Features:
- Typed structure-preserving chunks with token-aware encoder segmentation (> max_encoder_tokens)
- Domain-aware scientific BM25 + dense vector retrieval + weighted RRF fusion + cross-encoder reranking
- Six controlled context selection policies under a shared token budget:
  * 'focal_only'
  * 'parent_expansion'
  * 'query_ranked_parent'
  * 'reranked_pool_fill'
  * 'mmr_pool_fill'
  * 'dependency_bundle'
- Decoupled paragraph-level supporting evidence selection ('all_focal', 'top_k_chunks', 'paragraph_calibrated')
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import math
import re
from typing import Any, Callable, Sequence
import uuid

import numpy as np

from bl_pipeline.rag.config import RAGConfig, default_subword_token_counter
from bl_pipeline.rag.crag_gate import RetrievalQualityGate
from bl_pipeline.rag.dependency_bundler import ScientificDependencyBundler
from bl_pipeline.rag.evidence_selector import SupportingEvidenceSelector, is_evidence_visible_in_context
from bl_pipeline.rag.graph.structure_graph import DocumentStructureGraph
from bl_pipeline.rag.hybrid_search import tokenize_scientific_text
from bl_pipeline.rag.mmr import select_diverse_chunks_mmr
from bl_pipeline.rag.structured_chunker import StructurePreservingChunker, StructuredChunk
from bl_pipeline.rag.token_budgeter import RetrievedFocalItem, SemanticTokenBudgeter

_BM25_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "what", "which", "who", "whom", "whose", "where", "when",
    "why", "how", "that", "this", "these", "those", "and", "or", "but", "if",
    "as", "into", "about", "between", "through", "during", "before", "after",
    "above", "below", "can", "could", "would", "should", "may", "might", "will",
    "paper", "study", "work", "authors", "used", "using",
}


def _bm25_tokens(text: str) -> list[str]:
    """Tokenize text preserving scientific symbols, Greek aliases, and numbers while removing noisy stopwords."""
    sci_tokens = tokenize_scientific_text(text)
    filtered = [t for t in sci_tokens if t not in _BM25_STOPWORDS]
    if filtered:
        return filtered
    # Fallback to basic word tokens if everything was filtered
    return [
        t for t in re.findall(r"\w+|[^\w\s]", (text or "").lower())
        if t not in {"?", "!", ",", ".", ";", ":", '"', "'"}
    ]


class DocumentBM25:
    """Scientific-token-aware BM25 scorer with optional paper-id attribution boost for multi-paper corpora."""

    def __init__(self, corpus: Sequence[str], paper_ids: Sequence[str] | None = None):
        self.tf = [Counter(_bm25_tokens(s)) for s in corpus]
        self.paper_ids = list(paper_ids) if paper_ids is not None else None
        self.lengths = [sum(x.values()) for x in self.tf]
        self.avg = sum(self.lengths) / max(len(corpus), 1) or 1.0
        self.df = Counter(t for terms in self.tf for t in terms)

    def score(self, query: str, allow_paper_id_boost: bool = False) -> list[float]:
        tokens = _bm25_tokens(query or "")
        if not tokens or not self.tf:
            return [0.0] * len(self.tf)

        query_year = next(
            (t for t in tokens if t.isdigit() and len(t) == 4 and 1900 <= int(t) <= 2030),
            None,
        )
        out: list[float] = []
        n_docs = len(self.tf)
        for idx, (terms, length) in enumerate(zip(self.tf, self.lengths)):
            s = sum(
                math.log(1.0 + (n_docs - self.df[t] + 0.5) / (self.df[t] + 0.5))
                * terms[t] * 2.5
                / (terms[t] + 1.5 * (0.25 + 0.75 * length / self.avg))
                for t in tokens
                if terms[t]
            )
            if allow_paper_id_boost and self.paper_ids is not None and s > 0.0:
                pid = (self.paper_ids[idx] or "").lower()
                author_matches = sum(1 for t in tokens if len(t) > 3 and t in pid)
                has_year = query_year is not None and query_year in pid
                if author_matches >= 2 or (author_matches >= 1 and has_year):
                    s += 4.0
            out.append(s)
        return out


class ScientificRAG:
    """Unified RAG engine for both pre-parsed benchmark datasets (QASPER) and parsed PDF corpora (39 papers)."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        token_counter: Callable[[str], int] | None = None,
        dense_model: Any = None,
        reranker: Any = None,
    ):
        self.config = config or RAGConfig()
        self.token_counter = token_counter or default_subword_token_counter
        self.budgeter = SemanticTokenBudgeter(self.config.context_budget, self.token_counter)
        self.gate = RetrievalQualityGate(self.config.gate_threshold)
        self.evidence_selector = SupportingEvidenceSelector(
            policy=self.config.evidence_selection_policy,
            citation_top_k=self.config.citation_top_k,
            citation_min_logit=self.config.citation_min_logit,
            citation_margin=self.config.citation_margin,
            max_citation_paragraphs=self.config.max_citation_paragraphs,
        )
        if dense_model is None:
            from sentence_transformers import SentenceTransformer
            dense_model = SentenceTransformer(self.config.dense_model, revision=self.config.dense_revision)
        if reranker is None:
            from sentence_transformers import CrossEncoder
            reranker = CrossEncoder(self.config.reranker_model, revision=self.config.reranker_revision)
        self.dense = dense_model
        self.reranker = reranker
        self.chunks: list[StructuredChunk] = []
        self.parents: dict[str, StructuredChunk] = {}
        self.vectors: np.ndarray | None = None
        self.graph: DocumentStructureGraph = DocumentStructureGraph()
        self.bundler: ScientificDependencyBundler | None = None
        self.overlong_segmented_count: int = 0

    def index_elements(self, elements: Sequence[Any]) -> list[StructuredChunk]:
        """Chunk and index DocumentElements (from PDFs or pre-parsed QASPER papers)."""
        papers: dict[str, list[Any]] = {}
        for element in elements:
            papers.setdefault(element.paper_id, []).append(element)

        chunker = StructurePreservingChunker(
            max_encoder_tokens=self.config.max_encoder_tokens,
            token_counter=self.token_counter,
        )
        chunks = [
            c
            for paper_id, group in papers.items()
            for c in chunker.chunk_elements(group, paper_id=paper_id)
        ]
        return self.index_chunks(chunks)

    def index_chunks(self, chunks: Sequence[StructuredChunk]) -> list[StructuredChunk]:
        """Assign deterministic UUID5 identifiers, build structure graph, and encode child chunks."""
        chunks = list(chunks)
        papers: dict[str, list[StructuredChunk]] = {}
        for c in chunks:
            papers.setdefault(c.paper_id, []).append(c)

        mapping: dict[str, str] = {}
        for paper_id, paper_chunks in papers.items():
            for i, c in enumerate(paper_chunks):
                mapping[c.chunk_id] = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"{c.paper_id}:{c.section_path}:{i}:{c.content}")
                )
        for c in chunks:
            old = c.chunk_id
            c.chunk_id = mapping[old]
            c.parent_id = mapping.get(c.parent_id, c.parent_id)

        parents = {c.chunk_id: c for c in chunks if c.element_type == "parent"}
        children = [c for c in chunks if c.element_type != "parent"]
        for c in children:
            if c.parent_id not in parents:
                raise ValueError("Orphan child")

        self.parents = parents
        self.chunks = children
        self.overlong_segmented_count = sum(
            1 for c in children if (c.metadata or {}).get("segment_count", 1) > 1
        )
        self.vectors = (
            np.asarray(
                self.dense.encode(
                    [self._embedding_text(c) for c in children],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )
            if children
            else np.empty((0, 0))
        )
        self.graph = DocumentStructureGraph()
        for pid in papers:
            self.graph.add_paper(pid)
        for c in children:
            self.graph.add_chunk(c)
        self.bundler = ScientificDependencyBundler(
            children,
            graph=self.graph,
            token_counter=self.token_counter,
        )
        return chunks

    def load_from_qdrant(
        self,
        qdrant_store: Any,
        tracks: Sequence[str] = ("text", "equation", "table", "figure"),
        parent_track: str = "parent",
    ) -> int:
        """Load pre-indexed chunks from a QdrantMultiTrackStore (e.g. the 39-paper corpus) into ScientificRAG."""
        parents: dict[str, StructuredChunk] = {}
        parent_pts, _ = qdrant_store.client.scroll(parent_track, limit=20000, with_payload=True, with_vectors=False)
        for pt in parent_pts:
            p = pt.payload or {}
            cid = str(p.get("chunk_id") or pt.id)
            parents[cid] = StructuredChunk(
                chunk_id=cid,
                parent_id=None,
                paper_id=str(p.get("paper_id", "")),
                page=int(p.get("page", 1) or 1),
                section_path=str(p.get("section_path", "")),
                heading_level=int(p.get("heading_level", 0) or 0),
                element_type="parent",
                content=str(p.get("content", "")),
                metadata=dict(p),
            )

        children: list[StructuredChunk] = []
        for t in tracks:
            pts, _ = qdrant_store.client.scroll(t, limit=25000, with_payload=True, with_vectors=False)
            for pt in pts:
                p = pt.payload or {}
                cid = str(p.get("chunk_id") or pt.id)
                pid = str(p.get("parent_id") or "")
                paper_id = str(p.get("paper_id", ""))
                sec_path = str(p.get("section_path", "Root"))
                content = str(p.get("content", ""))
                if not pid or pid not in parents:
                    synth_pid = f"parent:{paper_id}:{sec_path}"
                    if synth_pid not in parents:
                        parents[synth_pid] = StructuredChunk(
                            chunk_id=synth_pid,
                            parent_id=None,
                            paper_id=paper_id,
                            page=int(p.get("page", 1) or 1),
                            section_path=sec_path,
                            element_type="parent",
                            content=content,
                        )
                    pid = synth_pid
                meta = dict(p)
                meta.setdefault("source_evidence", [content])
                children.append(
                    StructuredChunk(
                        chunk_id=cid,
                        parent_id=pid,
                        paper_id=paper_id,
                        page=int(p.get("page", 1) or 1),
                        section_path=sec_path,
                        heading_level=int(p.get("heading_level", 0) or 0),
                        element_type=str(p.get("element_type", t)),
                        content=content,
                        metadata=meta,
                    )
                )

        self.parents = parents
        self.chunks = children
        self.vectors = (
            np.asarray(
                self.dense.encode(
                    [self._embedding_text(c) for c in children],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )
            if children
            else np.empty((0, 0))
        )
        self.graph = DocumentStructureGraph()
        for c in children:
            self.graph.add_paper(c.paper_id)
            self.graph.add_chunk(c)
        self.bundler = ScientificDependencyBundler(
            children,
            graph=self.graph,
            token_counter=self.token_counter,
        )
        return len(children)

    @staticmethod
    def _embedding_text(c: StructuredChunk) -> str:
        return f"Section: {c.section_path}\n{c.content}"

    @staticmethod
    def _rank_parent_paragraphs_by_query(parent_text: str, query: str) -> str:
        """Order paragraphs within a parent section by query lexical similarity (query_ranked_parent control)."""
        paragraphs = [p.strip() for p in (parent_text or "").split("\n\n") if p.strip()]
        if len(paragraphs) <= 1:
            return parent_text
        bm25 = DocumentBM25(paragraphs)
        scores = bm25.score(query)
        ranked = [
            p for _, _, p in sorted(
                zip(scores, range(len(paragraphs)), paragraphs),
                key=lambda x: (-x[0], x[1]),
            )
        ]
        return "\n\n".join(ranked)

    def retrieve(
        self,
        query: str,
        paper_id: str | None = None,
        oracle_evidence: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        eligible = [
            i for i, c in enumerate(self.chunks)
            if paper_id is None or c.paper_id == paper_id
        ]
        if not eligible:
            return {
                "rankings": {k: [] for k in ("dense", "bm25", "hybrid", "hybrid_rerank_pool", "reranked")},
                "selected_evidence": [],
                "delivered_evidence": [],
                "selected_ids": [],
                "context": "",
                "context_tokens": 0,
                "omitted_ids": [],
                "gate": asdict(self.gate.evaluate_retrieval(query, [])),
                "context_policy": cfg.context_policy,
                "evidence_selection_policy": cfg.evidence_selection_policy,
            }

        # 1. Filter before both modalities: no unscoped lexical escape.
        texts = [self._embedding_text(self.chunks[i]) for i in eligible]
        elig_paper_ids = [self.chunks[i].paper_id for i in eligible]
        bm25 = DocumentBM25(texts, paper_ids=elig_paper_ids).score(
            query,
            allow_paper_id_boost=cfg.allow_paper_id_boost and (paper_id is None),
        )
        q = np.asarray(
            self.dense.encode(
                [cfg.query_instruction + query],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )[0]
        sims = self.vectors[eligible] @ q
        rank = lambda scores: [
            eligible[j]
            for j in sorted(range(len(eligible)), key=lambda j: (-float(scores[j]), j))[: cfg.retrieval_k]
        ]
        dense = rank(sims)
        sparse = rank(bm25)
        elig_pos = {idx: pos for pos, idx in enumerate(eligible)}
        # Do not award sparse RRF points to zero-overlap candidates.
        sparse = [i for i in sparse if bm25[elig_pos[i]] > 0]

        # 2. Weighted Reciprocal Rank Fusion
        rrf: Counter[int] = Counter()
        for r, i in enumerate(dense, 1):
            rrf[i] += cfg.dense_rrf_weight / (60.0 + r)
        for r, i in enumerate(sparse, 1):
            rrf[i] += cfg.sparse_rrf_weight / (60.0 + r)

        hybrid = sorted(rrf, key=lambda i: (-rrf[i], i))[: cfg.retrieval_k]
        pool = hybrid[: cfg.rerank_k]

        # 3. Cross-Encoder Reranking
        scores = self.reranker.predict([(query, self._embedding_text(self.chunks[i])) for i in pool])
        if len(scores) != len(pool) or not np.isfinite(scores).all():
            raise ValueError("Invalid reranker output")
        ordered = sorted(zip(pool, scores), key=lambda x: (-float(x[1]), x[0]))
        reranked = [i for i, _ in ordered]

        # 4. Quality Gate Assessment
        gate = self.gate.evaluate_retrieval(query, [{"rerank_score": float(s)} for _, s in ordered])

        # Resolve effective policy (respecting legacy expand_parents=False flag)
        effective_policy = cfg.context_policy
        if not cfg.expand_parents and effective_policy == "parent_expansion":
            effective_policy = "focal_only"

        # 5. Context Selection & Assembly Policy under shared token budget
        dependency_diag: dict[str, Any] | None = None
        if gate.abstain:
            selected_for_context: list[tuple[int, float]] = []
            focal_slice: list[tuple[int, float]] = []
        elif effective_policy in ("focal_only", "parent_expansion", "query_ranked_parent", "dependency_bundle"):
            focal_slice = ordered[: cfg.evidence_k]
            selected_for_context = focal_slice
        elif effective_policy == "reranked_pool_fill":
            focal_slice = ordered[: cfg.evidence_k]
            selected_for_context = ordered
        elif effective_policy == "mmr_pool_fill":
            focal_slice = ordered[: cfg.evidence_k]
            mmr_cands = [
                {"idx": i, "score": float(s), "content": self.chunks[i].content}
                for i, s in ordered
            ]
            mmr_embs = [self.vectors[i].tolist() for i, _ in ordered]
            mmr_selected = select_diverse_chunks_mmr(
                mmr_cands,
                embeddings=mmr_embs,
                limit=len(ordered),
                lambda_param=cfg.mmr_lambda,
            )
            selected_for_context = [(int(c["idx"]), float(c["score"])) for c in mmr_selected]
        else:
            raise ValueError(f"Unknown context_policy: {effective_policy}")

        # Build dependency bundles if policy == 'dependency_bundle'
        dep_texts_by_id: dict[str, list[str]] = {}
        if effective_policy == "dependency_bundle" and selected_for_context and self.bundler is not None:
            focal_objs = [self.chunks[i] for i, _ in selected_for_context]
            base_tokens = sum(
                self.token_counter((c.metadata or {}).get("full_source_text") or c.content or "") + 24
                for c in focal_objs
            )
            chunk_score_map = {self.chunks[i].chunk_id: float(s) for i, s in ordered}
            bundle_res = self.bundler.resolve_bundles(
                focal_chunks=focal_objs,
                query=query,
                token_budget=cfg.context_budget,
                base_focal_tokens=base_tokens,
                chunk_score_map=chunk_score_map,
                mode=cfg.dependency_mode,
                oracle_evidence=oracle_evidence,
            )
            dep_texts_by_id = bundle_res.dependency_texts_by_focal_id
            dependency_diag = bundle_res.to_dict()

        items: list[RetrievedFocalItem] = []
        for i, score in selected_for_context:
            c = self.chunks[i]
            parent = self.parents[c.parent_id]
            parent_text = ""
            if effective_policy == "parent_expansion":
                parent_text = parent.content
            elif effective_policy == "query_ranked_parent":
                parent_text = self._rank_parent_paragraphs_by_query(parent.content, query)

            items.append(
                RetrievedFocalItem(
                    item_id=c.chunk_id,
                    paper_id=c.paper_id,
                    element_type=c.element_type,
                    content=c.content,
                    score=float(score),
                    section_path=c.section_path,
                    page=c.page,
                    parent_section_text=parent_text,
                    dependency_texts=dep_texts_by_id.get(c.chunk_id, []),
                    metadata=c.metadata,
                )
            )

        # If dependency_bundle still has leftover token budget after packing dependencies,
        # optionally offer remaining reranked pool items so budget headroom is not wasted.
        packed = self.budgeter.pack(
            items,
            query=query,
            expand=(effective_policy in ("parent_expansion", "query_ranked_parent", "dependency_bundle")),
        )

        # 6. Supporting Evidence Prediction (Decoupled from Reader Context Window)
        ordered_chunk_pairs = [(self.chunks[i], float(s)) for i, s in ordered]
        focal_chunk_pairs = [(self.chunks[i], float(s)) for i, s in focal_slice]
        selected_ev, delivered_ev, para_diag = self.evidence_selector.select_evidence(
            query=query,
            ordered_candidates=ordered_chunk_pairs,
            selected_focal=focal_chunk_pairs,
            packed_context=packed.text,
            gate_abstain=gate.abstain,
        )

        keys = lambda indices: list(
            dict.fromkeys(
                key
                for i in indices
                for key in (self.chunks[i].metadata or {}).get("source_evidence", [self.chunks[i].content])
            )
        )

        return {
            "rankings": {
                name: [{"chunk_id": self.chunks[i].chunk_id, "evidence": keys([i])} for i in ids]
                for name, ids in [
                    ("dense", dense),
                    ("bm25", sparse),
                    ("hybrid", hybrid),
                    ("hybrid_rerank_pool", pool),
                    ("reranked", reranked),
                ]
            },
            "selected_evidence": selected_ev,
            "delivered_evidence": delivered_ev,
            "selected_ids": list(packed.included_ids),
            "focal_ids": [self.chunks[i].chunk_id for i, _ in focal_slice],
            "rerank_scores": [float(s) for _, s in ordered],
            "context": packed.text,
            "context_tokens": packed.token_count,
            "omitted_ids": packed.omitted_ids,
            "gate": asdict(gate),
            "context_policy": effective_policy,
            "evidence_selection_policy": cfg.evidence_selection_policy,
            "dependency_diagnostics": dependency_diag,
            "evidence_diagnostics": para_diag,
        }


class RAGEngine:
    """Lightweight compatibility shim for legacy agent1_fresh unit tests."""

    def __init__(self, *args: Any, **kwargs: Any):
        self._collections: dict[str, Any] = {}

    def get_or_create_collection(self, name: str) -> Any:
        return self._collections.get(name)

    def bm25_scores_for_collection(self, name: str, query: str) -> dict[str, float]:
        return {}
