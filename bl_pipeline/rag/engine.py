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

from bl_pipeline.rag.encoder_budget import segment_chunks, split_to_fit
from bl_pipeline.rag.config import RAGConfig, default_subword_token_counter
from bl_pipeline.rag.crag_gate import DEFAULT_DOMAIN_PACK, RetrievalQualityGate
from bl_pipeline.rag.domain import load_domain_pack
from bl_pipeline.rag.dependency_bundler import ScientificDependencyBundler
from bl_pipeline.rag.evidence_selector import SupportingEvidenceSelector, is_evidence_visible_in_context
from bl_pipeline.rag.graph.structure_graph import DocumentStructureGraph
from bl_pipeline.rag.dedup import drop_near_duplicates
from bl_pipeline.rag.router import QueryRouter, chunk_boost, track_of
from bl_pipeline.rag.hybrid_search import tokenize_scientific_text
from bl_pipeline.rag.mmr import select_diverse_chunks_mmr
from bl_pipeline.rag.qdrant_store import QdrantMultiTrackStore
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
        tokens = list(dict.fromkeys(_bm25_tokens(query or "")))  # a repeated query word counts once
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
        encoder_token_counter: Callable[[str], int] | None = None,
        store: Any = None,
    ):
        """``store`` is an optional QdrantMultiTrackStore. When given, every indexed chunk is also written to it
        (child chunks to the text/equation/table/figure tracks, parent sections to the parent track) and dense
        retrieval runs through its payload-filtered search instead of the in-process matrix."""
        self.config = config or RAGConfig()
        self.token_counter = token_counter or default_subword_token_counter
        self.budgeter = SemanticTokenBudgeter(self.config.context_budget, self.token_counter)
        self.gate = RetrievalQualityGate(self.config.gate_threshold, self.config.domain_checks,
                                         self.config.domain_pack)
        self.symbol_normalizer = None
        if self.config.normalize_symbols:
            self.symbol_normalizer = load_domain_pack(
                self.config.domain_pack or DEFAULT_DOMAIN_PACK).symbol_normalizer()
        self._lexical_texts: list[str] = []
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
        tokenizer = getattr(dense_model, 'tokenizer', None)
        self.encoder_budget_verified = tokenizer is not None or encoder_token_counter is not None
        self.encoder_token_counter = encoder_token_counter or (
            (lambda text: len(tokenizer.encode(text, add_special_tokens=True, truncation=False)))
            if tokenizer is not None else default_subword_token_counter)
        self.encoder_limit = min(self.config.max_encoder_tokens,
                                 getattr(dense_model, 'max_seq_length', None) or self.config.max_encoder_tokens)
        self.reranker = reranker
        self.chunks: list[StructuredChunk] = []
        self.parents: dict[str, StructuredChunk] = {}
        self.vectors: np.ndarray | None = None
        self.graph: DocumentStructureGraph = DocumentStructureGraph()
        self.bundler: ScientificDependencyBundler | None = None
        self.overlong_segmented_count: int = 0
        self.store = store
        self.router = QueryRouter()
        self.parent_vectors: np.ndarray | None = None
        self._parent_row: dict[str, int] = {}
        self._id_to_idx: dict[str, int] = {}

    def index_elements(self, elements: Sequence[Any]) -> list[StructuredChunk]:
        """Chunk and index DocumentElements (from PDFs or pre-parsed QASPER papers)."""
        papers: dict[str, list[Any]] = {}
        for element in elements:
            papers.setdefault(element.paper_id, []).append(element)

        chunker = StructurePreservingChunker(
            max_encoder_tokens=self.encoder_limit,
            token_counter=self.encoder_token_counter,
        )
        chunks = [
            c
            for paper_id, group in papers.items()
            for c in chunker.chunk_elements(group, paper_id=paper_id)
        ]
        return self.index_chunks(chunks)

    def index_chunks(self, chunks: Sequence[StructuredChunk]) -> list[StructuredChunk]:
        """Assign deterministic UUID5 identifiers, build structure graph, and encode child chunks."""
        chunks = segment_chunks(chunks, self.encoder_token_counter, self.encoder_limit)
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

        # Build everything into locals and commit at the end: a failure (encoder, store) must not leave the engine
        # holding new chunks with the previous corpus' vectors or bundler.
        lexical_texts = [self._lexical_text(c) for c in children]
        vectors = (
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
        parent_vectors, parent_row = self._index_parents(list(parents.values()))
        graph = DocumentStructureGraph()
        for pid in papers:
            graph.add_paper(pid)
        for c in children:
            graph.add_chunk(c)
        bundler = ScientificDependencyBundler(
            children,
            graph=graph,
            token_counter=self.token_counter,
        )
        self._persist_to_store(children, list(parents.values()), vectors, parent_vectors, parent_row)

        self.parents = parents
        self.chunks = children
        self._lexical_texts = lexical_texts
        self.overlong_segmented_count = sum(
            1 for c in children if (c.metadata or {}).get("segment_count", 1) > 1
        )
        self.vectors = vectors
        self._id_to_idx = {c.chunk_id: i for i, c in enumerate(children)}
        self.parent_vectors, self._parent_row = parent_vectors, parent_row
        self.graph = graph
        self.bundler = bundler
        return chunks

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(self.dense.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))

    def _index_parents(self, parents: list[StructuredChunk]) -> tuple[np.ndarray | None, dict[str, int]]:
        """Embed parent sections (encoder truncates long ones) for section-level ranking and the parent track."""
        if not parents or (self.config.parent_rrf_weight <= 0 and self.store is None):
            return None, {}
        return (self._encode([self._embedding_text(p) for p in parents]),
                {p.chunk_id: row for row, p in enumerate(parents)})

    def _persist_to_store(self, children: list[StructuredChunk], parents: list[StructuredChunk],
                          vectors: np.ndarray, parent_vectors: np.ndarray | None,
                          parent_row: dict[str, int]) -> None:
        if self.store is None or not children:
            return
        dim = int(vectors.shape[1])
        stored = int(self.store.vector_dim()) if hasattr(self.store, 'vector_dim') else dim
        if stored != dim:
            raise ValueError(f'Store vector_size {stored} != encoder dimension {dim}')
        # Replace these papers' points: chunk ids are content-derived, so edited papers would otherwise leave
        # stale points that occupy the per-track search limit.
        self.store.delete_papers(sorted({c.paper_id for c in children}))
        by_track: dict[str, list[int]] = {}
        for i, c in enumerate(children):
            by_track.setdefault(track_of(c.element_type), []).append(i)
        for track, rows in by_track.items():
            self.store.upsert_chunks(track, [children[i] for i in rows], [vectors[i].tolist() for i in rows])
        if parents and parent_vectors is not None:
            self.store.upsert_chunks('parent', parents, [parent_vectors[parent_row[p.chunk_id]].tolist()
                                                         for p in parents])

    def _eligible_indices(self, paper_id: str | None, filters: dict[str, Any] | None) -> tuple[list[int], dict[str, Any]]:
        """Chunks passing the payload filter (paper_id, element_type, section_path, page or any metadata key).

        A value may be a scalar or a list of allowed values. The same filter dict goes to the vector store, so the
        in-process and Qdrant paths select identical candidates for both dense and lexical retrieval. A ``paper_id``
        argument and ``filters['paper_id']`` both apply (intersection).

        Filters constrain which chunks are retrieved, cited and bundled. Parent-section context policies still add
        the surrounding section text, which can contain other element types or pages; use ``focal_only`` when the
        context itself must obey the filter.
        """
        active = QdrantMultiTrackStore.normalize_filter(filters)
        if paper_id is not None:
            wanted = active.get('paper_id')
            if wanted is None:
                active['paper_id'] = paper_id
            else:
                allowed_papers = wanted if isinstance(wanted, list) else [wanted]
                active['paper_id'] = paper_id if paper_id in allowed_papers else []
        allowed_by_key = {k: set(v) if isinstance(v, list) else {v} for k, v in active.items()}
        core_fields = ('paper_id', 'element_type', 'section_path', 'page', 'heading_level', 'parent_id', 'chunk_id')
        def passes(c: StructuredChunk) -> bool:
            for key, allowed in allowed_by_key.items():
                actual = getattr(c, key) if key in core_fields else (c.metadata or {}).get(key)
                try:
                    if actual not in allowed:
                        return False
                except TypeError:  # unhashable metadata value (list/dict) never equals a scalar filter
                    return False
            return True
        return [i for i, c in enumerate(self.chunks) if passes(c)], active

    def load_from_qdrant(
        self,
        qdrant_store: Any,
        tracks: Sequence[str] = ("text", "equation", "table", "figure"),
        parent_track: str = "parent",
    ) -> int:
        """Load pre-indexed chunks from a QdrantMultiTrackStore (e.g. the 39-paper corpus) into ScientificRAG."""
        if qdrant_store is self.store and not {"text", "equation", "table", "figure"} <= set(tracks):
            raise ValueError("Loading only some tracks from the engine's own store would delete the others on re-index")
        parents: dict[str, StructuredChunk] = {}
        parent_pts = self._scroll_all(qdrant_store.client, parent_track)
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
            pts = self._scroll_all(qdrant_store.client, t)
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
                    elif content and content not in parents[synth_pid].content:
                        parents[synth_pid].content += '\n\n' + content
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

        self.index_chunks(list(parents.values()) + children)
        return len(self.chunks)

    @staticmethod
    def _scroll_all(client, collection):
        offset = None
        seen = set()
        while True:
            kwargs = dict(limit=1000, with_payload=True, with_vectors=False)
            if offset is not None:
                kwargs['offset'] = offset
            points, next_offset = client.scroll(collection, **kwargs)
            yield from points
            if next_offset is None:
                break
            marker = str(next_offset)
            if marker in seen:
                raise ValueError('Qdrant scroll cursor did not advance')
            seen.add(marker)
            offset = next_offset

    def _rerank(self, query, pool):
        tokenizer = getattr(self.reranker, 'tokenizer', None)
        pairs, owners = [], []
        limit = getattr(self.reranker, 'max_length', None) or 512
        for pos, idx in enumerate(pool):
            chunk = self.chunks[idx]
            prefix = f'Section: {chunk.section_path}\n'
            if tokenizer is None:
                windows = [chunk.content]  # Explicitly unverified test/model adapters.
            else:
                windows = split_to_fit(chunk.content, lambda text: len(tokenizer.encode(
                    query, prefix + text, add_special_tokens=True, truncation=False)) <= limit)
            for text in windows:
                pairs.append((query, prefix + text))
                owners.append(pos)
        raw = np.asarray(self.reranker.predict(pairs))
        if len(raw) != len(pairs) or not np.isfinite(raw).all():
            raise ValueError('Invalid reranker output')
        scores = np.full(len(pool), -np.inf)
        for owner, score in zip(owners, raw):
            scores[owner] = max(scores[owner], float(score))
        return scores, len(pairs)

    @staticmethod
    def _embedding_text(c: StructuredChunk) -> str:
        return f"Section: {c.section_path}\n{c.content}"

    def _lexical_text(self, c: StructuredChunk) -> str:
        text = self._embedding_text(c)
        if self.symbol_normalizer is None:
            return text
        return self.symbol_normalizer.normalize_text(text, paper_id=c.paper_id)

    def _lexical_query(self, query: str) -> str:
        if self.symbol_normalizer is None:
            return query
        # Same transform as the documents (normalize_query skips multi-word aliases).
        return self.symbol_normalizer.normalize_text(query)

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
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ranked = self._rank_candidates(query, paper_id, filters)
        return self._assemble_candidates(query, self.config, ranked, oracle_evidence)

    def retrieve_variants(self, query, configurations, paper_id=None, filters=None):
        """Compare assembly/citation policies over one identical candidate ranking.

        Retrieval, embedding and chunking settings cannot differ between arms.
        This method performs no gold-assisted retrieval and does not mutate config.
        """
        assembly_fields = {'context_policy', 'expand_parents', 'context_budget', 'evidence_k',
            'dependency_mode', 'evidence_selection_policy', 'citation_top_k', 'citation_min_logit',
            'citation_margin', 'max_citation_paragraphs', 'mmr_lambda', 'gate_threshold', 'domain_checks',
            'domain_pack', 'source_labels'}  # query_routing, dedup_pool and parent_rrf_weight change the ranking, so they are not here
        for config in configurations.values():
            if config.dependency_mode == 'oracle':
                raise ValueError('Ordinary policy experiments cannot include oracle dependencies')
            if any(value != self.config.to_dict()[key] for key, value in config.to_dict().items()
                   if key not in assembly_fields):
                raise ValueError('Variant configurations must share retrieval and encoder settings')
        ranked = self._rank_candidates(query, paper_id, filters)
        return {name: self._assemble_candidates(query, config, ranked)
                for name, config in configurations.items()}

    def _rank_candidates(self, query, paper_id, filters=None):
        cfg = self.config
        if self.encoder_token_counter(cfg.query_instruction + query) > (getattr(self.dense, 'max_seq_length', None) or self.encoder_limit):
            raise ValueError('Dense query exceeds encoder token budget')
        eligible, active_filter = self._eligible_indices(paper_id, filters)
        if not eligible:
            return {'eligible': [], 'dense': [], 'sparse': [], 'hybrid': [], 'pool': [],
                    'ordered': [], 'rerank_windows': 0,
                    'routing': asdict(self.router.route_query(query)) if cfg.query_routing else None,
                    'dedup': {'dropped': []} if cfg.dedup_pool else None}
        # 1. Filter before both modalities: no unscoped lexical escape.
        texts = [self._lexical_texts[i] for i in eligible]
        elig_paper_ids = [self.chunks[i].paper_id for i in eligible]
        bm25 = DocumentBM25(texts, paper_ids=elig_paper_ids).score(
            self._lexical_query(query),
            allow_paper_id_boost=cfg.allow_paper_id_boost and (paper_id is None),
        )
        q = self._encode([cfg.query_instruction + query])[0]
        rank = lambda scores: [
            eligible[j]
            for j in sorted(range(len(eligible)), key=lambda j: (-float(scores[j]), j))[: cfg.retrieval_k]
        ]
        if self.store is not None:
            # Native payload pre-filtering inside the vector store, one search per track present in the filter.
            eligible_set = set(eligible)
            tracks = sorted({track_of(self.chunks[i].element_type) for i in eligible})
            # A shared or persisted store may hold other papers; without this scope their points would take up
            # the per-track limit and silently reduce recall.
            store_filter = dict(active_filter)
            store_filter.setdefault('paper_id', sorted({self.chunks[i].paper_id for i in eligible}))
            hits = self.store.search_multitrack(tracks, q.tolist(), limit_per_track=cfg.retrieval_k,
                                                payload_filter=store_filter)
            dense = []
            for hit in hits:
                idx = self._id_to_idx.get(str(hit['chunk_id']))
                if idx is not None and idx in eligible_set and idx not in dense:
                    dense.append(idx)
                if len(dense) == cfg.retrieval_k:
                    break
        else:
            dense = rank(self.vectors[eligible] @ q)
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
        if cfg.parent_rrf_weight > 0 and self.parent_vectors is not None:
            # Small-to-big: children inherit the rank of their parent section.
            # Only sections that hold an eligible child compete: ranking all sections of the corpus would leave a
            # paper-scoped or filtered query with few or no parents in the cut.
            parent_scores = self.parent_vectors @ q
            scoped = {self.chunks[i].parent_id for i in eligible} & self._parent_row.keys()
            parent_order = sorted(scoped, key=lambda pid: (-float(parent_scores[self._parent_row[pid]]), pid))
            parent_rank = {pid: r for r, pid in enumerate(parent_order[: cfg.retrieval_k], 1)}
            for i in eligible:
                r = parent_rank.get(self.chunks[i].parent_id)
                if r is not None and (i in rrf or r <= cfg.rerank_k):
                    rrf[i] += cfg.parent_rrf_weight / (60.0 + r)

        routing = None
        if cfg.query_routing:
            route = self.router.route_query(query)
            for i in list(rrf):
                rrf[i] *= chunk_boost(route, self.chunks[i])
            routing = asdict(route)

        hybrid = sorted(rrf, key=lambda i: (-rrf[i], i))
        dedup = None
        if cfg.dedup_pool:
            keep, dropped = drop_near_duplicates(
                [self.chunks[i].content for i in hybrid], cfg.dedup_threshold,
                exact_only=[self.chunks[i].element_type in ('equation', 'table') for i in hybrid])
            dedup = {'dropped': [{'chunk_id': self.chunks[hybrid[d]].chunk_id, 'kept_chunk_id': self.chunks[hybrid[k]].chunk_id}
                                 for d, k in dropped.items()]}
            hybrid = [hybrid[k] for k in keep]
        hybrid = hybrid[: cfg.retrieval_k]
        pool = hybrid[: cfg.rerank_k]

        # 3. Cross-Encoder Reranking
        scores, rerank_windows = self._rerank(query, pool)
        if len(scores) != len(pool) or not np.isfinite(scores).all():
            raise ValueError("Invalid reranker output")
        ordered = sorted(zip(pool, scores), key=lambda x: (-float(x[1]), x[0]))

        return dict(eligible=eligible, dense=dense, sparse=sparse, hybrid=hybrid,
                    pool=pool, ordered=ordered, rerank_windows=rerank_windows, routing=routing, dedup=dedup)

    def _assemble_candidates(self, query, cfg, ranked, oracle_evidence=None):
        eligible, dense, sparse, hybrid, pool, ordered, rerank_windows = (
            ranked[name] for name in ('eligible', 'dense', 'sparse', 'hybrid', 'pool', 'ordered', 'rerank_windows'))
        reranked = [i for i, _ in ordered]
        gate_evaluator = RetrievalQualityGate(cfg.gate_threshold, cfg.domain_checks, cfg.domain_pack)
        budgeter = SemanticTokenBudgeter(cfg.context_budget, self.token_counter, cfg.source_labels)
        evidence_selector = SupportingEvidenceSelector(cfg.evidence_selection_policy, cfg.citation_top_k,
            cfg.citation_min_logit, cfg.citation_margin, cfg.max_citation_paragraphs)
        # 4. Quality Gate Assessment
        gate = gate_evaluator.evaluate_retrieval(query, [{"rerank_score": float(s)} for _, s in ordered])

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

        proposals = []
        if effective_policy == 'dependency_bundle' and selected_for_context:
            proposals = self.bundler.propose_bundles(
                [self.chunks[i] for i, _ in selected_for_context], query,
                {self.chunks[i].chunk_id: float(score) for i, score in ordered},
                mode=cfg.dependency_mode, oracle_evidence=oracle_evidence)
            # The bundler sees the whole corpus; links must not bring back chunks that the filter excluded.
            eligible_ids = {self.chunks[i].chunk_id for i in eligible}
            proposals = [{**p, 'links': [l for l in p['links'] if l['target_chunk_id'] in eligible_ids]}
                         for p in proposals]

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
                    metadata=c.metadata,
                )
            )

        if effective_policy == 'dependency_bundle':
            by_id = {c.chunk_id: c for c in self.chunks}
            item_by_id = {item.item_id: item for item in items}
            bundles = []
            for proposal in proposals:
                members = [item_by_id[proposal['focal_id']]]
                # An unmatched control keeps its passage, so every arm sees the same passages, but gets no links.
                for link in [] if proposal['unmatched_control_ids'] else proposal['links']:
                    c = by_id[link['target_chunk_id']]
                    members.append(RetrievedFocalItem(c.chunk_id, c.paper_id, c.element_type,
                        c.content, section_path=c.section_path, page=c.page, metadata=c.metadata))
                bundles.append(members)
            packed = budgeter.pack_bundles(bundles)
            decisions = {d['focal_id']: d for d in packed.bundle_decisions}
            admitted, dropped = [], []
            for proposal in proposals:
                decision = decisions.get(proposal['focal_id'])
                accepted = (decision is not None and decision['admitted']
                            and not proposal['unmatched_control_ids'])
                for link in proposal['links']:
                    row = {**link, 'focal_id': proposal['focal_id']}
                    if not accepted:
                        row['reason'] = ('unmatched_length_control' if proposal['unmatched_control_ids']
                                         else 'bundle_exceeds_remaining_budget')
                    (admitted if accepted else dropped).append(row)
            dependency_diag = {'proposed_links': [l for p in proposals for l in p['links']],
                'admitted_links': admitted, 'dropped_infeasible_links': dropped,
                'bundle_decisions': packed.bundle_decisions,
                'unmatched_control_bundles': [p for p in proposals if p['unmatched_control_ids']],
                'link_type_counts': dict(Counter(l['link_type'] for l in admitted)),
                'admission_policy': 'focal_first_atomic_typed_closure_exact_serialized_budget'}
        else:
            packed = budgeter.pack(items, query=query,
                expand=effective_policy in ('parent_expansion', 'query_ranked_parent'))

        # Domain checks inspect what the reader actually receives, never score-only candidates.
        if not gate.abstain and cfg.domain_checks:
            delivered_scores = [float(score) for i, score in ordered
                                if self.chunks[i].chunk_id in packed.included_ids]
            gate = gate_evaluator.evaluate_retrieval(query, [{'content': packed.text,
                'rerank_score': max(delivered_scores) if delivered_scores else None}] if packed.text else [])

        # 6. Supporting Evidence Prediction (Decoupled from Reader Context Window)
        ordered_chunk_pairs = [(self.chunks[i], float(s)) for i, s in ordered]
        focal_chunk_pairs = [(self.chunks[i], float(s)) for i, s in focal_slice]
        visible_indices = [i for i in eligible if any(is_evidence_visible_in_context(e, packed.text)
            for e in self.chunks[i].metadata.get('source_evidence', [self.chunks[i].content]))]
        citation_windows = 0
        if cfg.evidence_selection_policy == 'paragraph_calibrated':
            extra_indices = [i for i in visible_indices if i not in reranked]
            if extra_indices:
                extra_scores, citation_windows = self._rerank(query, extra_indices)
                ordered_chunk_pairs += [(self.chunks[i], float(score))
                                        for i, score in zip(extra_indices, extra_scores)]

        selected_ev, delivered_ev, para_diag = evidence_selector.select_evidence(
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
            "source_handles": packed.handles,
            "omitted_ids": packed.omitted_ids,
            "gate": asdict(gate),
            "context_policy": effective_policy,
            "evidence_selection_policy": cfg.evidence_selection_policy,
            "dependency_diagnostics": dependency_diag,
            "selection_trace": {
                "top_k_evidence": keys([i for i, _ in focal_slice]),
                "offered_evidence": keys([i for i, _ in selected_for_context]),
                "visible_evidence": [e for e in keys(visible_indices)
                                     if is_evidence_visible_in_context(e, packed.text)],
                "offered_ids": [self.chunks[i].chunk_id for i, _ in selected_for_context],
                "packed_ids": list(packed.included_ids),
                "omitted_ids": list(packed.omitted_ids),
                "reranker_windows": rerank_windows,
                "citation_reranker_windows": citation_windows,
                "encoder_budget_verified": self.encoder_budget_verified,
                "reranker_budget_verified": getattr(self.reranker, 'tokenizer', None) is not None,
            },
            "evidence_diagnostics": para_diag,
            "routing": ranked.get('routing'),
            "dedup": ranked.get('dedup'),
        }
