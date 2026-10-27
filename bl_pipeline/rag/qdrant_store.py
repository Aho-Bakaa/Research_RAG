"""qdrant_store.py — Multi-track Qdrant vector store with pre-filtering on payload.

Implements section 5 of RAG_ARCHITECTURE.md:
- Multi-track storage: 'text', 'table', 'figure', 'equation', 'parent', 'memory'.
- Native payload pre-filtering (paper_id, section_path, element_type, case_id).
- Supports local in-memory (":memory:"), on-disk storage, or remote cluster.
- Includes a transparent in-memory numpy fallback when qdrant_client is not installed.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
    _HAS_QDRANT = True
except ImportError:
    QdrantClient = None  # type: ignore
    qmodels = None  # type: ignore
    _HAS_QDRANT = False

from bl_pipeline.rag.structured_chunker import StructuredChunk

log = logging.getLogger(__name__)

TRACK_COLLECTIONS = ["text", "table", "figure", "equation", "parent", "memory"]


@dataclass
class _FallbackPoint:
    id: str
    vector: list[float]
    payload: dict[str, Any]
    score: float = 0.0


class _FallbackInMemoryClient:
    """Drop-in in-memory client mirroring QdrantClient scroll/upsert/query_points when qdrant-client is absent."""

    def __init__(self, tracks: Sequence[str]):
        self._collections: dict[str, dict[str, _FallbackPoint]] = {t: {} for t in tracks}

    def upsert(self, collection_name: str, points: Sequence[_FallbackPoint]) -> None:
        col = self._collections.setdefault(collection_name, {})
        for pt in points:
            col[str(pt.id)] = pt

    def scroll(
        self,
        collection_name: str,
        limit: int = 5000,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> tuple[list[_FallbackPoint], None]:
        pts = list(self._collections.get(collection_name, {}).values())[:limit]
        return pts, None


class QdrantMultiTrackStore:
    """Multi-track vector store powered by Qdrant (with automatic in-memory fallback)."""

    def __init__(
        self,
        location: str | Path = ":memory:",
        vector_size: int = 384,
        distance: Any = None,
    ):
        self.vector_size = vector_size
        self.distance = distance
        if isinstance(location, Path):
            location = str(location)
        self.location = location
        self._use_qdrant = _HAS_QDRANT

        if self._use_qdrant:
            if distance is None:
                self.distance = qmodels.Distance.COSINE
            if location == ":memory:":
                self.client = QdrantClient(location=":memory:")
            elif location.startswith("http://") or location.startswith("https://"):
                self.client = QdrantClient(url=location)
            else:
                path = Path(location)
                path.mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(path))
            self._ensure_collections()
        else:
            self.client = _FallbackInMemoryClient(TRACK_COLLECTIONS)

    def _ensure_collections(self) -> None:
        """Create all multi-track collections if they do not exist."""
        if not self._use_qdrant:
            return
        existing = {c.name for c in self.client.get_collections().collections}
        for track in TRACK_COLLECTIONS:
            if track not in existing:
                self.client.create_collection(
                    collection_name=track,
                    vectors_config=qmodels.VectorParams(
                        size=self.vector_size,
                        distance=self.distance,
                    ),
                )

    def upsert_chunks(
        self,
        track: str,
        chunks: Sequence[StructuredChunk],
        embeddings: Sequence[list[float]],
    ) -> int:
        """Upsert a batch of StructuredChunks and vectors into a specific track."""
        if not chunks or not embeddings:
            return 0
        if track not in TRACK_COLLECTIONS:
            raise ValueError(f"Unknown track {track!r}. Must be one of {TRACK_COLLECTIONS}")
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        if self._use_qdrant:
            points = []
            for chunk, vector in zip(chunks, embeddings):
                payload = {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "paper_id": chunk.paper_id,
                    "page": chunk.page,
                    "section_path": chunk.section_path,
                    "heading_level": chunk.heading_level,
                    "element_type": chunk.element_type,
                    "content": chunk.content,
                    **chunk.metadata,
                }
                points.append(
                    qmodels.PointStruct(
                        id=chunk.chunk_id,
                        vector=vector,
                        payload=payload,
                    )
                )
            self.client.upsert(
                collection_name=track,
                points=points,
                wait=True,
            )
            return len(points)

        fallback_pts = []
        for chunk, vector in zip(chunks, embeddings):
            payload = {
                "chunk_id": chunk.chunk_id,
                "parent_id": chunk.parent_id,
                "paper_id": chunk.paper_id,
                "page": chunk.page,
                "section_path": chunk.section_path,
                "heading_level": chunk.heading_level,
                "element_type": chunk.element_type,
                "content": chunk.content,
                **chunk.metadata,
            }
            fallback_pts.append(_FallbackPoint(id=str(chunk.chunk_id), vector=list(vector), payload=payload))
        self.client.upsert(track, fallback_pts)
        return len(fallback_pts)

    @staticmethod
    def _matches_filter(payload: dict[str, Any], payload_filter: dict[str, Any] | None) -> bool:
        if not payload_filter:
            return True
        for key, value in payload_filter.items():
            if value is None:
                continue
            actual = payload.get(key)
            if isinstance(value, (list, tuple, set)):
                if actual not in value:
                    return False
            else:
                if actual != value:
                    return False
        return True

    def search(
        self,
        track: str,
        query_vector: list[float],
        limit: int = 10,
        payload_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search a single track with optional pre-filtering on payload."""
        if track not in TRACK_COLLECTIONS:
            raise ValueError(f"Unknown track {track!r}")

        if self._use_qdrant:
            q_filter = self._build_qdrant_filter(payload_filter) if payload_filter else None
            results = self.client.query_points(
                collection_name=track,
                query=query_vector,
                query_filter=q_filter,
                limit=limit,
            ).points

            out = []
            for r in results:
                p = r.payload or {}
                out.append({
                    "chunk_id": r.id,
                    "score": float(r.score) if r.score is not None else 0.0,
                    "content": p.get("content", ""),
                    "payload": p,
                    "track": track,
                })
            return out

        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        pts, _ = self.client.scroll(track, limit=100000)
        scored = []
        for pt in pts:
            if not self._matches_filter(pt.payload, payload_filter):
                continue
            v_arr = np.asarray(pt.vector, dtype=np.float32)
            v_norm = float(np.linalg.norm(v_arr))
            sim = float(np.dot(q_arr, v_arr) / (q_norm * v_norm)) if (q_norm > 0 and v_norm > 0) else 0.0
            scored.append((sim, pt))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "chunk_id": pt.id,
                "score": sim,
                "content": pt.payload.get("content", ""),
                "payload": pt.payload,
                "track": track,
            }
            for sim, pt in scored[:limit]
        ]

    def search_multitrack(
        self,
        tracks: Sequence[str],
        query_vector: list[float],
        limit_per_track: int = 5,
        payload_filter: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Query multiple tracks in parallel and return the aggregated candidate pool."""
        pool: list[dict[str, Any]] = []
        for t in tracks:
            if t in TRACK_COLLECTIONS:
                res = self.search(t, query_vector, limit=limit_per_track, payload_filter=payload_filter)
                pool.extend(res)
        pool.sort(key=lambda x: x["score"], reverse=True)
        return pool

    @staticmethod
    def _build_qdrant_filter(payload_filter: dict[str, Any]) -> Any:
        """Convert a python dict into Qdrant must condition filter."""
        must_clauses: list[Any] = []
        for key, value in payload_filter.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                must_clauses.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchAny(any=list(value)),
                    )
                )
            else:
                must_clauses.append(
                    qmodels.FieldCondition(
                        key=key,
                        match=qmodels.MatchValue(value=value),
                    )
                )
        return qmodels.Filter(must=must_clauses)
