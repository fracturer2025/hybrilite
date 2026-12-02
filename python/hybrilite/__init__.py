"""HybriLite — The SQLite of AI Agent Memory.

Zero-dependency, single-file C99 hybrid search engine
(BM25 + SIMD Vector + Metadata Pre-Filtering + Recency Decay) for Python.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Dict, Iterable, Iterator, List, Literal, Mapping, Optional, Sequence, Union

from . import _core

__version__ = "0.3.0"
__all__ = ["HybridDB", "SearchHit", "open", "__version__"]

QuantizeMode = Literal["f32", "int8"]
FusionMode = Literal["rrf", "weighted"]
VectorLike = Union[Sequence[float], bytes]


@dataclass(frozen=True)
class SearchHit:
    """A single ranked result from a HybriLite query."""

    id: str
    text: str
    score: float
    bm25_score: float
    vector_score: float
    timestamp: float
    meta: Dict[str, Any] = field(default_factory=dict)


class HybridDB:
    """Single-file C99 embedded hybrid search database."""

    def __init__(
        self,
        path: Union[str, PathLike[str]] = ":memory:",
        *,
        dim: int = 0,
        quantize: QuantizeMode = "f32",
    ) -> None:
        self._path = str(path)
        self._native = _core.NativeDB(self._path, dim, quantize)

    def __enter__(self) -> "HybridDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._native)

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"HybridDB(path={self._path!r}, docs={s['doc_count']}, "
            f"dim={s['dim']}, quantize={s['quantize']!r})"
        )

    def close(self) -> None:
        """Flush and close the underlying single-file database."""
        self._native.close()

    def upsert(
        self,
        id: str,
        text: str = "",
        vector: Optional[VectorLike] = None,
        meta: Optional[Mapping[str, Any]] = None,
        timestamp: float = 0.0,
    ) -> None:
        """Insert or update a document in the database."""
        meta_dict = dict(meta) if meta is not None else None
        self._native.upsert(id, text, vector, meta_dict, float(timestamp))

    @contextmanager
    def batch(self) -> Iterator["HybridDB"]:
        """Defer WAL disk flushes until exiting the block for high-speed bulk writes."""
        self._native.begin_batch()
        try:
            yield self
        finally:
            self._native.end_batch()

    def upsert_many(
        self,
        records: Iterable[Mapping[str, Any]],
    ) -> int:
        """Insert or update multiple documents using a single deferred WAL flush.

        Each dict accepts keys: ``id`` (required), ``text``, ``vector``,
        ``meta``, and ``timestamp``.
        """
        count = 0
        with self.batch():
            for rec in records:
                self.upsert(
                    id=rec["id"],
                    text=rec.get("text", ""),
                    vector=rec.get("vector"),
                    meta=rec.get("meta"),
                    timestamp=rec.get("timestamp", 0.0),
                )
                count += 1
        return count

    def ids(
        self,
        *,
        where: Optional[Mapping[str, Any]] = None,
        offset: int = 0,
        limit: int = 0,
    ) -> List[str]:
        """List document IDs matching an optional metadata filter."""
        where_dict = dict(where) if where is not None else None
        return self._native.list_ids(where=where_dict, offset=int(offset), limit=int(limit))

    def get(self, id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a document by ID, or ``None`` if it does not exist."""
        return self._native.get(id)

    def delete(self, id: str) -> bool:
        """Delete a document by ID. Returns ``True`` if the document existed."""
        return bool(self._native.delete(id))

    def search(
        self,
        query: Optional[str] = None,
        *,
        vector: Optional[VectorLike] = None,
        where: Optional[Mapping[str, Any]] = None,
        mode: FusionMode = "rrf",
        alpha: float = 0.5,
        rrf_k: float = 60.0,
        half_life_days: float = 0.0,
        now: float = 0.0,
        top_k: int = 10,
        nprobe: int = 0,
    ) -> List[SearchHit]:
        """Run keyword (BM25), vector, metadata-only, or hybrid search.

        Args:
            query: Optional UTF-8 text query (English, code identifiers, and CJK).
            vector: Optional query embedding matching the database ``dim``.
            where: Optional pre-filter dict, e.g.
                ``{"topic": "tech", "priority": {"$gte": 2}, "role": {"$in": ["a", "b"]}}``.
            mode: Fusion strategy (``"rrf"`` or ``"weighted"``) when both query and vector are given.
            alpha: Vector weight in ``[0.0, 1.0]`` (BM25 weight is ``1.0 - alpha``).
            rrf_k: RRF smoothing constant (default ``60.0``).
            half_life_days: Exponential recency decay half-life in days (``0`` disables decay).
            now: Reference Unix timestamp for decay calculations (``0`` uses current time).
            top_k: Maximum number of results to return.
            nprobe: Number of IVF clusters to probe when an IVF index is built (``0`` uses default).
        """
        where_dict = dict(where) if where is not None else None
        raw_hits = self._native.search(
            query=query,
            vector=vector,
            where=where_dict,
            mode=mode,
            alpha=float(alpha),
            rrf_k=float(rrf_k),
            half_life_days=float(half_life_days),
            now=float(now),
            top_k=int(top_k),
            nprobe=int(nprobe),
        )
        return [
            SearchHit(
                id=h["id"],
                text=h["text"],
                score=h["score"],
                bm25_score=h["bm25_score"],
                vector_score=h["vector_score"],
                timestamp=h["timestamp"],
                meta=h["meta"],
            )
            for h in raw_hits
        ]

    def build_index(
        self,
        *,
        nlist: int = 0,
        nprobe: int = 0,
        max_iters: int = 12,
    ) -> None:
        """Build an in-memory C99 IVF approximate nearest-neighbor index.

        Args:
            nlist: Number of K-means clusters (``0`` selects ``round(sqrt(N))`` automatically).
            nprobe: Default clusters to probe at query time (``0`` selects ``max(4, nlist // 8)``).
            max_iters: Number of Lloyd K-means refinement iterations.
        """
        self._native.build_index(nlist=int(nlist), nprobe=int(nprobe), max_iters=int(max_iters))

    def drop_index(self) -> None:
        """Drop the IVF index and revert to exact SIMD vector scan."""
        self._native.drop_index()

    def compact(self) -> None:
        """Compact the WAL file and reclaim dead slots in memory and on disk."""
        self._native.compact()

    def stats(self) -> Dict[str, Any]:
        """Return runtime and storage statistics for the database."""
        return self._native.stats()


def open(
    path: Union[str, PathLike[str]] = ":memory:",
    *,
    dim: int = 0,
    quantize: QuantizeMode = "f32",
) -> HybridDB:
    """Open or create a single-file HybriLite database."""
    return HybridDB(path, dim=dim, quantize=quantize)
