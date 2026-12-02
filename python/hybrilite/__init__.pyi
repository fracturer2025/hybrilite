from contextlib import AbstractContextManager
from os import PathLike
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Union

__version__: str
QuantizeMode = Literal["f32", "int8"]
FusionMode = Literal["rrf", "weighted"]
VectorLike = Union[Sequence[float], bytes]

class SearchHit:
    id: str
    text: str
    score: float
    bm25_score: float
    vector_score: float
    timestamp: float
    meta: Dict[str, Any]
    def __init__(
        self,
        id: str,
        text: str,
        score: float,
        bm25_score: float,
        vector_score: float,
        timestamp: float,
        meta: Dict[str, Any] = ...,
    ) -> None: ...

class HybridDB:
    def __init__(
        self,
        path: Union[str, PathLike[str]] = ":memory:",
        *,
        dim: int = 0,
        quantize: QuantizeMode = "f32",
    ) -> None: ...
    def __enter__(self) -> "HybridDB": ...
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...
    def __len__(self) -> int: ...
    def close(self) -> None: ...
    def upsert(
        self,
        id: str,
        text: str = "",
        vector: Optional[VectorLike] = None,
        meta: Optional[Mapping[str, Any]] = None,
        timestamp: float = 0.0,
    ) -> None: ...
    def batch(self) -> AbstractContextManager["HybridDB"]: ...
    def upsert_many(self, records: Iterable[Mapping[str, Any]]) -> int: ...
    def ids(
        self,
        *,
        where: Optional[Mapping[str, Any]] = None,
        offset: int = 0,
        limit: int = 0,
    ) -> List[str]: ...
    def get(self, id: str) -> Optional[Dict[str, Any]]: ...
    def delete(self, id: str) -> bool: ...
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
    ) -> List[SearchHit]: ...
    def build_index(
        self,
        *,
        nlist: int = 0,
        nprobe: int = 0,
        max_iters: int = 12,
    ) -> None: ...
    def drop_index(self) -> None: ...
    def compact(self) -> None: ...
    def stats(self) -> Dict[str, Any]: ...

def open(
    path: Union[str, PathLike[str]] = ":memory:",
    *,
    dim: int = 0,
    quantize: QuantizeMode = "f32",
) -> HybridDB: ...
