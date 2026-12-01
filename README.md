<div align="center">

# HybriLite

**The SQLite of AI Agent Memory**

*A zero-dependency, single-file C99 hybrid search engine (BM25 + SIMD Vector + Metadata Pre-Filtering + Recency Decay) for Python.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/Core-Pure%20C99-00599C.svg)]()
[![Python](https://img.shields.io/badge/Python-3.9%2B%20(Stable%20ABI)-3776AB.svg)]()
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-0-brightgreen.svg)]()

**[English](README.md)** | **[简体中文](README.zh-CN.md)**

</div>

---

## Why HybriLite?

Building local AI Agent memory or embedded RAG in Python usually forces an unpleasant trade-off:
- **Heavy vector databases** (ChromaDB, Qdrant, LanceDB) pull hundreds of megabytes of dependencies and scatter multi-file directories.
- **`SQLite + FTS5 + sqlite-vec`** requires `enable_load_extension` (often disabled on macOS/restricted Python), struggles with **CJK & code identifiers (`camelCase` / `snake_case`)**, forces manual 3-table sync + Python-level RRF glue, and lacks built-in **recency decay**.

**HybriLite** replaces all of that with a **~110 KB compiled C99 extension** and a **single portable `.hdb` file**:

| Feature | ChromaDB / Local Vector DBs | SQLite + FTS5 + `sqlite-vec` | **HybriLite** |
| :--- | :--- | :--- | :--- |
| **Runtime Dependencies** | Heavy (100+ MB) | Extension loading issues | **Zero** (not even `numpy`) |
| **Storage Format** | Multi-file directory | Single file (3 manual tables) | **Single `.hdb` file** (CRC32 WAL + `compact`) |
| **CJK & Code Search** | External tokenizers | Poor out-of-the-box FTS5 | **Native C99 EN + Code + CJK tokenizer** |
| **Vector Engine** | Heavy C++/Rust stack | Brute-force scan | **AVX2/NEON SIMD + Int8 quantization (~4x smaller)** |
| **Metadata Filtering** | Post/pre filter | SQL joins | **C-level pre-filtering before SIMD scan** |
| **Agent Recency Decay** | Manual | Manual SQL | **Built-in exponential half-life decay** |
| **Python Compatibility** | Per-version wheels | Per-version wheels | **Stable ABI (`abi3`, Python 3.9–3.13+)** |

---

## Benchmarks

Measured on **10,000 documents** (mixed English + Chinese + code identifiers, **384-dim** embeddings, 30 queries). Reproduce locally with `python benchmarks/bench.py`:

| Engine | File Size | Cold Open | Hybrid Search (P50) | Pre-Filtered Hybrid (P50) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **HybriLite (C99 + `int8`)** | **5.21 MB** | **64.4 ms** | **2.62 ms** | **0.32 ms** | **39.3x** |
| **HybriLite (C99 + `f32`)** | 16.16 MB | 95.8 ms | 2.98 ms | 0.36 ms | **34.6x** |
| SQLite FTS5 + Python Vec + RRF | 20.22 MB | 82.4 ms | 103.05 ms | 11.82 ms | 1.0x |

---

## Quickstart

### Installation

```bash
pip install hybrilite
```

Or build from source:

```bash
git clone https://github.com/fracturer2025/hybrilite.git
cd hybrilite
pip install -e .
```

### 15-Line AI Agent Memory Example

```python
import hybrilite

with hybrilite.open("agent_memory.hdb", dim=384, quantize="int8") as db:
    # Upsert text + embedding + typed metadata (timestamp recorded automatically)
    db.upsert(
        id="mem_001",
        text="User prefers Python and C99 for zero-dependency open-source tools.",
        vector=embedding_1,  # list[float], tuple[float, ...], or packed float32 bytes
        meta={"role": "profile", "topic": "engineering", "priority": 5},
    )

    # One-shot hybrid search: BM25 + SIMD Vector + Pre-Filter + RRF + Time Decay
    hits = db.search(
        query="Python C99 open source",
        vector=query_embedding,
        where={"topic": "engineering", "priority": {"$gte": 3}},
        mode="rrf",           # "rrf" or "weighted"
        alpha=0.5,            # 0.0 = keyword heavy, 1.0 = vector heavy
        half_life_days=30,    # recent memories rank higher
        top_k=5,
    )

    for hit in hits:
        print(hit.id, f"{hit.score:.4f}", hit.text, hit.meta)
```

---

## API Reference

### `hybrilite.open(path=":memory:", *, dim=0, quantize="f32") -> HybridDB`
- `path`: File path (`.hdb`) or `":memory:"` for in-memory mode.
- `dim`: Vector dimension (`0` for text/metadata-only databases; automatically read from header when reopening an existing file).
- `quantize`: `"f32"` (full float32) or `"int8"` (per-vector symmetric int8 quantization, ~4x smaller disk & RAM with high recall).

### `HybridDB` Methods
- `upsert(id, text="", vector=None, meta=None, timestamp=0.0)` — Insert or overwrite a document (appends a CRC32-protected WAL record).
- `upsert_many(records)` — Batch insert/update an iterable of dicts.
- `get(id) -> dict | None` — Fetch document text, vector, metadata, and timestamp.
- `delete(id) -> bool` — Delete a document by ID.
- `search(query=None, *, vector=None, where=None, mode="rrf", alpha=0.5, rrf_k=60.0, half_life_days=0.0, now=0.0, top_k=10) -> list[SearchHit]`
  - Supports **hybrid** (`query` + `vector`), **BM25-only** (`query`), **vector-only** (`vector`), or **metadata-only** (`where`) queries.
  - Supported `where` operators: exact match (`{"k": v}`), `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`.
- `compact()` — Atomically rewrites `.hdb` and compacts in-memory slots to reclaim deleted/overwritten space.
- `stats() -> dict` — Returns `doc_count`, `total_slots`, `dead_slots`, `unique_terms`, `dim`, `quantize`, and `file_size_bytes`.
- `close()` — Flushes and closes the database handle.

### Pure C99 Library Usage

HybriLite's core in `core/` has zero Python dependencies and can be embedded directly into any C/C++ project:

```bash
make test       # Build & run C99 unit tests
make test-asan  # Run with AddressSanitizer + UndefinedBehaviorSanitizer
```

See [core/include/hybrilite.h](core/include/hybrilite.h) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the binary format and C API specification.

---

## Roadmap

- [x] **v0.1**: Zero-dependency C99 core, single-file `.hdb` CRC32 WAL + atomic `compact()`, EN/Code/CJK BM25, AVX2/NEON SIMD + `int8` quantization, C-level pre-filtering, RRF/weighted fusion, recency decay, Python Stable ABI (`abi3`).
- [ ] **v0.2**: Built-in MCP Server (`hybrilite serve memory.hdb`) for plug-and-play AI coding agent memory + batch C-level `upsert_many`.
- [ ] **v0.3**: Optional IVF / HNSW approximate index for 1M+ vectors + single-header (`hybrilite.h`) C distribution.

---

## Contributing & License

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md).
Licensed under the [MIT License](LICENSE).
