<div align="center">

# HybriLite

**The SQLite of AI Agent Memory**

*A zero-dependency, single-file C99 hybrid search engine (BM25 + SIMD/IVF Vector + Metadata Pre-Filtering + Recency Decay + Built-in MCP Server) for Python.*

[![CI](https://github.com/fracturer2025/hybrilite/actions/workflows/ci.yml/badge.svg)](https://github.com/fracturer2025/hybrilite/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/Core-Pure%20C99%20(~118KB)-00599C.svg)]()
[![Python](https://img.shields.io/badge/Python-3.9%2B%20(Stable%20ABI)-3776AB.svg)]()
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-0-brightgreen.svg)]()

**[English](README.md)** | **[简体中文](README.zh-CN.md)**

</div>

---

<p align="center">
  <img src="assets/benchmark_en.svg" alt="HybriLite v0.2 Measured Benchmarks" width="100%" />
</p>

## Why HybriLite?

Building local AI Agent memory or embedded RAG in Python usually forces an unpleasant trade-off:
- **Heavy vector databases** (ChromaDB, Qdrant, LanceDB) pull hundreds of megabytes of dependencies and scatter multi-file directories.
- **`SQLite + FTS5 + sqlite-vec`** requires `enable_load_extension` (often disabled on macOS/restricted Python), struggles with **CJK & code identifiers (`camelCase` / `snake_case`)**, forces manual 3-table sync + Python-level RRF glue, and lacks built-in **recency decay**, **ANN indexing**, and **MCP integration**.

**HybriLite** replaces all of that with a **~118 KB compiled C99 extension** and a **single portable `.hdb` file**:

| Feature | ChromaDB / Local Vector DBs | SQLite + FTS5 + `sqlite-vec` | **HybriLite v0.2** |
| :--- | :--- | :--- | :--- |
| **Runtime Dependencies** | Heavy (100+ MB) | Extension loading issues | **Zero** (not even `numpy`) |
| **Storage Format** | Multi-file directory | Single file (3 manual tables) | **Single `.hdb` file** (CRC32 WAL + atomic `compact`) |
| **CJK & Code Search** | External tokenizers | Poor out-of-the-box FTS5 | **Native C99 EN + Code + CJK tokenizer** |
| **Vector Engine** | Heavy C++/Rust stack | Brute-force scan | **AVX2/NEON SIMD + Int8 (~4x smaller) + K-means++ IVF ANN** |
| **Metadata Filtering** | Post/pre filter | SQL joins | **C-level pre-filtering before SIMD/IVF scan** |
| **Agent Recency Decay** | Manual | Manual SQL | **Built-in exponential half-life decay** |
| **AI Agent Integration** | External glue | External glue | **Built-in zero-dependency CLI & MCP Server** |
| **Python Compatibility** | Per-version wheels | Per-version wheels | **Stable ABI (`abi3`, Python 3.9–3.13+)** |

---

## Benchmarks

Measured on Python 3.13. Reproduce locally and regenerate the SVG charts with `python benchmarks/bench.py --svg`:

### 10,000 Documents (384-dim, Mixed EN + Chinese + Code)

| Engine | File Size | Cold Open | Hybrid Search (P50) | Pre-Filtered Hybrid (P50) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **HybriLite (C99 + `int8`)** | **5.21 MB** | **59.5 ms** | **2.69 ms** | **0.36 ms** | **286.5x** |
| **HybriLite (C99 + `f32`)** | 16.16 MB | 87.3 ms | 3.08 ms | 0.41 ms | **250.4x** |
| SQLite FTS5 + Python Vec + RRF | 20.22 MB | 93.4 ms | 770.27 ms | 77.96 ms | 1.0x |

### 50,000 Clustered Vectors (128-dim): IVF ANN vs Exact SIMD

| Mode | P50 Latency | Recall@10 | Build Time | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| **HybriLite IVF ANN (`nlist=128, nprobe=12`, `int8`)** | **4.46 ms** | **96.0%** | 905 ms | **7.6x** |
| HybriLite Exact SIMD (`int8`) | 34.10 ms | 100.0% | — | 1.0x |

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

### 1. Python Hybrid Agent Memory API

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

    # Optional: build a C99 IVF approximate index for 50k–1M+ scale
    db.build_index(nlist=128, nprobe=12)

    # One-shot hybrid search: BM25 + SIMD/IVF Vector + Pre-Filter + RRF + Time Decay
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

### 2. Zero-Dependency MCP Server (Claude / Cursor / Antigravity)

Turn any single `.hdb` file into persistent AI Agent Memory with one command — no extra packages required:

```bash
hybrilite serve ~/.agent_memory.hdb
```

Add to your MCP client configuration (`claude_desktop_config.json`, Cursor, or Antigravity):

```json
{
  "mcpServers": {
    "hybrilite-memory": {
      "command": "hybrilite",
      "args": ["serve", "agent_memory.hdb"]
    }
  }
}
```

Exposed MCP tools: `memory_upsert`, `memory_search`, `memory_get`, `memory_delete`, and `memory_stats`.

### 3. Command-Line Interface (CLI)

```bash
hybrilite init memory.hdb --dim 0
hybrilite ingest memory.hdb docs.jsonl
hybrilite search memory.hdb "hybrid search 混合检索" --where '{"topic":"tech"}' --top-k 5
hybrilite stats memory.hdb
hybrilite compact memory.hdb
```

---

## API Reference

### `hybrilite.open(path=":memory:", *, dim=0, quantize="f32") -> HybridDB`
- `path`: File path (`.hdb`) or `":memory:"` for in-memory mode.
- `dim`: Vector dimension (`0` for text/metadata-only databases; automatically read from header when reopening an existing file).
- `quantize`: `"f32"` (full float32) or `"int8"` (per-vector symmetric int8 quantization, ~4x smaller disk & RAM with high recall).

### `HybridDB` Methods
- `upsert(id, text="", vector=None, meta=None, timestamp=0.0)` — Insert or overwrite a document (appends a CRC32-protected WAL record; incrementally updates IVF if built).
- `upsert_many(records)` — Batch insert/update an iterable of dicts.
- `get(id) -> dict | None` — Fetch document text, vector, metadata, and timestamp.
- `delete(id) -> bool` — Delete a document by ID.
- `search(query=None, *, vector=None, where=None, mode="rrf", alpha=0.5, rrf_k=60.0, half_life_days=0.0, now=0.0, top_k=10, nprobe=0) -> list[SearchHit]`
  - Supports **hybrid** (`query` + `vector`), **BM25-only** (`query`), **vector-only** (`vector`), or **metadata-only** (`where`) queries.
  - Supported `where` operators: exact match (`{"k": v}`), `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`.
- `build_index(*, nlist=0, nprobe=0, max_iters=12)` — Train a pure C99 K-means++ IVF approximate index (auto-tunes `nlist`/`nprobe` when `0`).
- `drop_index()` — Drop the IVF index and revert to exact SIMD scan.
- `compact()` — Atomically rewrites `.hdb` and compacts in-memory slots (preserving IVF if active).
- `stats() -> dict` — Returns `doc_count`, `total_slots`, `dead_slots`, `unique_terms`, `dim`, `quantize`, `file_size_bytes`, `ivf_built`, `ivf_nlist`, `ivf_nprobe`.
- `close()` — Flushes and closes the database handle.

### Pure C99 Library Usage

HybriLite's core in `core/` has zero Python dependencies and can be embedded directly into any C/C++ project:

```bash
make test       # Build & run C99 unit tests (including IVF)
make test-asan  # Run with AddressSanitizer + UndefinedBehaviorSanitizer
```

See [core/include/hybrilite.h](core/include/hybrilite.h) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the binary format and C API specification.

---

## Roadmap

- [x] **v0.1**: Zero-dependency C99 core, single-file `.hdb` CRC32 WAL + atomic `compact()`, EN/Code/CJK BM25, AVX2/NEON SIMD + `int8` quantization, C-level pre-filtering, RRF/weighted fusion, recency decay, Python Stable ABI (`abi3`).
- [x] **v0.2**: Pure C99 K-means++ **IVF ANN index** (`build_index` / `nprobe`), **CLI tool**, **zero-dependency MCP Server** (`hybrilite serve`), and reproducible **bilingual SVG benchmark suite**.
- [ ] **v0.3**: Persisted IVF centroids inside `.hdb` snapshots, optional HNSW graph index, and `stb`-style single-header (`hybrilite.h`) C distribution.

---

## Contributing & License

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md).
Licensed under the [MIT License](LICENSE).
