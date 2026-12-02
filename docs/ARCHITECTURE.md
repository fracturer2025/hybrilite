# HybriLite Architecture & File Format Specification

**[English](ARCHITECTURE.md)** | **[简体中文](ARCHITECTURE.zh-CN.md)**

---

## 1. Design Goals

1. **Zero external dependencies**: Pure ISO C99 core using only standard libc + `<math.h>` (plus optional compiler intrinsics for AVX2 / ARM NEON).
2. **Low maintenance across Python versions**: Python binding strictly targets **Stable ABI (`Py_LIMITED_API = 0x03090000`)**, allowing one compiled wheel per OS/arch to run on Python 3.9, 3.10, 3.11, 3.12, 3.13, and future 3.x releases.
3. **Single-file durability**: All text, vectors, timestamps, and typed metadata live in a single `.hdb` file with CRC32-protected append-only WAL records and atomic compaction.

---

## 2. Layered Architecture

```text
+-------------------------------------------------------------------+
|  CLI & Zero-Dependency MCP Server (cli.py + mcp_server.py)        |
+-------------------------------------------------------------------+
|  Python API (python/hybrilite/__init__.py + __init__.pyi)         |
+-------------------------------------------------------------------+
|  Thin CPython Stable ABI Binding (python/_core.c, GIL-free search)|
+-------------------------------------------------------------------+
|  Public C99 API (core/include/hybrilite.h)                        |
+-------------------+-------------------+---------------------------+
| hl_tokenizer.c    | hl_vector.c       | hl_filter.c               |
| EN + Code + CJK   | f32 / int8 SIMD   | Pre-filter predicates     |
+-------------------+-------------------+---------------------------+
| hl_bm25.c         | hl_ivf.c          | hl_storage.c              |
| Inverted Index    | K-means++ IVF ANN | .hdb WAL + CRC32          |
+-------------------+-------------------+---------------------------+
|                     hl_engine.c (RRF / Weighted + Recency Decay)  |
+-------------------------------------------------------------------+
```

---

## 3. Single-File `.hdb` Binary Format (Version 1)

All integers and IEEE-754 floats are encoded in **little-endian** byte order without struct-padding dependencies.

### 3.1 Header (32 bytes)

| Offset | Size | Type | Description |
| :--- | :--- | :--- | :--- |
| `0` | 8 | `char[8]` | Magic bytes: `"HBLITE01"` |
| `8` | 4 | `uint32` | Format version (`1`) |
| `12` | 4 | `uint32` | Vector dimension (`dim`) |
| `16` | 4 | `uint32` | Quantization (`0 = f32`, `1 = int8`) |
| `20` | 4 | `uint32` | Reserved flags (`0`) |
| `24` | 8 | `uint8[8]` | Reserved (zeroed) |

### 3.2 WAL Record Frame

Immediately following the 32-byte header is a stream of variable-length frames:

```text
+-----------+-----------------+-------------+------------------------+
| rec_type  | payload_len     | crc32       | payload                |
| (1 byte)  | (uint32 LE)     | (uint32 LE) | (payload_len bytes)    |
+-----------+-----------------+-------------+------------------------+
```

- `rec_type`: `1 = UPSERT`, `2 = DELETE`, `3 = IVF` (persisted `nlist`, `nprobe`, and `nlist * dim` float32 centroids), `4 = IVF_DROP`.
- `crc32`: Standard IEEE 802.3 CRC32 computed over `[rec_type][payload_len][payload]`.
- **Crash recovery**: On `hl_open()`, frames are replayed sequentially. If a trailing frame is truncated or fails CRC32 verification (e.g., power loss mid-write), the file is cleanly truncated to the end of the last valid record.
- **Compaction (`hl_compact`)**: Writes only currently live documents to `<path>.tmp`, flushes and closes, atomically replaces `<path>`, and rebuilds the in-memory arenas with zero dead slots.

---

## 4. Retrieval Pipeline

1. **Pre-filtering (`hl_filter.c`)**: Evaluates `where` predicates (`$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`) across live slots into a compact byte mask **before** any BM25 posting scoring or SIMD vector dot products.
2. **Multilingual & Code BM25 (`hl_tokenizer.c` + `hl_bm25.c`)**:
   - Lowercases ASCII words and splits `snake_case`, `camelCase`, and `PascalCase` identifiers.
   - Emits both unigrams and overlapping bigrams for CJK (Chinese/Japanese/Korean) runs.
   - Scores using Okapi BM25 (`k1 = 1.2`, `b = 0.75`).
3. **SIMD Vector Scoring & Optional IVF ANN (`hl_vector.c` + `hl_ivf.c`)**:
   - Vectors are L2-normalized at ingest so cosine similarity equals inner product.
   - In `int8` mode, each normalized vector is quantized symmetrically (`scale = max_abs / 127.0`), reducing storage/RAM by ~4x while computing dot products directly against the float32 query vector via AVX2/FMA or NEON.
   - Calling `build_index(nlist, nprobe)` trains L2-normalized centroids via **K-means++ & Lloyd iterations** in pure C99, partitions slots into inverted clusters, incrementally indexes subsequent `upsert()` calls, and automatically falls back to exact scan when metadata pre-filtering shrinks the candidate set to a small subset.
4. **Fusion & Recency Decay (`hl_engine.c`)**:
   - **RRF**: $\text{score}(d) = \frac{1 - \alpha}{k + r_{\text{bm25}}(d)} + \frac{\alpha}{k + r_{\text{vec}}(d)}$
   - **Recency Decay**: When `half_life_days > 0`, multiplies the fused score by $2^{-\Delta t_{\text{days}} / H}$.
5. **Zero-Dependency MCP Server (`python/hybrilite/mcp_server.py`)**:
   - Implements newline-delimited JSON-RPC 2.0 over stdio (`initialize`, `tools/list`, `tools/call`, `ping`) using only the Python standard library, exposing `memory_upsert`, `memory_search`, `memory_get`, `memory_delete`, and `memory_stats` directly to AI coding agents.
