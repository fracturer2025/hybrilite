<div align="center">

# HybriLite

**面向 AI Agent 记忆的「SQLite」**

*零依赖、单文件、纯 C99 编写的本地混合检索引擎（BM25 全文 + SIMD/IVF 向量 + 元数据前置过滤 + 时间衰减 + 内置 MCP Server），为 Python 开箱即用。*

[![CI](https://github.com/fracturer2025/hybrilite/actions/workflows/ci.yml/badge.svg)](https://github.com/fracturer2025/hybrilite/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/fracturer2025/hybrilite?label=Release)](https://github.com/fracturer2025/hybrilite/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/Core-Pure%20C99%20(~120KB)-00599C.svg)]()
[![Python](https://img.shields.io/badge/Python-3.9%2B%20(Stable%20ABI)-3776AB.svg)]()
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-0-brightgreen.svg)]()

**[English](README.md)** | **[简体中文](README.zh-CN.md)**

</div>

---

<p align="center">
  <img src="assets/benchmark_zh.svg" alt="HybriLite v0.2 实测性能基准" width="100%" />
</p>

## 为什么选择 HybriLite？

在 Python 中为 AI Agent 构建本地持久化记忆或轻量级 RAG 时，开发者往往面临两难：
- **重型向量库**（ChromaDB、Qdrant、LanceDB）：依赖动辄数百 MB，生成大量分散目录与文件，冷启动开销高；
- **`SQLite + FTS5 + sqlite-vec` 拼接方案**：macOS 等环境默认禁用 `enable_load_extension`；FTS5 对**中文（CJK）和代码标识符（`camelCase` / `snake_case`）**支持极差；需要手动维护三张表并在 Python 层拼接 RRF；缺少 Agent 记忆必需的**时间衰减**、**ANN 近似索引**和 **MCP 协议接入**。

**HybriLite** 用一个仅 **~118 KB 的纯 C99 原生扩展** 和 **单个可移植的 `.hdb` 文件** 彻底解决上述痛点：

| 特性对比 | ChromaDB / 本地重型向量库 | SQLite + FTS5 + `sqlite-vec` | **HybriLite v0.2** |
| :--- | :--- | :--- | :--- |
| **运行时依赖** | 重依赖（100+ MB） | 受限于 SQLite 扩展加载权限 | **零依赖**（连 `numpy` 都不强制） |
| **存储形态** | 多文件目录 | 单文件（需手写维护 3 张表） | **真正单文件 `.hdb`**（CRC32 WAL + 原子 `compact`） |
| **中文 & 代码检索** | 需外部接入分词器 | FTS5 原生中文分词极弱 | **C99 内置英文 + 代码标识符 + CJK 混合分词** |
| **向量引擎** | 重型 C++/Rust 运行时 | 线性全扫 | **AVX2/NEON SIMD + Int8（省 ~4 倍）+ K-means++ IVF 索引** |
| **元数据过滤** | 后过滤或复杂索引 | SQL Join 拼接 | **C 层前置过滤（先过滤再做 SIMD/IVF 检索）** |
| **Agent 记忆衰减** | 需业务层手动计算 | 需手写复杂 SQL | **原生内置指数半衰期时间衰减（Recency Decay）** |
| **AI Agent 生态** | 需额外封装 | 需额外封装 | **内置零依赖 CLI 与 MCP Server（一行接入 Claude/Cursor）** |
| **Python 兼容维护** | 需按版本逐一编译 | 需按版本逐一编译 | **Stable ABI（`abi3`，一套包通吃 Python 3.9–3.13+）** |

---

## 实测性能（Benchmarks）

测试环境：Python 3.13。可在本机运行 `python benchmarks/bench.py --svg` 一键复现并重新生成性能图表：

### 10,000 条中英文混合文档（384 维向量）

| 引擎 | 单文件大小 | 冷启动加载 | 混合检索 (P50) | 前置过滤 + 混合检索 (P50) | 加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **HybriLite（C99 + `int8`）** | **5.21 MB** | **59.5 ms** | **2.69 ms** | **0.36 ms** | **286.5x** |
| **HybriLite（C99 + `f32`）** | 16.16 MB | 87.3 ms | 3.08 ms | 0.41 ms | **250.4x** |
| SQLite FTS5 + Python 向量 + RRF | 20.22 MB | 93.4 ms | 770.27 ms | 77.96 ms | 1.0x |

### 50,000 条聚类向量（128 维）：IVF 近似索引 vs 精确 SIMD 扫描

| 检索模式 | P50 延迟 | Recall@10 | 建索引耗时 | 加速比 |
| :--- | ---: | ---: | ---: | ---: |
| **HybriLite IVF 索引（`nlist=128, nprobe=12`, `int8`）** | **4.46 ms** | **96.0%** | 905 ms | **7.6x** |
| HybriLite 精确 SIMD（`int8`） | 34.10 ms | 100.0% | — | 1.0x |

---

## 快速上手

### 安装

**方式一：下载预编译安装包（推荐，无需 C 编译器，兼容 Python 3.9–3.13+）：**

前往 [GitHub Releases](https://github.com/fracturer2025/hybrilite/releases/latest) 下载对应系统（Windows / macOS / Linux）的 `.whl` 安装包并安装：

```bash
pip install hybrilite-0.3.0-cp39-abi3-*.whl
```

**方式二：从 GitHub 源码直接安装：**

```bash
pip install git+https://github.com/fracturer2025/hybrilite.git
```

**方式三：纯 C / C++ 单头文件直用：**

直接下载 [`single_include/hybrilite.h`](single_include/hybrilite.h)（或在 Releases 页面下载）放进项目即可：

```c
#define HYBRILITE_IMPLEMENTATION
#include "hybrilite.h"
```

### 1. Python 混合记忆检索与 IVF 索引

```python
import hybrilite

with hybrilite.open("agent_memory.hdb", dim=384, quantize="int8") as db:
    # 写入文本 + 向量 + 强类型元数据（自动记录当前时间戳）
    db.upsert(
        id="mem_001",
        text="用户擅长 Python 和 C99，偏好零依赖的单文件高性能开源工具。",
        vector=embedding_1,  # 支持 list[float]、tuple 或打包好的 float32 bytes
        meta={"role": "profile", "topic": "tech", "priority": 5},
    )

    # 可选：数据量达到数万～百万级时，一行构建纯 C99 IVF 近似索引
    db.build_index(nlist=128, nprobe=12)

    # 一行完成：中文/英文/代码 BM25 + SIMD/IVF 向量 + 前置过滤 + RRF 融合 + 时间衰减
    hits = db.search(
        query="本地 混合检索 Python C99",
        vector=query_embedding,
        where={"topic": "tech", "priority": {"$gte": 3}},
        mode="rrf",           # 可选 "rrf"（倒数排名融合）或 "weighted"（加权融合）
        alpha=0.5,            # 0.0 偏重关键词，1.0 偏重语义向量
        half_life_days=30,    # 30 天半衰期，越近期的记忆权重越高
        top_k=5,
    )

    for hit in hits:
        print(hit.id, f"{hit.score:.4f}", hit.text, hit.meta)
```

### 2. 一行命令启动零依赖 MCP Server（直连 Claude / Cursor / Antigravity）

无需安装任何第三方依赖，把单个 `.hdb` 文件直接变成 AI 编程助手的持久化本地记忆库：

```bash
hybrilite serve ~/.agent_memory.hdb
```

在 Claude Desktop / Cursor / Antigravity 的 MCP 配置文件中加入：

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

内置暴露的 7 个标准 MCP 工具：`memory_upsert`、`memory_search`、`memory_get`、`memory_delete`、`memory_list`、`memory_compact`、`memory_stats`。

### 3. 命令行工具（CLI）

```bash
hybrilite init memory.hdb --dim 0
hybrilite ingest memory.hdb docs.jsonl
hybrilite search memory.hdb "本地 混合检索" --where '{"path":{"$prefix":"src/"}}' --top-k 5
hybrilite export memory.hdb backup.jsonl --where '{"topic":"tech"}'
hybrilite delete memory.hdb --id mem_001
hybrilite stats memory.hdb
hybrilite compact memory.hdb
```

---

## API 文档

### `hybrilite.open(path=":memory:", *, dim=0, quantize="f32") -> HybridDB`
- `path`：单文件路径（如 `"memory.hdb"`），或 `":memory:"` 纯内存模式。
- `dim`：向量维度（`0` 表示纯文本/元数据检索；重新打开已有文件时会自动从文件头读取维度）。
- `quantize`：`"f32"`（全精度）或 `"int8"`（每向量对称 Int8 量化，磁盘与内存占用缩小约 4 倍且保持极高召回率）。

### `HybridDB` 核心方法
- `upsert(id, text="", vector=None, meta=None, timestamp=0.0)`：新增或覆盖文档（自动追加带 CRC32 校验的 WAL 日志；若已建 IVF 索引会自动实时归桶）。
- `batch()`：批量写入上下文管理器（`with db.batch():`），延迟刷盘至块结束，大幅提升批量导入速度。
- `upsert_many(records)`：基于单次 WAL 刷盘高速批量写入字典集合。
- `get(id) -> dict | None`：按 ID 获取完整文档（文本、向量、元数据与时间戳）。
- `delete(id) -> bool`：按 ID 删除文档。
- `ids(*, where=None, offset=0, limit=0) -> list[str]`：支持元数据前置过滤与分页的 ID 列表查询。
- `search(query=None, *, vector=None, where=None, mode="rrf", alpha=0.5, rrf_k=60.0, half_life_days=0.0, now=0.0, top_k=10, nprobe=0) -> list[SearchHit]`
  - 无缝支持**混合检索**（`query` + `vector`）、**纯关键词**（`query`）、**纯向量**（`vector`）以及**纯元数据条件查询**（`where`）。
  - 支持的 `where` 操作符：等值简写（`{"k": v}`）、`$eq`、`$ne`、`$gt`、`$gte`、`$lt`、`$lte`、`$in`、`$prefix`、`$contains`、`$exists`。
- `build_index(*, nlist=0, nprobe=0, max_iters=12)`：构建纯 C99 K-means++ IVF 近似索引，并将聚类中心**持久化进 `.hdb` 文件**（重启打开自动恢复，无需重新训练）。
- `drop_index()`：移除 IVF 索引（写入持久化记录）并恢复为精确 SIMD 扫描。
- `compact()`：原子重写 `.hdb` 文件并紧缩内存槽位（自动保留持久化 IVF 聚类中心）。
- `stats() -> dict`：返回文档数、槽位统计、唯一词项数、维度、量化模式、文件大小以及 IVF 索引状态。
- `close()`：刷盘并关闭数据库句柄。

### 纯 C99 核心库独立调用

`core/` 目录下的 C99 引擎不依赖任何 Python 头文件，同时也提供 `stb` 风格单头文件 [`single_include/hybrilite.h`](single_include/hybrilite.h)：

```bash
make test               # 编译并运行纯 C99 单元测试（含持久化 IVF 测试）
make test-single-header # 验证单头文件 single_include/hybrilite.h
make test-asan          # 在 Linux 下启用 ASan + UBSan 进行内存安全检测
```

更多单文件二进制格式与底层架构细节，请查阅 [core/include/hybrilite.h](core/include/hybrilite.h) 和 [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)。

---

## 迭代路线图（Roadmap）

- [x] **v0.1**：零依赖纯 C99 内核、单文件 `.hdb`（CRC32 WAL + 崩溃截断恢复 + 原子 `compact()`）、中英/代码混合分词 BM25、AVX2/NEON SIMD + `int8` 量化、C 层前置元数据过滤、RRF/加权融合、指数时间衰减、Python Stable ABI（`abi3`）。
- [x] **v0.2**：纯 C99 K-means++ **IVF 近似索引**（`build_index` / `nprobe`）、**CLI 命令行工具**、**零依赖内置 MCP Server**（`hybrilite serve`）、可复现的**中英双语 SVG 性能对比图**。
- [x] **v0.3**：**IVF 索引持久化进 `.hdb`**、增强元数据前置过滤（`$prefix` / `$contains` / `$exists`）、**延迟刷盘批量写入**（`with db.batch():`）、`ids()` 分页与 CLI `export`/`delete`、**`stb` 风格单头文件 C99 库**与 **GitHub Releases 全平台预编译安装包**。
- [ ] **v0.4**：可选 HNSW 图索引与可插拔本地 Embedding 适配器。

---

## 参与贡献 & 开源协议

欢迎提交 Issue 和 PR！请查阅 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)。
本项目采用 [MIT License](LICENSE) 开源。
