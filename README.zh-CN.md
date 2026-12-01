<div align="center">

# HybriLite

**面向 AI Agent 记忆的「SQLite」**

*零依赖、单文件、纯 C99 编写的本地混合检索引擎（BM25 全文 + SIMD 向量 + 元数据前置过滤 + 时间衰减），为 Python 开箱即用。*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![C99](https://img.shields.io/badge/Core-Pure%20C99-00599C.svg)]()
[![Python](https://img.shields.io/badge/Python-3.9%2B%20(Stable%20ABI)-3776AB.svg)]()
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-0-brightgreen.svg)]()

**[English](README.md)** | **[简体中文](README.zh-CN.md)**

</div>

---

## 为什么选择 HybriLite？

在 Python 中为 AI Agent 构建本地持久化记忆或轻量级 RAG 时，开发者往往面临两难：
- **重型向量库**（ChromaDB、Qdrant、LanceDB）：依赖动辄数百 MB，生成大量分散目录与文件，冷启动开销高；
- **`SQLite + FTS5 + sqlite-vec` 拼接方案**：macOS 等环境默认禁用 `enable_load_extension`；FTS5 对**中文（CJK）和代码标识符（`camelCase` / `snake_case`）**支持极差；需要手动维护三张表并在 Python 层拼接 RRF；缺少 Agent 记忆必需的**时间衰减**机制。

**HybriLite** 用一个仅 **~110 KB 的纯 C99 原生扩展** 和 **单个可移植的 `.hdb` 文件** 彻底解决上述痛点：

| 特性对比 | ChromaDB / 本地重型向量库 | SQLite + FTS5 + `sqlite-vec` | **HybriLite** |
| :--- | :--- | :--- | :--- |
| **运行时依赖** | 重依赖（100+ MB） | 受限于 SQLite 扩展加载权限 | **零依赖**（连 `numpy` 都不强制） |
| **存储形态** | 多文件目录 | 单文件（需手写维护 3 张表） | **真正单文件 `.hdb`**（CRC32 WAL + 原子 `compact`） |
| **中文 & 代码检索** | 需外部接入分词器 | FTS5 原生中文分词极弱 | **C99 内置英文 + 代码标识符 + CJK 混合分词** |
| **向量计算** | 重型 C++/Rust 运行时 | 线性全扫 | **AVX2/NEON SIMD + Int8 量化（体积缩小 ~4 倍）** |
| **元数据过滤** | 后过滤或复杂索引 | SQL Join 拼接 | **C 层前置过滤（先过滤再做 SIMD 向量计算）** |
| **Agent 记忆衰减** | 需业务层手动计算 | 需手写复杂 SQL | **原生内置指数半衰期时间衰减（Recency Decay）** |
| **Python 兼容维护** | 需按版本逐一编译 | 需按版本逐一编译 | **Stable ABI（`abi3`，一套包通吃 Python 3.9–3.13+）** |

---

## 实测性能（Benchmarks）

测试环境：**10,000 条中英文混合文档**、**384 维向量**、30 组混合查询。可直接运行 `python benchmarks/bench.py` 在本机复现：

| 引擎 | 单文件大小 | 冷启动加载 | 混合检索 (P50) | 前置过滤 + 混合检索 (P50) | 加速比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **HybriLite（C99 + `int8`）** | **5.21 MB** | **64.4 ms** | **2.62 ms** | **0.32 ms** | **39.3x** |
| **HybriLite（C99 + `f32`）** | 16.16 MB | 95.8 ms | 2.98 ms | 0.36 ms | **34.6x** |
| SQLite FTS5 + Python 向量 + RRF | 20.22 MB | 82.4 ms | 103.05 ms | 11.82 ms | 1.0x |

---

## 快速上手

### 安装

```bash
pip install hybrilite
```

或从源码本地构建：

```bash
git clone https://github.com/fracturer2025/hybrilite.git
cd hybrilite
pip install -e .
```

### 15 行代码实现本地 AI Agent 混合记忆检索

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

    # 一行完成：中文/英文/代码 BM25 + SIMD 向量 + 前置过滤 + RRF 融合 + 时间衰减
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

---

## API 文档

### `hybrilite.open(path=":memory:", *, dim=0, quantize="f32") -> HybridDB`
- `path`：单文件路径（如 `"memory.hdb"`），或 `":memory:"` 纯内存模式。
- `dim`：向量维度（`0` 表示纯文本/元数据检索；重新打开已有文件时会自动从文件头读取维度）。
- `quantize`：`"f32"`（全精度）或 `"int8"`（每向量对称 Int8 量化，磁盘与内存占用缩小约 4 倍且保持极高召回率）。

### `HybridDB` 核心方法
- `upsert(id, text="", vector=None, meta=None, timestamp=0.0)`：新增或覆盖文档（自动追加带 CRC32 校验的 WAL 日志，崩溃安全）。
- `upsert_many(records)`：批量写入可迭代的字典集合。
- `get(id) -> dict | None`：按 ID 获取完整文档（文本、向量、元数据与时间戳）。
- `delete(id) -> bool`：按 ID 删除文档。
- `search(query=None, *, vector=None, where=None, mode="rrf", alpha=0.5, rrf_k=60.0, half_life_days=0.0, now=0.0, top_k=10) -> list[SearchHit]`
  - 无缝支持**混合检索**（`query` + `vector`）、**纯关键词**（`query`）、**纯向量**（`vector`）以及**纯元数据条件查询**（`where`）。
  - 支持的 `where` 操作符：等值简写（`{"k": v}`）、`$eq`、`$ne`、`$gt`、`$gte`、`$lt`、`$lte`、`$in`。
- `compact()`：原子重写 `.hdb` 文件并紧缩内存槽位，彻底回收已删除或被覆盖的历史空间。
- `stats() -> dict`：返回文档数、总槽位、死槽位、唯一词项数、维度、量化模式和文件大小。
- `close()`：刷盘并关闭数据库句柄。

### 纯 C99 核心库独立调用

`core/` 目录下的 C99 引擎不依赖任何 Python 头文件，可直接嵌入 C/C++ 项目：

```bash
make test       # 编译并运行纯 C99 单元测试
make test-asan  # 在 Linux 下启用 ASan + UBSan 进行内存安全检测
```

更多单文件二进制格式与底层架构细节，请查阅 [core/include/hybrilite.h](core/include/hybrilite.h) 和 [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md)。

---

## 迭代路线图（Roadmap）

- [x] **v0.1**：零依赖纯 C99 内核、单文件 `.hdb`（CRC32 WAL + 崩溃截断恢复 + 原子 `compact()`）、中英/代码混合分词 BM25、AVX2/NEON SIMD + `int8` 量化、C 层前置元数据过滤、RRF/加权融合、指数时间衰减、Python Stable ABI（`abi3`）。
- [ ] **v0.2**：内置 **MCP Server 模式**（`hybrilite serve memory.hdb` 一行命令为 Claude / Cursor / Antigravity 提供本地持久化记忆）+ C 层原生批量写入优化。
- [ ] **v0.3**：可选 IVF / HNSW 近似索引（面向百万级向量）+ `stb` 风格单头文件 C 库发布。

---

## 参与贡献 & 开源协议

欢迎提交 Issue 和 PR！请查阅 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)。
本项目采用 [MIT License](LICENSE) 开源。
