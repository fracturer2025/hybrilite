# HybriLite 系统架构与单文件格式规范

**[English](ARCHITECTURE.md)** | **[简体中文](ARCHITECTURE.zh-CN.md)**

---

## 1. 核心设计目标

1. **纯 C99 零依赖**：内核仅依赖标准 C 库与 `<math.h>`（外加可选的 AVX2 / ARM NEON SIMD 指令集加速），彻底杜绝外部动态库编译地狱。
2. **极低跨版本维护成本**：Python 绑定层严格遵循 **Stable ABI（`Py_LIMITED_API = 0x03090000`）**，每个平台只需构建一份 `abi3` Wheel 即可兼容 Python 3.9 至 3.13+。
3. **单文件崩溃安全**：文本、向量、时间戳与强类型元数据全部存于单个 `.hdb` 文件中，通过带 CRC32 校验的追加写 WAL 日志和原子 `compact()` 保证数据完整性。

---

## 2. 分层架构

```text
+-------------------------------------------------------------------+
|  CLI 命令行 & 零依赖 MCP Server (cli.py + mcp_server.py)          |
+-------------------------------------------------------------------+
|  Python 高层封装 (python/hybrilite/__init__.py + __init__.pyi)     |
+-------------------------------------------------------------------+
|  轻量 CPython Stable ABI 绑定 (python/_core.c，检索阶段释放 GIL)    |
+-------------------------------------------------------------------+
|  稳定 C99 公共接口 (core/include/hybrilite.h)                      |
+-------------------+-------------------+---------------------------+
| hl_tokenizer.c    | hl_vector.c       | hl_filter.c               |
| 英文+代码+CJK分词  | f32/int8 SIMD点积 | 元数据前置过滤器           |
+-------------------+-------------------+---------------------------+
| hl_bm25.c         | hl_ivf.c          | hl_storage.c              |
| 倒排索引与 BM25    | K-means++ IVF ANN | .hdb WAL + CRC32          |
+-------------------+-------------------+---------------------------+
|                   hl_engine.c（RRF/加权融合 + 时间衰减）           |
+-------------------------------------------------------------------+
```

---

## 3. 单文件 `.hdb` 二进制格式（v1）

所有整数与 IEEE-754 浮点数均按**小端字节序（Little-Endian）**显式序列化，不依赖编译器结构体对齐。

### 3.1 文件头（固定 32 字节）

| 偏移量 | 长度 | 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| `0` | 8 | `char[8]` | 魔数标识：`"HBLITE01"` |
| `8` | 4 | `uint32` | 格式版本号（`1`） |
| `12` | 4 | `uint32` | 向量维度（`dim`） |
| `16` | 4 | `uint32` | 量化模式（`0 = f32`，`1 = int8`） |
| `20` | 4 | `uint32` | 预留标志位（`0`） |
| `24` | 8 | `uint8[8]` | 保留字节（全 0） |

### 3.2 追加日志帧（WAL Record Frame）

文件头之后按顺序存放变长日志帧：

```text
+-----------+-----------------+-------------+------------------------+
| rec_type  | payload_len     | crc32       | payload                |
| (1 byte)  | (uint32 LE)     | (uint32 LE) | (payload_len bytes)    |
+-----------+-----------------+-------------+------------------------+
```

- `rec_type`：`1 = UPSERT`（写入/更新），`2 = DELETE`（删除），`3 = IVF`（持久化的 `nlist`、`nprobe` 与 `nlist * dim` 个 float32 聚类中心），`4 = IVF_DROP`（移除 IVF 索引）。
- `crc32`：覆盖 `[rec_type][payload_len][payload]` 的标准 IEEE 802.3 CRC32 校验和。
- **崩溃恢复**：`hl_open()` 顺序回放日志帧；若尾部帧因断电或进程异常终止导致残缺或 CRC 校验失败，引擎会自动截断到最后一条合法记录位置，保障已有数据完好无损。
- **碎片紧缩（`hl_compact`）**：仅将当前存活文档写入 `<path>.tmp`，刷盘关闭后原子替换原文件，并同步重建紧凑的内存槽位与倒排索引。

---

## 4. 混合检索执行流水线

1. **元数据前置过滤（`hl_filter.c`）**：在执行 BM25 打分和向量相似度计算**之前**，先对存活槽位评估 `where` 条件（`$eq`、`$ne`、`$gt`、`$gte`、`$lt`、`$lte`、`$in`）生成掩码，直接跳过不满足条件的文档。
2. **多语言与代码分词 BM25（`hl_tokenizer.c` + `hl_bm25.c`）**：
   - 自动拆分 `snake_case`、`camelCase` 和 `PascalCase` 代码标识符并转小写；
   - 对中文/日文/韩文（CJK）连续字符生成**单字（Unigram）+ 相邻双字（Bigram）**索引，兼顾单字召回与多字精确度；
   - 使用标准 Okapi BM25（`k1 = 1.2, b = 0.75`）计分。
3. **SIMD 量化向量检索与可选 IVF 近似索引（`hl_vector.c` + `hl_ivf.c`）**：
   - 写入时先对向量做 L2 归一化，使余弦相似度等价于纯内积；
   - `int8` 模式下对归一化向量做对称标量量化（`scale = max_abs / 127.0`），磁盘与内存占用缩小约 4 倍，查询时利用 AVX2/FMA 或 NEON 直接与 float32 查询向量做内积；
   - 调用 `build_index(nlist, nprobe)` 后，纯 C99 核心使用 **K-means++ 初始化与 Lloyd 迭代**训练聚类中心并建立倒排桶；后续新增写入会实时增量归桶；当前置元数据过滤把候选集压缩到很小时，引擎会自动退化回精确扫描，兼顾速度与召回率。
4. **融合排序与时间衰减（`hl_engine.c`）**：
   - **RRF 融合**：$\text{score}(d) = \frac{1 - \alpha}{k + r_{\text{bm25}}(d)} + \frac{\alpha}{k + r_{\text{vec}}(d)}$
   - **时间衰减**：开启 `half_life_days > 0` 时，按指数半衰期 $2^{-\Delta t_{\text{days}} / H}$ 调整最终得分，让近期记忆自然排在前列。
5. **零依赖 MCP Server（`python/hybrilite/mcp_server.py`）**：
   - 仅依赖 Python 标准库实现基于 stdio 的 JSON-RPC 2.0 MCP 协议（`initialize`、`tools/list`、`tools/call`、`ping`），直接向 Claude / Cursor / Antigravity 暴露 `memory_upsert`、`memory_search`、`memory_get`、`memory_delete` 和 `memory_stats` 五大记忆工具。
