"""Reproducible benchmark & SVG chart generator for HybriLite v0.2.

Measures:
  1. 10,000 docs (384-dim, EN + CJK + Code):
     HybriLite (C99 + int8), HybriLite (C99 + f32) vs SQLite FTS5 + Python Vec + RRF
  2. 50,000 clustered docs (384-dim):
     HybriLite Exact SIMD (int8) vs HybriLite IVF ANN (int8, nlist=128, nprobe=16) + Recall@10

Run:
    PYTHONPATH=python python benchmarks/bench.py --svg
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sqlite3
import statistics
import struct
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import hybrilite

TOPICS = ["systems", "ai", "database", "compiler", "network", "security", "memory", "agent"]
VOCAB_EN = [
    "c99", "python", "hybrid", "search", "bm25", "vector", "simd", "quantize",
    "memory", "agent", "local", "embedded", "latency", "throughput", "index",
    "filter", "storage", "compact", "wal", "crc32", "getUserProfile", "sync_wal",
]
VOCAB_ZH = [
    "本地", "混合检索", "向量", "量化", "持久化", "智能体记忆", "单文件", "零依赖",
    "毫秒级", "前置过滤", "时间衰减", "开源引擎",
]


def _normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def make_corpus(n_docs: int, dim: int, seed: int = 42):
    rng = random.Random(seed)
    docs = []
    for i in range(n_docs):
        en_words = rng.sample(VOCAB_EN, 6)
        zh_words = rng.sample(VOCAB_ZH, 3)
        text = f"doc_{i} " + " ".join(en_words) + " " + " ".join(zh_words)
        vec = _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
        meta = {"topic": TOPICS[i % len(TOPICS)], "priority": (i % 10) + 1}
        docs.append((f"id_{i}", text, vec, meta))
    return docs


def make_queries(n_queries: int, dim: int, seed: int = 123):
    rng = random.Random(seed)
    qs = []
    for i in range(n_queries):
        qtext = " ".join(rng.sample(VOCAB_EN, 2)) + " " + rng.choice(VOCAB_ZH)
        qvec = _normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])
        qs.append((qtext, qvec, TOPICS[i % len(TOPICS)]))
    return qs


def bench_hybrilite_10k(docs, queries, dim: int, quantize: str, tmpdir: str) -> Dict[str, float]:
    path = os.path.join(tmpdir, f"bench_{quantize}.hdb")
    t0 = time.perf_counter()
    db = hybrilite.open(path, dim=dim, quantize=quantize)
    for doc_id, text, vec, meta in docs:
        db.upsert(doc_id, text, struct.pack(f"<{dim}f", *vec), meta)
    insert_ms = (time.perf_counter() - t0) * 1000.0
    file_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    db.close()

    t0 = time.perf_counter()
    db = hybrilite.open(path)
    open_ms = (time.perf_counter() - t0) * 1000.0

    lat_hybrid = []
    for qtext, qvec, _ in queries:
        qbytes = struct.pack(f"<{dim}f", *qvec)
        t0 = time.perf_counter()
        db.search(qtext, vector=qbytes, mode="rrf", top_k=10)
        lat_hybrid.append((time.perf_counter() - t0) * 1000.0)

    lat_filtered = []
    for qtext, qvec, topic in queries:
        qbytes = struct.pack(f"<{dim}f", *qvec)
        t0 = time.perf_counter()
        db.search(
            qtext,
            vector=qbytes,
            where={"topic": topic, "priority": {"$gte": 5}},
            mode="rrf",
            top_k=10,
        )
        lat_filtered.append((time.perf_counter() - t0) * 1000.0)

    db.close()
    return {
        "insert_ms": insert_ms,
        "open_ms": open_ms,
        "file_mb": file_mb,
        "hybrid_p50": statistics.median(lat_hybrid),
        "filtered_p50": statistics.median(lat_filtered),
    }


def bench_sqlite_python_10k(docs, queries, dim: int, tmpdir: str) -> Dict[str, float]:
    path = os.path.join(tmpdir, "bench_sqlite.db")
    t0 = time.perf_counter()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE docs (
            rowid INTEGER PRIMARY KEY,
            id TEXT UNIQUE,
            text TEXT,
            topic TEXT,
            priority INTEGER,
            vec BLOB
        );
        CREATE VIRTUAL TABLE docs_fts USING fts5(text, content='docs', content_rowid='rowid');
        """
    )
    with conn:
        for i, (doc_id, text, vec, meta) in enumerate(docs, start=1):
            blob = struct.pack(f"<{dim}f", *vec)
            conn.execute(
                "INSERT INTO docs(rowid, id, text, topic, priority, vec) VALUES (?, ?, ?, ?, ?, ?)",
                (i, doc_id, text, meta["topic"], meta["priority"], blob),
            )
            conn.execute("INSERT INTO docs_fts(rowid, text) VALUES (?, ?)", (i, text))
    insert_ms = (time.perf_counter() - t0) * 1000.0
    file_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    conn.close()

    t0 = time.perf_counter()
    conn = sqlite3.connect(path)
    rows_cache: List[Tuple[int, str, int, Tuple[float, ...]]] = [
        (r[0], r[1], r[2], struct.unpack(f"<{dim}f", r[3]))
        for r in conn.execute("SELECT rowid, topic, priority, vec FROM docs")
    ]
    open_ms = (time.perf_counter() - t0) * 1000.0

    def run_hybrid(qtext: str, qvec: List[float], topic_filter=None):
        tokens = [t for t in qtext.split() if t.isascii()]
        fts_q = " OR ".join(tokens) if tokens else "c99"
        fts_rows = conn.execute(
            "SELECT rowid FROM docs_fts WHERE docs_fts MATCH ? ORDER BY rank LIMIT 100",
            (fts_q,),
        ).fetchall()
        bm25_rank = {r[0]: idx + 1 for idx, r in enumerate(fts_rows)}

        vec_scored = []
        for rowid, topic, prio, dvec in rows_cache:
            if topic_filter is not None and (topic != topic_filter or prio < 5):
                continue
            dot = sum(a * b for a, b in zip(qvec, dvec))
            vec_scored.append((dot, rowid))
        vec_scored.sort(reverse=True)
        vec_rank = {rowid: idx + 1 for idx, (_, rowid) in enumerate(vec_scored[:100])}

        rrf = {}
        for rid in set(bm25_rank) | set(vec_rank):
            s = 0.0
            if rid in bm25_rank:
                s += 0.5 / (60.0 + bm25_rank[rid])
            if rid in vec_rank:
                s += 0.5 / (60.0 + vec_rank[rid])
            rrf[rid] = s
        return sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:10]

    lat_hybrid = []
    for qtext, qvec, _ in queries:
        t0 = time.perf_counter()
        run_hybrid(qtext, qvec, topic_filter=None)
        lat_hybrid.append((time.perf_counter() - t0) * 1000.0)

    lat_filtered = []
    for qtext, qvec, topic in queries:
        t0 = time.perf_counter()
        run_hybrid(qtext, qvec, topic_filter=topic)
        lat_filtered.append((time.perf_counter() - t0) * 1000.0)

    conn.close()
    return {
        "insert_ms": insert_ms,
        "open_ms": open_ms,
        "file_mb": file_mb,
        "hybrid_p50": statistics.median(lat_hybrid),
        "filtered_p50": statistics.median(lat_filtered),
    }


def bench_ivf_50k(n_docs: int = 50_000, dim: int = 128, n_clusters: int = 64, n_queries: int = 30) -> Dict[str, float]:
    """Benchmark exact SIMD int8 vs IVF ANN int8 on 50k realistic clustered embeddings."""
    rng = random.Random(7)
    centers = [_normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_clusters)]

    db = hybrilite.open(":memory:", dim=dim, quantize="int8")
    for i in range(n_docs):
        c = centers[i % n_clusters]
        vec = [c[d] + rng.gauss(0.0, 0.18) for d in range(dim)]
        db.upsert(f"v_{i}", "", struct.pack(f"<{dim}f", *vec))

    queries = []
    for i in range(n_queries):
        c = centers[(i * 7) % n_clusters]
        q = [c[d] + rng.gauss(0.0, 0.18) for d in range(dim)]
        queries.append(struct.pack(f"<{dim}f", *q))

    # Exact scan baseline
    exact_sets = []
    exact_lats = []
    for q in queries:
        t0 = time.perf_counter()
        hits = db.search(vector=q, top_k=10)
        exact_lats.append((time.perf_counter() - t0) * 1000.0)
        exact_sets.append({h.id for h in hits})

    # Build IVF index
    t0 = time.perf_counter()
    db.build_index(nlist=128, nprobe=12, max_iters=10)
    build_ms = (time.perf_counter() - t0) * 1000.0

    ivf_lats = []
    recalls = []
    for q, gt in zip(queries, exact_sets):
        t0 = time.perf_counter()
        hits = db.search(vector=q, top_k=10, nprobe=12)
        ivf_lats.append((time.perf_counter() - t0) * 1000.0)
        got = {h.id for h in hits}
        recalls.append(len(got & gt) / 10.0)

    db.close()
    return {
        "n_docs": float(n_docs),
        "dim": float(dim),
        "exact_p50": statistics.median(exact_lats),
        "ivf_p50": statistics.median(ivf_lats),
        "build_ms": build_ms,
        "recall_at_10": statistics.mean(recalls) * 100.0,
    }


def render_svg(
    out_path: Path,
    *,
    lang: str,
    res_i8: Dict[str, float],
    res_f32: Dict[str, float],
    res_sql: Dict[str, float],
    res_ivf: Dict[str, float],
) -> None:
    is_zh = lang == "zh"
    font = "'Segoe UI', 'PingFang SC', 'Microsoft YaHei', -apple-system, sans-serif"

    title = "HybriLite v0.2 实测性能基准" if is_zh else "HybriLite v0.2 Measured Benchmarks"
    subtitle = (
        "纯 C99 零依赖单文件引擎 · 10K 混合检索 (384维) &amp; 50K IVF 近似索引 (128维)"
        if is_zh
        else "Pure C99 Zero-Dependency Single-File Engine · 10K Hybrid (384-dim) &amp; 50K IVF ANN (128-dim)"
    )

    sec1 = "1. 混合检索延迟 P50 — 越低越好 (10K 文档, 384 维)" if is_zh else "1. Hybrid Search Latency P50 — Lower is Better (10K docs, 384-dim)"
    sec2 = "2. 单文件磁盘占用 — 越小越好 (10K 文档, 384 维)" if is_zh else "2. Single-File Disk Footprint — Smaller is Better (10K docs, 384-dim)"
    sec3 = "3. 50,000 向量检索：IVF ANN vs 精确 SIMD 扫描" if is_zh else "3. 50,000-Vector Search: IVF ANN vs Exact SIMD Scan"

    speedup_i8 = res_sql["hybrid_p50"] / max(res_i8["hybrid_p50"], 1e-6)
    speedup_ivf = res_ivf["exact_p50"] / max(res_ivf["ivf_p50"], 1e-6)
    size_ratio = res_sql["file_mb"] / max(res_i8["file_mb"], 1e-6)

    max_lat = max(res_sql["hybrid_p50"], 1.0)
    max_mb = max(res_sql["file_mb"], 1.0)
    max_ivf = max(res_ivf["exact_p50"], 1.0)
    bar_max_w = 430.0

    def w(val: float, mx: float) -> float:
        return max(10.0, (val / mx) * bar_max_w)

    kpi1_val = f"{speedup_i8:.1f}x"
    kpi1_lbl = "混合检索加速比" if is_zh else "Faster Hybrid Search"
    kpi2_val = f"{size_ratio:.1f}x"
    kpi2_lbl = "单文件体积压缩" if is_zh else "Smaller Single File"
    kpi3_val = f"{res_i8['filtered_p50']:.2f} ms"
    kpi3_lbl = "前置过滤混合检索" if is_zh else "Pre-Filtered Hybrid P50"
    kpi4_val = f"{res_ivf['recall_at_10']:.1f}%"
    kpi4_lbl = f"50K IVF Recall@10 ({speedup_ivf:.1f}x)" if is_zh else f"50K IVF Recall@10 ({speedup_ivf:.1f}x)"

    lbl_i8 = "HybriLite (C99 + int8)"
    lbl_f32 = "HybriLite (C99 + f32)"
    lbl_sql = "SQLite FTS5 + Python Vec"
    lbl_ivf = "HybriLite IVF (nprobe=12)"
    lbl_exact = "HybriLite Exact SIMD (int8)"

    footer = (
        "运行 python benchmarks/bench.py 可在本机一键复现全部真实数据 · MIT License"
        if is_zh
        else "Reproduce locally with `python benchmarks/bench.py --svg` · Pure C99 · MIT License"
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="880" height="575" viewBox="0 0 880 575" role="img" aria-label="{title}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0D1117"/>
      <stop offset="100%" stop-color="#131922"/>
    </linearGradient>
    <linearGradient id="emerald" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10B981"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="cyan" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0EA5E9"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="slate" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#475569"/>
      <stop offset="100%" stop-color="#64748B"/>
    </linearGradient>
    <linearGradient id="violet" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#8B5CF6"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
  </defs>

  <rect x="1" y="1" width="878" height="573" rx="14" fill="url(#bg)" stroke="#30363D" stroke-width="1.5"/>

  <!-- Header -->
  <text x="32" y="42" fill="#F0F6FC" font-family="{font}" font-size="22" font-weight="700">{title}</text>
  <text x="32" y="65" fill="#8B949E" font-family="{font}" font-size="12.5">{subtitle}</text>

  <!-- KPI Cards -->
  <g transform="translate(32, 84)">
    <rect x="0" y="0" width="194" height="66" rx="10" fill="#161B22" stroke="#30363D"/>
    <text x="16" y="31" fill="#34D399" font-family="{font}" font-size="22" font-weight="700">{kpi1_val}</text>
    <text x="16" y="52" fill="#8B949E" font-family="{font}" font-size="11.5">{kpi1_lbl}</text>

    <rect x="208" y="0" width="194" height="66" rx="10" fill="#161B22" stroke="#30363D"/>
    <text x="224" y="31" fill="#38BDF8" font-family="{font}" font-size="22" font-weight="700">{kpi2_val}</text>
    <text x="224" y="52" fill="#8B949E" font-family="{font}" font-size="11.5">{kpi2_lbl}</text>

    <rect x="416" y="0" width="194" height="66" rx="10" fill="#161B22" stroke="#30363D"/>
    <text x="432" y="31" fill="#FBBF24" font-family="{font}" font-size="22" font-weight="700">{kpi3_val}</text>
    <text x="432" y="52" fill="#8B949E" font-family="{font}" font-size="11.5">{kpi3_lbl}</text>

    <rect x="624" y="0" width="192" height="66" rx="10" fill="#161B22" stroke="#30363D"/>
    <text x="640" y="31" fill="#A78BFA" font-family="{font}" font-size="22" font-weight="700">{kpi4_val}</text>
    <text x="640" y="52" fill="#8B949E" font-family="{font}" font-size="11.5">{kpi4_lbl}</text>
  </g>

  <!-- Section 1: Hybrid Search Latency -->
  <g transform="translate(32, 180)">
    <text x="0" y="0" fill="#E6EDF3" font-family="{font}" font-size="13.5" font-weight="600">{sec1}</text>

    <text x="0" y="30" fill="#C9D1D9" font-family="{font}" font-size="12.5">{lbl_i8}</text>
    <rect x="215" y="16" width="{w(res_i8['hybrid_p50'], max_lat):.1f}" height="20" rx="5" fill="url(#emerald)"/>
    <text x="{225 + w(res_i8['hybrid_p50'], max_lat):.1f}" y="31" fill="#34D399" font-family="{font}" font-size="12.5" font-weight="700">{res_i8['hybrid_p50']:.2f} ms ({speedup_i8:.1f}x)</text>

    <text x="0" y="60" fill="#C9D1D9" font-family="{font}" font-size="12.5">{lbl_f32}</text>
    <rect x="215" y="46" width="{w(res_f32['hybrid_p50'], max_lat):.1f}" height="20" rx="5" fill="url(#cyan)"/>
    <text x="{225 + w(res_f32['hybrid_p50'], max_lat):.1f}" y="61" fill="#38BDF8" font-family="{font}" font-size="12.5" font-weight="600">{res_f32['hybrid_p50']:.2f} ms</text>

    <text x="0" y="90" fill="#8B949E" font-family="{font}" font-size="12.5">{lbl_sql}</text>
    <rect x="215" y="76" width="{w(res_sql['hybrid_p50'], max_lat):.1f}" height="20" rx="5" fill="url(#slate)"/>
    <text x="{225 + w(res_sql['hybrid_p50'], max_lat):.1f}" y="91" fill="#8B949E" font-family="{font}" font-size="12.5">{res_sql['hybrid_p50']:.2f} ms</text>
  </g>

  <!-- Section 2: File Size -->
  <g transform="translate(32, 310)">
    <text x="0" y="0" fill="#E6EDF3" font-family="{font}" font-size="13.5" font-weight="600">{sec2}</text>

    <text x="0" y="30" fill="#C9D1D9" font-family="{font}" font-size="12.5">{lbl_i8}</text>
    <rect x="215" y="16" width="{w(res_i8['file_mb'], max_mb):.1f}" height="20" rx="5" fill="url(#emerald)"/>
    <text x="{225 + w(res_i8['file_mb'], max_mb):.1f}" y="31" fill="#34D399" font-family="{font}" font-size="12.5" font-weight="700">{res_i8['file_mb']:.2f} MB</text>

    <text x="0" y="60" fill="#C9D1D9" font-family="{font}" font-size="12.5">{lbl_f32}</text>
    <rect x="215" y="46" width="{w(res_f32['file_mb'], max_mb):.1f}" height="20" rx="5" fill="url(#cyan)"/>
    <text x="{225 + w(res_f32['file_mb'], max_mb):.1f}" y="61" fill="#38BDF8" font-family="{font}" font-size="12.5" font-weight="600">{res_f32['file_mb']:.2f} MB</text>

    <text x="0" y="90" fill="#8B949E" font-family="{font}" font-size="12.5">{lbl_sql}</text>
    <rect x="215" y="76" width="{w(res_sql['file_mb'], max_mb):.1f}" height="20" rx="5" fill="url(#slate)"/>
    <text x="{225 + w(res_sql['file_mb'], max_mb):.1f}" y="91" fill="#8B949E" font-family="{font}" font-size="12.5">{res_sql['file_mb']:.2f} MB</text>
  </g>

  <!-- Section 3: 50K IVF ANN vs Exact -->
  <g transform="translate(32, 440)">
    <text x="0" y="0" fill="#E6EDF3" font-family="{font}" font-size="13.5" font-weight="600">{sec3}</text>

    <text x="0" y="30" fill="#C9D1D9" font-family="{font}" font-size="12.5">{lbl_ivf}</text>
    <rect x="215" y="16" width="{w(res_ivf['ivf_p50'], max_ivf):.1f}" height="20" rx="5" fill="url(#violet)"/>
    <text x="{225 + w(res_ivf['ivf_p50'], max_ivf):.1f}" y="31" fill="#A78BFA" font-family="{font}" font-size="12.5" font-weight="700">{res_ivf['ivf_p50']:.2f} ms ({speedup_ivf:.1f}x · Recall@10 {res_ivf['recall_at_10']:.1f}%)</text>

    <text x="0" y="60" fill="#8B949E" font-family="{font}" font-size="12.5">{lbl_exact}</text>
    <rect x="215" y="46" width="{w(res_ivf['exact_p50'], max_ivf):.1f}" height="20" rx="5" fill="url(#slate)"/>
    <text x="{225 + w(res_ivf['exact_p50'], max_ivf):.1f}" y="61" fill="#8B949E" font-family="{font}" font-size="12.5">{res_ivf['exact_p50']:.2f} ms (100% exact)</text>
  </g>

  <!-- Footer -->
  <line x1="32" y1="534" x2="848" y2="534" stroke="#21262D" stroke-width="1"/>
  <text x="32" y="556" fill="#6E7681" font-family="{font}" font-size="11">{footer}</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HybriLite benchmarks and optionally export SVG charts.")
    parser.add_argument("--svg", action="store_true", help="Write assets/benchmark_en.svg and assets/benchmark_zh.svg")
    args = parser.parse_args()

    n_docs = 10_000
    dim = 384
    n_queries = 30
    print(f"[1/2] Benchmarking {n_docs:,} docs, dim={dim}, {n_queries} hybrid queries...")
    docs = make_corpus(n_docs, dim)
    queries = make_queries(n_queries, dim)

    with tempfile.TemporaryDirectory() as tmpdir:
        res_f32 = bench_hybrilite_10k(docs, queries, dim, "f32", tmpdir)
        res_i8 = bench_hybrilite_10k(docs, queries, dim, "int8", tmpdir)
        res_sql = bench_sqlite_python_10k(docs, queries, dim, tmpdir)

    print("\n| Engine | File Size | Cold Open | Hybrid Search (P50) | Pre-Filtered Hybrid (P50) | Speedup |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for name, r in [
        ("HybriLite (C99 + int8)", res_i8),
        ("HybriLite (C99 + f32)", res_f32),
        ("SQLite FTS5 + Python Vec", res_sql),
    ]:
        speedup = res_sql["hybrid_p50"] / r["hybrid_p50"]
        print(
            f"| {name} | {r['file_mb']:.2f} MB | {r['open_ms']:.1f} ms | "
            f"{r['hybrid_p50']:.2f} ms | {r['filtered_p50']:.2f} ms | {speedup:.1f}x |"
        )

    print("\n[2/2] Benchmarking 50,000 clustered vectors (dim=128): Exact SIMD vs IVF ANN...")
    res_ivf = bench_ivf_50k(50_000, 128, 64, 30)
    print(
        f"Exact SIMD (int8): {res_ivf['exact_p50']:.2f} ms | "
        f"IVF ANN (nlist=128, nprobe=12): {res_ivf['ivf_p50']:.2f} ms "
        f"({res_ivf['exact_p50']/res_ivf['ivf_p50']:.1f}x speedup, "
        f"Recall@10={res_ivf['recall_at_10']:.1f}%, build={res_ivf['build_ms']:.0f} ms)"
    )

    if args.svg:
        root = Path(__file__).resolve().parent.parent
        render_svg(root / "assets" / "benchmark_en.svg", lang="en", res_i8=res_i8, res_f32=res_f32, res_sql=res_sql, res_ivf=res_ivf)
        render_svg(root / "assets" / "benchmark_zh.svg", lang="zh", res_i8=res_i8, res_f32=res_f32, res_sql=res_sql, res_ivf=res_ivf)
        print(f"\nGenerated SVG charts in {root / 'assets'}")


if __name__ == "__main__":
    main()
