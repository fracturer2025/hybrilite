"""Reproducible benchmark: HybriLite (C99 f32 & int8) vs SQLite FTS5 + Python Vector + RRF.

Run:
    PYTHONPATH=python python benchmarks/bench.py
"""

from __future__ import annotations

import math
import os
import random
import sqlite3
import statistics
import struct
import tempfile
import time
from typing import List, Tuple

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


def make_corpus(n_docs: int, dim: int, seed: int = 42):
    rng = random.Random(seed)
    docs = []
    for i in range(n_docs):
        en_words = rng.sample(VOCAB_EN, 6)
        zh_words = rng.sample(VOCAB_ZH, 3)
        text = f"doc_{i} " + " ".join(en_words) + " " + " ".join(zh_words)
        vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        vec = [x / norm for x in vec]
        meta = {"topic": TOPICS[i % len(TOPICS)], "priority": (i % 10) + 1}
        docs.append((f"id_{i}", text, vec, meta))
    return docs


def make_queries(n_queries: int, dim: int, seed: int = 123):
    rng = random.Random(seed)
    qs = []
    for i in range(n_queries):
        qtext = " ".join(rng.sample(VOCAB_EN, 2)) + " " + rng.choice(VOCAB_ZH)
        qvec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in qvec)) or 1.0
        qvec = [x / norm for x in qvec]
        qs.append((qtext, qvec, TOPICS[i % len(TOPICS)]))
    return qs


def bench_hybrilite(docs, queries, dim: int, quantize: str, tmpdir: str):
    path = os.path.join(tmpdir, f"bench_{quantize}.hdb")
    t0 = time.perf_counter()
    db = hybrilite.open(path, dim=dim, quantize=quantize)
    for doc_id, text, vec, meta in docs:
        db.upsert(doc_id, text, struct.pack(f"<{dim}f", *vec), meta)
    insert_ms = (time.perf_counter() - t0) * 1000.0
    file_kb = os.path.getsize(path) / 1024.0
    db.close()

    # Cold open + replay
    t0 = time.perf_counter()
    db = hybrilite.open(path)
    open_ms = (time.perf_counter() - t0) * 1000.0

    # Hybrid search latency (unfiltered)
    lat_hybrid = []
    for qtext, qvec, _ in queries:
        qbytes = struct.pack(f"<{dim}f", *qvec)
        t0 = time.perf_counter()
        db.search(qtext, vector=qbytes, mode="rrf", top_k=10)
        lat_hybrid.append((time.perf_counter() - t0) * 1000.0)

    # Pre-filtered hybrid search latency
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
        "file_kb": file_kb,
        "hybrid_p50": statistics.median(lat_hybrid),
        "filtered_p50": statistics.median(lat_filtered),
    }


def bench_sqlite_python(docs, queries, dim: int, tmpdir: str):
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
    file_kb = os.path.getsize(path) / 1024.0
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
        "file_kb": file_kb,
        "hybrid_p50": statistics.median(lat_hybrid),
        "filtered_p50": statistics.median(lat_filtered),
    }


def main():
    n_docs = 10_000
    dim = 384
    n_queries = 30
    print(f"Benchmarking {n_docs:,} documents, dim={dim}, {n_queries} hybrid queries...")
    docs = make_corpus(n_docs, dim)
    queries = make_queries(n_queries, dim)

    with tempfile.TemporaryDirectory() as tmpdir:
        res_f32 = bench_hybrilite(docs, queries, dim, "f32", tmpdir)
        res_i8 = bench_hybrilite(docs, queries, dim, "int8", tmpdir)
        res_sql = bench_sqlite_python(docs, queries, dim, tmpdir)

    print("\n| Engine | File Size | Cold Open | Hybrid Search (P50) | Pre-Filtered Hybrid (P50) | Speedup vs Baseline |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for name, r in [
        ("HybriLite (C99 + int8)", res_i8),
        ("HybriLite (C99 + f32)", res_f32),
        ("SQLite FTS5 + Python Vec", res_sql),
    ]:
        speedup = res_sql["hybrid_p50"] / r["hybrid_p50"]
        print(
            f"| {name} | {r['file_kb']/1024:.2f} MB | {r['open_ms']:.1f} ms | "
            f"{r['hybrid_p50']:.2f} ms | {r['filtered_p50']:.2f} ms | {speedup:.1f}x |"
        )


if __name__ == "__main__":
    main()
