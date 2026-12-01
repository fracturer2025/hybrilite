import math
import struct
import pytest
import hybrilite


def test_crud_and_context_manager():
    with hybrilite.open(":memory:", dim=4, quantize="f32") as db:
        assert len(db) == 0
        db.upsert("doc1", "hello world", [1.0, 0.0, 0.0, 0.0], {"tag": "intro", "rank": 1})
        assert len(db) == 1

        doc = db.get("doc1")
        assert doc is not None
        assert doc["id"] == "doc1"
        assert doc["text"] == "hello world"
        assert doc["meta"] == {"tag": "intro", "rank": 1}
        assert len(doc["vector"]) == 4
        assert math.isclose(doc["vector"][0], 1.0, rel_tol=1e-5)

        # Overwrite existing id
        db.upsert("doc1", "updated text", [0.0, 1.0, 0.0, 0.0], {"tag": "v2", "active": True})
        assert len(db) == 1
        doc2 = db.get("doc1")
        assert doc2["text"] == "updated text"
        assert doc2["meta"] == {"tag": "v2", "active": True}

        assert db.delete("doc1") is True
        assert db.delete("doc1") is False
        assert len(db) == 0
        assert db.get("doc1") is None


def test_closed_db_raises():
    db = hybrilite.open(":memory:", dim=2)
    db.close()
    with pytest.raises(RuntimeError):
        db.get("x")


def test_multilingual_cjk_and_code_tokenizer():
    with hybrilite.open(":memory:", dim=0) as db:
        db.upsert("cjk1", "本地 AI Agent 持久化记忆与混合检索引擎")
        db.upsert("cjk2", "这是一个纯 C99 编写的超快倒排索引库")
        db.upsert("code1", "def fetchUserProfile_v2(httpResponseCode): return True")

        # Chinese multi-char query
        hits = db.search("混合检索")
        assert len(hits) >= 1
        assert hits[0].id == "cjk1"

        # Chinese single-char query
        hits_single = db.search("倒")
        assert len(hits_single) == 1
        assert hits_single[0].id == "cjk2"

        # Mixed English + Chinese
        hits_mixed = db.search("Agent 记忆")
        assert hits_mixed[0].id == "cjk1"

        # camelCase + snake_case + acronym splitting
        hits_code = db.search("user profile response code")
        assert len(hits_code) == 1
        assert hits_code[0].id == "code1"


@pytest.mark.parametrize("quantize", ["f32", "int8"])
def test_vector_search_and_bytes_input(quantize):
    with hybrilite.open(":memory:", dim=4, quantize=quantize) as db:
        db.upsert("a", "alpha", [1.0, 0.0, 0.0, 0.0])
        db.upsert("b", "beta", [0.8, 0.6, 0.0, 0.0])
        # Packed float32 bytes
        vec_c = struct.pack("<4f", 0.0, 0.0, 1.0, 0.0)
        db.upsert("c", "gamma", vec_c)

        hits = db.search(vector=[0.95, 0.31, 0.0, 0.0], top_k=3)
        assert [h.id for h in hits] == ["a", "b", "c"]
        assert hits[0].vector_score > hits[1].vector_score > hits[2].vector_score
        assert hits[0].vector_score > 0.9

        with pytest.raises(ValueError):
            db.upsert("bad", "bad dim", [1.0, 2.0])


def test_metadata_prefiltering():
    with hybrilite.open(":memory:", dim=3) as db:
        db.upsert_many([
            {"id": "1", "text": "python systems", "vector": [1, 0, 0], "meta": {"topic": "tech", "score": 90, "pin": True}},
            {"id": "2", "text": "python ml", "vector": [0.9, 0.1, 0], "meta": {"topic": "ai", "score": 75.5, "pin": False}},
            {"id": "3", "text": "python web", "vector": [0.8, 0.2, 0], "meta": {"topic": "web", "score": 40, "pin": False}},
            {"id": "4", "text": "python notes", "vector": [0.7, 0.3, 0], "meta": {"topic": "tech"}},
        ])

        # Equality + $gte
        hits = db.search("python", vector=[1, 0, 0], where={"topic": "tech", "score": {"$gte": 80}})
        assert [h.id for h in hits] == ["1"]

        # $in + $lt (mixed int/float comparison)
        hits = db.search("python", where={"topic": {"$in": ["ai", "web"]}, "score": {"$lt": 80}})
        assert {h.id for h in hits} == {"2", "3"}

        # $ne (missing key passes $ne)
        hits = db.search("python", where={"pin": {"$ne": True}})
        assert {h.id for h in hits} == {"2", "3", "4"}

        # Metadata-only query (no query text, no vector)
        hits = db.search(where={"pin": True})
        assert [h.id for h in hits] == ["1"]


def test_hybrid_fusion_rrf_and_weighted():
    with hybrilite.open(":memory:", dim=3) as db:
        # doc_kw matches keyword strongly, vector poorly
        db.upsert("doc_kw", "hybrilite bm25 exact keyword match", [0.0, 1.0, 0.0])
        # doc_vec matches vector strongly, keyword poorly
        db.upsert("doc_vec", "unrelated semantic document", [1.0, 0.0, 0.0])
        # doc_both matches both reasonably well
        db.upsert("doc_both", "hybrilite hybrid search", [0.85, 0.52, 0.0])

        # Balanced RRF favors doc_both
        hits_rrf = db.search("hybrilite", vector=[1.0, 0.0, 0.0], mode="rrf", alpha=0.5, top_k=3)
        assert hits_rrf[0].id == "doc_both"

        # Vector-heavy weighted favors doc_vec
        hits_vec = db.search("hybrilite", vector=[1.0, 0.0, 0.0], mode="weighted", alpha=0.95, top_k=3)
        assert hits_vec[0].id == "doc_vec"

        # Keyword-heavy weighted favors doc_kw or doc_both over doc_vec
        hits_kw = db.search("hybrilite exact keyword", vector=[1.0, 0.0, 0.0], mode="weighted", alpha=0.05, top_k=3)
        assert hits_kw[0].id == "doc_kw"


def test_agent_memory_recency_decay():
    t0 = 1_700_000_000.0
    t_now = t0 + 21.0 * 86400.0  # 21 days later

    with hybrilite.open(":memory:", dim=2) as db:
        db.upsert("old_mem", "user prefers dark mode editor", [1.0, 0.0], timestamp=t0)
        db.upsert("new_mem", "user prefers dark mode editor", [1.0, 0.0], timestamp=t_now)

        hits = db.search(
            "dark mode",
            vector=[1.0, 0.0],
            half_life_days=7.0,
            now=t_now,
            top_k=2,
        )
        assert [h.id for h in hits] == ["new_mem", "old_mem"]
        # 21 days / 7-day half-life = 3 half-lives -> 1/8 = 0.125
        ratio = hits[1].score / hits[0].score
        assert math.isclose(ratio, 0.125, rel_tol=0.05)


def test_persistence_compact_and_crash_recovery(tmp_path):
    db_file = tmp_path / "agent.hdb"

    with hybrilite.open(db_file, dim=8, quantize="int8") as db:
        for i in range(50):
            vec = [float((i + j) % 7) for j in range(8)]
            db.upsert(f"m{i}", f"memory entry number {i} 中文记录", vec, {"idx": i})
        for i in range(40):
            assert db.delete(f"m{i}") is True

        stats_before = db.stats()
        assert stats_before["doc_count"] == 10
        assert stats_before["dead_slots"] == 40
        size_before = stats_before["file_size_bytes"]

        db.compact()
        stats_after = db.stats()
        assert stats_after["doc_count"] == 10
        assert stats_after["dead_slots"] == 0
        assert stats_after["file_size_bytes"] < size_before

    # Simulate crash by appending garbage bytes at EOF
    with open(db_file, "ab") as f:
        f.write(b"\x01\x99\x00\x00\x00corrupt_partial_wal_frame")

    # Reopen should cleanly truncate trailing garbage and keep all 10 valid docs
    with hybrilite.open(db_file) as db2:
        assert len(db2) == 10
        s = db2.stats()
        assert s["dim"] == 8
        assert s["quantize"] == "int8"
        hits = db2.search("中文记录", where={"idx": {"$gte": 45}}, top_k=10)
        assert len(hits) == 5
