import io
import json
import math
import random
import subprocess
import sys

import hybrilite
from hybrilite.cli import main as cli_main
from hybrilite.mcp_server import HybriLiteMCPServer


def _norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def test_ivf_recall_incremental_and_compact(tmp_path):
    rng = random.Random(99)
    dim = 16
    centers = [_norm([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(8)]
    db_file = tmp_path / "ivf_test.hdb"

    with hybrilite.open(db_file, dim=dim, quantize="int8") as db:
        for i in range(400):
            c = centers[i % 8]
            v = [c[d] + rng.gauss(0, 0.15) for d in range(dim)]
            db.upsert(f"d{i}", f"cluster {i % 8} doc {i}", v, {"cluster": i % 8})

        q = [centers[3][d] + rng.gauss(0, 0.1) for d in range(dim)]
        exact_ids = {h.id for h in db.search(vector=q, top_k=10)}

        db.build_index(nlist=16, nprobe=4, max_iters=10)
        st = db.stats()
        assert st["ivf_built"] is True
        assert st["ivf_nlist"] == 16
        assert st["ivf_nprobe"] == 4

        ivf_ids = {h.id for h in db.search(vector=q, top_k=10, nprobe=4)}
        recall = len(exact_ids & ivf_ids) / 10.0
        assert recall >= 0.8

        # Incremental insert after build_index must be searchable immediately
        db.upsert("exact_new", "brand new exact match", q, {"cluster": 3})
        hits_new = db.search(vector=q, top_k=3)
        assert hits_new[0].id == "exact_new"

        # Compact must preserve IVF index
        assert db.delete("d0") is True
        db.compact()
        st2 = db.stats()
        assert st2["ivf_built"] is True
        assert st2["dead_slots"] == 0
        hits_after = db.search(vector=q, top_k=3)
        assert hits_after[0].id == "exact_new"

        # Drop index reverts to exact scan cleanly
        db.drop_index()
        assert db.stats()["ivf_built"] is False


def test_cli_end_to_end(tmp_path, capsys):
    db_file = tmp_path / "cli_demo.hdb"
    jsonl_file = tmp_path / "docs.jsonl"
    jsonl_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "j1", "text": "HybriLite C99 single file search", "meta": {"tag": "core"}}),
                json.dumps({"id": "j2", "text": "本地 AI Agent 混合记忆检索", "meta": {"tag": "agent"}}),
            ]
        ),
        encoding="utf-8",
    )

    assert cli_main(["init", str(db_file), "--dim", "0"]) == 0
    assert cli_main(["ingest", str(db_file), str(jsonl_file)]) == 0
    assert cli_main(["upsert", str(db_file), "--id", "j3", "--text", "fetchUserMemory_v2", "--meta", '{"tag":"code"}']) == 0
    capsys.readouterr()

    assert cli_main(["search", str(db_file), "混合记忆", "--json", "--top-k", "3"]) == 0
    out = capsys.readouterr().out
    hits = json.loads(out)
    assert len(hits) == 1
    assert hits[0]["id"] == "j2"

    assert cli_main(["stats", str(db_file)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["doc_count"] == 3

    assert cli_main(["compact", str(db_file)]) == 0
    comp = json.loads(capsys.readouterr().out)
    assert comp["status"] == "compacted"


def test_mcp_server_protocol_and_stdio(tmp_path):
    db_file = tmp_path / "mcp_mem.hdb"
    with hybrilite.open(db_file, dim=4, quantize="int8") as db:
        srv = HybriLiteMCPServer(db)

        # 1. initialize
        init_resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp["result"]["serverInfo"]["name"] == "hybrilite"

        # 2. notification -> None
        assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        # 3. tools/list
        tools_resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {
            "memory_upsert",
            "memory_search",
            "memory_get",
            "memory_delete",
            "memory_list",
            "memory_compact",
            "memory_stats",
        } == tool_names

        # 4. upsert via stdio loop
        requests = [
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_upsert",
                    "arguments": {
                        "id": "m1",
                        "text": "用户偏好 C99 与 Python 本地混合检索",
                        "vector": [1.0, 0.0, 0.0, 0.0],
                        "meta": {"topic": "pref", "priority": 5},
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {
                        "query": "本地混合检索",
                        "vector": [0.95, 0.05, 0.0, 0.0],
                        "where": {"topic": "pref"},
                        "top_k": 3,
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "memory_get", "arguments": {"id": "m1"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "memory_delete", "arguments": {"id": "m1"}},
            },
        ]
        stdin_buf = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n")
        stdout_buf = io.StringIO()
        srv.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)

        responses = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        assert len(responses) == 4
        search_payload = json.loads(responses[1]["result"]["content"][0]["text"])
        assert search_payload["count"] == 1
        assert search_payload["hits"][0]["id"] == "m1"
        get_payload = json.loads(responses[2]["result"]["content"][0]["text"])
        assert get_payload["found"] is True
        del_payload = json.loads(responses[3]["result"]["content"][0]["text"])
        assert del_payload["deleted"] is True


def test_mcp_subprocess_smoke(tmp_path):
    """Verify `python -m hybrilite serve <db>` works end-to-end as a real stdio process."""
    db_file = tmp_path / "sub_mcp.hdb"
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "hybrilite", "serve", str(db_file)],
        input=req,
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    resp = json.loads(proc.stdout.strip())
    assert resp == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_v03_persisted_ivf_filters_batch_ids_and_cli_export(tmp_path, capsys):
    db_file = tmp_path / "v03_demo.hdb"
    export_file = tmp_path / "exported.jsonl"

    rng = random.Random(7)
    dim = 8
    centers = [_norm([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(4)]

    # Bulk batch insert + build persisted IVF
    with hybrilite.open(db_file, dim=dim, quantize="int8") as db:
        with db.batch():
            for i in range(40):
                c = centers[i % 4]
                vec = [c[d] + rng.gauss(0, 0.1) for d in range(dim)]
                meta = {
                    "path": f"src/core/mod_{i}.c" if i % 2 == 0 else f"tests/test_{i}.py",
                    "summary": "URGENT memory leak fix" if i % 4 == 0 else "regular note",
                }
                if i % 5 != 0:
                    meta["owner"] = "alice"
                db.upsert(f"doc_{i:02d}", f"document {i}", vec, meta)
        db.build_index(nlist=4, nprobe=2)

    # Reopen: IVF must already be restored from .hdb without calling build_index!
    with hybrilite.open(db_file) as db2:
        st = db2.stats()
        assert st["ivf_built"] is True
        assert st["ivf_nlist"] == 4
        assert st["ivf_nprobe"] == 2

        # $prefix + $contains (case-insensitive)
        ids_pref = db2.ids(where={"path": {"$prefix": "src/core/"}, "summary": {"$contains": "urgent"}})
        assert len(ids_pref) == 10

        # $exists False + pagination
        ids_no_owner = db2.ids(where={"owner": {"$exists": False}}, offset=2, limit=4)
        assert len(ids_no_owner) == 4

        # Search with $prefix + persisted IVF
        hits = db2.search(vector=centers[0], where={"path": {"$prefix": "src/core/"}}, top_k=5)
        assert len(hits) == 5
        assert all(h.meta["path"].startswith("src/core/") for h in hits)

    # CLI export & delete
    assert cli_main(["export", str(db_file), str(export_file), "--where", '{"path":{"$prefix":"src/core/"}}']) == 0
    lines = [json.loads(l) for l in export_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 20

    assert cli_main(["delete", str(db_file), "--id", "doc_00"]) == 0
    del_out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert del_out["deleted"] is True
    assert del_out["doc_count"] == 39
