"""Command-line interface for HybriLite."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__, open as open_db
from .mcp_server import run_mcp_server


def _ensure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def _cmd_init(args: argparse.Namespace) -> int:
    with open_db(args.db, dim=args.dim, quantize=args.quantize) as db:
        print(json.dumps(db.stats(), ensure_ascii=False, indent=2))
    return 0


def _cmd_upsert(args: argparse.Namespace) -> int:
    meta = json.loads(args.meta) if args.meta else None
    vec = json.loads(args.vector) if args.vector else None
    with open_db(args.db, dim=args.dim, quantize=args.quantize) as db:
        db.upsert(id=args.id, text=args.text, vector=vec, meta=meta, timestamp=args.timestamp)
        print(json.dumps({"status": "ok", "id": args.id, "doc_count": len(db)}, ensure_ascii=False))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    count = 0
    with open_db(args.db, dim=args.dim, quantize=args.quantize) as db:
        with db.batch():
            with open(args.jsonl, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    db.upsert(
                        id=str(rec["id"]),
                        text=str(rec.get("text", "")),
                        vector=rec.get("vector"),
                        meta=rec.get("meta"),
                        timestamp=float(rec.get("timestamp", 0.0)),
                    )
                    count += 1
        print(json.dumps({"ingested": count, "stats": db.stats()}, ensure_ascii=False, indent=2))
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    with open_db(args.db) as db:
        deleted = db.delete(args.id)
        print(json.dumps({"deleted": deleted, "id": args.id, "doc_count": len(db)}, ensure_ascii=False))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    where = json.loads(args.where) if args.where else None
    count = 0
    with open_db(args.db) as db:
        doc_ids = db.ids(where=where)
        with open(args.jsonl, "w", encoding="utf-8") as fh:
            for doc_id in doc_ids:
                doc = db.get(doc_id)
                if doc is not None:
                    fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    count += 1
    print(json.dumps({"exported": count, "output": args.jsonl}, ensure_ascii=False))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    where = json.loads(args.where) if args.where else None
    vec = json.loads(args.vector) if args.vector else None
    with open_db(args.db) as db:
        hits = db.search(
            query=args.query,
            vector=vec,
            where=where,
            mode=args.mode,
            alpha=args.alpha,
            half_life_days=args.half_life,
            top_k=args.top_k,
        )
        if args.json:
            payload = [
                {
                    "id": h.id,
                    "text": h.text,
                    "score": h.score,
                    "bm25_score": h.bm25_score,
                    "vector_score": h.vector_score,
                    "timestamp": h.timestamp,
                    "meta": h.meta,
                }
                for h in hits
            ]
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            if not hits:
                print("No matching documents found.")
            for idx, h in enumerate(hits, start=1):
                print(
                    f"{idx}. [{h.id}] score={h.score:.4f} "
                    f"(bm25={h.bm25_score:.2f}, vec={h.vector_score:.2f}) | {h.text}"
                )
                if h.meta:
                    print(f"   meta={json.dumps(h.meta, ensure_ascii=False)}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with open_db(args.db) as db:
        print(json.dumps(db.stats(), ensure_ascii=False, indent=2))
    return 0


def _cmd_compact(args: argparse.Namespace) -> int:
    with open_db(args.db) as db:
        before = db.stats()["file_size_bytes"]
        db.compact()
        after = db.stats()["file_size_bytes"]
        print(
            json.dumps(
                {"status": "compacted", "before_bytes": before, "after_bytes": after},
                ensure_ascii=False,
            )
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    run_mcp_server(args.db, dim=args.dim, quantize=args.quantize)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrilite",
        description="HybriLite — Zero-dependency C99 single-file hybrid search & AI Agent Memory CLI.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"hybrilite {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Create or inspect a .hdb database file.")
    p_init.add_argument("db", help="Path to .hdb database file.")
    p_init.add_argument("--dim", type=int, default=0, help="Vector dimension (default: 0).")
    p_init.add_argument("--quantize", choices=["f32", "int8"], default="int8")
    p_init.set_defaults(func=_cmd_init)

    p_up = sub.add_parser("upsert", help="Insert or update a single document.")
    p_up.add_argument("db", help="Path to .hdb database file.")
    p_up.add_argument("--id", required=True, help="Document ID.")
    p_up.add_argument("--text", default="", help="Document UTF-8 text.")
    p_up.add_argument("--vector", default=None, help="JSON float array.")
    p_up.add_argument("--meta", default=None, help="JSON object of metadata.")
    p_up.add_argument("--timestamp", type=float, default=0.0, help="Unix timestamp (0=now).")
    p_up.add_argument("--dim", type=int, default=0)
    p_up.add_argument("--quantize", choices=["f32", "int8"], default="int8")
    p_up.set_defaults(func=_cmd_upsert)

    p_ing = sub.add_parser("ingest", help="Bulk ingest documents from a JSONL file.")
    p_ing.add_argument("db", help="Path to .hdb database file.")
    p_ing.add_argument("jsonl", help="Path to input .jsonl file.")
    p_ing.add_argument("--dim", type=int, default=0)
    p_ing.add_argument("--quantize", choices=["f32", "int8"], default="int8")
    p_ing.set_defaults(func=_cmd_ingest)

    p_del = sub.add_parser("delete", help="Delete a document by ID.")
    p_del.add_argument("db", help="Path to .hdb database file.")
    p_del.add_argument("--id", required=True, help="Document ID to delete.")
    p_del.set_defaults(func=_cmd_delete)

    p_exp = sub.add_parser("export", help="Export matching documents to a JSONL file.")
    p_exp.add_argument("db", help="Path to .hdb database file.")
    p_exp.add_argument("jsonl", help="Path to output .jsonl file.")
    p_exp.add_argument("--where", default=None, help="Optional JSON filter object.")
    p_exp.set_defaults(func=_cmd_export)

    p_s = sub.add_parser("search", help="Run keyword, vector, or hybrid search.")
    p_s.add_argument("db", help="Path to .hdb database file.")
    p_s.add_argument("query", nargs="?", default=None, help="Optional text query.")
    p_s.add_argument("--vector", default=None, help="Optional JSON float array.")
    p_s.add_argument("--where", default=None, help="Optional JSON filter object.")
    p_s.add_argument("--mode", choices=["rrf", "weighted"], default="rrf")
    p_s.add_argument("--alpha", type=float, default=0.5)
    p_s.add_argument("--half-life", type=float, default=0.0, dest="half_life")
    p_s.add_argument("--top-k", type=int, default=5, dest="top_k")
    p_s.add_argument("--json", action="store_true", help="Output JSON.")
    p_s.set_defaults(func=_cmd_search)

    p_st = sub.add_parser("stats", help="Show database statistics.")
    p_st.add_argument("db", help="Path to .hdb database file.")
    p_st.set_defaults(func=_cmd_stats)

    p_cp = sub.add_parser("compact", help="Compact WAL and reclaim deleted slots.")
    p_cp.add_argument("db", help="Path to .hdb database file.")
    p_cp.set_defaults(func=_cmd_compact)

    for cmd_name in ("serve", "mcp"):
        p_sv = sub.add_parser(cmd_name, help="Start zero-dependency MCP stdio server for AI agents.")
        p_sv.add_argument("db", help="Path to .hdb database file.")
        p_sv.add_argument("--dim", type=int, default=0)
        p_sv.add_argument("--quantize", choices=["f32", "int8"], default="int8")
        p_sv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
