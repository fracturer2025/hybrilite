"""Zero-dependency Model Context Protocol (MCP) stdio server for HybriLite.

Exposes a local single-file `.hdb` database as persistent hybrid AI Agent Memory
for Claude Desktop, Claude Code, Cursor, Windsurf, and Antigravity.

Usage:
    hybrilite serve agent_memory.hdb
    # or:
    python -m hybrilite serve agent_memory.hdb --dim 384 --quantize int8
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, IO, List, Optional

from . import HybridDB, __version__, open as open_db

PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "memory_upsert",
        "description": (
            "Store or update a persistent memory entry in the local HybriLite database. "
            "Supports UTF-8 text (English, code identifiers, and CJK), optional embedding vector, "
            "typed metadata, and automatic Unix timestamping."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Unique memory identifier."},
                "text": {"type": "string", "description": "Memory text content."},
                "vector": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional float embedding matching database dim.",
                },
                "meta": {
                    "type": "object",
                    "description": "Optional flat key-value metadata (str, int, float, bool).",
                },
                "timestamp": {
                    "type": "number",
                    "description": "Optional Unix timestamp (0 uses current wall time).",
                },
            },
            "required": ["id", "text"],
        },
    },
    {
        "name": "memory_search",
        "description": (
            "Search agent memories using BM25 keyword matching (English + code + CJK), "
            "optional SIMD/IVF vector similarity, metadata pre-filtering, RRF fusion, "
            "and optional exponential recency decay."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text search query."},
                "vector": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional query embedding vector.",
                },
                "where": {
                    "type": "object",
                    "description": "Optional metadata pre-filter (supports exact match, $eq, $ne, $gt, $gte, $lt, $lte, $in, $prefix, $contains, $exists).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["rrf", "weighted"],
                    "default": "rrf",
                },
                "alpha": {
                    "type": "number",
                    "description": "Vector weight in [0.0, 1.0] (default 0.5).",
                    "default": 0.5,
                },
                "half_life_days": {
                    "type": "number",
                    "description": "Recency decay half-life in days (0 disables decay).",
                    "default": 0.0,
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum results to return (default 5).",
                    "default": 5,
                },
            },
        },
    },
    {
        "name": "memory_get",
        "description": "Retrieve a stored memory entry by its exact ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Memory ID to retrieve."},
            },
            "required": ["id"],
        },
    },
    {
        "name": "memory_delete",
        "description": "Delete a memory entry by its exact ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Memory ID to delete."},
            },
            "required": ["id"],
        },
    },
    {
        "name": "memory_list",
        "description": "List stored memory IDs with optional metadata pre-filtering and pagination.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "where": {"type": "object", "description": "Optional metadata pre-filter."},
                "offset": {"type": "integer", "default": 0},
                "limit": {"type": "integer", "default": 50},
            },
        },
    },
    {
        "name": "memory_compact",
        "description": "Compact the .hdb file and reclaim deleted/overwritten storage space.",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "memory_stats",
        "description": "Inspect HybriLite database statistics (doc count, file size, quantization, IVF status).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


class HybriLiteMCPServer:
    """Stateless JSON-RPC 2.0 MCP request dispatcher backed by a HybridDB."""

    def __init__(self, db: HybridDB) -> None:
        self.db = db

    def _ok(self, req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(self, req_id: Any, code: int, message: str) -> Dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def _tool_result(self, payload: Any, is_error: bool = False) -> Dict[str, Any]:
        text = json.dumps(payload, ensure_ascii=False)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }

    def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if name == "memory_upsert":
                self.db.upsert(
                    id=str(args["id"]),
                    text=str(args.get("text", "")),
                    vector=args.get("vector"),
                    meta=args.get("meta"),
                    timestamp=float(args.get("timestamp", 0.0)),
                )
                return self._tool_result({"status": "ok", "id": str(args["id"]), "doc_count": len(self.db)})

            if name == "memory_search":
                hits = self.db.search(
                    query=args.get("query"),
                    vector=args.get("vector"),
                    where=args.get("where"),
                    mode=args.get("mode", "rrf"),
                    alpha=float(args.get("alpha", 0.5)),
                    half_life_days=float(args.get("half_life_days", 0.0)),
                    top_k=int(args.get("top_k", 5)),
                )
                return self._tool_result(
                    {
                        "count": len(hits),
                        "hits": [
                            {
                                "id": h.id,
                                "text": h.text,
                                "score": round(h.score, 6),
                                "bm25_score": round(h.bm25_score, 6),
                                "vector_score": round(h.vector_score, 6),
                                "timestamp": h.timestamp,
                                "meta": h.meta,
                            }
                            for h in hits
                        ],
                    }
                )

            if name == "memory_get":
                doc = self.db.get(str(args["id"]))
                if doc is None:
                    return self._tool_result({"found": False, "id": str(args["id"])})
                return self._tool_result({"found": True, "document": doc})

            if name == "memory_delete":
                deleted = self.db.delete(str(args["id"]))
                return self._tool_result({"deleted": deleted, "id": str(args["id"]), "doc_count": len(self.db)})

            if name == "memory_list":
                ids = self.db.ids(
                    where=args.get("where"),
                    offset=int(args.get("offset", 0)),
                    limit=int(args.get("limit", 50)),
                )
                return self._tool_result({"count": len(ids), "ids": ids})

            if name == "memory_compact":
                before = self.db.stats()["file_size_bytes"]
                self.db.compact()
                after = self.db.stats()["file_size_bytes"]
                return self._tool_result({"status": "compacted", "before_bytes": before, "after_bytes": after})

            if name == "memory_stats":
                return self._tool_result(self.db.stats())

            return self._tool_result({"error": f"Unknown tool: {name}"}, is_error=True)
        except Exception as exc:  # noqa: BLE001
            return self._tool_result({"error": str(exc)}, is_error=True)

    def handle_message(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 message. Returns None for notifications."""
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no 'id'
        if req_id is None:
            return None

        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hybrilite", "version": __version__},
                },
            )

        if method == "ping":
            return self._ok(req_id, {})

        if method == "tools/list":
            return self._ok(req_id, {"tools": TOOLS_SPEC})

        if method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            return self._ok(req_id, self._dispatch_tool(tool_name, tool_args))

        return self._err(req_id, -32601, f"Method not found: {method}")

    def serve_stdio(
        self,
        stdin: Optional[IO[str]] = None,
        stdout: Optional[IO[str]] = None,
    ) -> None:
        """Run the blocking newline-delimited JSON-RPC 2.0 stdio loop."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = self._err(None, -32700, f"Parse error: {exc}")
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()


def run_mcp_server(path: str, dim: int = 0, quantize: str = "int8") -> None:
    """Open a HybriLite database and serve it over MCP stdio."""
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with open_db(path, dim=dim, quantize=quantize) as db:  # type: ignore[arg-type]
        server = HybriLiteMCPServer(db)
        server.serve_stdio()
