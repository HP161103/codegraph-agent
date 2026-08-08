"""MCP server exposing the code graph tools over stdio.

Why MCP rather than five bespoke integrations: once more than one client needs
the same tools — an IDE, a chat surface, a CI bot — you are either writing an
adapter per client or you are speaking one protocol. The registry in
`agent.py` is already shaped as JSON Schema, so this module is a transport,
not a translation layer.

Implements the subset of the protocol that matters here: initialize,
tools/list, tools/call. Framed as newline-delimited JSON-RPC 2.0 on stdio.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from .graph import CodeGraph
from .retrieval import HybridRetriever
from .agent import build_registry

PROTOCOL_VERSION = "2024-11-05"


class MCPServer:
    def __init__(self, registry, name: str = "codegraph", version: str = "0.1.0"):
        self.registry = registry
        self.name = name
        self.version = version

    def handle(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method, rid = req.get("method"), req.get("id")
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.name, "version": self.version},
                }
            elif method == "notifications/initialized":
                return None
            elif method == "tools/list":
                result = {
                    "tools": [
                        {"name": s["name"], "description": s["description"],
                         "inputSchema": s["input_schema"]}
                        for s in self.registry.specs()
                    ]
                }
            elif method == "tools/call":
                params = req.get("params", {})
                tool = self.registry.get(params.get("name", ""))
                if tool is None:
                    return _err(rid, -32602, f"unknown tool {params.get('name')!r}")
                payload = tool.fn(**params.get("arguments", {}))
                result = {
                    "content": [
                        {"type": "text",
                         "text": json.dumps(payload, indent=2, default=str)}
                    ],
                    "isError": False,
                }
            else:
                return _err(rid, -32601, f"method not found: {method}")
        except Exception as exc:
            return _err(rid, -32603, str(exc))
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def serve(self, stdin=sys.stdin, stdout=sys.stdout) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle(req)
            if resp is not None:
                stdout.write(json.dumps(resp) + "\n")
                stdout.flush()


def _err(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def build_server(root: str, db: str = ":memory:") -> MCPServer:
    graph = CodeGraph(db)
    graph.build(root)
    return MCPServer(build_registry(graph, HybridRetriever(graph)))


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    build_server(root).serve()
