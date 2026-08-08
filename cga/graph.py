"""Code graph construction and querying.

Builds a symbol/call/import graph from Python source using the stdlib `ast`
module, and stores it in SQLite. No external dependencies.

The design point this module exists to demonstrate: structural questions about
a codebase ("what calls X", "what does this module depend on") have enumerable
answers. They should be answered by traversal, not by asking a language model
to infer them from similar-looking text.
"""

from __future__ import annotations

import ast
import hashlib
import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path        TEXT PRIMARY KEY,
    engagement  TEXT NOT NULL DEFAULT 'internal',
    sha256      TEXT NOT NULL,
    loc         INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS symbols (
    id          INTEGER PRIMARY KEY,
    fqn         TEXT NOT NULL,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    path        TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    start_line  INTEGER NOT NULL,
    end_line    INTEGER NOT NULL,
    docstring   TEXT,
    source      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_fqn  ON symbols(fqn);
CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(path);

CREATE TABLE IF NOT EXISTS calls (
    caller_id   INTEGER NOT NULL REFERENCES symbols(id) ON DELETE CASCADE,
    callee_name TEXT NOT NULL,
    line        INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_calls_callee ON calls(callee_name);
CREATE INDEX IF NOT EXISTS idx_calls_caller ON calls(caller_id);

CREATE TABLE IF NOT EXISTS imports (
    path        TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    module      TEXT NOT NULL,
    is_internal INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_imports_module ON imports(module);
CREATE INDEX IF NOT EXISTS idx_imports_path   ON imports(path);
"""


@dataclass
class Symbol:
    fqn: str
    name: str
    kind: str
    path: str
    start_line: int
    end_line: int
    docstring: str | None
    source: str
    calls: list[tuple[str, int]] = field(default_factory=list)


class _Walker(ast.NodeVisitor):
    """Collects symbols and their outgoing call edges from one module."""

    def __init__(self, path: str, module: str, src_lines: list[str]) -> None:
        self.path = path
        self.module = module
        self.src_lines = src_lines
        self.symbols: list[Symbol] = []
        self.imports: list[str] = []
        self._scope: list[str] = []

    # -- imports ---------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            self.imports.append(node.module)
        self.generic_visit(node)

    # -- definitions -----------------------------------------------------
    def _record(self, node, kind: str) -> None:
        self._scope.append(node.name)
        fqn = ".".join([self.module, *self._scope])
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        source = "\n".join(self.src_lines[node.lineno - 1 : end])
        sym = Symbol(
            fqn=fqn,
            name=node.name,
            kind=kind,
            path=self.path,
            start_line=node.lineno,
            end_line=end,
            docstring=ast.get_docstring(node),
            source=source,
            calls=_collect_calls(node),
        )
        self.symbols.append(sym)
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node, "method" if len(self._scope) else "function")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record(node, "method" if len(self._scope) else "function")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record(node, "class")


def _collect_calls(node: ast.AST) -> list[tuple[str, int]]:
    """Direct call edges inside a definition, excluding nested definitions."""
    out: list[tuple[str, int]] = []
    for child in ast.walk(node):
        if child is not node and isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if isinstance(child, ast.Call):
            name = _call_name(child.func)
            if name:
                out.append((name, getattr(child, "lineno", 0)))
    return out


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class CodeGraph:
    """SQLite-backed code graph. Open, build, then query."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    # -- construction ----------------------------------------------------
    def build(
        self,
        root: str | Path,
        engagement_map: dict[str, str] | None = None,
        exclude: Iterable[str] = (".git", "__pycache__", ".venv", "node_modules"),
    ) -> dict[str, int]:
        """Index every .py file under `root`.

        `engagement_map` maps a path prefix to an engagement id. This is what
        makes permission filtering possible later: every row carries the
        engagement it belongs to, so the filter can be pushed into the query
        rather than applied after retrieval.
        """
        root = Path(root).resolve()
        engagement_map = engagement_map or {}
        excl = set(exclude)
        stats = {"files": 0, "symbols": 0, "calls": 0, "imports": 0, "errors": 0}

        for path in sorted(root.rglob("*.py")):
            if any(part in excl for part in path.parts):
                continue
            rel = str(path.relative_to(root))
            try:
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text)
            except (SyntaxError, UnicodeDecodeError):
                stats["errors"] += 1
                continue

            lines = text.splitlines()
            module = rel[:-3].replace(os.sep, ".")
            engagement = _match_engagement(rel, engagement_map)

            self.conn.execute(
                "INSERT OR REPLACE INTO files VALUES (?,?,?,?)",
                (rel, engagement, hashlib.sha256(text.encode()).hexdigest(), len(lines)),
            )

            walker = _Walker(rel, module, lines)
            walker.visit(tree)

            for sym in walker.symbols:
                cur = self.conn.execute(
                    "INSERT INTO symbols (fqn,name,kind,path,start_line,end_line,"
                    "docstring,source) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        sym.fqn, sym.name, sym.kind, sym.path,
                        sym.start_line, sym.end_line, sym.docstring, sym.source,
                    ),
                )
                sid = cur.lastrowid
                stats["symbols"] += 1
                for callee, line in sym.calls:
                    self.conn.execute(
                        "INSERT INTO calls VALUES (?,?,?)", (sid, callee, line)
                    )
                    stats["calls"] += 1

            local_prefixes = {module.split(".")[0]}
            for mod in walker.imports:
                internal = int(mod.split(".")[0] in local_prefixes or mod.startswith("."))
                self.conn.execute(
                    "INSERT INTO imports VALUES (?,?,?)", (rel, mod, internal)
                )
                stats["imports"] += 1

            stats["files"] += 1

        self.conn.commit()
        return stats

    # -- structural queries ----------------------------------------------
    def find_symbol(self, name: str, scope: list[str] | None = None) -> list[sqlite3.Row]:
        sql = (
            "SELECT s.*, f.engagement FROM symbols s JOIN files f ON f.path = s.path "
            "WHERE (s.name = ? OR s.fqn LIKE ?)"
        )
        params: list = [name, f"%.{name}"]
        sql, params = _scope_filter(sql, params, scope)
        return list(self.conn.execute(sql + " LIMIT 50", params))

    def callers_of(self, name: str, scope: list[str] | None = None) -> list[sqlite3.Row]:
        """Who calls this symbol. Deterministic — this is the whole point."""
        sql = (
            "SELECT DISTINCT s.fqn, s.path, s.start_line, s.kind, c.line AS call_line, "
            "f.engagement FROM calls c JOIN symbols s ON s.id = c.caller_id "
            "JOIN files f ON f.path = s.path WHERE c.callee_name = ?"
        )
        params: list = [name]
        sql, params = _scope_filter(sql, params, scope)
        return list(self.conn.execute(sql + " ORDER BY s.fqn LIMIT 100", params))

    def callees_of(self, fqn: str, scope: list[str] | None = None) -> list[sqlite3.Row]:
        sql = (
            "SELECT DISTINCT c.callee_name, c.line FROM calls c "
            "JOIN symbols s ON s.id = c.caller_id JOIN files f ON f.path = s.path "
            "WHERE s.fqn = ?"
        )
        params: list = [fqn]
        sql, params = _scope_filter(sql, params, scope)
        return list(self.conn.execute(sql + " ORDER BY c.line LIMIT 100", params))

    def dependencies_of(self, path: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT DISTINCT module, is_internal FROM imports WHERE path = ? "
                "ORDER BY is_internal DESC, module",
                (path,),
            )
        )

    def dependents_of(self, module: str) -> list[sqlite3.Row]:
        return list(
            self.conn.execute(
                "SELECT DISTINCT path FROM imports WHERE module = ? OR module LIKE ? "
                "ORDER BY path LIMIT 100",
                (module, f"{module}.%"),
            )
        )

    def neighbourhood(self, fqn: str, hops: int = 1) -> dict[str, list]:
        """Expand a seed symbol into its callers and callees.

        Retrieval finds the function. The graph supplies the context that makes
        the function comprehensible. Skipping this step is the most common way
        a code assistant produces an answer that is locally correct and
        globally wrong.
        """
        row = self.conn.execute(
            "SELECT name FROM symbols WHERE fqn = ?", (fqn,)
        ).fetchone()
        if not row:
            return {"callers": [], "callees": []}
        callers = self.callers_of(row["name"])
        callees = self.callees_of(fqn)
        if hops > 1:
            for c in list(callers):
                callers.extend(self.callers_of(c["fqn"].split(".")[-1]))
        return {"callers": callers[:20], "callees": callees[:20]}

    def all_symbols(self, scope: list[str] | None = None) -> list[sqlite3.Row]:
        sql = (
            "SELECT s.*, f.engagement FROM symbols s JOIN files f ON f.path = s.path "
            "WHERE 1=1"
        )
        params: list = []
        sql, params = _scope_filter(sql, params, scope)
        return list(self.conn.execute(sql, params))

    def stats(self) -> dict[str, int]:
        q = lambda t: self.conn.execute(f"SELECT COUNT(*) c FROM {t}").fetchone()["c"]
        return {t: q(t) for t in ("files", "symbols", "calls", "imports")}

    def close(self) -> None:
        self.conn.close()


def _scope_filter(sql: str, params: list, scope: list[str] | None) -> tuple[str, list]:
    """Push the permission filter into the query.

    Post-filtering leaks two ways: result counts reveal existence, and you burn
    context budget on rows you are about to discard.
    """
    if scope is None:
        return sql, params
    if not scope:
        return sql + " AND 0=1", params
    placeholders = ",".join("?" * len(scope))
    return sql + f" AND f.engagement IN ({placeholders})", params + list(scope)


def _match_engagement(rel_path: str, mapping: dict[str, str]) -> str:
    for prefix, eng in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        if rel_path.startswith(prefix):
            return eng
    return "internal"
