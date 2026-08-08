"""Hybrid retrieval over the code graph.

The router is the architecturally interesting part. Not every question is a
similarity problem:

  "what calls charge_card"       -> enumerable. Traverse. Do not embed.
  "where is the rate limiter"    -> lexical. Exact symbols beat semantics.
  "how does auth work here"      -> conceptual. Fuse everything, expand graph.

An 80%-correct answer to the first kind is worse than useless, because the
reader cannot tell which 20% to distrust. Routing structural questions away
from the model is both the cheapest and the most accurate path through the
system.

BM25 is implemented here rather than imported so the whole retrieval layer
runs with no installs. Swap in a real vector index when you outgrow it; the
fusion and routing logic is unchanged.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal

from .graph import CodeGraph

Intent = Literal["structural", "locational", "conceptual"]

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def tokenize(text: str) -> list[str]:
    """Split identifiers as well as words: camelCase and snake_case both."""
    out: list[str] = []
    for tok in _WORD.findall(text):
        out.append(tok.lower())
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").split()
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
    return out


# --------------------------------------------------------------------------
# Lexical
# --------------------------------------------------------------------------

class BM25:
    """Okapi BM25. ~40 lines, no dependencies, good enough to beat a bad
    embedding pipeline on identifier-heavy text."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs: list[dict[str, Any]] = []
        self.tf: list[Counter] = []
        self.df: Counter = Counter()
        self.lengths: list[int] = []
        self.avg_len = 0.0

    def add(self, doc_id: Any, text: str, meta: dict[str, Any]) -> None:
        toks = tokenize(text)
        tf = Counter(toks)
        self.docs.append({"id": doc_id, **meta})
        self.tf.append(tf)
        self.lengths.append(len(toks))
        for term in tf:
            self.df[term] += 1

    def finalize(self) -> None:
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        if not self.docs:
            return []
        q = tokenize(query)
        n = len(self.docs)
        scores: list[float] = [0.0] * n
        for term in q:
            df = self.df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (
                    1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1)
                )
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        ranked = sorted(range(n), key=lambda i: -scores[i])
        return [(i, scores[i]) for i in ranked[:k] if scores[i] > 0]


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------

def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """Combine rankings without needing comparable scores.

    RRF only reads position, which is why it survives mixing a BM25 score with
    a graph hop count with a cosine distance. Score normalisation across
    retrievers is a trap.
    """
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, key in enumerate(ranking):
            scores[key] += w / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------

_STRUCTURAL = re.compile(
    r"(?i)\b(what|who|which)\b.{0,24}\b(calls?|call|uses?|invokes?|depends?|"
    r"imports?|references?|callers?|callees?|dependenc\w+|dependents?)\b"
    r"|\bcall (graph|chain|tree)\b|\bwho calls\b|\bwhat (does|do) .* (call|import|use)\b"
)
_LOCATIONAL = re.compile(
    r"(?i)\b(where is|where are|find|locate|show me the|which file|defined)\b"
)


@dataclass
class RoutedQuery:
    intent: Intent
    query: str
    target: str | None = None
    reason: str = ""


def route(query: str) -> RoutedQuery:
    """Rule-based router. Cheap, deterministic, and auditable.

    A small tuned classifier does better on ambiguous phrasing. Start here:
    the rules give you a labelled dataset for free, and you can measure the
    upgrade instead of assuming it.
    """
    target = _extract_target(query)
    if _STRUCTURAL.search(query):
        return RoutedQuery("structural", query, target, "matched structural pattern")
    if _LOCATIONAL.search(query):
        return RoutedQuery("locational", query, target, "matched locational pattern")
    return RoutedQuery("conceptual", query, target, "default")


def _extract_target(query: str) -> str | None:
    """Prefer an explicitly quoted or code-styled identifier."""
    m = re.search(r"[`'\"]([A-Za-z_][A-Za-z0-9_.]*)[`'\"]", query)
    if m:
        return m.group(1).split(".")[-1]
    cands = [
        t for t in _WORD.findall(query)
        if ("_" in t and t.islower()) or re.search(r"[a-z][A-Z]", t)
    ]
    return cands[0] if cands else None


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

@dataclass
class Hit:
    key: str
    path: str
    start_line: int
    end_line: int
    kind: str
    source: str
    why: str
    engagement: str = "internal"

    def cite(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


@dataclass
class RetrievalResult:
    intent: Intent
    hits: list[Hit] = field(default_factory=list)
    deterministic: bool = False
    structural_answer: dict[str, Any] | None = None
    trace: list[str] = field(default_factory=list)


class HybridRetriever:
    def __init__(self, graph: CodeGraph) -> None:
        self.graph = graph
        self.bm25 = BM25()
        self._by_index: list[dict[str, Any]] = []
        self._build_lexical()

    def _build_lexical(self) -> None:
        for row in self.graph.all_symbols():
            text = " ".join(
                filter(None, [row["fqn"], row["name"], row["docstring"], row["source"]])
            )
            meta = {
                "fqn": row["fqn"], "path": row["path"], "kind": row["kind"],
                "start_line": row["start_line"], "end_line": row["end_line"],
                "source": row["source"], "engagement": row["engagement"],
            }
            self.bm25.add(row["fqn"], text, meta)
            self._by_index.append(meta)
        self.bm25.finalize()

    def retrieve(
        self, query: str, scope: list[str] | None = None, k: int = 8
    ) -> RetrievalResult:
        routed = route(query)
        res = RetrievalResult(intent=routed.intent)
        res.trace.append(f"route={routed.intent} target={routed.target} ({routed.reason})")

        if routed.intent == "structural" and routed.target:
            answer = self._structural(query, routed.target, scope)
            if answer["rows"]:
                res.deterministic = True
                res.structural_answer = answer
                res.hits = answer["hits"][:k]
                res.trace.append(
                    f"structural: {answer['relation']} -> {len(answer['rows'])} rows"
                )
                return res
            res.trace.append("structural: no rows, falling through to hybrid")

        lex = [self._by_index[i]["fqn"] for i, _ in self.bm25.search(query, k=k * 3)]
        res.trace.append(f"lexical: {len(lex)} candidates")

        struct: list[str] = []
        if routed.target:
            for row in self.graph.find_symbol(routed.target, scope=scope):
                struct.append(row["fqn"])
            res.trace.append(f"symbol lookup: {len(struct)} candidates")

        fused = reciprocal_rank_fusion([lex, struct], weights=[1.0, 1.4])
        res.trace.append(f"rrf: {len(fused)} fused")

        seeds = [key for key, _ in fused[:k]]
        expanded = self._expand(seeds, limit=k // 2)
        if expanded:
            res.trace.append(f"graph expansion: +{len(expanded)} neighbours")

        allowed = set(scope) if scope is not None else None
        seen: set[str] = set()
        for fqn, why in [(s, "retrieved") for s in seeds] + expanded:
            if fqn in seen:
                continue
            meta = self._meta(fqn)
            if not meta:
                continue
            if allowed is not None and meta["engagement"] not in allowed:
                continue
            seen.add(fqn)
            res.hits.append(Hit(key=fqn, why=why, **{
                "path": meta["path"], "start_line": meta["start_line"],
                "end_line": meta["end_line"], "kind": meta["kind"],
                "source": meta["source"], "engagement": meta["engagement"],
            }))
        res.hits = res.hits[:k]
        return res

    def _structural(
        self, query: str, target: str, scope: list[str] | None
    ) -> dict[str, Any]:
        ql = query.lower()
        if re.search(r"\b(callers?|who calls|what calls|used by|referenced)\b", ql):
            rows = self.graph.callers_of(target, scope=scope)
            relation = "callers_of"
        elif re.search(r"\b(depend|import)\w*\b", ql):
            rows = self.graph.dependents_of(target)
            relation = "dependents_of"
        else:
            rows = self.graph.callers_of(target, scope=scope)
            relation = "callers_of"

        hits: list[Hit] = []
        for r in rows:
            keys = r.keys()
            fqn = r["fqn"] if "fqn" in keys else r["path"]
            meta = self._meta(fqn) if "fqn" in keys else None
            hits.append(Hit(
                key=fqn,
                path=r["path"] if "path" in keys else fqn,
                start_line=r["start_line"] if "start_line" in keys else 1,
                end_line=(meta or {}).get("end_line", 1),
                kind=r["kind"] if "kind" in keys else "module",
                source=(meta or {}).get("source", ""),
                why=relation,
                engagement=r["engagement"] if "engagement" in keys else "internal",
            ))
        return {"relation": relation, "target": target,
                "rows": [dict(r) for r in rows], "hits": hits}

    def _expand(self, seeds: Iterable[str], limit: int = 4) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for fqn in list(seeds)[:3]:
            nb = self.graph.neighbourhood(fqn, hops=1)
            for c in nb["callers"][:limit]:
                out.append((c["fqn"], f"calls {fqn.split('.')[-1]}"))
        return out[:limit]

    def _meta(self, fqn: str) -> dict[str, Any] | None:
        for m in self._by_index:
            if m["fqn"] == fqn:
                return m
        return None
