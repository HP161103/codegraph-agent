"""Evaluation harness.

Two claims this module exists to make checkable:

1. Retrieval quality and generation quality are different numbers. Reporting
   one blended score means a retrieval regression looks like a prompt problem,
   and you spend a week tuning the wrong thing.

2. Agents must be scored on the path, not only the destination. An agent that
   reaches the right answer by calling six tools at random is not correct, it
   is lucky, and it will break the moment the codebase moves.

Most public agent projects ship neither. That is the gap this fills.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


# --------------------------------------------------------------------------
# Golden set
# --------------------------------------------------------------------------

@dataclass
class GoldenItem:
    id: str
    query: str
    intent: str                       # expected route
    relevant: list[str]               # file paths or path:line that should surface
    expected_tools: list[str] = field(default_factory=list)
    must_be_deterministic: bool = False
    notes: str = ""

    @staticmethod
    def load(path: str | Path) -> list["GoldenItem"]:
        items: list[GoldenItem] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            items.append(GoldenItem(**json.loads(line)))
        return items


def _matches(candidate: str, relevant: Iterable[str]) -> bool:
    """A hit counts if it names the right file. Line ranges are advisory —
    requiring exact line matches makes the metric brittle against any edit."""
    cand_file = candidate.split(":")[0]
    return any(cand_file == r.split(":")[0] for r in relevant)


# --------------------------------------------------------------------------
# Retrieval metrics
# --------------------------------------------------------------------------

def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return 1.0
    top = retrieved[:k]
    found = {r for r in relevant if any(_matches(c, [r]) for c in top)}
    return len(found) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for i, c in enumerate(retrieved, 1):
        if _matches(c, relevant):
            return 1.0 / i
    return 0.0


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(_matches(c, relevant) for c in top) / len(top)


# --------------------------------------------------------------------------
# Trajectory metrics
# --------------------------------------------------------------------------

def tool_precision(used: list[str], expected: list[str]) -> float:
    """Share of calls that were on the expected path. Penalises thrashing."""
    if not used:
        return 0.0
    if not expected:
        return 1.0
    return sum(t in expected for t in used) / len(used)


def tool_recall(used: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    return sum(e in used for e in expected) / len(expected)


def step_efficiency(steps: int, expected: list[str]) -> float:
    """1.0 when the agent used exactly the necessary calls; decays after."""
    floor = max(1, len(expected))
    return min(1.0, floor / max(1, steps))


def groundedness(citations: list[str], retrieved: list[str]) -> float:
    """Share of cited locations that actually appeared in retrieved context.

    Cheap, deterministic, and the single highest-leverage check in the whole
    harness: it converts the failure mode from confidently wrong to visibly
    uncertain.
    """
    if not citations:
        return 1.0
    return sum(_matches(c, retrieved) for c in citations) / len(citations)


# --------------------------------------------------------------------------
# Runners
# --------------------------------------------------------------------------

@dataclass
class ItemResult:
    id: str
    query: str
    mode: str
    route_correct: bool
    recall_at_5: float
    recall_at_10: float
    mrr: float
    precision_at_5: float
    deterministic: bool = False
    tools_used: list[str] = field(default_factory=list)
    tool_precision: float = 1.0
    tool_recall: float = 1.0
    step_efficiency: float = 1.0
    redundant_calls: int = 0
    groundedness: float = 1.0
    usd: float = 0.0
    ms: float = 0.0
    injection_flags: int = 0


def evaluate_pipeline(retriever, golden: list[GoldenItem]) -> list[ItemResult]:
    out: list[ItemResult] = []
    for item in golden:
        import time
        t0 = time.time()
        res = retriever.retrieve(item.query, k=10)
        ms = (time.time() - t0) * 1000
        cites = [h.cite() for h in res.hits]
        out.append(ItemResult(
            id=item.id, query=item.query, mode="pipeline",
            route_correct=(res.intent == item.intent),
            recall_at_5=recall_at_k(cites, item.relevant, 5),
            recall_at_10=recall_at_k(cites, item.relevant, 10),
            mrr=reciprocal_rank(cites, item.relevant),
            precision_at_5=precision_at_k(cites, item.relevant, 5),
            deterministic=res.deterministic,
            ms=ms,
        ))
    return out


def evaluate_agent(
    agent_factory: Callable[[], Any], golden: list[GoldenItem]
) -> list[ItemResult]:
    out: list[ItemResult] = []
    for item in golden:
        agent = agent_factory()
        traj = agent.run(item.query)
        retrieved = _cites_from_trajectory(traj)
        out.append(ItemResult(
            id=item.id, query=item.query, mode="agent",
            route_correct=True,
            recall_at_5=recall_at_k(retrieved, item.relevant, 5),
            recall_at_10=recall_at_k(retrieved, item.relevant, 10),
            mrr=reciprocal_rank(retrieved, item.relevant),
            precision_at_5=precision_at_k(retrieved, item.relevant, 5),
            tools_used=traj.tools_used,
            tool_precision=tool_precision(traj.tools_used, item.expected_tools),
            tool_recall=tool_recall(traj.tools_used, item.expected_tools),
            step_efficiency=step_efficiency(len(traj.steps), item.expected_tools),
            redundant_calls=traj.redundant_calls,
            groundedness=groundedness(traj.citations, retrieved),
            usd=traj.usd,
            ms=traj.wall_ms,
            injection_flags=sum(len(s.injection_flags) for s in traj.steps),
        ))
    return out


def _cites_from_trajectory(traj) -> list[str]:
    out: list[str] = []
    for step in traj.steps:
        payload = getattr(step, "_payload", None)
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, dict) and "cite" in item:
                    out.append(item["cite"])
        elif isinstance(payload, dict) and "cite" in payload:
            out.append(payload["cite"])
    return list(dict.fromkeys(out))


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def aggregate(results: list[ItemResult]) -> dict[str, Any]:
    if not results:
        return {}
    mean = lambda f: round(statistics.fmean(f(r) for r in results), 3)
    agg = {
        "n": len(results),
        "mode": results[0].mode,
        "route_accuracy": mean(lambda r: float(r.route_correct)),
        "recall@5": mean(lambda r: r.recall_at_5),
        "recall@10": mean(lambda r: r.recall_at_10),
        "mrr": mean(lambda r: r.mrr),
        "precision@5": mean(lambda r: r.precision_at_5),
        "median_ms": round(statistics.median(r.ms for r in results), 1),
        "total_usd": round(sum(r.usd for r in results), 4),
    }
    if results[0].mode == "agent":
        agg |= {
            "tool_precision": mean(lambda r: r.tool_precision),
            "tool_recall": mean(lambda r: r.tool_recall),
            "step_efficiency": mean(lambda r: r.step_efficiency),
            "groundedness": mean(lambda r: r.groundedness),
            "redundant_calls": sum(r.redundant_calls for r in results),
            "injection_flags": sum(r.injection_flags for r in results),
        }
    else:
        agg["deterministic_share"] = mean(lambda r: float(r.deterministic))
    return agg


def compare(pipeline: list[ItemResult], agent: list[ItemResult]) -> dict[str, Any]:
    """Head-to-head on the same golden set.

    Expect the agent to lose on bounded structural questions: it costs more,
    takes longer, and a deterministic traversal is already exhaustive. The
    useful output is not a winner. It is the boundary — which question shapes
    justify the loop.
    """
    by_id = {r.id: r for r in pipeline}
    wins = {"agent": [], "pipeline": [], "tie": []}
    for a in agent:
        p = by_id.get(a.id)
        if not p:
            continue
        if a.recall_at_10 > p.recall_at_10 + 1e-9:
            wins["agent"].append(a.id)
        elif p.recall_at_10 > a.recall_at_10 + 1e-9:
            wins["pipeline"].append(a.id)
        else:
            wins["tie"].append(a.id)
    p_agg, a_agg = aggregate(pipeline), aggregate(agent)
    p_usd, a_usd = p_agg.get("total_usd", 0.0), a_agg.get("total_usd", 0.0)
    # The pipeline makes no model calls at all, so a ratio is meaningless.
    # Report the absolute delta instead of a number with no denominator.
    cost = (f"{a_usd / p_usd:.1f}x" if p_usd > 0
            else f"${a_usd:.4f} vs $0.00 (pipeline calls no model)")
    return {
        "pipeline": p_agg,
        "agent": a_agg,
        "wins": {k: len(v) for k, v in wins.items()},
        "win_ids": wins,
        "cost": cost,
        "latency_ratio": round(a_agg["median_ms"] / max(p_agg["median_ms"], 1e-9), 1),
    }


def render(report: dict[str, Any]) -> str:
    lines = ["", "=" * 62, "  EVALUATION REPORT", "=" * 62]
    for mode in ("pipeline", "agent"):
        agg = report.get(mode)
        if not agg:
            continue
        lines.append(f"\n{mode.upper()}  (n={agg['n']})")
        for k, v in agg.items():
            if k in ("n", "mode"):
                continue
            lines.append(f"  {k:<20} {v}")
    if "wins" in report:
        lines += [
            "\nHEAD TO HEAD  (recall@10)",
            f"  agent better         {report['wins']['agent']}",
            f"  pipeline better      {report['wins']['pipeline']}",
            f"  tie                  {report['wins']['tie']}",
            f"  agent cost          {report['cost']}",
            f"  agent latency mult.  {report['latency_ratio']}x",
        ]
    lines.append("=" * 62)
    return "\n".join(lines)
