"""Command line entry point.

    python -m cga.cli index   <path>
    python -m cga.cli ask     <path> "question"
    python -m cga.cli agent   <path> "question"
    python -m cga.cli eval    <path> [golden.jsonl]
    python -m cga.cli gateway-demo
    python -m cga.cli mcp     <path>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .graph import CodeGraph
from .retrieval import HybridRetriever
from .agent import CodeAgent, OfflineLLM, Budget, build_registry
from .gateway import Gateway, PolicyError, redact
from . import evaluate as ev


def _load(root: str) -> tuple[CodeGraph, HybridRetriever]:
    g = CodeGraph(":memory:")
    stats = g.build(root)
    print(f"indexed {stats['files']} files, {stats['symbols']} symbols, "
          f"{stats['calls']} call edges, {stats['imports']} imports "
          f"({stats['errors']} parse errors)", file=sys.stderr)
    return g, HybridRetriever(g)


def cmd_index(args):
    g, _ = _load(args.path)
    print(json.dumps(g.stats(), indent=2))


def cmd_ask(args):
    _, r = _load(args.path)
    res = r.retrieve(args.query, k=args.k)
    print(f"\nintent: {res.intent}   deterministic: {res.deterministic}")
    for t in res.trace:
        print(f"  · {t}")
    print()
    for h in res.hits:
        print(f"  {h.cite():<44} {h.kind:<9} {h.key}")
        print(f"    why: {h.why}")
    if not res.hits:
        print("  (no hits)")


def cmd_agent(args):
    g, r = _load(args.path)
    agent = CodeAgent(
        build_registry(g, r), OfflineLLM(),
        Budget(max_steps=args.max_steps, max_usd=args.max_usd),
        on_step=lambda s: print(
            f"  step {s.n}: {s.tool}({json.dumps(s.args)[:60]}) "
            f"-> {s.result_size}B {'FLAGGED' if s.injection_flags else ''}",
            file=sys.stderr),
    )
    traj = agent.run(args.query)
    print(f"\nstop: {traj.stop_reason}   steps: {len(traj.steps)}   "
          f"redundant: {traj.redundant_calls}   ${traj.usd:.4f}   "
          f"{traj.wall_ms:.0f}ms\n")
    print(traj.answer or "(no answer)")


def cmd_eval(args):
    g, r = _load(args.path)
    golden_path = args.golden or Path(__file__).parent.parent / "evals" / "golden.jsonl"
    golden = ev.GoldenItem.load(golden_path)
    print(f"golden set: {len(golden)} items\n", file=sys.stderr)

    pipe = ev.evaluate_pipeline(r, golden)
    registry = build_registry(g, r)
    agent_results = ev.evaluate_agent(
        lambda: CodeAgent(registry, OfflineLLM(), Budget(max_steps=6)), golden
    )
    report = ev.compare(pipe, agent_results)
    print(ev.render(report))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.json}")

    # Quality gate. The point of an eval harness is that it can fail a build.
    failures = []
    if args.min_recall is not None:
        got = report["pipeline"]["recall@10"]
        if got < args.min_recall:
            failures.append(f"pipeline recall@10 {got} < {args.min_recall}")
    if args.min_groundedness is not None:
        got = report["agent"].get("groundedness", 1.0)
        if got < args.min_groundedness:
            failures.append(f"agent groundedness {got} < {args.min_groundedness}")
    if failures:
        print("\nQUALITY GATE FAILED")
        for f in failures:
            print(f"  · {f}")
        sys.exit(1)
    if args.min_recall or args.min_groundedness:
        print("\nquality gate passed")


def cmd_gateway_demo(args):
    gw = Gateway()
    prompt = (
        "Review this config:\n"
        "  AWS_KEY = 'AKIAIOSFODNN7EXAMPLE'\n"
        "  api_key = 'sk-live-4a91f2c8e7b3d5601faa9928cc31'\n"
        "  contact = ops@example.com\n"
    )
    print("--- redaction ---")
    print(redact(prompt).text)

    invoke = lambda model, p: (f"[{model}] ok", len(p) // 4, 60)
    for eng, pref in [("internal", "frontier-large"),
                      ("globex", "frontier-large"),
                      ("acme-restricted", "frontier-large")]:
        try:
            text, rec = gw.call(
                prompt=prompt, user="dev@creart", team="platform",
                engagement=eng, capability="code-qa",
                invoke=invoke, preferred_model=pref,
            )
            print(f"{eng:<18} requested={pref:<16} routed={rec.model:<15} "
                  f"redactions={rec.redactions} ${rec.usd:.5f}")
        except PolicyError as exc:
            print(f"{eng:<18} BLOCKED: {exc}")
    print("\n--- audit summary ---")
    print(json.dumps(gw.summary(), indent=2))


def cmd_mcp(args):
    from .mcp_server import build_server
    build_server(args.path).serve()


def main(argv=None):
    p = argparse.ArgumentParser(prog="cga", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index"); s.add_argument("path"); s.set_defaults(fn=cmd_index)
    s = sub.add_parser("ask"); s.add_argument("path"); s.add_argument("query")
    s.add_argument("-k", type=int, default=8); s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("agent"); s.add_argument("path"); s.add_argument("query")
    s.add_argument("--max-steps", type=int, default=6)
    s.add_argument("--max-usd", type=float, default=0.25); s.set_defaults(fn=cmd_agent)
    s = sub.add_parser("eval"); s.add_argument("path")
    s.add_argument("golden", nargs="?"); s.add_argument("--json")
    s.add_argument("--min-recall", type=float,
                   help="fail if pipeline recall@10 falls below this")
    s.add_argument("--min-groundedness", type=float,
                   help="fail if agent groundedness falls below this")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("gateway-demo"); s.set_defaults(fn=cmd_gateway_demo)
    s = sub.add_parser("mcp"); s.add_argument("path"); s.set_defaults(fn=cmd_mcp)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
