# codegraph-agent

[![ci](https://github.com/HP161103/codegraph-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/HP161103/codegraph-agent/actions)

A small, complete code-intelligence system: a code graph, hybrid retrieval, a
governance gateway, an MCP server, a tool-calling agent, and an evaluation
harness that scores all of it.

Built to answer one question with numbers instead of opinion:

> **Does giving a language model tools and a goal beat a fixed retrieval
> pipeline for answering questions about a codebase?**

Short answer, on this benchmark: **no, not for bounded structural questions.**
The agent ties or loses on recall, costs real money where the pipeline costs
nothing, and runs slower. It earns its keep only where the question shape is
genuinely open. The interesting output is not a winner — it's the boundary.

The core runs on **the Python standard library alone**. No pip install, no API
key, no network. Clone it and the graph, retrieval, gateway, MCP server and
eval harness all work immediately.

---

## Quick start

```bash
git clone https://github.com/HP161103/codegraph-agent
cd codegraph-agent

# Index any Python codebase — including this one
python -m cga.cli index cga

# Structural question: answered by traversal, no model involved
python -m cga.cli ask cga "what calls \`shannon_entropy\`"

# Conceptual question: falls through to hybrid retrieval
python -m cga.cli ask cga "how does redaction work"

# The agent, with budgets and a recorded trajectory
python -m cga.cli agent cga "what calls \`redact\`"

# Contract-aware routing, redaction, cost attribution
python -m cga.cli gateway-demo

# The benchmark
python -m cga.cli eval cga

# Tests
python -m unittest discover -s tests

# The eval as a CI gate — exits non-zero on regression
python -m cga.cli eval cga --min-recall 0.90 --min-groundedness 0.95
```

CI runs the tests on Python 3.10–3.12 and gates every push on the evaluation
thresholds, so a retrieval regression fails the build the same way a broken
test does.

---

## The one design decision everything follows from

Most code assistants are built as retrieval-augmented generation: chunk the
repo, embed it, retrieve by similarity, generate. That produces a demo that
impresses in week three and loses trust by month two.

The reason is that the highest-value questions have **enumerable** answers.
"What calls `charge_card`" is not a similarity problem. It has a correct
answer, and an answer that is 80% right is worse than useless, because the
reader cannot tell which 20% to distrust.

So the router splits by problem shape:

| Question | Route | Answered by |
|---|---|---|
| "what calls X" | structural | graph traversal, deterministic |
| "where is the rate limiter" | locational | lexical + symbol lookup |
| "how does auth work here" | conceptual | fused retrieval + graph expansion |

Structural questions never reach a model. That path is both the cheapest and
the most accurate in the system.

Real output:

```
$ python -m cga.cli ask cga "what calls \`shannon_entropy\`"

intent: structural   deterministic: True
  · route=structural target=shannon_entropy (matched structural pattern)
  · structural: callers_of -> 2 rows

  gateway.py:127-151      function  gateway.redact
  gateway.py:139-148      method    gateway.redact._ent
```

---

## Architecture

```
cga/
├── graph.py        AST → symbols, call edges, imports → SQLite
├── retrieval.py    BM25 + traversal + RRF fusion + intent router
├── gateway.py      contract routing, redaction, audit, cost attribution
├── agent.py        tool loop, budgets, injection scan, trajectory
├── mcp_server.py   JSON-RPC 2.0 over stdio, tools/list + tools/call
├── evaluate.py     recall@k, MRR, groundedness, trajectory scoring
└── cli.py
```

### Code graph

Python `ast` walk producing files, symbols, call edges and imports into
SQLite. Every row carries an `engagement` label, which is what makes
permission filtering possible: the filter is pushed **into** the query rather
than applied to results afterwards.

Post-filtering leaks two ways — result counts reveal existence, and you burn
context budget on rows you are about to discard.

### Retrieval

BM25 implemented from scratch (~40 lines) so the layer runs with no installs.
Identifier-aware tokenisation splits `camelCase` and `snake_case`, which
matters more than it sounds: a question says "rate limiter" and the code says
`RateLimiterMiddleware`.

Rankings are combined with reciprocal rank fusion, which reads position only.
That's deliberate — RRF survives mixing a BM25 score with a graph hop count
with a cosine distance. Normalising scores across heterogeneous retrievers is
a trap.

Seeds are then expanded one hop through the graph to pull in callers. Semantic
search finds the function; the graph supplies the context that makes it
comprehensible.

### Gateway

One controlled path for every model call:

```
$ python -m cga.cli gateway-demo

internal          requested=frontier-large  routed=frontier-large  redactions=3
globex            requested=frontier-large  routed=frontier-small  redactions=3
acme-restricted   requested=frontier-large  routed=local-8b        redactions=3
```

Routing is a property of the **data's contract**, not the caller's preference.
`acme-restricted` forbids third-party processing, so it silently downgrades to
a self-hosted model rather than failing. Unknown engagements fail closed.

Redaction combines pattern matching with a Shannon-entropy scan over long
tokens, with an allowlist for obvious test fixtures. The entropy threshold is
a tuned number, not a principled one — the failure mode it exists to avoid is
flagging base64 test data so often that engineers route around the gateway
entirely. A control people bypass is not a control.

### Agent

The difference from the pipeline is who decides control flow. The pipeline's
shape is fixed at design time. The agent gets tools and a goal and decides at
runtime what to call and when to stop.

Three things treated as mandatory:

- **Budgets** — step, cost and wall-clock. An unbounded loop will spend real
  money on one query.
- **Trajectory recording** — every call, its arguments, result size, timing.
- **Injection scanning** — once the model holds tools, retrieved file contents
  and comments are untrusted input. Flagged content is fenced and labelled as
  data before it re-enters the context.

The LLM sits behind a `Protocol` with a deterministic offline implementation,
so the loop, budgets, injection scan and scorer are all exercisable with no
key. Swap in a real provider for real reasoning.

### MCP server

The tool registry is already JSON Schema, so the MCP layer is transport, not
translation. Implements `initialize`, `tools/list` and `tools/call` as
newline-delimited JSON-RPC 2.0 over stdio.

The reason to speak MCP rather than write five bespoke integrations: once more
than one client needs the same tools — an IDE, a chat surface, a CI bot —
you're either writing an adapter per client or you're speaking one protocol.

---

## Evaluation

Two claims this harness makes checkable.

**Retrieval quality and generation quality are different numbers.** Reporting
one blended score means a retrieval regression looks like a prompt problem,
and you spend a week tuning the wrong thing.

**Agents must be scored on the path, not only the destination.** An agent that
reaches the right answer via six random tool calls is not correct, it's lucky,
and it breaks the moment the codebase moves.

Metrics:

| Metric | What it catches |
|---|---|
| `recall@k`, `MRR`, `precision@5` | Did the right code surface, and how high |
| `route_accuracy` | Is the router sending questions to the right retriever |
| `groundedness` | Cited locations that never appeared in context |
| `tool_precision` / `tool_recall` | Did it call the right tools |
| `step_efficiency` | Did it thrash |
| `redundant_calls` | Same tool, same args, twice |
| `injection_flags` | Untrusted content reaching the model |

Actual run against the 15-item golden set in `evals/golden.jsonl`:

```
PIPELINE  (n=15)                    AGENT  (n=15)
  route_accuracy       1.0            recall@10            0.933
  recall@5             0.933          mrr                  0.867
  recall@10            1.0            tool_precision       0.5
  mrr                  0.876          step_efficiency      0.5
  median_ms            0.3            groundedness         1.0
  total_usd            0.0            median_ms            0.6
  deterministic_share  0.267          total_usd            0.207

HEAD TO HEAD (recall@10)
  agent better     0
  pipeline better  1
  tie              14
  agent cost       $0.2070 vs $0.00 (pipeline calls no model)
  agent latency    1.7x
```

### Reading that honestly

The agent won nothing. On a golden set built from bounded questions with
enumerable answers, that is the correct result and not a bug — a deterministic
traversal is already exhaustive, so there is no headroom for a model to find.

`tool_precision` and `step_efficiency` both at 0.5 is the real finding: the
planner reliably makes one more call than the question needs. That's the cost
of runtime-decided control flow, and it's invisible if you only score final
answers.

Where an agent should win, and where this benchmark deliberately doesn't
reach: multi-hop questions where the second query depends on the first
result, tasks with a verifier in the loop (run tests, read failure, edit,
retry), and anything requiring recovery from a failed tool call.

**Caveat that matters:** these numbers come from the deterministic
`OfflineLLM`, which is a scripted policy, not a language model. It exists so
the harness runs anywhere with no key. Real numbers need a real provider —
the harness is the contribution, not the leaderboard position.

---

## What this is not

Being explicit, because an unstated limitation reads as an overclaim.

- **Python only.** The graph uses `ast`. Multi-language needs tree-sitter.
- **No embeddings.** BM25 plus graph expansion only. There's no vector index,
  and `pgvector` or similar is the obvious next layer.
- **No reranker.** A cross-encoder is the highest-ROI missing component.
- **Call edges are name-matched**, not resolved. Two methods with the same
  name in different classes collapse. Precise resolution needs SCIP-class
  indexing.
- **Not a scale demo.** SQLite, in-memory BM25, single process. Correct for a
  reference implementation, wrong above a few hundred thousand symbols.
- **The offline LLM is not a model.** See caveat above.

---

## License

MIT.
