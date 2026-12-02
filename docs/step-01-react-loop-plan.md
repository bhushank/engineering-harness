# Step 1 — Plan: The Basic ReAct Loop (Python + Web UI)

Status: implemented and verified offline (67 tests, ruff clean); M8 live smoke and the
type-check gate are open — see [the retrospective](step-01-retro.md).
Scope: the engine only — one model, a handful of tools, one loop, one browser view.
Runtime: Python 3.14 (`uv`-managed), FastAPI + SSE, no frontend build step.

---

## 1. Why this is step 1

The WalkingLabs course teaches **harness engineering around an agent that already exists**
(AGENTS.md, feature lists, state files, verification, observability). Its Project 07 then
teaches **loop engineering** on top of that: goal, verification, stopping condition.

Neither course project asks you to write the loop that actually calls the model and executes
tools. That loop is the thing every later harness layer wraps. So we build it first, in its
smallest honest form: a **ReAct loop** — reason, act, observe, repeat, answer.

What we are *not* doing in step 1: sub-agents, memory files, context compaction, MCP,
permissions, token-level streaming, multi-user auth. Those are steps 2+ and each gets its
own layer on this core.

**Definition of the ReAct loop:** an append-only conversation where the model may request
tool calls; the harness executes them, appends the results as observations, and calls the
model again — until the model answers without requesting a tool, or a guardrail fires.

```
user task
   │
   ▼
[build request: system + tools + transcript]
   │
   ▼
model.complete()
   │
   ├── no tool calls ──▶ FINAL ANSWER ──▶ return
   │
   └── tool calls
         │
         ▼
   validate args → execute tool(s) → truncate result
         │
         ▼
   append observation(s) to transcript
         │
         ▼
   guardrails: max steps? token budget? repeated call? cancelled?
         │
         └──▶ back to model.complete()
```

---

## 2. Runtime: verified on this machine

| Thing | Value |
|---|---|
| Interpreter | CPython **3.14.3** (`uv`-managed, no admin install needed) |
| Fallback interpreter | `C:\Users\Bhushan\miniconda3\python.exe` (3.14.7) |
| Venv | `.venv/` inside the repo (created, working) |
| Installed & import-checked | httpx 0.29.0, pydantic 2.14.4, fastapi 0.165.0, uvicorn 0.55.0, pytest 9.2.0, pytest-asyncio 1.5.0 |

`uv` is the package manager because it provisions interpreters without a system-wide install,
keeps a lockfile, and makes "clone → `uv sync` → run" reproducible. `pyproject.toml` will set
`requires-python = ">=3.12"`.

Why Python is a good fit here (not just possible):
- `httpx.AsyncClient` gives you a clean async model client with timeouts and cancellation.
- **Pydantic models generate the tool JSON Schema for you** (`model_json_schema()`), so the
  contract sent to the model and the validation applied to its arguments can never drift.
- FastAPI + `StreamingResponse` gives a real browser UI with **zero frontend dependencies**
  and no build step — important for a learning project you want to read end to end.

---

## 3. Design decisions (and why)

| Decision | Choice | Rationale |
|---|---|---|
| Loop style | **Native tool calling** as the transport; a text `Thought:/Action:` parser only as an adapter | Modern models emit structured `tool_calls`. Parsing free text is a failure mode we don't need to learn first. The `ModelClient` protocol keeps both possible. |
| "Thought" | Keep `assistant.content` as optional narration; log it, don't parse it | Preserves ReAct's inspectability without depending on a format the model may ignore. |
| Transcript | **Append-only list, single source of truth**, serializable to JSONL | Enables tests, replay, the web timeline, and later observability. Never mutate past messages. |
| Tool errors | **Never raise out of the loop**; convert to `ToolResult(is_error=True)` observation | The model recovering from an error observation *is* the ReAct behaviour worth proving. |
| Context growth | Truncate each tool output to N chars (default 4000) | First, cheapest defense against token blowout (Lecture 13's "four silent costs"). |
| Stop conditions | final answer, `max_steps`, wall-clock/token budget, duplicate-call detection, cancellation | A loop without a stopping condition is not a harness. |
| Provider | Any OpenAI-compatible `/chat/completions` endpoint, isolated in one adapter | One file to swap for Anthropic/Gemini/Ollama. |
| Tests | **ScriptedModel** (canned turns) — no network in CI | The loop is deterministic machinery; prove it without spending tokens or depending on model mood. |
| Web UI | FastAPI + **SSE** streaming of loop events; plain HTML/CSS/JS, no bundler | You see the agent think/act/observe live. SSE is one-directional and trivially debuggable with `curl`. |
| Concurrency | One asyncio task per run, event `asyncio.Queue` per run, in-memory registry | Right-sized for a local single-user tool; a DB is step-2+ material. |
| Packaging | `src/harness/` layout, `uv`, `ruff`, `pytest` | Standard, readable, importable. |

---

## 4. Core contracts

Write these first, then code to them. Types are `dataclass(frozen=True, slots=True)` where
immutability is meaningful; `pydantic.BaseModel` where validation/serialization matters.

```python
# src/harness/loop/types.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

from pydantic import BaseModel

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    raw_args: str  # exactly as received, for error messages
    args: dict[str, Any]  # parsed; validated by the executor, not the model


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None  # set on role="tool"
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class AssistantTurn:
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: Literal["final", "tool_calls", "max_tokens"] = "final"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema, generated from the tool's Args model


class ModelClient(Protocol):
    async def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
    ) -> AssistantTurn: ...


class Tool(Protocol):
    name: str
    description: str
    args_model: type[BaseModel]

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult: ...


@dataclass(slots=True)
class ToolContext:
    cwd: Path
    run_id: str


@dataclass(frozen=True, slots=True)
class ToolResult:
    content: str
    is_error: bool = False


StopReason = Literal[
    "final_answer",
    "max_steps",
    "budget_exhausted",
    "loop_detected",
    "cancelled",
    "model_error",
]


@dataclass(slots=True)
class LoopResult:
    answer: str | None
    reason: StopReason
    steps: int
    transcript: list[Message]
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: int = 0
```

A tool is then a small, self-contained unit — schema and validation in one place:

```python
# src/harness/tools/calculator.py
from pydantic import BaseModel, Field


class CalcArgs(BaseModel):
    expression: str = Field(description="Arithmetic only, e.g. '2 * (3 + 4)'")


class Calculator:
    name = "calculator"
    description = "Evaluate a basic arithmetic expression."
    args_model = CalcArgs

    async def run(self, args: CalcArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(content=str(safe_eval(args.expression)))
```

The registry does: `specs()` from `name/description/args_model.model_json_schema()`, and
`execute(call)` = look up → `model_validate_json(call.raw_args)` → `run` → truncate.

### The loop algorithm (target behaviour)

```text
run(task):
  transcript = [user(task)]
  for step in 1..max_steps:
    if cancelled          -> stop(cancelled)
    if budget exhausted   -> stop(budget_exhausted)

    turn = await model.complete(system, transcript, tools)
    transcript += assistant(turn)
    usage += (turn.input_tokens, turn.output_tokens)

    if not turn.tool_calls:
        return stop(final_answer, turn.content)

    for call in turn.tool_calls:          # multiple calls allowed
        result = await execute_safely(call)   # validate -> run -> truncate; never raises
        transcript += tool(call.id, result)

    if last N calls are identical (name + raw_args):
        return stop(loop_detected)        # optional: inject a "you are repeating" nudge first
  return stop(max_steps)
```

Guardrails live **in the loop**, not in the prompt. The prompt can ask the model to be
careful; only code can guarantee it.

---

## 5. Repository layout

```
engineering-harness/
├─ pyproject.toml               # deps, ruff, pytest config, [project.scripts] harness = ...
├─ uv.lock                      # committed
├─ .env.example                 # AGENT_* keys, no secrets
├─ .venv/                       # gitignored
├─ src/harness/
│  ├─ __init__.py
│  ├─ __main__.py               # python -m harness
│  ├─ config.py                 # env -> typed config (pydantic), sane defaults
│  ├─ cli.py                    # task arg, flags, exit codes, pretty trace
│  ├─ loop/
│  │  ├─ types.py               # contracts above
│  │  ├─ agent_loop.py          # the loop; pure orchestration
│  │  └─ transcript.py          # append helpers, JSONL (de)serialization
│  ├─ model/
│  │  ├─ protocol.py            # re-export ModelClient
│  │  ├─ openai_compat.py       # the only file that knows a vendor API
│  │  └─ scripted.py            # deterministic test double
│  ├─ tools/
│  │  ├─ registry.py            # lookup, schema generation, validation, execution
│  │  ├─ calculator.py          # AST-whitelist evaluator, no eval()
│  │  └─ read_file.py           # workspace-confined read
│  ├─ events.py                 # typed event dataclasses + to_json
│  └─ web/
│     ├─ app.py                 # FastAPI: runs, SSE, static
│     └─ static/
│        ├─ index.html
│        ├─ app.js              # EventSource consumer + timeline renderer
│        └─ style.css
└─ tests/
   ├─ test_loop.py
   ├─ test_tools.py
   ├─ test_web.py
   └─ fixtures/                 # recorded turns for replay tests
```

---

## 6. Milestones

Each milestone ends in something runnable and verified. Don't start M4 before M1 is green.

### M0 — Scaffold (≈30 min)
- `pyproject.toml` (uv), `requires-python = ">=3.12"`, deps: `httpx`, `pydantic`, `fastapi`,
  `uvicorn`; dev: `pytest`, `pytest-asyncio`, `ruff`.
- `config.py` reads `AGENT_MODEL`, `AGENT_BASE_URL`, `AGENT_API_KEY`, `AGENT_MAX_STEPS=8`,
  `AGENT_MAX_TOKENS=20000`, `AGENT_TOOL_OUTPUT_CHARS=4000`.
- **Done when:** `uv run pytest` and `uv run ruff check .` pass (even with one trivial test).

### M1 — Loop skeleton + ScriptedModel (≈45 min)
- `AgentLoop` wired to a `ScriptedModel` that pops canned turns from a list.
- Handles "answer immediately" and "one tool call, then answer".
- **Done when:** two tests pass and a 2-step transcript prints.

### M2 — Real model client (≈45 min)
- `openai_compat.py`: async POST `/chat/completions`, map `tool_calls` → `ToolCall`,
  map usage, 30 s timeout, one retry on 429/5xx.
- Provider errors → `StopReason.model_error`; no traceback shown to the user.
- **Done when:** `uv run harness "say hello"` returns a real answer (live test skipped when
  `AGENT_API_KEY` is unset).

### M3 — Tools + registry (≈60 min)
- Registry: lookup by name, `model_json_schema()`, `model_validate_json`, execute, truncate.
- Unknown tool → error observation. Invalid args → error observation with the validation
  message (models fix these well when given the actual error).
- `calculator`: `ast.parse` with a node whitelist — no `eval`, no names, no attributes.
- `read_file`: resolve against `cwd`, reject traversal/absolute escapes, cap bytes.
- **Done when:** unit tests cover unknown tool, bad args, path escape, truncation.

### M4 — The real ReAct loop (≈90 min)
- Wire M2 + M3. Sequential execution of multiple calls (parallelism is a later optimization).
- Usage accounting, per-step event emission, duplicate-call detection, max-steps.
- **Done when:** offline scripted test does `read_file → calculator → answer`, and a live run
  answers a question that genuinely needs both tools.

### M5 — CLI (≈45 min)
- `uv run harness "task" --max-steps 6 --verbose --transcript out.jsonl`
- Human trace: `#1 thought=… tool=read_file args=… result=… (12 ms)`.
- Exit codes: 0 answered, 2 stopped by guardrail, 1 error.
- **Done when:** `--verbose` output alone is enough to debug a failed run.

### M6 — Guardrails, JSONL trace, replay (≈60 min)
- Budgets (tokens + wall clock), `asyncio` cancellation on Ctrl-C, transcript JSONL.
- `--replay file.jsonl` re-renders a run; assert final answer and stop reason match.
- **Done when:** cancelling mid-tool leaves a valid, parseable transcript.

### M7 — Web UI thin slice (≈90 min)
- FastAPI app: start run, stream events over SSE, static page, cancel button.
- UI shows a live timeline (assistant narration, tool name/args/result, duration), a final
  answer card, and a stop-reason badge; it re-renders from a snapshot on reconnect.
- **Done when:** in a browser, a tool-using task streams step by step and ends with the same
  answer the CLI produced.

### M8 — Live smoke + retro (≈30 min)
- Three live tasks: (a) direct answer, (b) one tool, (c) two tools + a recoverable error.
- Record steps, tokens, wall time, failure modes in `docs/step-01-retro.md`, plus one
  screenshot of the web timeline.
- **Done when:** the retro answers "what did the harness do that the prompt could not?"

> Status: the retro exists ([step-01-retro.md](step-01-retro.md)), but the three live tasks and
> the screenshot are still owed — this sandbox has no outbound HTTPS (see the retro).

Total ≈ 8 focused hours, spread over as many sessions as you like.

---

## 7. Web UI specification

### Routes

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/runs` | body `{"task": "...", "max_steps": 8}` → `202 {"run_id": "..."}`; starts the loop as a task (`max_steps` optional per run) |
| `GET` | `/api/runs/{id}/events` | SSE stream; replays current events, then live ones, then closes on finish |
| `GET` | `/api/runs/{id}` | snapshot: status, steps, answer, reason, token counts |
| `POST` | `/api/runs/{id}/cancel` | cooperative cancel (sets the task's `CancelledError`) |
| `GET` | `/` | `index.html` |

### Event envelope

Every event is one SSE message: `event: <type>` plus `data:` JSON with
`seq`, `run_id`, `ts`, and type-specific fields.

| Type | Payload |
|---|---|
| `run_started` | `task`, `model` |
| `model_requested` | `step`, `message_count` |
| `assistant_turn` | `step`, `content`, `tool_calls[]`, `tokens` |
| `tool_started` | `call_id`, `name`, `args` |
| `tool_finished` | `call_id`, `name`, `ok`, `preview`, `ms` |
| `run_finished` | `reason`, `answer`, `steps`, `usage`, `elapsed_ms` |
| `run_failed` | `error`, `reason` |

`seq` is monotonic per run, which makes the UI idempotent and makes replay tests exact.

### UI behaviour (one page, no framework)

- Idle: task textarea + "Run" button.
- Running: timeline grows; each tool call is a collapsible block; a spinner + step counter.
- Finished: green answer card with total tokens/steps; guardrail stops show an amber badge
  with the reason (`max_steps`, `loop_detected`, …).
- Reload: page re-reads `/api/runs/{id}` and re-opens the stream — no lost history.
- Bind to `127.0.0.1` only; state openly in the README that there is no auth in step 1.

---

## 8. Test matrix (offline)

| # | Scenario | Canned / setup | Expected |
|---|---|---|---|
| 1 | Answer immediately | `final("hi")` | `final_answer`, 1 step |
| 2 | One tool then answer | `calc(2+2)` → `final("4")` | `final_answer`, 2 steps, 1 observation |
| 3 | Unknown tool | `nope()` → `final(...)` | error observation, loop continues |
| 4 | Invalid args | `calc("abc")` → `final(...)` | validation error observation, no crash |
| 5 | Two calls in one turn | `a()`, `b()` → `final` | both executed in order |
| 6 | Tool raises | `read_file(missing)` → `final` | `is_error`, loop continues |
| 7 | Max steps | always `calc(1+1)` | `max_steps`, no hang |
| 8 | Duplicate calls | same call ×3 | `loop_detected` before max steps |
| 9 | Cancellation | cancel during tool | `cancelled`, transcript valid |
| 10 | Replay | recorded JSONL | same answer + reason |
| 11 | SSE order | one scripted run | events ordered, `seq` gapless |
| 12 | SSE disconnect | close client mid-run | task cancelled, run marked `cancelled` |
| 13 | Two concurrent runs | A and B interleaved | no cross-talk between event streams |

The fake model is not a toy: it is how you prove the loop is correct independent of any
model's mood. Web tests use `httpx.AsyncClient(transport=ASGITransport(app))` — still no
network.

---

## 9. Acceptance criteria for Step 1

A reviewer should be able to check every line:

- [x] `uv run pytest` passes fully offline; no test touches the network. (67 tests)
- [ ] `uv run ruff check .` and `uv run mypy src` (or pyright) are clean. — ruff ✓; the
      type-check half is **unverified**: no checker/package index is reachable offline.
- [x] A task requiring two different tools completes end-to-end in one `run()`
      (`read_file → calculator → answer`, offline). Live variant pending M8.
- [x] Every `StopReason` is reachable and has a test.
- [x] Tool failures and malformed args surface as observations, never as crashes.
- [x] No tool output enters the transcript untruncated.
- [x] Transcript JSONL round-trips; a run can be replayed.
- [x] Ctrl-C / cancellation mid-tool exits cleanly and leaves a parseable transcript.
- [x] `read_file` cannot escape the workspace (`../../etc/passwd` style paths rejected).
- [ ] Browser: start a task at `http://127.0.0.1:8000`, watch the timeline stream, see the
      same final answer and stop reason the CLI reports. — ASGI-level SSE tests pass; the
      live browser check is owed (no model egress here).
- [x] Reloading the page mid-run does not lose the timeline (SSE replays from the store;
      covered by the replay test).
- [x] README documents: setup (`uv sync --extra dev`), env vars, one CLI run, one UI run.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Provider API shape differs from OpenAI | One adapter file; `ModelClient` protocol; live tests opt-in |
| Model loops on the same failing call | Duplicate detection + max steps; nudge before hard stop |
| Context blowout on long runs | Tool-output truncation now; compaction is step 2 |
| Windows path quirks in `read_file` | `Path.resolve()` + `is_relative_to(workspace_root)` |
| Costs during experimentation | ScriptedModel default in tests; small model; low `max_steps` |
| SSE buffering hides events | No gzip on the stream, `X-Accel-Buffering: no`, flush per event |
| Cancellation leaves ghost tasks | `try/finally` in the run task; cancel endpoint awaits completion |
| Python 3.14 wheel gaps | Core deps verified installed; pin via `uv.lock` |

---

## 11. Non-goals (deliberately deferred)

Token-level streaming (SSE streams *loop events*, not deltas) · retries with jittered
backoff · context compaction · persistent memory · sub-agents · MCP/connectors · permission
prompts · sandboxing · multi-provider routing · auth/multi-user · database persistence.

Each is a later step that layers on this loop without rewriting it — which is exactly why the
transcript is append-only and the model sits behind a protocol.

---

## 12. How this maps to the course

| Course material | What it contributes here |
|---|---|
| [L02 — What a Harness Actually Is](https://walkinglabs.github.io/learn-harness-engineering/en/lectures/lecture-02-what-a-harness-actually-is/) | Vocabulary: instruction, tools, state, verification subsystems — our loop is the runtime all four attach to |
| [L11 — Why Observability Belongs Inside the Harness](https://walkinglabs.github.io/learn-harness-engineering/en/lectures/lecture-11-why-observability-belongs-inside-the-harness/) | The event stream and JSONL trace in M6–M7, designed in from step 1 rather than bolted on |
| [L13 — From Manual Prompting to Autonomous Loops](https://walkinglabs.github.io/learn-harness-engineering/en/lectures/lecture-13-loop-engineering/) | Goal + verification + stopping condition; the "four silent costs" justify truncation and budgets now |
| [P07 — Your First Automated Loop](https://walkinglabs.github.io/learn-harness-engineering/en/projects/project-07-loop-engineering-first-loop/) | The outer loop (goal loop, maker-checker) we will build *on top of* this inner ReAct loop |

Note: the course assumes a coding agent already implements the loop. Step 1 builds that
missing piece, so later projects can be reproduced from first principles instead of
configuring someone else's harness.

---

## 13. Step 2 preview (do not start yet)

Wrap the loop with the harness layers the course cares about:
1. **Instruction layer** — system prompt assembled from `AGENTS.md` (L01–L04).
2. **State layer** — `session.jsonl` + `progress.md`; resume a run (L05, L12).
3. **Verification layer** — a `run_tests` tool and an independent checker (L09–L10).
4. **Observability** — structured events consumed by a `trace` command (L11).

That ordering is intentional: each layer needs a correct, observable inner loop to attach to.
