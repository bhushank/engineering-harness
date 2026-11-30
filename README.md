# engineering-harness

Agentic Harness Experiments for Mechanical Engineering.

An agent harness is the software shell around a language model: it owns the tool loop,
the transcript, the guardrails, and the interface. This repo builds one from scratch,
one step at a time, following [Learn Harness Engineering](https://walkinglabs.github.io/learn-harness-engineering/en/).

## Learning path

- [Step 1 — Plan: The Basic ReAct Loop](docs/step-01-react-loop-plan.md) — design doc
- **Step 1 — Implementation: the loop, tools, CLI, and browser UI** (this README) — done, tests green

## Step 1: the ReAct loop

The agent gets a task, calls a model with tools, executes the requested tools, and feeds
results back until the model answers or a budget runs out. Every turn and tool call is
streamed as an event and persisted to a JSONL transcript, so failures are inspectable
after the fact.

```
task ─▶ AgentLoop ─▶ model.complete(messages)
             │              │
             │         tool_calls?
             │              ▼
             │        ToolRegistry.execute ─▶ observation message
             └──────────────┬───────────────┘
                            ▼
                   final answer | stop reason
```

### Quickstart

Prerequisites: Python ≥ 3.12 (this repo is developed on 3.14) and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev           # create .venv and install deps + dev tools
cp .env.example .env          # optional; export AGENT_API_KEY instead
```

Set a key (or point `AGENT_BASE_URL` at a local OpenAI-compatible server):

```bash
export AGENT_API_KEY="sk-..."
```

Run one task, with a transcript:

```bash
harness "What is 21 * 2? Then read notes.txt and count its words." --transcript runs/demo.jsonl
```

Replay what happened, offline:

```bash
harness --replay runs/demo.jsonl
harness --replay runs/demo.jsonl --verbose
```

Run the browser UI:

```bash
harness web            # http://127.0.0.1:8000
```

The page posts a task, subscribes to the run's SSE stream, and renders each model turn and
tool result as it happens. `Cancel` aborts the run; the loop reports reason `cancelled`.

### Configuration

All configuration is environment variables (see `src/harness/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AGENT_MODEL` | `gpt-4.1-mini` | Model name |
| `AGENT_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `AGENT_API_KEY` / `OPENAI_API_KEY` | — | API key |
| `AGENT_MAX_STEPS` | `8` | Model calls per run |
| `AGENT_MAX_TOKENS` | `20000` | Total input+output tokens |
| `AGENT_MAX_SECONDS` | `120` | Wall-clock budget |
| `AGENT_TOOL_OUTPUT_CHARS` | `4000` | Tool observation truncation |

### Stop reasons

`final_answer`, `max_steps`, `budget_exhausted`, `loop_detected`, `cancelled`, `model_error`.
The exit code is `0` only for `final_answer`; the web UI shows the reason on the run.

## Layout

```
src/harness/
  config.py               env-driven configuration
  events.py               Event + Emitter (sync sinks)
  loop/types.py           ToolCall, Message, AssistantTurn, Tool, ModelClient contracts
  loop/agent_loop.py      AgentLoop + LoopResult
  loop/transcript.py      JSONL Recorder, reader, replay renderer
  model/openai_compat.py  OpenAI-compatible adapter (the only vendor-specific file)
  model/scripted.py       deterministic model for offline tests
  tools/                  calculator, read_file, registry, default_registry()
  web/app.py              FastAPI app + SSE endpoint
  web/static/index.html   no-build UI
  cli.py                  `harness`, `harness web`, `--replay`
tests/                    offline suite (54 tests), no network or API key needed
```

## Design decisions, briefly

- **Native tool calling** instead of a text protocol: typed arguments, no brittle parsing.
- **Append-only transcript** as the single source of truth; events are a projection of it.
- **Errors are observations.** Tool failures become `is_error` messages the model can read;
  they never raise out of the loop. Fatal loop errors become `model_error`.
- **Budget checks in code**, not in the prompt: step, token, and time limits, plus a
  repeated-`(tool, args)` loop detector.
- **Tools are small and typed**: Pydantic `args_model` generates the JSON Schema *and*
  validates incoming arguments against it — schema drift is impossible.
- **One vendor-specific file.** Everything else depends on the `ModelClient` protocol, so a
  local model is an adapter, not a rewrite.
- **Browser UI with zero build step**: FastAPI serves one HTML file that uses `EventSource`.

## Tests

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The suite uses `ScriptedModel`, so it needs no network and no API key; it covers the loop's
event ordering, all stop reasons, tool validation and truncation, the OpenAI wire format,
transcript round-trips and crash tolerance, and the web API (including SSE replay and
cancellation).

> If `tmp_path`-based tests fail with `PermissionError`, see the note in `tests/conftest.py`:
> in some sandboxed Windows environments only plain `path.mkdir()` directories are writable.

## Step 1 retrospective

What worked: contracts first (types + events) made the loop and the web layer independent;
a scripted model made almost every behavior testable before spending a token; JSONL
transcripts made "why did it do that?" a `--replay` away.

What to do differently: put the Event/Emitter split in place before writing the loop
(avoiding a circular-import detour), and wire the recorder sink in tests when the loop is
constructed rather than after.

Where this is weak, and what step 2 should attack:

1. **No verification beyond tool success.** The loop trusts the model's final answer. Step 2
   (course P07) introduces maker-checker: a separate evaluator that checks the goal.
2. **No context management.** The transcript grows until the token budget stops the run.
   Compaction/retrieval belongs next.
3. **Prompt-only tool choice.** The system prompt is minimal and static; no skills, no
   sub-agents, no MCP connectors yet.
4. **No persistence.** Transcripts are files; runs are not resumable, and the web store is
   in-memory.
5. **Live smoke still owed.** The real-model path (`OpenAIClient.complete`) is covered by
   wire-format tests, not by an actual completion. Set `AGENT_API_KEY` and run the
   quickstart once to close that gap.

## Roadmap

- Step 2: verification loop (generator/evaluator, acceptance criteria).
- Step 3: context management (compaction, retrieval, token accounting).
- Step 4: harness primitives — skills, external state, sub-agents.
