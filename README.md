# engineering-harness

Agentic Harness Experiments for Mechanical Engineering.

An agent harness is the software shell around a language model: it owns the tool loop,
the transcript, the guardrails, and the interface. This repo builds one from scratch,
one step at a time, following [Learn Harness Engineering](https://walkinglabs.github.io/learn-harness-engineering/en/).

## Learning path

- [Step 1 — Plan: The Basic ReAct Loop](docs/step-01-react-loop-plan.md) — design doc
- [Step 1 — Retrospective](docs/step-01-retro.md) — what shipped, deviations, open items
- **Step 1 — Implementation: the loop, tools, CLI, and browser UI** (this README) — done
- [Step 2 — Plan: Custom Execution Policies](docs/step-02-execution-policies-plan.md) — implemented (offline)
- [Step 3 — Plan: Verification Loop (Generator / Evaluator)](docs/step-03-verification-loop-plan.md) — implemented (offline)
- [Step 4 — Plan: Event Pipeline with Configurable Hooks](docs/step-04-event-pipeline-plan.md) — implemented (offline)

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
cp .env.example .env          # then put your key in .env
```

`.env.example` targets DeepSeek's OpenAI-compatible API (`deepseek-chat`); the CLI loads
`.env` automatically. Shell exports always win over the file.

Get a key at [platform.deepseek.com](https://platform.deepseek.com/api_keys) and set:

```bash
AGENT_API_KEY=sk-...
```

(or export `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` instead). For OpenAI, change
`AGENT_BASE_URL` to `https://api.openai.com/v1` and `AGENT_MODEL` to `gpt-4.1-mini`.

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

## Step 2: execution policies

A policy decides, in code, whether each tool call may run, is refused, or needs human
approval. `auto` (default) allows everything — step 1 behaviour. Built-ins:

| Policy | Behaviour |
| --- | --- |
| `auto` | allow every tool |
| `read-only` | allow `read` tools, deny writes |
| `plan` | read-only plus a system-prompt suffix asking for a plan |
| `guarded` | allow reads, ask before writes, deny execute |
| `ask-all` | ask before every tool call |

```bash
harness --list-policies
harness --policy read-only "Read notes.txt and summarize it."
harness --policy guarded --approve "Write out.txt with 'hello'."   # prompts y/n per ask
harness --policy ./my-policy.toml "..."                            # custom policy file
AGENT_POLICY=guarded harness web                                   # default for the UI
```

A denied call is fed back to the model as an `is_error` observation, so it can adapt; it does
not crash the run. `--approve` prompts on stdin; without it (or in the browser) an `ask`
decision is denied with "approval unavailable". In the browser UI the policy is a dropdown,
and pending approvals render as Approve/Deny cards (bounded by `AGENT_APPROVAL_TIMEOUT`).

Custom policy files are TOML; first matching rule wins:

```toml
name = "docs-only"
default = "deny"

[[rules]]
tool = "write_file"
args = { path = "docs/*" }
decision = "allow"
reason = "docs are safe to edit"

[[rules]]
tool = "*"
risk = ["read"]
decision = "allow"
```

## Step 3: verification loop

The loop no longer trusts the generator's final answer. With `--verify`, an independent,
tool-less evaluator call judges the answer against acceptance criteria *from the transcript*;
a `fail` becomes a user message ("Verifier feedback (round N): ...") and the generator gets
another bounded attempt. If rounds run out, the run stops with `verification_failed` — never a
silent `final_answer`.

```bash
harness --verify "Compute 6*7 and quote the calculator output." --transcript runs/v.jsonl
harness --verify --criteria-file acceptance.md "Refactor the parser."
harness --verify --max-verifications 1 "Fix the failing test."
AGENT_VERIFY=true harness web            # "Verify result" checkbox in the UI
```

The default criterion: the answer satisfies the task and every claim is supported by the
transcript. Criteria files are `- ` bullets; each becomes a named criterion the evaluator must
answer with a quoted piece of evidence. Malformed evaluator JSON is a protocol error
(`verification_failed`), a transport failure is `model_error`, and the evaluator's own tokens
count against `AGENT_MAX_TOKENS`. The same model is used by default; `--evaluator-model`
picks a stronger judge. In the browser the answer panel shows a pass/fail verdict badge and the
defects list.

## Step 4: event pipeline with configurable hooks

The loop now narrates the same sequence DSH does, and the three seams an operator normally
patches are real extension points instead of code branches:

```
turn/start → user/message → step/start → agent/request → request/context
           → assistant/message → tool/call → tools/pre-execute → tools/execute
           → tools/post-execute → tool/result → step/end → turn/end
```

Hooks are ordinary `async def hook(call, next) -> result` functions, configured in TOML:

```toml
[[hooks]]
phase = "pre_execute"                # pre_step | pre_execute | post_execute
path = "examples/hooks/deny_secret_paths.py:deny_secret_paths"
order = 20
```

```bash
harness --hooks examples/hooks.toml "Read AGENTS.md and summarize the project."
AGENT_HOOKS=examples/hooks.toml harness web     # same hooks behind the UI
```

- `pre_step` can reject the turn (stop reason `rejected`), override the system prompt, or inject
  extra user messages.
- `pre_execute` can allow, deny, ask, or rewrite tool args. The built-in policy is now a hook and
  runs after user hooks; an `ask` still goes through the approval flow.
- `post_execute` can keep, replace, block, or add context. Truncation is the built-in post hook.

Every model request also logs `request/context` (exact system prompt + tool list), and the
transcript reader upgrades step-1–3 flat event names, so old runs still replay. Hooks are trusted
operator code: imported at startup, never from run input, no sandbox.

### Configuration

All configuration is environment variables (see `src/harness/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AGENT_MODEL` | `gpt-4.1-mini` | Model name |
| `AGENT_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible endpoint |
| `AGENT_API_KEY` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` | — | API key (first one set wins) |
| `AGENT_MAX_STEPS` | `8` | Model calls per run |
| `AGENT_MAX_TOKENS` | `20000` | Total input+output tokens |
| `AGENT_MAX_SECONDS` | `120` | Wall-clock budget |
| `AGENT_TOOL_OUTPUT_CHARS` | `4000` | Tool observation truncation |
| `AGENT_POLICY` | `auto` | Default execution policy (`auto`, `read-only`, `plan`, `guarded`, `ask-all`, or a `.toml` path) |
| `AGENT_APPROVAL_TIMEOUT` | `60` | Seconds to wait for an `ask` approval before denying |
| `AGENT_VERIFY` | `false` | Run the evaluator before accepting the answer |
| `AGENT_MAX_VERIFICATIONS` | `2` | Maximum evaluator rounds (1–10) |
| `AGENT_EVALUATOR_MODEL` | — | Evaluator model (default: the generator's model) |
| `AGENT_HOOKS` | — | Default `hooks.toml` for the CLI and web app |

### Stop reasons

`final_answer`, `max_steps`, `budget_exhausted`, `loop_detected`, `cancelled`, `model_error`,
`verification_failed`, `rejected`, `hook_error`.
Exit codes: `0` answered, `1` errored (`model_error`), `2` stopped by a guardrail (including
`verification_failed`); the web UI shows the reason on the run. `--max-steps N` overrides the
budget for a single run. Policy denials add no stop reason: the run continues with the denial
as an error observation.

## Layout

```
src/harness/
  config.py               env-driven configuration
  events.py               Event + Emitter (sync sinks)
  loop/types.py           ToolCall, Message, AssistantTurn, Tool, ModelClient contracts
  loop/agent_loop.py      AgentLoop + LoopResult
  loop/transcript.py      JSONL Recorder, reader, replay renderer
  policy/                 policy types, engine, presets, TOML loader, console approver
  model/openai_compat.py  OpenAI-compatible adapter (the only vendor-specific file)
  model/scripted.py       deterministic model for offline tests
  tools/                  calculator, read_file, write_file, registry, default_registry()
  verify/                 Evaluator contract, criteria parsing, strict JSON evaluator
  pipeline/               hook phases, waterfall runner, TOML loader, built-in hooks
  web/app.py              FastAPI app + SSE endpoint + approval API
  web/static/index.html   no-build UI
  cli.py                  `harness`, `harness web`, `--replay`, `--policy`, `--approve`, `--verify`, `--hooks`
examples/                 AGENTS.md injection, secret-path guard, redaction hooks + TOML
tests/                    offline suite (158 tests), no network or API key needed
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
- **Policies are data plus one pure function**, enforced at the loop's tool seam, never in the
  prompt: the model cannot talk past a denial, and the same engine serves the CLI and the web.
- **Generator and evaluator are separate roles**: the judge never sees the generator's system
  prompt, can quote evidence, and a malformed verdict is an error, not a pass.
- **The loop is a fixed narrative with named seams**: policy, truncation, and observability
  attach at `pre_step` / `pre_execute` / `post_execute` waterfalls; no Cordis registry, no
  plugin runtime, just ordered async middleware.

## Tests

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The suite uses `ScriptedModel`, so it needs no network and no API key; it covers the loop's
event ordering, all stop reasons, tool validation and truncation, the OpenAI wire format,
transcript round-trips and crash tolerance, and the web API (including SSE replay,
cancellation, policy enforcement, approval flows, and verification rounds).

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

1. **No verification beyond tool success.** The loop trusts the model's final answer. Step 3
   (course P05) adds a separate evaluator role that checks the goal against the transcript.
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

- [x] [Step 3 — verification loop](docs/step-03-verification-loop-plan.md): generator/evaluator, grounded acceptance criteria, bounded revisions.
- [x] [Step 4 — event pipeline](docs/step-04-event-pipeline-plan.md): DSH event vocabulary, three configurable hook seams, policy/truncation as built-ins.
- Step 5: context management (compaction, retrieval, token accounting).
- Step 6: harness primitives — skills, external state, sub-agents.
