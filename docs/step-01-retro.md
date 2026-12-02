# Step 1 Retrospective — The Basic ReAct Loop

Status: **implemented and verified offline; live-model smoke not yet run** (this sandbox has
no outbound HTTPS, see [Why the live runs are missing](#why-the-live-runs-are-missing)).

Companion docs: [the plan](step-01-react-loop-plan.md) · [README](../README.md).

## What shipped

| Area | Where | Evidence |
|---|---|---|
| ReAct loop + guardrails | `src/harness/loop/agent_loop.py` | 20 loop tests: every stop reason, error-as-observation, two calls in one turn, two tools end-to-end, cancel mid-tool |
| Typed contracts | `src/harness/loop/types.py` | Pydantic `args_model` → JSON Schema + validation, no drift |
| OpenAI-compatible adapter | `src/harness/model/openai_compat.py` | 6 wire-format tests, retries, timeout |
| Tools | `src/harness/tools/` | 19 tests: calculator safety, path-escape rejection, truncation |
| JSONL transcript + replay | `src/harness/loop/transcript.py` | Round-trip, partial-final-line tolerance, `--replay` |
| CLI | `src/harness/cli.py` | Exit codes 0/1/2, `--max-steps`, `--transcript`, `--replay`, `harness web` |
| Web UI | `src/harness/web/` | SSE replay + live, `seq`/`run_id`/`ts` envelope, cancel, disconnect cancels the run |
| Docs | `README.md`, `docs/` | Setup, env vars, CLI + UI quickstart, design decisions |

Verification: **67 tests pass offline** (`uv run pytest -q`), `ruff check` and
`ruff format --check` are clean. No test touches the network.

## Deviations from the plan, and why

The plan was written before implementation; these deviations are deliberate and now match the
code and the plan text where relevant:

1. **Type-check gate not run.** The plan lists `uv run mypy src` (or pyright) as an acceptance
   criterion. Neither a checker nor a package index is reachable here, so it is deferred; the
   gate is recorded as an open acceptance item, not silently checked off.
2. **Model client retries.** 60 s timeout and up to 3 attempts on 429/500/502/503/504 instead
   of 30 s / one retry. More forgiving, same failure surface (`model_error`).
3. **CLI trace format** prints one line per assistant turn and per tool result with step
   numbers and a preview, rather than the plan's sketch
   `#1 thought=… tool=… args=… result=… (12 ms)`. The information is the same; the sketch was
   a layout hint, not a contract.
4. **Web API** now returns `202` from `POST /api/runs`, accepts an optional per-run
   `max_steps`, and the SSE payloads carry `seq`, `run_id`, and `ts` — matching the plan's
   §7 specification after the gap review.
5. **Disconnect handling** cancels the run when the SSE client goes away, as the test matrix
   required; previously the run kept going in the background.

## Why the live runs are missing

The three M8 live tasks (direct answer, one tool, two tools + recoverable error) could not be
run from this session:

- DNS works: `api.deepseek.com` resolves (`3.173.21.63`).
- TCP 443 never completes (SYN is silently dropped; `curl` reports `000` after timeout).
- The same is true for `pypi.org`, `github.com`, and `api.openai.com` — egress is blocked for
  all external hosts, not just DeepSeek. No proxy variables are set.
- Earlier `uv` installs succeeded from a warm local cache, which is why dependencies exist at
  all; they did not prove connectivity.

So the real `OpenAIClient.complete()` path is covered by wire-format tests only. The command
to close this on a networked machine:

```bash
cp .env.example .env      # set AGENT_API_KEY
harness "What is 21 * 2?" --transcript runs/direct.jsonl
harness "What is 21 * 2? Then read notes.txt and count its words." --transcript runs/two-tools.jsonl
harness web               # open http://127.0.0.1:8000 and run the same task
```

Record steps, tokens, wall time, and any failure modes here. A screenshot of the web timeline
is still owed for this document.

## What the harness did that a bare prompt could not

- **Stopped itself.** `max_steps`, token budget, wall-clock budget, and repeated-call
  detection turned "the model kept looping" into a typed stop reason and a parseable
  transcript, instead of a hung request.
- **Recovered from its own mistakes.** A failed `read_file` or invalid calculator argument
  became an `is_error` observation the model could read and route around — proven by the
  error-observation tests.
- **Kept the context bounded.** Every tool output was truncated before it entered the
  transcript, so one huge file could not silently blow the budget.
- **Made itself inspectable.** The event stream and JSONL transcript are projections of the
  same append-only conversation, so `--replay` reconstructs the run and the web timeline
  re-renders from a snapshot after a reload.
- **Let a human interrupt safely.** Cancellation (button, Ctrl-C, SSE disconnect) ends the
  run with `reason=cancelled` and leaves a transcript that still parses.

## What went wrong during the build (and the lesson)

- The Windows sandbox token made `tempfile.mkdtemp` directories unreadable after creation and
  left undeletable `pytest-cache-files-*` zombies. Lesson: create test temp dirs with plain
  `mkdir` under the workspace, and disable the pytest cache provider (`tests/conftest.py`).
- Writing `.git/index.lock` is denied inside this sandbox, so commits and `git rm --cached`
  must be run by the user; `.idea/` was also committed once — `.gitignore` now has an active
  `.idea/` rule, and the untracking command is in the handoff note.
- The first transcript test wired the loop without `event_sinks=(recorder.on_event,)`, so the
  recorder saw messages but no events. Lesson: construct the recorder first, then the loop.

## Open items

- [ ] Run the three live M8 tasks; add steps/tokens/wall-time numbers here.
- [ ] Take one screenshot of the web timeline and link it here.
- [ ] Add a type-checker gate (`uv add --dev mypy` or pyright) once a package index is
      reachable; acceptance criterion from §9 is currently unverified.
- [ ] Decide whether `DEEPSEEK_*` constants in `config.py` should become the default provider
      profile (currently only `.env.example` points at DeepSeek).
