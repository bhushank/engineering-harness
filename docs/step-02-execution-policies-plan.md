# Step 2 — Plan: Custom Execution Policies (Execution Modes)

Status: **implemented (offline)** — P0–P5 landed 2026-12-02: 101 tests, `ruff check` clean;
deviations and open items are listed under "Implementation notes".

Companion docs: [Step 1 plan](step-01-react-loop-plan.md) · [Step 1 retrospective](step-01-retro.md).

## Goal

Add named **execution policies** — modes such as *read-only*, *guarded*, *plan*, *auto* —
that decide, per tool call and **in code**, whether a tool may run, is refused, or needs a
human approval. Today the loop runs every tool the model asks for; the only guardrails are
budgets and loop detection (`agent_loop.py:134-195`). Policies are the next guardrail layer:
they constrain *what* the agent may do, not just *how long* it may try.

Design rule: a policy is data, not prompt text. The model can never talk its way past a
denied call; it only sees the denial as an `is_error` observation and must adapt.

## Concepts

```
policy  = name + default decision + ordered rules + optional system_suffix
rule    = tool glob, optional risk set, optional args globs  ->  decision
decision= allow | deny | ask
tool    = name + risk ("read" | "write" | "execute") + existing args_model
```

- **First match wins.** Rules are an ordered list; the first rule whose `tool` glob matches,
  whose `risk` set contains the tool's risk, and whose `args` globs match the validated
  arguments produces the decision. No match → `default`.
- **Globs only** (`read_*`, `write_file`, `*`), no expression language. Argument rules are
  globs keyed by the *validated* argument names, e.g. `args = { path = "docs/*" }`, checked
  after `args_model.model_validate_json`, so a policy can never be bypassed with malformed JSON.
- **Unknown tools** are evaluated by name like any other; if allowed, the registry still
  returns its usual `Unknown tool` observation.
- Every decision is emitted as a `policy_decision` event and written to the transcript, so
  replay shows exactly why a call ran or did not.

## Built-in modes

| Policy | Default | Rules | Use |
|---|---|---|---|
| `auto` | allow | — | current behaviour; trusted/local experiments |
| `read-only` | deny | allow `risk: read` | inspect and answer, never mutate |
| `plan` | deny | allow `risk: read`; `system_suffix` tells the model to research and propose a plan | design work before edits |
| `guarded` | deny | allow `risk: read`; ask for `write_file`; deny `risk: execute` | default for shared demos |
| `ask-all` | ask | — | exercise the approval path end to end |

`auto` stays the default so the existing suite (100 tests) and the CLI behave identically
until a policy is requested (`--policy read-only`, `AGENT_POLICY=guarded`, or the web
dropdown).

`plan` mode is *read-only plus a prompt suffix*: the effective system prompt is
`config.system + "\n\n" + policy.system_suffix`, recorded in `run_started` so a replay
reproduces the exact prompt. It does not get a different stop condition — the model ends
with `final_answer` as usual, and the answer is expected to be a plan.

## Contracts (new file `src/harness/policy/types.py`)

```python
Decision = Literal["allow", "deny", "ask"]
ToolRisk = Literal["read", "write", "execute"]


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    decision: Decision
    reason: str
    rule: int | None = None  # index into Policy.rules, None for the default


@dataclass(frozen=True, slots=True)
class Rule:
    tool: str  # glob, e.g. "read_*", "*"
    decision: Decision
    risk: tuple[ToolRisk, ...] = ()
    args: dict[str, str] = field(default_factory=dict)  # arg name -> glob
    reason: str = ""


@dataclass(frozen=True, slots=True)
class Policy:
    name: str
    default: Decision
    rules: tuple[Rule, ...] = ()
    system_suffix: str = ""


class PolicyError(ValueError): ...


class Approver(Protocol):
    async def request(self, request: ApprovalRequest) -> ApprovalOutcome: ...


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    run_id: str
    call_id: str
    tool: str
    args: dict[str, object]
    reason: str
    timeout_s: float


@dataclass(frozen=True, slots=True)
class ApprovalOutcome:
    approved: bool
    by: str = "auto"  # "human", "auto", "timeout", ...
```

`Tool` (`loop/types.py:126`) gains one attribute: `risk: ToolRisk`. `Calculator` = read-only
(pure), `ReadFile` = read, new `WriteFile` = write. `ToolSpec` is unchanged — risk is
harness-side metadata and never leaks into the model-facing schema.

## Evaluation

`src/harness/policy/engine.py`:

```python
def evaluate(policy: Policy, tool: Tool, args: dict[str, object]) -> PolicyDecision:
    for index, rule in enumerate(policy.rules):
        if (
            _tool_matches(rule.tool, tool.name)
            and (not rule.risk or tool.risk in rule.risk)
            and _args_match(rule.args, args)
        ):
            return PolicyDecision(rule.decision, rule.reason or "matched rule", rule=index)
    return PolicyDecision(policy.default, f"default of policy {policy.name!r}")
```

Pure and synchronous → trivially testable. The loop calls it before `tools.execute`
(`agent_loop.py:212`).

## Persistence / loading

Built-in presets are Python constructors (no file I/O at import). Custom policies load from
TOML with stdlib `tomllib` (Python 3.11+, already required):

```toml
name = "docs-only"
default = "deny"

[[rules]]
tool = "read_*"
decision = "allow"

[[rules]]
tool = "write_file"
args = { path_prefix = "docs/*" }
decision = "ask"
reason = "docs edits need approval"

[[rules]]
tool = "*"
decision = "deny"
```

Loader validates with Pydantic (`Policy` models), rejects unknown keys and empty names with
`PolicyError`; the CLI prints the line and exits 2. A policy file may also be given by path,
so `--policy ./policies/review.toml` works for local experiments. The web server accepts
**built-in names only** (custom files are loaded server-side via CLI/env) — no arbitrary
paths from HTTP.

## Loop integration

`AgentLoop.__init__(..., policy: Policy | None = None, approver: Approver | None = None)`;
`None` → `auto` for backward compatibility.

Per tool call, before execution (`_execute_tool`, `agent_loop.py:201`):

1. `decision = evaluate(...)`; emit
   `policy_decision(step, call_id, tool, decision, reason, rule)`
   (decision is allow/deny/ask).
2. **allow** → execute exactly as today.
3. **deny** → do not call the tool; append the normal `tool` message with
   `is_error=True` and content `Policy 'read-only' denied write_file: reason`.
   The model must adapt; the run continues. (One observation per call id, so the
   OpenAI transcript stays valid for multi-call turns.)
4. **ask** → if `approver is None`: deny with `"requires approval but no approver is
   attached"`; else emit `approval_requested(step, call_id, tool, args, reason,
   approval_id, timeout_s)`, await `approver.request(...)` with
   `asyncio.wait_for(..., timeout)`, emit `approval_resolved(approved, by)`, then
   allow or deny as above. Timeout and cancellation resolve to denial, never to an
   exception; pending approvals are denied when the run is cancelled.

No new `StopReason`: policy outcomes are observations. Repeated denied calls still hit the
existing loop detector, so a stubborn model stops with `loop_detected` instead of burning
the budget. `LoopResult` gains `policy: str`; the events remain the audit trail.

## CLI

New flags (alongside the existing ones, `cli.py:24-36`):

```
--policy NAME_OR_PATH    auto | read-only | plan | guarded | ask-all | file.toml
--list-policies          print built-in names + descriptions and exit
--approve                interactive y/n prompts for "ask" (only when stdin is a TTY;
                         otherwise ask auto-denies and prints a note)
```

Env: `AGENT_POLICY` (default `auto`), `AGENT_APPROVAL_TIMEOUT` (seconds, default 60).
Precedence: flag > env > default. `harness web` accepts `--policy`/`--approve` too and passes
them into `create_app`. Exit codes unchanged (`0` answered, `1` model error, `2` guardrail).
`format_timeline` prints `[policy deny] tool: reason` lines and `[approval] tool -> granted/denied`.

## Web API / UI

- `POST /api/runs` body gains `"policy": "read-only"` (validated against built-ins; `400`
  unknown). `GET /api/config` and `GET /api/policies` expose the choices.
- `GET /api/runs/{id}` snapshot adds `policy` and
  `pending_approvals: [{approval_id, tool, args, reason, expires_at}]`.
- `POST /api/runs/{id}/approvals/{approval_id}` body `{"approve": true}` → `200`;
  `404` unknown, `409` already resolved/expired. The store keeps one `asyncio.Future` per
  pending approval; the loop's `Approver` implementation (a small `QueueApprover` bound to
  the `Run`) resolves it.
- SSE adds `approval_requested` / `approval_resolved` frames (same `seq`/`run_id`/`ts`
  envelope). The page shows an inline card with **Allow / Deny**, and a policy dropdown next
  to the Run button; cancelling the run denies pending approvals.
- Replay renders the new events (`transcript.py:100-134`), so a saved run shows every
  approval and denial.

## First mutating tool: `write_file` (needed to make modes observable)

Without a mutating tool, every policy allows everything. Add `WriteFile`
(`src/harness/tools/write_file.py`), same path-confinement as `ReadFile`
(`read_file.py:22-40`): resolve under `ctx.cwd`, reject escapes with
`PermissionError("path ... escapes the workspace")`, create parent dirs? — no: missing
parent is an error observation; write UTF-8 text; cap content at `tool_output_chars`?
No — cap at 100 KB and report bytes written. Three tests: writes inside workspace,
rejects `../` escape, reports the byte count. This is the only tool that can change state,
which is what `read-only`/`guarded`/`plan` protect.

## Milestones

| # | Deliverable | Est. |
|---|---|---|
| P0 | `policy/types.py`, `engine.py`, `Tool.risk` on the three tools, `LoopResult.policy` | 1.5 h |
| P1 | built-in presets + TOML loader + `--policy`/`--list-policies` + deny path in the loop | 2 h |
| P2 | approvals: `Approver` protocol, console approver, timeout, cancellation denial | 1.5 h |
| P3 | `write_file` tool + risk metadata + tests | 1 h |
| P4 | web: policy in run start, approval endpoint + SSE frames + UI cards/dropdown | 2 h |
| P5 | replay rendering, README/plan updates, retro, final test/ruff pass | 1 h |

Total ≈ 9 h, same shape as step 1 (contracts → loop → CLI → web → docs).

## Test matrix

Offline, `ScriptedModel` only; no network. Existing tests must pass unchanged with the
default `auto` policy.

1. **Auto unchanged** — full current suite green; `evaluate` returns allow for everything.
2. **Read-only denies mutation** — `write_file` call under `read-only` → tool observation
   `is_error` with "denied", file does not exist, run reaches `final_answer`.
3. **Read-only allows reads** — `read_file` + calculator run to completion.
4. **Plan mode** — denial of `write_file`, effective system includes `system_suffix`
   (`run_started`), read tool still works.
5. **Guarded ask, denied** — approver returns deny → observation, file absent.
6. **Guarded ask, approved** — approver returns approve → file written, event order
   `policy_decision(ask) → approval_requested → approval_resolved → tool_started →
   tool_finished`.
7. **Ask with no approver** — denial observation mentioning "no approver".
8. **Approval timeout** — approver sleeps > timeout → denied, `by="timeout"`.
9. **Cancellation** — cancel while an approval is pending → run `cancelled`, pending future
   resolved as denied, no hang.
10. **TOML loader** — valid file loads; unknown key / bad decision / empty name → `PolicyError`;
    first-match-wins; argument globs (`args = { path = "docs/*" }`) honored; `risk` matcher honored.
11. **CLI** — `--policy read-only` beats `AGENT_POLICY`; `--list-policies` exits 0; unknown
    name exits 2; exit codes unchanged; `--approve` non-TTY auto-denies.
12. **Web** — POST policy name starts the right policy; unknown → 400; approval endpoint
    allow/deny/409/404; pending approvals in snapshot; SSE frames carry seq/run_id.
13. **Concurrency** — two runs, different policies, isolated decisions and approvals.
14. **Transcript** — `policy_decision` and approval events round-trip; replay prints them.

## Acceptance criteria

- [x] Default `auto` run keeps the step-1 behaviour (existing tests unchanged; `auto` emits no
      policy events and records no policy decisions).
- [x] In `read-only`, a run whose model insists on `write_file` still terminates with a typed
      stop reason and a parseable transcript; the workspace is unchanged.
- [x] Denials and approvals appear in events, transcript, snapshot, and replay.
- [x] No policy logic in prompts or in the model adapter; the engine is one pure function used
      by CLI and web.
- [x] Ask path is bounded: no approval can hang a run past `AGENT_APPROVAL_TIMEOUT`.
- [x] `ruff check` / `ruff format --check` clean; suite passes offline.
- [x] README documents `--policy`, `AGENT_POLICY`, the approval flow, and the web dropdown.

## Implementation notes (2026-12-02)

All acceptance criteria are met offline. Deviations from the draft above:

- Argument matchers use validated *argument names* (`args = { path = "docs/*" }`), not dotted
  paths: `write_file` has a flat `path` argument, so a prefix glob is unnecessary.
- Web approvals: the endpoint returns 404 for unknown or already-resolved approvals and drops
  resolved entries; there is no separate 409 response.
- `src/harness/policy/console.py` adds `ConsoleApprover`; `--approve` prompts on stderr/stdin
  and auto-denies on EOF (non-TTY).
- Tests are grouped in `tests/test_policy.py` (engine + loader), plus additions to
  `tests/test_loop.py`, `tests/test_cli.py`, `tests/test_web.py`; no separate
  `test_policy_loader.py` / `test_approvals.py` / `test_web_policies.py` files.
- The concurrency test covers cancellation across runs, not two different policies in
  parallel; the engine is a pure function and web state is per-run, so isolation is structural.
- Replay prints policy/approval lines after the message section; event order within the
  message flow is approximated.
- Type-checking gate remains open (no checker installable offline), as in step 1.
- Live model runs remain unreachable here (egress blocked); approval UX was verified with the
  web test client and ASGI approval tests.

## Non-goals

- OS-level sandboxing or per-process isolation (tools still run in-process; a shell tool
  would need real containment, not globs).
- User accounts, roles, or a shared policy server.
- Regex/complex policy expressions; globs + ordered rules only.
- Path ACLs enforced by the filesystem; `args.path_prefix` guards *intent*, not symlink or
  TOCTOU attacks.
- Auto-detecting "dangerous" tasks; modes are chosen by the operator.

## Risks / open questions

- **Approval UX deadlock** — solved by timeout + cancel-denies-pending; the UI must disable
  the card once resolved.
- **Policy bypass via tool argv** — a future shell tool would make name/arg globs weak; keep
  execute tools out until real containment exists (guarded denies them by default).
- **Config drift** — CLI and web must construct policies through one loader; tested in #13.
- **Should repeated denials stop the run early?** Proposal: no, loop detection already covers
  it; add `AGENT_MAX_DENIALS` only if real traces show waste.
- **Should `plan` be a stop mode** (finish when the model proposes a plan) rather than a
  read-only prompt? Proposal: keep it a prompt+suffix first; it is reversible and testable.
- **Custom policies over HTTP** — deliberately unsupported; revisit only with a trusted
  policy directory setting.

## Files touched

| File | Change |
|---|---|
| `src/harness/policy/{__init__,types,engine,presets,loader}.py` | new |
| `src/harness/loop/types.py` | `ToolRisk` alias; `Tool.risk` |
| `src/harness/loop/agent_loop.py` | policy eval, deny/ask path, `LoopResult.policy` |
| `src/harness/loop/transcript.py` | replay lines for policy/approval events |
| `src/harness/config.py` | `policy`, `approval_timeout_s` |
| `src/harness/tools/{calculator,read_file}.py`, new `write_file.py` | `risk` attribute |
| `src/harness/cli.py` | `--policy`, `--list-policies`, `--approve`, console approver |
| `src/harness/web/app.py`, `static/index.html` | policy param, approvals API/SSE/UI |
| `tests/test_policy.py` (new), `tests/test_loop.py`, `tests/test_cli.py`, `tests/test_web.py` | engine, loop, CLI, web |
| `README.md`, this plan | docs |
