"""Console approver for the CLI (`harness --approve`)."""

from __future__ import annotations

import asyncio
import sys

from harness.policy.types import ApprovalOutcome, ApprovalRequest


class ConsoleApprover:
    """Ask the person at the terminal; non-interactive stdin denies by default."""

    async def request(self, request: ApprovalRequest) -> ApprovalOutcome:
        prompt = f"approve {request.tool}({request.args})? [{request.reason}] (y/N): "
        sys.stderr.write(prompt)
        sys.stderr.flush()
        try:
            answer = await asyncio.to_thread(input)
        except (EOFError, KeyboardInterrupt):
            return ApprovalOutcome(False, "denied by human (non-interactive)")
        return ApprovalOutcome(answer.strip().lower() in {"y", "yes"}, "human")
