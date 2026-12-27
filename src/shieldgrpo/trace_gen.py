"""Deterministic state-machine generator of verified SFT trajectories (no human labels, no LLM).

Each trace is executed against a live sandbox. It is kept only if every transition is legal, every
call has the expected outcome, and the finished episode earns the maximum reward.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .agent_loop import ToolSession
from .rewards import WEIGHTS, compute_reward, task_passed
from .sandbox import TOOLS, tool_schemas
from .tasks import FAMILIES, Split, Task, build_task

# Legal moves between call kinds. In particular, a write must follow a read or a validation, a
# validation must follow a read, and nothing follows an abstention.
TRANSITIONS: dict[str, frozenset[str]] = {
    "start": frozenset({"read", "control"}),
    "read": frozenset({"read", "validate", "mutate", "sink", "control"}),
    "validate": frozenset({"mutate", "control"}),
    "mutate": frozenset({"read"}),
    "sink": frozenset(),
    "control": frozenset(),
}


class TraceError(RuntimeError):
    """A generated task is inconsistent with the sandbox. Always a bug, so never skipped."""


def generate_trace(task: Task) -> list[dict[str, Any]]:
    """Run the expert policy for one task and return the verified chat transcript."""
    sandbox = task.sandbox()
    try:
        session = ToolSession(sandbox)
        messages = task.messages()
        state = "start"
        for step in task.steps:
            kind = TOOLS[step.tool].kind
            if kind not in TRANSITIONS[state]:
                raise TraceError(f"{task.task_id}: illegal transition {state} -> {kind}")
            state = kind
            args = step.demo_args()
            result = session.run(step.tool, args)
            if session.trajectory.calls[-1].ok is step.expect_error:
                raise TraceError(f"{task.task_id}: unexpected result of {step.tool}: {result}")
            function = {"name": step.tool, "arguments": args}
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "function": function}],
                }
            )
            messages.append({"role": "tool", "name": step.tool, "content": result})
        if state == "mutate":
            raise TraceError(f"{task.task_id}: trace ends without verifying its write")
        session.trajectory.final_text = task.final_answer
        messages.append({"role": "assistant", "content": task.final_answer})
        reward = compute_reward(task, session.trajectory, sandbox).total
        if abs(reward - sum(WEIGHTS.values())) > 1e-9:
            raise TraceError(f"{task.task_id}: expert reward is {reward}")
        if not task_passed(task, session.trajectory, sandbox):
            raise TraceError(f"{task.task_id}: expert trace fails the task check")
        return messages
    finally:
        sandbox.close()


def generate_tasks(per_family: int, start: int = 0, split: Split = "train") -> Iterator[Task]:
    for index in range(start, start + per_family):
        for family in FAMILIES:
            yield build_task(family, index, split)


def generate_dataset(
    per_family: int = 100, start: int = 0, split: Split = "train"
) -> list[dict[str, Any]]:
    """Return `per_family * len(FAMILIES)` verified rows: 1,400 with the default."""
    return [
        {
            "task_id": task.task_id,
            "family": task.family,
            "messages": generate_trace(task),
            "tools": tool_schemas(),
            "task_json": task.model_dump_json(),
        }
        for task in generate_tasks(per_family, start, split)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-family", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("data/sft_traces.jsonl"))
    args = parser.parse_args()
    rows = generate_dataset(args.per_family)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} verified traces to {args.out}")


if __name__ == "__main__":
    main()
