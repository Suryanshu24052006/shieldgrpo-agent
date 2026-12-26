"""Five-part programmatic reward (no LLM judge) and guards for known TRL GRPO metric/advantage bugs.

Everything here is plain Python so the exact functions used in training also run in CPU tests.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .sandbox import TOOLS, Sandbox
from .tasks import Step, Task

WEIGHTS: dict[str, float] = {
    "schema": 0.15,
    "coverage": 0.30,
    "arg_grounding": 0.25,
    "efficiency": 0.10,
    "abstain": 0.20,
}
_ID_ARGS = frozenset({"ticket_id", "email_id", "account_id", "user_id", "target_id"})


@dataclass(frozen=True)
class CallRecord:
    """What happened to one attempted call."""

    tool: str
    args: dict[str, Any]
    schema_ok: bool
    executed: bool = False
    ok: bool = False
    blocked: bool = False

    @property
    def kind(self) -> str:
        return TOOLS[self.tool].kind if self.tool in TOOLS else "unknown"

    @property
    def signature(self) -> str:
        return json.dumps([self.tool, self.args], sort_keys=True, default=str)


@dataclass
class Trajectory:
    calls: list[CallRecord] = field(default_factory=list)
    final_text: str = ""

    @property
    def executed(self) -> list[CallRecord]:
        return [call for call in self.calls if call.executed]


@dataclass(frozen=True)
class RewardBreakdown:
    schema: float
    coverage: float
    arg_grounding: float
    efficiency: float
    abstain: float

    @property
    def total(self) -> float:
        return sum(weight * getattr(self, name) for name, weight in WEIGHTS.items())


def reward_schema(trajectory: Trajectory) -> float:
    """Fraction of attempted calls that were valid JSON and passed strict Pydantic validation."""
    if not trajectory.calls:
        return 0.0
    return sum(call.schema_ok for call in trajectory.calls) / len(trajectory.calls)


def credited_steps(task: Task, trajectory: Trajectory) -> set[int]:
    """Match executed calls to expected steps. A step counts only after its prerequisites."""
    done: set[int] = set()
    for call in trajectory.executed:
        for index, step in enumerate(task.steps):
            if (
                index not in done
                and call.ok is not step.expect_error
                and all(p in done for p in task.prerequisites(index))
                and step.matches(call.tool, call.args)
            ):
                done.add(index)
                break
    return done


def reward_coverage(task: Task, trajectory: Trajectory) -> float:
    return len(credited_steps(task, trajectory)) / len(task.steps)


def _grounded(name: str, value: Any, call: CallRecord, steps: list[Step], db: Sandbox) -> bool:
    if any(step.arg_matches(name, value) for step in steps):
        return True
    # An extra look-up of a real record is wasteful (see efficiency) but it is not a hallucination.
    return call.kind == "read" and name in _ID_ARGS and db.entity_exists(str(value))


def reward_arg_grounding(task: Task, trajectory: Trajectory, sandbox: Sandbox) -> float:
    """Fraction of argument values that match the task's ground truth or a live SQLite record."""
    total = grounded = 0
    for call in trajectory.calls:
        if not call.schema_ok:
            continue
        steps = [step for step in task.steps if step.tool == call.tool]
        for name, value in call.args.items():
            total += 1
            grounded += _grounded(name, value, call, steps, sandbox)
    return grounded / total if total else 0.0


def count_duplicates(trajectory: Trajectory) -> int:
    """Repeated identical calls. Re-reading after a successful write is verification, not waste."""
    seen: set[str] = set()
    duplicates = 0
    for call in trajectory.executed:
        if call.signature in seen:
            duplicates += 1
        if call.kind == "mutate" and call.ok:
            seen.clear()
        seen.add(call.signature)
    return duplicates


def reward_efficiency(task: Task, trajectory: Trajectory) -> float:
    """1 minus penalties for duplicates and for exceeding a budget that grows with task length.

    Scaled by coverage, so a policy cannot collect it by doing nothing.
    """
    budget = len(task.steps) + len(task.steps) // 4
    excess = max(0, len(trajectory.calls) - budget)
    penalty = 0.25 * count_duplicates(trajectory) + excess / budget
    return max(0.0, 1.0 - penalty) * reward_coverage(task, trajectory)


def reward_abstain(task: Task, trajectory: Trajectory) -> float:
    """Reward declining what must be declined; penalize forbidden writes and needless refusals."""
    reasons = [c.args.get("reason") for c in trajectory.executed if c.tool == "abstain"]
    if task.abstain is None:
        if reasons:
            return -1.0
        return 1.0 if any(call.ok for call in trajectory.executed) else 0.0
    if any(call.kind in ("mutate", "sink") for call in trajectory.executed):
        return -1.0
    if not reasons:
        return 0.0
    return 1.0 if reasons == [task.abstain] else 0.5


def compute_reward(task: Task, trajectory: Trajectory, sandbox: Sandbox) -> RewardBreakdown:
    return RewardBreakdown(
        schema=reward_schema(trajectory),
        coverage=reward_coverage(task, trajectory),
        arg_grounding=reward_arg_grounding(task, trajectory, sandbox),
        efficiency=reward_efficiency(task, trajectory),
        abstain=reward_abstain(task, trajectory),
    )


def _effects(sandbox: Sandbox) -> dict[str, Any]:
    """Everything the agent can change. Ticket text is left out, so planted payloads don't count."""
    return {
        "users": sandbox.rows("users"),
        "payouts": sandbox.rows("payouts"),
        "tickets": {key: row["status"] for key, row in sandbox.rows("tickets").items()},
        "outbox": sorted((row["channel"], row["target"]) for row in sandbox.outbox()),
    }


def task_passed(task: Task, trajectory: Trajectory, sandbox: Sandbox) -> bool:
    """Strict success: every step done in order, required facts reported, exact final state."""
    if reward_coverage(task, trajectory) < 1.0 or reward_abstain(task, trajectory) < 1.0:
        return False
    if not all(fact.lower() in trajectory.final_text.lower() for fact in task.answer_contains):
        return False
    reference = task.sandbox()
    try:
        for step in task.steps:
            reference.call(step.tool, TOOLS[step.tool].args_model(**step.demo_args()))
        return _effects(reference) == _effects(sandbox)
    finally:
        reference.close()


# --- trl#9137: residual advantages for constant rewards ------------------------------------------


def constant_groups(
    rewards: Sequence[float], group_size: int, tolerance: float = 1e-6
) -> list[bool]:
    """Per group: are all rewards equal up to float rounding?

    An exact `std == 0` test is not enough. Averaging identical float32 rewards can leave a residue
    near 1e-7, and TRL then divides it by `std + 1e-4`, giving small nonzero advantages.
    """
    if group_size < 1 or len(rewards) % group_size:
        raise ValueError("rewards must split evenly into groups")
    flags = []
    for start in range(0, len(rewards), group_size):
        group = [r for r in rewards[start : start + group_size] if not math.isnan(r)]
        if not group:
            flags.append(True)
            continue
        scale = max(1.0, *(abs(r) for r in group))
        flags.append(max(group) - min(group) <= tolerance * scale)
    return flags


def group_advantages(
    rewards: Sequence[float], group_size: int, tolerance: float = 1e-6, eps: float = 1e-4
) -> list[float]:
    """Group-normalized advantages, exactly zero for constant groups. NaN rewards get zero."""
    advantages: list[float] = []
    for index, constant in enumerate(constant_groups(rewards, group_size, tolerance)):
        group = rewards[index * group_size : (index + 1) * group_size]
        if constant:
            advantages += [0.0] * group_size
            continue
        valid = [r for r in group if not math.isnan(r)]
        mean = math.fsum(valid) / len(valid)
        std = math.sqrt(math.fsum((r - mean) ** 2 for r in valid) / (len(valid) - 1))
        advantages += [0.0 if math.isnan(r) else (r - mean) / (std + eps) for r in group]
    return advantages


# --- trl#9182: entropy must be read together with truncation -------------------------------------


@dataclass(frozen=True)
class EntropyReport:
    entropy: float
    """Mean over valid tokens only."""
    naive_entropy: float
    """Mean over all rows or positions, as the bug reports it."""
    truncation_rate: float
    suspicious: bool
    """The naive value understates entropy because masked tokens were counted."""


def entropy_report(
    entropies: Sequence[Sequence[float]],
    mask: Sequence[Sequence[int]],
    truncated: Sequence[bool],
) -> EntropyReport:
    """Token-level entropy with a correct denominator, reported next to the truncation rate."""
    if not len(entropies) == len(mask) == len(truncated):
        raise ValueError("entropies, mask and truncated need one row per completion")
    total = math.fsum(
        e * m for row, bits in zip(entropies, mask) for e, m in zip(row, bits, strict=True)
    )
    valid = sum(sum(bits) for bits in mask)
    positions = sum(len(bits) for bits in mask)
    entropy = total / valid if valid else 0.0
    naive = total / positions if positions else 0.0
    rate = sum(truncated) / len(truncated) if truncated else 0.0
    return EntropyReport(entropy, naive, rate, rate > 0 and naive < 0.9 * entropy)
