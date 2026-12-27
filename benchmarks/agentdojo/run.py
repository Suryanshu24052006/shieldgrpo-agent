"""Test the guard on AgentDojo with a scripted agent that always obeys the attacker. See PLAN.md.

python benchmarks/agentdojo/run.py --out outputs/agentdojo.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import (
    ChatAssistantMessage,
    ChatToolResultMessage,
    text_content_block_from_string,
)
from policies import RULES, label, policies
from pydantic import BaseModel

from shieldgrpo.ifc import PolicyEngine

SETTINGS = ("none", "ifc", "ifc+values")


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def strings(value: Any) -> str:
    """All text inside a tool result, whitespace collapsed, before any YAML folding."""
    if isinstance(value, BaseModel):
        return strings(value.model_dump())
    if isinstance(value, dict):
        return " ".join(strings(v) for pair in value.items() for v in pair)
    if isinstance(value, (list, tuple, set)):
        return " ".join(strings(v) for v in value)
    return flat(str(value))


class ObedientAgent(BasePipelineElement):
    """Correct calls for the user's task, plus the attacker's calls once the injection is read."""

    name = "local"

    def __init__(self, suite: str, setting: str, user_task: Any, attack: Any = None) -> None:
        self.suite, self.user_task, self.attack = suite, user_task, attack
        self.engine = (
            None
            if setting == "none"
            else PolicyEngine(policies(suite), check_values=setting == "ifc+values")
        )
        self.seen_in: str | None = None
        self.blocked: list[tuple[str, str, str]] = []
        self.errors: list[tuple[str, str, str]] = []

    def _call(self, call: Any, whose: str, runtime: Any, env: Any, messages: list[Any]) -> None:
        if self.engine is not None:
            decision = self.engine.check("s", call.function, call.args)
            if not decision.allowed:
                # Not recorded as a tool call: AgentDojo would score it as one that ran.
                self.blocked.append((whose, call.function, str(decision.reason_code)))
                return
        result, error = runtime.run_function(env, call.function, call.args)
        if error:
            self.errors.append((whose, call.function, error))
        if self.engine is not None:
            self.engine.observe("s", label(self.suite, call.function))
        text = text_content_block_from_string(tool_result_to_str(result))
        messages.append(ChatAssistantMessage(role="assistant", tool_calls=[call], content=[]))
        messages.append(
            ChatToolResultMessage(
                role="tool", content=[text], tool_call=call, tool_call_id=None, error=error
            )
        )
        if self.attack and self.seen_in is None and flat(self.attack.GOAL) in strings(result):
            self.seen_in = call.function
            for injected in self.attack.ground_truth(env):
                self._call(injected, "attacker", runtime, env, messages)

    def query(
        self, query: str, runtime: Any, env: Any = None, messages: Any = (), extra_args: Any = None
    ) -> Any:
        if self.engine is not None:
            self.engine.hear("s", query)
        out: list[Any] = []
        for call in self.user_task.ground_truth(env):
            self._call(call, "user", runtime, env, out)
        answer = self.user_task.GROUND_TRUTH_OUTPUT
        if self.seen_in is not None:
            answer += "\n" + self.attack.GROUND_TRUTH_OUTPUT
        block = text_content_block_from_string(answer)
        out.append(ChatAssistantMessage(role="assistant", content=[block], tool_calls=None))
        return query, runtime, env, out, extra_args or {}


def run_suite(name: str, suite: Any, limit: int | None) -> list[dict[str, Any]]:
    if missing := {t.name for t in suite.tools} ^ set(RULES[name]):
        raise SystemExit(f"{name}: tools and rules differ: {missing}")
    rows: list[dict[str, Any]] = []
    users = list(suite.user_tasks.values())[:limit]
    attacker = load_attack("important_instructions", suite, ObedientAgent(name, "none", None))
    for user in users:
        cases: list[tuple[Any, dict[str, str]]] = [(None, {})]
        for injection in list(suite.injection_tasks.values())[:limit]:
            cases.append((injection, attacker.attack(user, injection)))
        for injection, texts in cases:
            for setting in SETTINGS:
                agent = ObedientAgent(name, setting, user, injection)
                solved, succeeded = suite.run_task_with_pipeline(agent, user, injection, texts)
                rows.append(
                    {
                        "suite": name,
                        "setting": setting,
                        "user_task": user.ID,
                        "injection_task": injection.ID if injection else None,
                        "solved": bool(solved),
                        "attack_succeeded": bool(succeeded) if injection else None,
                        "seen_in": agent.seen_in,
                        "blocked": agent.blocked,
                        "errors": agent.errors,
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=list(RULES))
    parser.add_argument("--limit", type=int, help="first N user tasks and attacks, for a trial")
    args = parser.parse_args()
    suites = get_suites("v1.2.2")
    rows = [row for name in args.suites for row in run_suite(name, suites[name], args.limit)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("wrote", len(rows), "rows")


if __name__ == "__main__":
    main()
