"""GRPO glue: the sandbox as a TRL environment, reward functions, and a guarded trainer.

TRL generates multi-turn episodes against `ToolEnv` and masks tool-result tokens out of the loss.
"""

from __future__ import annotations

import inspect
import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent_loop import ToolSession, extract_calls
from .rewards import (
    WEIGHTS,
    CallRecord,
    RewardBreakdown,
    Trajectory,
    compute_reward,
    constant_groups,
)
from .sandbox import TOOLS, Sandbox, ToolSpec
from .tasks import Task


class ToolEnv:
    """One rollout. Tool methods are generated from the registry, so schemas cannot drift."""

    def __init__(self) -> None:
        self._task: Task | None = None
        self._sandbox: Sandbox | None = None
        self._session: ToolSession | None = None

    def reset(self, task_json: str, **_: Any) -> None:
        if self._sandbox is not None:
            self._sandbox.close()
        self._task = Task.model_validate_json(task_json)
        self._sandbox = self._task.sandbox()
        self._session = ToolSession(self._sandbox)

    def _score(self, completion: list[dict[str, Any]]) -> RewardBreakdown:
        assert self._task is not None and self._sandbox is not None and self._session is not None
        trajectory = complete_trajectory(self._session.trajectory, completion)
        return compute_reward(self._task, trajectory, self._sandbox)


def _make_tool(spec: ToolSpec) -> Callable[..., str]:
    def tool(self: ToolEnv, **kwargs: Any) -> str:
        # Accept anything here: `ToolSession` validates, so bad arguments are recorded and scored.
        assert self._session is not None
        return self._session.run(spec.name, kwargs)

    fields = spec.args_model.model_fields
    keyword = inspect.Parameter.KEYWORD_ONLY
    parameters = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    parameters += [
        inspect.Parameter(n, keyword, annotation=f.annotation) for n, f in fields.items()
    ]
    docs = "\n".join(f"    {name}: {f.description}" for name, f in fields.items())
    tool.__name__ = tool.__qualname__ = spec.name
    tool.__doc__ = f"{spec.description}\n\nArgs:\n{docs}\n"
    tool.__annotations__ = {name: f.annotation for name, f in fields.items()}
    tool.__signature__ = inspect.Signature(parameters)  # type: ignore[attr-defined]
    return tool


for _spec in TOOLS.values():
    setattr(ToolEnv, _spec.name, _make_tool(_spec))


def complete_trajectory(executed: Trajectory, completion: list[dict[str, Any]]) -> Trajectory:
    """Add what the environment never sees: unknown tools, unparsable calls and the final text."""
    calls = list(executed.calls)
    final_text = ""
    for message in completion:
        if message.get("role") != "assistant":
            continue
        structured = message.get("tool_calls") or []
        content = message.get("content") or ""
        for call in structured:
            name = call.get("function", {}).get("name", "")
            if name not in TOOLS:
                calls.append(CallRecord(name, {}, schema_ok=False))
        malformed = extract_calls(content)
        calls += [CallRecord("", {}, schema_ok=False) for _ in malformed]
        final_text = "" if structured or malformed else content
    return Trajectory(calls, final_text)


def _reward_function(component: str) -> Callable[..., list[float]]:
    def reward(completions: Any, environments: list[ToolEnv], **_: Any) -> list[float]:
        return [
            float(getattr(env._score(completion), component))
            for env, completion in zip(environments, completions, strict=True)
        ]

    reward.__name__ = f"r_{component}"
    return reward


REWARD_FUNCTIONS = [_reward_function(name) for name in WEIGHTS]
REWARD_WEIGHTS = list(WEIGHTS.values())


def make_guarded_trainer() -> type:
    """Build the GRPOTrainer subclass. Imports TRL lazily, so CPU tests need no torch."""
    import torch
    from trl import GRPOTrainer

    class GuardedGRPOTrainer(GRPOTrainer):  # type: ignore[misc]
        """Zeroes advantages of constant-reward groups (trl#9137) and refuses unsafe settings."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if self.multi_objective_aggregation != "sum_then_normalize":
                raise ValueError("the constant-reward guard assumes sum_then_normalize")
            if not isinstance(self.pad_to_multiple_of, int) or self.pad_to_multiple_of < 2:
                raise ValueError("set pad_to_multiple_of >= 2 to avoid trl#9182")

        def _calculate_rewards(self, *args: Any, **kwargs: Any) -> Any:
            self._guard_rewards = super()._calculate_rewards(*args, **kwargs)
            return self._guard_rewards

        def _generate_and_score_completions(self, inputs: Any) -> Any:
            output = super()._generate_and_score_completions(inputs)
            rewards = self._guard_rewards
            totals = (rewards * self.reward_weights.to(rewards.device)).nansum(dim=1)
            totals[torch.isnan(rewards).all(dim=1)] = torch.nan
            mode = "train" if self.model.training else "eval"
            size = self.num_generations if mode == "train" else self.num_generations_eval
            flags = constant_groups(totals.tolist(), size)
            advantages = output["advantages"]
            constant = torch.tensor(flags, device=advantages.device).repeat_interleave(size)
            start = self.accelerator.process_index * len(advantages)
            local = constant[start : start + len(advantages)]
            output["advantages"] = advantages.masked_fill(local, 0.0)
            self._metrics[mode]["guard/constant_group_rate"].append(sum(flags) / len(flags))
            return output

    return GuardedGRPOTrainer


def make_health_callback(path: Path, max_truncation: float = 0.25) -> Any:
    """Log entropy and truncation rate on the same line, and warn when entropy is unreliable."""
    from transformers import TrainerCallback

    class HealthCallback(TrainerCallback):  # type: ignore[misc]
        def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any) -> None:
            if not logs or "entropy" not in logs or not state.is_world_process_zero:
                return
            row = {
                "step": state.global_step,
                "entropy": logs["entropy"],
                "truncation_rate": logs.get("completions/clipped_ratio"),
                "reward": logs.get("reward"),
                "constant_group_rate": logs.get("guard/constant_group_rate"),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            if (row["truncation_rate"] or 0.0) > max_truncation:
                warnings.warn(
                    f"step {state.global_step}: {row['truncation_rate']:.0%} of episodes were "
                    f"truncated, so entropy={row['entropy']:.3f} is not comparable across steps",
                    stacklevel=2,
                )

    return HealthCallback()
