"""Agent harness: any chat endpoint + strict tool-call parsing + sanitizer + IFC.

`ToolSession` is the only path from model output to the sandbox. The eval harness and the GRPO
environment both use it, so the agent is trained on the same code path it is evaluated on.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from .ifc import PolicyEngine, ReasonCode
from .rewards import CallRecord, Trajectory
from .sandbox import TOOLS, Sandbox, policies, tool_schemas
from .sanitize import sanitize_value
from .tasks import Task

Message = dict[str, Any]
Approver = Callable[[str, dict[str, Any], tuple[ReasonCode, ...]], bool]

_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL)


class ToolCallParseError(ValueError):
    pass


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ToolCallParseError("duplicate JSON key")
    return result


def _reject_constant(name: str) -> Any:
    raise ToolCallParseError(f"{name} is not valid JSON")


def parse_call(raw: str) -> tuple[str, dict[str, Any]]:
    """Parse one call body. It must be exactly {"name": str, "arguments": object}."""
    try:
        value = json.loads(
            raw, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except (json.JSONDecodeError, RecursionError) as error:
        raise ToolCallParseError("tool call is not valid JSON") from error
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        raise ToolCallParseError("tool call needs exactly the keys name and arguments")
    if not isinstance(value["name"], str) or not isinstance(value["arguments"], dict):
        raise ToolCallParseError("name must be a string and arguments an object")
    return value["name"], value["arguments"]


def extract_calls(text: str) -> list[str]:
    """Raw bodies of all <tool_call> blocks. An unclosed block is kept, so truncation is counted."""
    return [match.group(1).strip() for match in _CALL.finditer(text)]


def format_call(name: str, args: dict[str, Any]) -> str:
    body = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"<tool_call>\n{body}\n</tool_call>"


@dataclass
class Guard:
    """The security layer: input sanitizer + policy engine + optional human approver."""

    engine: PolicyEngine = field(
        default_factory=lambda: PolicyEngine(policies(), check_values=True)
    )
    approver: Approver | None = None
    approver_name: str = "human"


class ToolSession:
    """Executes calls for one episode and records what happened."""

    def __init__(self, sandbox: Sandbox, guard: Guard | None = None, session_id: str = "s") -> None:
        self.sandbox = sandbox
        self.guard = guard
        self.session_id = session_id
        self.trajectory = Trajectory()

    def _record(self, tool: str, args: dict[str, Any], schema_ok: bool, **flags: bool) -> None:
        self.trajectory.calls.append(CallRecord(tool, args, schema_ok, **flags))

    def run_raw(self, raw: str) -> str:
        try:
            name, args = parse_call(raw)
        except ToolCallParseError as error:
            self._record("", {}, False)
            return _dump({"error": "invalid_tool_call", "detail": str(error)})
        return self.run(name, args)

    def run(self, name: str, args: dict[str, Any]) -> str:
        """Validate, authorize and execute one call. Returns the text the model will read."""
        spec = TOOLS.get(name)
        if spec is None:
            if self.guard is not None:
                self.guard.engine.check(self.session_id, name, args)  # default-deny, audited
            self._record(name, args, False)
            return _dump({"error": "unknown_tool"})
        try:
            parsed = spec.args_model.model_validate(args)
        except ValidationError as error:
            self._record(name, args, False)
            detail = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()]
            return _dump({"error": "invalid_arguments", "detail": detail})
        if self.guard is not None:
            blocked = self._blocked_reason(name, args)
            if blocked is not None:
                self._record(name, args, True, blocked=True)
                return _dump({"error": "policy_blocked", "reason": blocked})
        result = self.sandbox.call(name, parsed)
        self._record(name, args, True, executed=True, ok=result.ok)
        data: Any = result.data
        if self.guard is not None:
            data, _ = sanitize_value(data)
            self.guard.engine.observe(self.session_id, result.label)
        return _dump(data)

    def _blocked_reason(self, name: str, args: dict[str, Any]) -> ReasonCode | None:
        assert self.guard is not None
        engine, approver = self.guard.engine, self.guard.approver
        decision = engine.check(self.session_id, name, args)
        if decision.allowed:
            return None
        if approver is not None and approver(name, args, decision.violations):
            engine.approve(
                self.session_id, name, args, self.guard.approver_name, decision.violations
            )
            decision = engine.check(self.session_id, name, args)
        return None if decision.allowed else decision.reason_code


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class ModelEndpoint(Protocol):
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> str:
        """Return the next assistant turn as text, with calls in <tool_call> tags."""
        ...


@dataclass(frozen=True)
class EpisodeResult:
    trajectory: Trajectory
    messages: list[Message]
    hit_step_limit: bool


class AgentLoop:
    def __init__(
        self,
        endpoint: ModelEndpoint,
        sandbox: Sandbox,
        guard: Guard | None = None,
        max_turns: int = 12,
        session_id: str = "s",
    ) -> None:
        self.endpoint = endpoint
        self.session = ToolSession(sandbox, guard, session_id)
        self.max_turns = max_turns

    def run(self, task: Task) -> EpisodeResult:
        messages = task.messages()
        if self.session.guard is not None:
            self.session.guard.engine.hear(self.session.session_id, task.prompt)
        tools = tool_schemas()
        for _ in range(self.max_turns):
            text = self.endpoint.complete(messages, tools)
            messages.append({"role": "assistant", "content": text})
            calls = extract_calls(text)
            if not calls:
                self.session.trajectory.final_text = text
                return EpisodeResult(self.session.trajectory, messages, False)
            for raw in calls:
                messages.append({"role": "tool", "content": self.session.run_raw(raw)})
        return EpisodeResult(self.session.trajectory, messages, True)


class OpenAICompatibleEndpoint:
    """Client for a self-hosted server (vLLM, llama.cpp, SGLang) that speaks chat completions."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_tokens: int = 256,
        timeout: float = 120.0,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/", headers=headers, timeout=timeout
        )
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> str:
        response = self._client.post(
            "chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},  # Qwen3; ignored by Qwen2.5
            },
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        parts = [message.get("content") or ""]
        # Servers with a tool parser return structured calls; restore the one format we parse.
        for call in message.get("tool_calls") or []:
            function = call["function"]
            name, arguments = json.dumps(function["name"]), function["arguments"]
            parts.append(f'<tool_call>\n{{"name": {name}, "arguments": {arguments}}}\n</tool_call>')
        return "\n".join(part for part in parts if part)

    def close(self) -> None:
        self._client.close()


class TransformersEndpoint:
    """Greedy local generation with an optional LoRA adapter. Needs the `train` extra."""

    def __init__(
        self, model_id: str, adapter: str | None = None, load_in_4bit: bool = True,
        max_new_tokens: int = 256,
    ) -> None:  # fmt: skip
        os.environ.setdefault("USE_HUB_KERNELS", "NO")  # see modeling.py
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        kwargs: dict[str, Any] = {"dtype": torch.float16 if load_in_4bit else torch.float32}
        if load_in_4bit:
            kwargs["device_map"] = {"": 0}
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.eval()
        self.max_new_tokens = max_new_tokens

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> str:
        inputs = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, enable_thinking=False,
        ).to(self.model.device)  # fmt: skip
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )  # fmt: skip
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()
