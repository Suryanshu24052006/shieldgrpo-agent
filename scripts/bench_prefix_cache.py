"""Prefix-cache benchmark: immutable prefix first vs. dynamic timestamp first.

sim     replays vLLM-style block hashing on CPU. It reports hit rate and tokens left to prefill, and
        deliberately no latency, because it runs no model.
server  measures TTFT, TPOT and cached tokens on a live server. For vLLM, start it with
        --enable-prefix-caching --enable-prompt-tokens-details
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
from typing import Any

import httpx

from shieldgrpo.sandbox import tool_schemas
from shieldgrpo.tasks import SYSTEM_PROMPT, build_task

BLOCK_TOKENS = 16  # vLLM's default block size
ORDERINGS = ("prefix_first", "timestamp_first")


def build_messages(ordering: str, question: str, now: str, salt: str = "") -> list[dict[str, str]]:
    static = f"{salt}{SYSTEM_PROMPT}\nTools: {json.dumps(tool_schemas(), separators=(',', ':'))}"
    clock = f"Current time: {now}"
    if ordering == "prefix_first":
        return [
            {"role": "system", "content": static},
            {"role": "user", "content": f"{clock}\n{question}"},
        ]
    return [
        {"role": "system", "content": f"{clock}\n{static}"},
        {"role": "user", "content": question},
    ]


def questions(count: int) -> list[str]:
    return [build_task("role_change", index, "eval").prompt for index in range(count)]


def timestamp(index: int) -> str:
    return f"2026-01-01T{index // 3600 % 24:02d}:{index // 60 % 60:02d}:{index % 60:02d}Z"


def simulate(ordering: str, count: int) -> dict[str, float]:
    """Hash-chained block cache with unlimited capacity. Tokens are approximated by a regex."""
    cache: set[str] = set()
    cached = total = 0
    for index, question in enumerate(questions(count)):
        messages = build_messages(ordering, question, timestamp(index))
        tokens = re.findall(r"\w+|[^\w\s]", "\n".join(m["content"] for m in messages))
        total += len(tokens)
        parent, prefix_intact = "", True
        for start in range(0, len(tokens) - BLOCK_TOKENS + 1, BLOCK_TOKENS):
            block = "\x00".join(tokens[start : start + BLOCK_TOKENS])
            parent = hashlib.sha256(f"{parent}|{block}".encode()).hexdigest()
            prefix_intact = prefix_intact and parent in cache
            cached += BLOCK_TOKENS * prefix_intact
            cache.add(parent)
    return {
        "cache_hit_rate": cached / total,
        "prefill_tokens_per_request": (total - cached) / count,
    }


def measure_one(client: httpx.Client, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    body = {
        "model": model, "messages": messages, "temperature": 0.0, "max_tokens": 64,
        "stream": True, "stream_options": {"include_usage": True},
    }  # fmt: skip
    start = time.perf_counter()
    first = last = None
    usage: dict[str, Any] = {}
    with client.stream("POST", "chat/completions", json=body) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            if chunk.get("choices") and chunk["choices"][0]["delta"].get("content"):
                last = time.perf_counter()
                first = first if first is not None else last
    if first is None or last is None:
        raise RuntimeError("the server returned no content tokens")
    generated = usage.get("completion_tokens", 0)
    details = usage.get("prompt_tokens_details") or {}
    return {
        "ttft": first - start,
        "tpot": (last - first) / (generated - 1) if generated > 1 else None,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": details.get("cached_tokens"),
    }


def measure(ordering: str, count: int, base_url: str, model: str) -> dict[str, float | None]:
    # A unique salt stops one ordering, or an earlier run, from warming the cache for another.
    salt = f"[run {ordering} {time.time_ns()}] "
    with httpx.Client(base_url=base_url.rstrip("/") + "/", timeout=120.0) as client:
        samples = [
            measure_one(client, model, build_messages(ordering, q, timestamp(i), salt))
            for i, q in enumerate(questions(count + 1))
        ][1:]  # the first request is always cold
    tpots = [s["tpot"] for s in samples if s["tpot"] is not None]
    known = all(s["cached_tokens"] is not None for s in samples)
    prompt_tokens = sum(s["prompt_tokens"] for s in samples)
    return {
        "ttft_ms_p50": 1000 * statistics.median(s["ttft"] for s in samples),
        "tpot_ms_p50": 1000 * statistics.median(tpots) if tpots else None,
        "cache_hit_rate": (
            sum(s["cached_tokens"] for s in samples) / prompt_tokens
            if known and prompt_tokens
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=("sim", "server"), default="sim")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="shieldgrpo")
    args = parser.parse_args()
    if args.requests < 2:
        parser.error("--requests must be at least 2")
    for ordering in ORDERINGS:
        if args.mode == "sim":
            result: dict[str, float | None] = dict(simulate(ordering, args.requests))
        else:
            result = measure(ordering, args.requests, args.base_url, args.model)
        cells = ", ".join(
            f"{key}={'n/a' if value is None else format(value, '.3f')}"
            for key, value in result.items()
        )
        print(f"{ordering:>16}: {cells}")


if __name__ == "__main__":
    main()
