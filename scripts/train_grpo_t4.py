"""Stage 2: multi-turn GRPO with programmatic rewards, for one 16 GB T4.

python scripts/train_grpo_t4.py --adapter outputs/sft --out outputs/grpo
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from shieldgrpo.trace_gen import generate_tasks, generate_trace
from shieldgrpo.train_config import (
    DEFAULT_MODEL,
    GROUP_SIZE,
    MAX_COMPLETION_LENGTH,
    check_t4_safe,
    cpu_smoke_overrides,
    grpo_kwargs,
)

SFT_INDEX_RANGE = 10_000  # GRPO tasks start here, so they never repeat an SFT task
ANSWER_MARGIN = 32


def build_dataset(tokenizer: Any, per_family: int) -> Any:
    """Prompts whose expert episode fits the completion budget. The rest would only be truncated."""
    from datasets import Dataset

    rows, dropped = [], 0
    for task in generate_tasks(per_family, start=SFT_INDEX_RANGE):
        transcript = generate_trace(task)
        prompt = task.messages()
        full = tokenizer.apply_chat_template(transcript, tokenize=False)
        head = tokenizer.apply_chat_template(prompt, tokenize=False)
        needed = len(tokenizer(full[len(head) :], add_special_tokens=False)["input_ids"])
        if needed + ANSWER_MARGIN > MAX_COMPLETION_LENGTH:
            dropped += 1
            continue
        rows.append({"prompt": prompt, "task_json": task.model_dump_json()})
    print(f"GRPO tasks: {len(rows)} kept, {dropped} dropped as longer than the completion budget")
    if not rows:
        raise SystemExit("no task fits the completion budget")
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None, help="SFT adapter to continue training")
    parser.add_argument("--out", default="outputs/grpo")
    parser.add_argument("--per-family", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--backend", choices=("hf", "unsloth"), default="hf")
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    parser.add_argument("--smoke", action="store_true", help="two CPU steps with a tiny model")
    args = parser.parse_args()
    # Kaggle offers two T4s. Both stages fit on one, and quantized models must not be split by
    # DataParallel. This has to be set before torch is imported.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    kwargs = {**grpo_kwargs(), "output_dir": args.out}
    if args.max_steps is not None:
        kwargs["max_steps"] = args.max_steps
    check_t4_safe(kwargs)
    if args.smoke:
        kwargs |= cpu_smoke_overrides(args.out)
        # The effective batch must hold one whole group.
        kwargs |= {"gradient_accumulation_steps": GROUP_SIZE, "max_completion_length": 48}

    if args.backend == "unsloth":
        import unsloth  # noqa: F401  (must be imported before trl to apply its patches)
    from trl import GRPOConfig

    from shieldgrpo.modeling import load_model_and_tokenizer, peak_vram
    from shieldgrpo.trl_integration import (
        REWARD_FUNCTIONS,
        REWARD_WEIGHTS,
        ToolEnv,
        make_guarded_trainer,
        make_health_callback,
    )

    model, tokenizer = load_model_and_tokenizer(
        args.model, args.backend, args.adapter, smoke=args.smoke
    )
    trainer = make_guarded_trainer()(
        model=model,
        args=GRPOConfig(reward_weights=REWARD_WEIGHTS, **kwargs),
        train_dataset=build_dataset(tokenizer, args.per_family),
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCTIONS,
        environment_factory=ToolEnv,
        callbacks=[make_health_callback(Path(args.out) / "health.jsonl")],
    )
    trainer.train(resume_from_checkpoint=args.resume or None)
    trainer.save_model(args.out)
    print(peak_vram())
    print(f"saved GRPO adapter to {args.out}")


if __name__ == "__main__":
    main()
