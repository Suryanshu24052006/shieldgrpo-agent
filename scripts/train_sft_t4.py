"""Stage 1: QLoRA SFT cold start on verified traces, for one 16 GB T4.

python scripts/train_sft_t4.py --out outputs/sft
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from shieldgrpo.trace_gen import generate_dataset
from shieldgrpo.train_config import DEFAULT_MODEL, check_t4_safe, cpu_smoke_overrides, sft_kwargs


def build_dataset(per_family: int, varied: bool = False) -> Any:
    from datasets import Dataset

    rows = [
        {"messages": row["messages"], "tools": row["tools"]}
        for row in generate_dataset(per_family, split="varied" if varied else "train")
    ]
    # Arguments and schemas differ per tool. Plain Arrow structs would fill the gaps with nulls and
    # teach the model to emit them, so store these columns as JSON.
    return Dataset.from_list(rows, on_mixed_types="use_json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="outputs/sft")
    parser.add_argument("--per-family", type=int, default=100, help="14 families; 100 = 1,400 rows")
    parser.add_argument("--varied", action="store_true", help="many more wordings per family")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4), default=2, help="1 for 6 GB")
    parser.add_argument("--max-steps", type=int, default=-1, help="short timing runs")
    parser.add_argument("--backend", choices=("hf", "unsloth"), default="hf")
    parser.add_argument("--smoke", action="store_true", help="two CPU steps with a tiny model")
    args = parser.parse_args()
    # Kaggle offers two T4s. Both stages fit on one, and quantized models must not be split by
    # DataParallel. This has to be set before torch is imported.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    kwargs = {**sft_kwargs(), "output_dir": args.out, "max_steps": args.max_steps}
    # Change memory use only: the effective batch stays at 16.
    kwargs["per_device_train_batch_size"] = args.batch_size
    kwargs["gradient_accumulation_steps"] = 16 // args.batch_size
    check_t4_safe(kwargs)
    if args.smoke:
        kwargs |= cpu_smoke_overrides(args.out)

    if args.backend == "unsloth":
        import unsloth  # noqa: F401  (must be imported before trl to apply its patches)
    from trl import SFTConfig, SFTTrainer

    from shieldgrpo.modeling import load_model_and_tokenizer, peak_vram

    model, tokenizer = load_model_and_tokenizer(args.model, args.backend, smoke=args.smoke)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**kwargs),
        train_dataset=build_dataset(args.per_family, args.varied),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.out)
    print(peak_vram())
    print(f"saved SFT adapter to {args.out}")


if __name__ == "__main__":
    main()
