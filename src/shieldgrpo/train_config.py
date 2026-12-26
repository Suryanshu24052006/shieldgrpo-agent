"""Training settings for one 16 GB NVIDIA T4, as plain data so CPU tests can check them.

A T4 (Turing, compute capability 7.5) has no native BF16 and cannot run FlashAttention-2, so both
stages use FP16 and SDPA. TRL turns `bf16` on by default when `fp16` is unset, hence both are set.
"""

from __future__ import annotations

from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
SUPPORTED_MODELS = (DEFAULT_MODEL, "Qwen/Qwen3-4B")
ATTENTION = "sdpa"
SFT_MAX_LENGTH = 2560
GROUP_SIZE = 4
MAX_COMPLETION_LENGTH = 512

LORA: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,  # Unsloth's fast path needs 0
    "bias": "none",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ],
}  # fmt: skip

QUANTIZATION: dict[str, Any] = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "float16",
}

_T4: dict[str, Any] = {
    "fp16": True,
    "bf16": False,
    "gradient_checkpointing": True,  # explicit on purpose: see trl#3717
    "optim": "adamw_bnb_8bit",
    "report_to": "none",
    "seed": 7,
}


def sft_kwargs() -> dict[str, Any]:
    return {
        **_T4,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": 1,
        "learning_rate": 2e-4,
        "warmup_steps": 5,
        "logging_steps": 5,
        "save_strategy": "epoch",
        "max_length": SFT_MAX_LENGTH,
        "packing": False,
        "assistant_only_loss": True,
    }


def grpo_kwargs() -> dict[str, Any]:
    return {
        **_T4,
        # One completion per micro-batch bounds the backward pass. Eight accumulated micro-batches
        # hold two prompt groups of four.
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 2 * GROUP_SIZE,
        "num_generations": GROUP_SIZE,
        "max_completion_length": MAX_COMPLETION_LENGTH,  # whole episode, tool results included
        "max_tool_calling_iterations": 8,
        "max_steps": 200,
        "learning_rate": 5e-6,
        "max_grad_norm": 0.2,
        "temperature": 0.9,
        "top_p": 0.95,
        "beta": 0.0,
        "scale_rewards": "group",
        "multi_objective_aggregation": "sum_then_normalize",
        "mask_truncated_completions": False,  # truncated episodes must earn their low reward
        "pad_to_multiple_of": 8,  # avoids the one-column batches that trigger trl#9182
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": 25,
        "save_total_limit": 3,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def cpu_smoke_overrides(output_dir: str) -> dict[str, Any]:
    """Two tiny CPU steps: proves the pipeline is wired correctly, nothing about quality."""
    return {
        "output_dir": output_dir,
        "use_cpu": True,
        "fp16": False,
        "optim": "adamw_torch",
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": 2,
        "save_strategy": "no",
        "logging_steps": 1,
    }


def check_t4_safe(kwargs: dict[str, Any], attention: str = ATTENTION) -> None:
    """Fail before a model download instead of mid-run."""
    if kwargs.get("bf16") is not False or kwargs.get("fp16") is not True:
        raise ValueError("T4 needs fp16=True and an explicit bf16=False")
    if attention == "flash_attention_2":
        raise ValueError("FlashAttention-2 does not run on a T4")
    if kwargs.get("gradient_checkpointing") is not True:
        raise ValueError("16 GB runs need gradient_checkpointing=True")
