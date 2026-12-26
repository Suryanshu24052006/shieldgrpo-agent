"""QLoRA model loading shared by both training stages. Needs the `train` extra."""

from __future__ import annotations

import os
from typing import Any

from .train_config import ATTENTION, LORA, QUANTIZATION, SFT_MAX_LENGTH


def load_model_and_tokenizer(
    model_id: str, backend: str = "hf", adapter: str | None = None, smoke: bool = False
) -> tuple[Any, Any]:
    """Load the 4-bit base with a new LoRA adapter, or continue training an existing adapter."""
    if backend == "unsloth":
        return _load_unsloth(adapter or model_id, new_adapter=adapter is None)

    # Hub kernels are optional code fetched at run time. They need triton, which Windows lacks.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if torch.cuda.is_available():
        # Varying sequence lengths fragment the cache. Without a cap, Windows spills it into system
        # RAM and training slows down; with one, PyTorch frees cached blocks first.
        torch.cuda.set_per_process_memory_fraction(0.9)
    kwargs: dict[str, Any] = {"attn_implementation": ATTENTION}
    if smoke:
        kwargs["dtype"] = torch.float32
    else:
        kwargs |= {
            "dtype": torch.float16,
            "device_map": {"": 0},
            "quantization_config": BitsAndBytesConfig(**QUANTIZATION),
        }
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not smoke:
        # `prepare_model_for_kbit_training` is skipped on purpose: it makes embeddings and norms
        # FP32, which costs memory and breaks FP16 generation. PEFT freezes the base weights itself.
        torch.cuda.empty_cache()  # loading leaves unquantized shards in the allocator's cache
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    # FP16 loss scaling cannot unscale FP16 gradients, so the trainable weights must be FP32.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    print(f"after load: {peak_vram()}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return model, AutoTokenizer.from_pretrained(model_id)


def _load_unsloth(source: str, new_adapter: bool) -> tuple[Any, Any]:
    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        source, max_seq_length=SFT_MAX_LENGTH, dtype=torch.float16, load_in_4bit=True
    )
    if new_adapter:
        model = FastLanguageModel.get_peft_model(
            model, use_gradient_checkpointing="unsloth", random_state=7, **LORA
        )
    return model, tokenizer


def peak_vram() -> str:
    import torch

    if not torch.cuda.is_available():
        return "peak VRAM: no GPU"
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    return f"peak VRAM: {allocated / 2**30:.2f} GiB allocated, {reserved / 2**30:.2f} GiB reserved"
