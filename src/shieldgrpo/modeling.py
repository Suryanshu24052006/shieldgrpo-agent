"""QLoRA model loading shared by both training stages. Needs the `train` extra."""

from __future__ import annotations

from typing import Any

from .train_config import ATTENTION, LORA, QUANTIZATION, SFT_MAX_LENGTH


def load_model_and_tokenizer(
    model_id: str, backend: str = "hf", adapter: str | None = None, smoke: bool = False
) -> tuple[Any, Any]:
    """Load the 4-bit base with a new LoRA adapter, or continue training an existing adapter."""
    if backend == "unsloth":
        return _load_unsloth(adapter or model_id, new_adapter=adapter is None)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
    # FP16 loss scaling cannot unscale FP16 gradients, so the trainable weights must be FP32.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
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
    return f"peak VRAM reserved: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB"
