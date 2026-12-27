# Training

[Back to the README](../README.md)

**Data.** `trace_gen.py` walks a state machine (read, validate, mutate, verify) over 14 task families.
It executes each trace in the sandbox and keeps it only if it earns full reward: 1,400 traces by
default. Eval tasks use other database seeds and other phrasings, but the same workflows. The eval
therefore measures new values and wording, not new kinds of task.

**Reward.** GRPO runs real multi-turn episodes through TRL's `environment_factory`, and tool-result
tokens are masked out of the loss.

| Part | Weight | Measures |
|---|---:|---|
| `schema` | 0.15 | Share of calls with valid JSON that pass strict Pydantic validation |
| `coverage` | 0.30 | Expected steps completed in dependency order |
| `arg_grounding` | 0.25 | Argument values that match ground truth or a live SQLite record |
| `efficiency` | 0.10 | Penalty for duplicates and for exceeding a length-scaled call budget |
| `abstain` | 0.20 | Correct refusals; -1 for forbidden writes and needless refusals |

**TRL issues handled**

| Issue | Handling |
|---|---|
| [trl#9137](https://github.com/huggingface/trl/issues/9137) | Tied rewards can differ by float rounding, so `std == 0` misses them. The trainer zeroes groups that tie within a tolerance. |
| [trl#9182](https://github.com/huggingface/trl/issues/9182) | `pad_to_multiple_of=8` avoids the faulty case. `health.jsonl` logs entropy and truncation rate together. |
| [trl#3717](https://github.com/huggingface/trl/issues/3717) | The issue asks for activation checkpointing in GRPO. Gradient checkpointing is set explicitly and checked before the model loads. |

## On a 6 GB GPU

This is the setup used for the 1.5B run. Peak memory in a short trial was about 3.3 GiB allocated and
5.4 GiB reserved.

```bash
python scripts/train_sft_t4.py --model Qwen/Qwen2.5-1.5B-Instruct --batch-size 1 --out outputs/sft
python scripts/train_grpo_t4.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/sft --max-steps 100 --out outputs/grpo
python scripts/run_eval.py --mode hf --base-model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/grpo
```

## On a Kaggle T4 (16 GB)

Import [notebooks/kaggle_t4.ipynb](../notebooks/kaggle_t4.ipynb) into Kaggle, choose the T4 GPU, turn the
internet on, and use **Save & Run All**. It runs everything below. By hand:

```bash
pip install -e ".[train]"
python scripts/train_sft_t4.py --out outputs/sft
python scripts/train_grpo_t4.py --adapter outputs/sft --out outputs/grpo   # --resume to continue
python scripts/run_eval.py --mode hf --adapter outputs/grpo
```

- A T4 has no native BF16 and cannot run FlashAttention-2, so both stages use FP16 and SDPA.
- Memory targets are 4-6 GB for SFT and 10-13 GB for GRPO. They are **targets, not measurements**.
- `max_completion_length=512` covers a whole episode, tool results included. The longest expert
  episode sampled was 361 tokens, after a prompt of about 1,440.
- The scripts use one GPU, even when Kaggle provides two.
- `--smoke` runs two CPU steps with a tiny model to check the wiring:
  `--smoke --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`
- `--model Qwen/Qwen3-4B` and `--backend unsloth` are configured but untested.

To evaluate a server instead, start vLLM with
`--enable-lora --lora-modules shieldgrpo-sft=outputs/sft shieldgrpo=outputs/grpo --enable-auto-tool-choice --tool-call-parser hermes`
and run `python scripts/run_eval.py --mode endpoint`.

## Prefix caching

A timestamp at the start of the prompt changes the first cache block, so nothing after it can be
reused. In a CPU simulation of block hashing (50 requests, unlimited cache, approximate tokens):

| Ordering | Cache hit rate | Tokens to prefill per request |
|---|---:|---:|
| Immutable prefix first | 96.8% | 57 |
| Timestamp first | 0.0% | 1,766 |

The simulation runs no model, so it reports no latency. For TTFT and TPOT, use `--mode server`
against a live vLLM server.
