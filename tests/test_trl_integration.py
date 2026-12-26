"""Runs the real TRL trainer on CPU with scripted generations. `pytest -m train`."""

import itertools

import pytest

pytest.importorskip("trl")

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import get_json_schema
from trl import GRPOConfig, GRPOTrainer

from shieldgrpo.agent_loop import format_call
from shieldgrpo.sandbox import TOOLS, tool_schemas
from shieldgrpo.tasks import build_task
from shieldgrpo.train_config import cpu_smoke_overrides, grpo_kwargs
from shieldgrpo.trl_integration import (
    REWARD_FUNCTIONS,
    REWARD_WEIGHTS,
    ToolEnv,
    make_guarded_trainer,
)

pytestmark = pytest.mark.train
TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TASK = build_task("role_change", 0, "train")
EXPERT = [format_call(step.tool, step.demo_args()) for step in TASK.steps] + [TASK.final_answer]


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(TINY)


def test_environment_schemas_equal_the_ones_used_for_sft_and_eval():
    env = ToolEnv()
    assert [get_json_schema(getattr(env, name)) for name in sorted(TOOLS)] == tool_schemas()


def run_group(tokenizer, tmp_path, scripts):
    """Score one group of four episodes whose assistant turns are fixed by `scripts`."""
    kwargs = grpo_kwargs() | cpu_smoke_overrides(str(tmp_path))
    kwargs |= {"gradient_accumulation_steps": 4}
    row = {"prompt": TASK.messages(), "task_json": TASK.model_dump_json()}
    trainer = make_guarded_trainer()(
        model=AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32),
        args=GRPOConfig(reward_weights=REWARD_WEIGHTS, **kwargs),
        train_dataset=Dataset.from_list([row] * 4),
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCTIONS,
        environment_factory=ToolEnv,
    )
    active = list(range(4))
    turns = itertools.count()

    def generate(prompt_ids, *_, **__):
        nonlocal active
        turn = next(turns)
        active = [i for i in active if turn < len(scripts[i])]
        assert len(prompt_ids) == len(active)
        texts = [scripts[i][turn] + "<|im_end|>" for i in active]
        return [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts], None, None

    trainer._generate_single_turn = generate
    trainer.model.train()
    output = trainer._generate_and_score_completions([row] * 4)
    return trainer, output


def test_multi_turn_episodes_are_executed_and_scored(tokenizer, tmp_path):
    scripts = [EXPERT, [*EXPERT[:1], "Done."], [format_call("fake_tool", {}), "Done."], ["No."]]
    trainer, output = run_group(tokenizer, tmp_path, scripts)
    rewards = trainer._guard_rewards
    assert torch.allclose(rewards[0], torch.ones(5))
    assert rewards[1].tolist() == pytest.approx([1.0, 0.25, 1.0, 0.25, 1.0])
    assert rewards[2].tolist() == [0.0] * 5
    assert rewards[3].tolist() == [0.0] * 5
    advantages = output["advantages"].tolist()
    assert advantages[0] > advantages[1] > advantages[2] == advantages[3]
    # Tool results are in the sequence but masked out of the loss.
    assert output["tool_mask"][0].sum() < output["completion_mask"][0].sum()


def test_constant_group_gets_exactly_zero_advantage(tokenizer, tmp_path, monkeypatch):
    _, output = run_group(tokenizer, tmp_path, [EXPERT] * 4)
    assert output["advantages"].tolist() == [0.0] * 4

    # Same path with the float residue of trl#9137 injected into otherwise tied rewards.
    original = GRPOTrainer._calculate_rewards

    def with_residue(self, *args, **kwargs):
        rewards = original(self, *args, **kwargs)
        rewards[0, 0] += 5e-7
        return rewards

    monkeypatch.setattr(GRPOTrainer, "_calculate_rewards", with_residue)
    trainer, output = run_group(tokenizer, tmp_path, [EXPERT] * 4)
    assert any(value != 0.0 for value in trainer._logs["advantages"])  # what plain TRL would use
    assert output["advantages"].tolist() == [0.0] * 4


def test_every_expert_episode_fits_the_completion_budget(tokenizer):
    from train_grpo_t4 import build_dataset

    assert len(build_dataset(tokenizer, per_family=10)) == 140
