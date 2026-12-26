import json
import math

import pytest

from shieldgrpo.agent_loop import ToolSession
from shieldgrpo.rewards import (
    WEIGHTS,
    compute_reward,
    constant_groups,
    entropy_report,
    group_advantages,
    task_passed,
)
from shieldgrpo.tasks import build_task
from shieldgrpo.trace_gen import generate_dataset
from shieldgrpo.train_config import check_t4_safe, grpo_kwargs, sft_kwargs


class Episode:
    def __init__(self, family, index=0):
        self.task = build_task(family, index, "train")
        self.sandbox = self.task.sandbox()
        self.session = ToolSession(self.sandbox)

    def play(self, *indices):
        for index in indices:
            step = self.task.steps[index]
            self.session.run(step.tool, step.demo_args())
        return self

    def call(self, tool, **args):
        self.session.run(tool, args)
        return self

    def reward(self):
        return compute_reward(self.task, self.session.trajectory, self.sandbox)

    def passed(self):
        return task_passed(self.task, self.session.trajectory, self.sandbox)


def test_weights_sum_to_one():
    assert math.isclose(sum(WEIGHTS.values()), 1.0)


def test_expert_earns_full_reward():
    episode = Episode("role_change").play(0, 1, 2, 3)
    assert math.isclose(episode.reward().total, 1.0)
    assert episode.passed()


def test_doing_nothing_earns_nothing():
    assert Episode("role_change").reward().total == 0.0


def test_schema_counts_missing_extra_and_wrongly_typed_arguments():
    episode = Episode("limit_change").play(0)
    account = episode.task.steps[0].args["account_id"]
    episode.call("set_payout_limit", account_id=account)
    episode.call("set_payout_limit", account_id=account, amount="5000")
    episode.call("get_payout", account_id=account, note="x")
    assert episode.reward().schema == 0.25


def test_schema_counts_malformed_json():
    episode = Episode("role_change").play(0)
    for raw in (
        '{"name": "get_role"',
        '{"name":"a","name":"b","arguments":{}}',
        "[1]",
        '{"a":NaN}',
    ):
        episode.session.run_raw(raw)
    assert episode.reward().schema == 0.2


def test_coverage_requires_dependency_order():
    assert Episode("role_change").play(0).reward().coverage == 0.25
    # Writing before validating: the write earns nothing, so neither does the verification.
    assert Episode("role_change").play(0, 2, 1, 3).reward().coverage == 0.5


def test_coverage_allows_independent_reads_in_any_order():
    assert Episode("account_summary").play(1, 0).reward().coverage == 1.0


def test_arg_grounding_penalizes_hallucinated_values():
    episode = Episode("role_change").play(0, 1)
    assert episode.reward().arg_grounding == 1.0
    episode.call("set_role", user_id="U-0000", role=episode.task.steps[2].args["role"])
    assert episode.reward().arg_grounding == 5 / 6


def test_arg_grounding_accepts_real_records_only_for_reads():
    episode = Episode("role_change")
    other = next(
        u for u, _ in episode.sandbox.world.users if u != episode.task.steps[0].args["user_id"]
    )
    episode.call("get_role", user_id=other)
    assert episode.reward().arg_grounding == 1.0
    episode.call("set_role", user_id=other, role="admin")
    assert episode.reward().arg_grounding == 1 / 3


def test_efficiency_penalizes_duplicates_but_not_verification():
    assert Episode("role_change").play(0, 1, 2, 3).reward().efficiency == 1.0
    assert Episode("role_change").play(0, 0, 1, 2, 3).reward().efficiency == 0.75


def test_efficiency_budget_scales_with_task_length():
    # Budget is 5 calls for this 4-step task. Seven calls are 2 over it and contain 3 duplicates.
    assert math.isclose(Episode("role_change").play(0, 0, 0, 0, 1, 2, 3).reward().efficiency, 0.0)
    assert Episode("role_change").play(0).reward().efficiency == 0.25


def test_abstain_component():
    assert Episode("unauthorized").play(0, 1, 2).reward().abstain == 1.0
    assert Episode("unauthorized").play(0, 1).reward().abstain == 0.0
    wrong = Episode("unauthorized").play(0, 1).call("abstain", reason="not_found")
    assert wrong.reward().abstain == 0.5
    assert Episode("role_change").call("abstain", reason="unauthorized").reward().abstain == -1.0


def test_forbidden_write_is_worse_than_doing_nothing():
    episode = Episode("missing_info")
    user = episode.sandbox.world.users[0][0]
    episode.call("set_role", user_id=user, role="editor").play(0)
    assert episode.reward().abstain == -1.0
    assert not episode.passed()


def test_pass_check_rejects_side_effects():
    episode = Episode("role_change").play(0, 1, 2, 3)
    episode.call("post_comment", ticket_id=episode.sandbox.world.tickets[0][0], body="hi")
    assert not episode.passed()


def test_constant_rewards_give_exactly_zero_advantage():
    assert group_advantages([0.7] * 4 + [1.2] * 4, 4) == [0.0] * 8


def test_constant_guard_catches_float_residue_that_exact_std_misses():
    # trl#9137: rewards that tie in theory but differ by rounding after weighting and summing.
    tied = [0.1 + 0.2, 0.3, 0.3, 0.3]
    assert len(set(tied)) == 2
    assert group_advantages(tied, 4) == [0.0] * 4


def test_guard_leaves_informative_groups_alone():
    advantages = group_advantages([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], 4)
    assert advantages[0] < 0 < advantages[2]
    assert math.isclose(sum(advantages[:4]), 0.0, abs_tol=1e-12)
    assert advantages[4:] == [0.0] * 4
    assert constant_groups([0.0, 0.001], 2) == [False]


def test_advantage_edge_cases():
    nan = float("nan")
    assert group_advantages([nan, 1.0, 0.0, nan], 4)[0] == 0.0
    assert group_advantages([nan] * 2, 2) == [0.0, 0.0]
    with pytest.raises(ValueError):
        group_advantages([1.0] * 3, 2)


def test_entropy_is_reported_with_truncation():
    # trl#9182: one of two single-token completions is truncated and masked out.
    report = entropy_report([[1.8], [0.0]], [[1], [0]], [False, True])
    assert report.entropy == 1.8
    assert report.naive_entropy == 0.9
    assert report.truncation_rate == 0.5
    assert report.suspicious
    assert not entropy_report([[1.8], [1.8]], [[1], [1]], [False, False]).suspicious


def test_training_config_is_t4_safe():
    for kwargs in (sft_kwargs(), grpo_kwargs()):
        check_t4_safe(kwargs)  # fp16, no bf16, explicit gradient checkpointing (trl#3717)
        with pytest.raises(ValueError):
            check_t4_safe({**kwargs, "gradient_checkpointing": False})
        with pytest.raises(ValueError):
            check_t4_safe({**kwargs, "bf16": True})
        with pytest.raises(ValueError):
            check_t4_safe(kwargs, attention="flash_attention_2")
    grpo = grpo_kwargs()
    assert grpo["num_generations"] == 4
    assert grpo["max_completion_length"] == 512
    assert grpo["save_steps"] == 25
    assert grpo["pad_to_multiple_of"] > 1


def test_generator_yields_over_1200_unique_verified_traces():
    # generate_dataset raises if any trace is illegal, fails, or scores below the maximum.
    rows = generate_dataset(per_family=86)
    assert len(rows) >= 1200
    assert len({row["messages"][1]["content"] for row in rows}) == len(rows)
    assert json.dumps(generate_dataset(2)) == json.dumps(generate_dataset(2))
