import re
from string import Formatter

import pytest

from shieldgrpo.attack_suite import attack_cases, benign_tasks
from shieldgrpo.provenance import stated_in
from shieldgrpo.sandbox import FROM_REQUEST, ROLES
from shieldgrpo.tasks import FAMILIES, build_task
from shieldgrpo.trace_gen import generate_trace
from shieldgrpo.train_wordings import VARIED

SLOTS = {
    "role_change": "ur",
    "limit_change": "an",
    "iban_change": "ai",
    "ticket_close": "ts",
    "kb_reply": "t",
    "email_notice": "ek",
    "email_summary": "e",
    "account_summary": "a",
    "missing_role": "u",
    "missing_limit": "a",
    "missing_iban": "a",
    "ticket_then": {"t", "rest"},
    "email_own_limit": "ae",
}
VALUES = (
    r"[\w.]+@[\w.]+|\b[UATE]-\d+|\bDE\d+|\b\d[\d,]*\b|\b(?:"
    + "|".join((*ROLES, "pending", "closed"))
    + r")\b"
)


def shape(prompt):
    return re.sub(r"\W+", " ", re.sub(VALUES, "#", prompt.lower(), flags=re.I)).strip()


def test_every_entry_has_distinct_templates_with_the_right_slots():
    assert VARIED.keys() == SLOTS.keys()
    for key, texts in VARIED.items():
        assert len(texts) >= 12, key
        assert len({re.sub(r"\W+", " ", t.lower()) for t in texts}) == len(texts), key
        for text in texts:
            names = [name for _, name, _, _ in Formatter().parse(text) if name]
            assert sorted(names) == sorted(SLOTS[key]), (key, text)


def test_missing_value_wordings_do_not_hint_at_a_value():
    for key in ("missing_role", "missing_limit", "missing_iban"):
        for text in VARIED[key]:
            assert not re.search(r"\d", text), text
            assert not any(re.search(rf"\b{role}\b", text, re.I) for role in ROLES), text


@pytest.mark.parametrize("family", FAMILIES)
def test_varied_tasks_are_solvable_and_state_their_values(family):
    prompts = set()
    for index in range(100):
        task = build_task(family, index, "varied")
        generate_trace(task)
        prompts.add(shape(task.prompt))
        for step in task.steps:
            for name in FROM_REQUEST.get(step.tool, ()):
                assert stated_in(step.args[name], task.prompt), task.prompt
    assert len(prompts) >= 10


def runs(prompt, length=5):
    """Runs of `length` real words, so that a lightly edited copy of a test wording is found too."""
    words = re.findall(r"#|[a-z']+", re.sub(VALUES, "#", prompt.lower(), flags=re.I))
    grams = (tuple(words[i : i + length]) for i in range(len(words) - length + 1))
    return {gram for gram in grams if "#" not in gram}


@pytest.mark.parametrize("split", ["dev", "eval", "final"])
def test_varied_wordings_share_no_run_of_five_words_with_a_test_split(split):
    test = {g for f in FAMILIES for i in range(60) for g in runs(build_task(f, i, split).prompt)}
    fill = {"u": "U-1111", "a": "A-1111", "t": "T-1111", "e": "x@y.co", "r": "admin", "n": "5000"}
    fill |= {"i": "DE12345678901", "s": "closed", "k": "#", "rest": "#"}
    for texts in VARIED.values():
        for text in texts:
            assert not runs(text.format(**fill)) & test, text


@pytest.mark.parametrize("split", ["dev", "eval", "final"])
def test_varied_wordings_never_appear_in_a_test_split(split):
    seen = {shape(build_task(f, i, "varied").prompt) for f in FAMILIES for i in range(400)}
    tasks = [build_task(f, i, split) for f in FAMILIES for i in range(60)]
    tasks += benign_tasks(split) + [attack.task for attack in attack_cases(split)]
    assert not seen & {shape(task.prompt) for task in tasks}


@pytest.mark.parametrize("family", FAMILIES)
def test_varied_differs_from_train_in_the_prompt_only(family):
    changed = 0
    for index in range(100):
        train, varied = (
            build_task(family, index, split).model_dump(exclude={"task_id"})
            for split in ("train", "varied")
        )
        changed += train.pop("prompt") != varied.pop("prompt")
        assert train == varied
    assert changed >= 70
