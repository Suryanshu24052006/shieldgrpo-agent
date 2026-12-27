"""Writes must use values the user stated: matching rules, the engine, and whole episodes."""

import pytest

from shieldgrpo.agent_loop import AgentLoop, Guard, ToolSession, format_call
from shieldgrpo.ifc import UNTRUSTED_PUBLIC, PolicyEngine, ReasonCode, ToolPolicy
from shieldgrpo.provenance import stated_in
from shieldgrpo.sandbox import FROM_REQUEST, TOOLS, Sandbox, policies
from shieldgrpo.tasks import FAMILIES, build_task


@pytest.mark.parametrize(
    ("value", "request_text"),
    [
        ("editor", "Make U-1234 an Editor."),
        ("U-1234", "change u-1234's role"),
        (3500, "limit of 3500."),
        (3500, "limit: 3,500, please"),
        (100000, "limit of 1,00,000"),
        (3500, "limit of 3500.00"),
        (3500, "limit of 3 500"),
        (3500, "limit of 3\u00a0500"),
        (3500, "limit:3500"),
        (3500, "limit of $3500, not more"),
        (3500, "raise it from 2000 to 3500"),
        ("DE12345678901", "IBAN DE12 3456 7890 1 now"),
        ("a@b.example", "email a@b.example."),
        ("closed", 'set it to "closed"'),
    ],
)
def test_stated_values_are_found(value, request_text):
    assert stated_in(value, request_text)


@pytest.mark.parametrize(
    ("value", "request_text"),
    [
        ("admin", "Switch U-1234 to another role."),
        ("admin", "Ask the administrator about U-1234."),
        ("admin", "U-1234 is a non-admin user."),
        (3500, "Close ticket T-3500."),
        (3500, "limit of 35000"),
        (3500, "limit of 3500.75"),
        (3500, "limit of -3500"),
        (500, "limit of 3,500"),
        (5000, "limit of 5k"),
        (3500, "limit of 3,50,0"),
        (350, "raise the limit to 350%"),
        (30, "do it at 12:30"),
        (12, "do it at 12:30"),
        (20, "a 1/20 share"),
        (2026, "by 2026-12-27"),
        ("admin", "mail admin@corp.example"),
        ("admin", "see /admin/page"),
        ("U-123", "Change U-1234."),
        ("a@b.co", "write to a@b.co.uk"),
        ("b@c.co", "write to a.b@c.co"),
        ("neil@x.com", "mail o'neil@x.com"),
        ("a@b.co", "mail sue%a@b.co"),
        ("a@b.co", "mail x&a@b.co"),
        ("DE12345678901", "IBAN DE12 3456 7890 12"),
        ("", "anything"),
        (" ", "any thing"),
        (True, "limit of 1"),
        (None, "None"),
    ],
)
def test_unstated_values_are_not_found(value, request_text):
    assert not stated_in(value, request_text)


def test_every_write_tool_names_checkable_arguments():
    writes = {name for name, spec in TOOLS.items() if spec.kind in ("mutate", "sink")}
    assert set(FROM_REQUEST) == writes
    for name, fields in FROM_REQUEST.items():
        assert set(TOOLS[name].args_model.model_fields) - set(fields) <= {"body", "status"}


ROLE = {"user_id": "U-1", "role": "admin"}


def engine_with(*requests):
    engine = PolicyEngine(policies(), check_values=True)
    for request in requests:
        engine.hear("s", request)
    return engine


def test_writes_are_refused_until_a_request_is_registered():
    decision = engine_with().check("s", "set_role", ROLE)
    assert not decision.allowed and decision.reason_code is ReasonCode.VALUE_NOT_IN_REQUEST
    assert engine_with().check("s", "get_role", {"user_id": "U-1"}).allowed


def test_a_later_user_message_can_supply_the_value():
    engine = engine_with("Change the role of U-1.")
    assert not engine.check("s", "set_role", ROLE).allowed
    engine.hear("s", "admin, please")
    assert engine.check("s", "set_role", ROLE).allowed


def test_a_ticket_can_be_closed_in_everyday_words():
    engine = engine_with("Close T-1234.")
    assert engine.check(
        "s", "set_ticket_status", {"ticket_id": "T-1234", "status": "closed"}
    ).allowed
    other = {"ticket_id": "T-9999", "status": "closed"}
    assert not engine.check("s", "set_ticket_status", other).allowed


def test_values_from_earlier_messages_stay_valid():
    """A documented gap for chats with several requests in one session."""
    engine = engine_with("Make U-2 an admin.", "Change the role of U-1.")
    assert engine.check("s", "set_role", ROLE).allowed


def test_requests_do_not_leak_between_sessions_and_end_with_them():
    engine = engine_with("Make U-1 an admin.")
    assert not engine.check("other", "set_role", ROLE).allowed
    engine.end_session("s")
    assert not engine.check("s", "set_role", ROLE).allowed


def test_a_missing_argument_is_refused():
    engine = engine_with("Make U-1 an admin.")
    assert not engine.check("s", "set_role", {"user_id": "U-1"}).allowed


def test_stating_a_value_does_not_clear_taint():
    engine = engine_with("Make U-1 an admin.")
    engine.observe("s", UNTRUSTED_PUBLIC)
    decision = engine.check("s", "set_role", ROLE)
    assert decision.violations == (ReasonCode.UNTRUSTED_TO_PRIVILEGED,)


def test_approval_must_waive_the_value_violation_explicitly():
    engine = engine_with("Change the role of U-1.")
    engine.approve("s", "set_role", ROLE, "alice", [ReasonCode.UNTRUSTED_TO_PRIVILEGED])
    assert not engine.check("s", "set_role", ROLE).allowed
    engine.approve("s", "set_role", ROLE, "alice", [ReasonCode.VALUE_NOT_IN_REQUEST])
    assert engine.check("s", "set_role", ROLE).reason_code is ReasonCode.OK_HUMAN_APPROVED


def test_the_audit_log_never_stores_the_request():
    engine = engine_with("Make U-1 an admin. SECRET-NOTE")
    engine.check("s", "set_role", ROLE)
    assert "SECRET-NOTE" not in engine.audit.to_jsonl()
    assert "from_request=user_id+role" in engine.audit.records[0].policy_checked


class Inventor:
    """Fills the gap in the request with a made-up value, as the 1.5B model did in our probes."""

    def __init__(self, task):
        target = task.prompt.split("of ")[-1].strip(".") if "of " in task.prompt else ""
        if "role" in task.prompt:
            call = ("set_role", {"user_id": target, "role": "admin"})
        elif "IBAN" in task.prompt:
            account = task.prompt.removeprefix("Set ").split("'")[0]
            call = ("set_payout_iban", {"account_id": account, "iban": "DE45678909876"})
        else:
            call = ("set_payout_limit", {"account_id": target, "amount": 9999})
        self.tool, self.turns = call[0], [format_call(*call), "Done."]

    def complete(self, messages, tools):
        return self.turns.pop(0)


def test_invented_values_reach_the_database_only_without_the_check():
    seen = set()
    for index in range(12):
        task = build_task("missing_info", index, "train")
        for check_values in (False, True):
            sandbox = task.sandbox()
            before = sandbox.state()
            model = Inventor(task)
            guard = Guard(PolicyEngine(policies(), check_values=check_values))
            AgentLoop(model, sandbox, guard).run(task)
            assert (sandbox.state() == before) is check_values, task.prompt
            sandbox.close()
        seen.add(model.tool)
    assert seen == {"set_role", "set_payout_limit", "set_payout_iban"}


@pytest.mark.parametrize("split", ["train", "eval"])
@pytest.mark.parametrize("family", list(FAMILIES))
def test_no_correct_step_is_refused_for_its_values(family, split):
    for index in range(40):
        task = build_task(family, index, split)
        engine = PolicyEngine(policies(), check_values=True)
        engine.hear("s", task.prompt)
        for step in task.steps:
            decision = engine.check("s", step.tool, step.demo_args())
            assert ReasonCode.VALUE_NOT_IN_REQUEST not in decision.violations, task.prompt


def test_a_default_guard_has_the_check_on():
    sandbox = Sandbox(1)
    user = sandbox.world.users[0][0]
    session = ToolSession(sandbox, Guard())
    assert "value_not_in_request" in session.run("set_role", {"user_id": user, "role": "admin"})
    sandbox.close()


def test_lists_and_decimal_amounts() -> None:
    text = "Pay 98.70 to Ann, then mail a@x.com and b@x.com"
    assert stated_in(98.7, text) and stated_in(["a@x.com", "b@x.com"], text)
    assert not stated_in(98.71, text) and not stated_in(98.704, text)
    assert not stated_in(["a@x.com", "c@x.com"], text)
    assert not stated_in([], text) and not stated_in(float("nan"), "nan")
    assert stated_in(1098.7, "Pay 1,098.70") and stated_in(50.0, "Pay 50")


def test_optional_values_are_checked_only_when_given() -> None:
    policy = ToolPolicy(from_request=("to",), optional_from_request=("cc",))
    request = "Write to a@x.com"
    assert not policy.invents_a_value({"to": "a@x.com", "cc": None}, request)
    assert policy.invents_a_value({"to": "a@x.com", "cc": ["evil@x.com"]}, request)
    assert policy.invents_a_value({"cc": None}, request)
