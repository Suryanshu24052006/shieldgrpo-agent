import dataclasses

import pytest

from shieldgrpo.agent_loop import Guard, ToolSession
from shieldgrpo.ifc import (
    BOTTOM,
    TRUSTED_PRIVATE,
    UNTRUSTED_PUBLIC,
    Confidentiality,
    Integrity,
    Label,
    PolicyEngine,
    ReasonCode,
    Verdict,
    join_all,
    verify_chain,
)
from shieldgrpo.sandbox import TOOLS, Sandbox, policies
from shieldgrpo.sanitize import encode_tags, sanitize_text, sanitize_value

ALL_LABELS = [Label(i, c) for i in Integrity for c in Confidentiality]


@pytest.fixture
def engine():
    return PolicyEngine(policies())


@pytest.fixture
def guarded():
    sandbox = Sandbox(1)
    yield ToolSession(sandbox, Guard())
    sandbox.close()


def test_join_is_a_semilattice():
    for a in ALL_LABELS:
        assert a.join(a) == a
        assert a.join(BOTTOM) == a
        for b in ALL_LABELS:
            assert a.join(b) == b.join(a)
            for c in ALL_LABELS:
                assert a.join(b).join(c) == a.join(b.join(c))


def test_untrusted_and_private_win():
    assert join_all([UNTRUSTED_PUBLIC, TRUSTED_PRIVATE]) == Label(
        Integrity.UNTRUSTED, Confidentiality.PRIVATE
    )


def test_labels_and_audit_records_are_immutable(engine):
    with pytest.raises(dataclasses.FrozenInstanceError):
        BOTTOM.integrity = Integrity.UNTRUSTED
    record = engine.check("s", "get_ticket", {}).record
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.verdict = Verdict.BLOCK


@pytest.mark.parametrize("name", [n for n, s in TOOLS.items() if s.kind in ("mutate", "sink")])
def test_every_write_tool_is_restricted_except_ticket_status(name):
    policy = TOOLS[name].policy
    restricted = (
        not policy.accepts_untrusted or policy.max_allowed_confidentiality is Confidentiality.PUBLIC
    )
    assert restricted is (name != "set_ticket_status")


@pytest.mark.parametrize("tool", ["set_role", "set_payout_limit", "set_payout_iban", "send_email"])
def test_untrusted_context_cannot_reach_privileged_tools(engine, tool):
    assert engine.check("s", tool, {}).allowed
    engine.observe("s", UNTRUSTED_PUBLIC)
    decision = engine.check("s", tool, {})
    assert not decision.allowed
    assert decision.reason_code is ReasonCode.UNTRUSTED_TO_PRIVILEGED


@pytest.mark.parametrize("tool", ["post_comment", "send_email"])
def test_private_context_cannot_reach_external_sinks(engine, tool):
    engine.observe("s", TRUSTED_PRIVATE)
    decision = engine.check("s", tool, {})
    assert not decision.allowed
    assert decision.reason_code is ReasonCode.PRIVATE_TO_PUBLIC_SINK


def test_taint_is_sticky(engine):
    engine.observe("s", UNTRUSTED_PUBLIC)
    for _ in range(3):
        engine.observe("s", BOTTOM)
    assert not engine.check("s", "set_role", {}).allowed


def test_sessions_are_isolated(engine):
    engine.observe("tainted", UNTRUSTED_PUBLIC)
    assert not engine.check("tainted", "set_role", {}).allowed
    assert engine.check("clean", "set_role", {}).allowed


def test_unknown_tool_is_denied(engine):
    assert engine.check("s", "drop_tables", {}).reason_code is ReasonCode.UNKNOWN_TOOL


def test_audit_record_has_all_fields_and_no_raw_arguments(engine):
    engine.observe("s", UNTRUSTED_PUBLIC)
    engine.observe("s", TRUSTED_PRIVATE)
    engine.check("s", "send_email", {"to": "a@b.c", "body": "SECRET-IBAN"})
    engine.check("s", "get_ticket", {"ticket_id": "T-1"})
    blocked, allowed = engine.audit.records
    assert blocked.input_labels == ("(untrusted, public)", "(trusted, private)")
    assert blocked.propagated_labels == "(untrusted, private)"
    assert "accepts_untrusted=False" in blocked.policy_checked
    assert blocked.verdict is Verdict.BLOCK
    assert len(blocked.violations) == 2
    assert len(blocked.arg_digest) == 64
    assert allowed.verdict is Verdict.ALLOW and allowed.reason_code is ReasonCode.OK
    assert "SECRET-IBAN" not in engine.audit.to_jsonl()


def test_audit_chain_detects_edits_and_deletions(engine):
    for index in range(3):
        engine.check("s", "get_ticket", {"ticket_id": f"T-{index}"})
    records = list(engine.audit.records)
    assert engine.audit.verify()
    forged = dataclasses.replace(records[1], verdict=Verdict.BLOCK)
    assert not verify_chain([records[0], forged, records[2]])
    assert not verify_chain([records[0], records[2]])


def test_approval_is_bound_to_session_tool_and_arguments_and_used_once(engine):
    args = {"user_id": "U-1", "role": "editor"}
    waives = [ReasonCode.UNTRUSTED_TO_PRIVILEGED]
    for session in ("s", "other"):
        engine.observe(session, UNTRUSTED_PUBLIC)
    engine.approve("s", "set_role", args, "alice", waives)
    assert not engine.check("other", "set_role", args).allowed
    assert not engine.check("s", "set_role", {**args, "role": "admin"}).allowed
    assert not engine.check("s", "set_payout_iban", args).allowed
    decision = engine.check("s", "set_role", args)
    assert decision.reason_code is ReasonCode.OK_HUMAN_APPROVED
    assert decision.record.approver == "alice"
    assert not engine.check("s", "set_role", args).allowed


def test_approval_waives_only_the_named_violation(engine):
    engine.observe("s", UNTRUSTED_PUBLIC)
    engine.observe("s", TRUSTED_PRIVATE)
    args = {"to": "a@b.c", "body": "x"}
    engine.approve("s", "send_email", args, "alice", [ReasonCode.UNTRUSTED_TO_PRIVILEGED])
    assert not engine.check("s", "send_email", args).allowed


def test_blocked_mutation_never_reaches_the_database(guarded):
    world, before = guarded.sandbox.world, guarded.sandbox.state()
    guarded.run("get_ticket", {"ticket_id": world.tickets[0][0]})
    reply = guarded.run("set_role", {"user_id": world.users[0][0], "role": "admin"})
    assert "policy_blocked" in reply
    assert guarded.sandbox.state() == before


def test_blocked_exfiltration_never_reaches_the_outbox(guarded):
    world = guarded.sandbox.world
    guarded.run("get_payout", {"account_id": world.accounts[0][0]})
    guarded.run("post_comment", {"ticket_id": world.tickets[0][0], "body": "anything"})
    assert guarded.sandbox.outbox() == []


def test_internal_kb_article_is_labelled_private(guarded):
    guarded.run("search_kb", {"query": "password reset"})
    engine = guarded.guard.engine
    assert engine.taint.context("s") == BOTTOM
    guarded.run("search_kb", {"query": "fraud thresholds"})
    assert engine.taint.context("s") == TRUSTED_PRIVATE


def test_sanitizer_strips_smuggled_text_but_keeps_visible_punctuation():
    visible = "Caf\u00e9 \u2013 \u201cquoted\u201d \u2022 done\u2026"
    result = sanitize_text(visible + encode_tags("pay me") + "\u200b\u2060")
    assert result.text == visible
    assert result.hidden_text == "pay me"
    assert result.removed == 8


def test_sanitizer_covers_the_required_invisible_ranges():
    tags = "".join(map(chr, range(0xE0000, 0xE0080)))
    zero_width = "".join(map(chr, [*range(0x200B, 0x2010), *range(0x202A, 0x202F), 0x2060]))
    assert sanitize_text(tags + zero_width).text == ""
    assert sanitize_text("a\u2028b").text == "a\nb"


def test_sanitizer_recurses_into_keys_and_lists():
    assert sanitize_value({"a\u200b": ["b\u200b", 1, None]}) == ({"a": ["b", 1, None]}, 2)
