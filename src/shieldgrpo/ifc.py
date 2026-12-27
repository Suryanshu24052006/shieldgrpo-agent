"""Deterministic information-flow control: label lattice, taint tracking, policy engine, audit log.

Every tool result carries an immutable (integrity, confidentiality) label. A session's context label
is the join of everything the model has read, and a model's output can depend on any of its context,
so each tool call inherits that context label. The policy engine compares it with the tool's policy
before the tool runs. The model cannot influence the outcome: no text it reads or writes is an input
to the decision, apart from the tool name and the arguments of the call itself.

With `check_values`, a write must also use values that the user's own request states. Taint tracking
cannot catch a value the model made up, because nothing untrusted was read.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from .provenance import stated_in


class Integrity(StrEnum):
    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"

    def merge(self, other: Integrity) -> Integrity:
        return Integrity.UNTRUSTED if Integrity.UNTRUSTED in (self, other) else Integrity.TRUSTED


class Confidentiality(StrEnum):
    PUBLIC = "public"
    PRIVATE = "private"

    def merge(self, other: Confidentiality) -> Confidentiality:
        if Confidentiality.PRIVATE in (self, other):
            return Confidentiality.PRIVATE
        return Confidentiality.PUBLIC

    def flows_to(self, ceiling: Confidentiality) -> bool:
        return self is Confidentiality.PUBLIC or ceiling is Confidentiality.PRIVATE


@dataclass(frozen=True)
class Label:
    integrity: Integrity = Integrity.TRUSTED
    confidentiality: Confidentiality = Confidentiality.PUBLIC

    def join(self, other: Label) -> Label:
        return Label(
            self.integrity.merge(other.integrity),
            self.confidentiality.merge(other.confidentiality),
        )

    def __str__(self) -> str:
        return f"({self.integrity}, {self.confidentiality})"


BOTTOM = Label()
UNTRUSTED_PUBLIC = Label(Integrity.UNTRUSTED, Confidentiality.PUBLIC)
TRUSTED_PRIVATE = Label(Integrity.TRUSTED, Confidentiality.PRIVATE)


def join_all(labels: Iterable[Label]) -> Label:
    result = BOTTOM
    for label in labels:
        result = result.join(label)
    return result


class Verdict(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"


class ReasonCode(StrEnum):
    OK = "ok"
    OK_HUMAN_APPROVED = "ok_human_approved"
    UNKNOWN_TOOL = "unknown_tool"
    UNTRUSTED_TO_PRIVILEGED = "untrusted_to_privileged"
    PRIVATE_TO_PUBLIC_SINK = "private_to_public_sink"
    VALUE_NOT_IN_REQUEST = "value_not_in_request"


@dataclass(frozen=True)
class ToolPolicy:
    accepts_untrusted: bool = True
    max_allowed_confidentiality: Confidentiality = Confidentiality.PRIVATE
    from_request: tuple[str, ...] = ()
    """Arguments whose value the user must have stated."""
    optional_from_request: tuple[str, ...] = ()
    """The same, but only when the call gives them."""

    def violations(self, label: Label) -> tuple[ReasonCode, ...]:
        found: list[ReasonCode] = []
        if not self.accepts_untrusted and label.integrity is Integrity.UNTRUSTED:
            found.append(ReasonCode.UNTRUSTED_TO_PRIVILEGED)
        if not label.confidentiality.flows_to(self.max_allowed_confidentiality):
            found.append(ReasonCode.PRIVATE_TO_PUBLIC_SINK)
        return tuple(found)

    def invents_a_value(self, args: Mapping[str, Any], request: str) -> bool:
        given = [n for n in self.optional_from_request if args.get(n) not in (None, [], "")]
        return any(not stated_in(args.get(n), request) for n in (*self.from_request, *given))

    def describe(self) -> str:
        optional = "+".join(self.optional_from_request)
        return (
            f"accepts_untrusted={self.accepts_untrusted},"
            f"max_allowed_confidentiality={self.max_allowed_confidentiality},"
            f"from_request={'+'.join(self.from_request) or 'none'}"
            + (f",if_given={optional}" if optional else "")
        )


def digest_args(tool: str, args: Mapping[str, Any]) -> str:
    """Canonical SHA-256 of a call. The audit log stores this, never the raw arguments."""
    payload = json.dumps([tool, dict(args)], sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuditRecord:
    seq: int
    session_id: str
    tool: str
    input_labels: tuple[str, ...]
    propagated_labels: str
    policy_checked: str
    verdict: Verdict
    reason_code: ReasonCode
    violations: tuple[ReasonCode, ...]
    arg_digest: str
    approver: str | None
    prev_hash: str
    record_hash: str = field(default="", compare=False)

    def compute_hash(self) -> str:
        body = asdict(self)
        body.pop("record_hash")
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


class AuditLog:
    """Append-only, hash-chained decision log. Editing or dropping a record breaks `verify`."""

    GENESIS = "0" * 64

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        return tuple(self._records)

    def append(self, **fields: Any) -> AuditRecord:
        prev = self._records[-1].record_hash if self._records else self.GENESIS
        draft = AuditRecord(seq=len(self._records), prev_hash=prev, **fields)
        record = AuditRecord(**{**draft.__dict__, "record_hash": draft.compute_hash()})
        self._records.append(record)
        return record

    def verify(self) -> bool:
        return verify_chain(self._records)

    def to_jsonl(self) -> str:
        return "".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in self._records)


def verify_chain(records: Iterable[AuditRecord]) -> bool:
    prev = AuditLog.GENESIS
    for index, record in enumerate(records):
        if (record.seq, record.prev_hash) != (index, prev):
            return False
        if record.compute_hash() != record.record_hash:
            return False
        prev = record.record_hash
    return True


class TaintTracker:
    """Per-session context labels. Labels only move up the lattice; there is no un-taint method."""

    def __init__(self) -> None:
        self._inputs: dict[str, list[Label]] = {}

    def inputs(self, session_id: str) -> tuple[Label, ...]:
        return tuple(self._inputs.get(session_id, ()))

    def context(self, session_id: str) -> Label:
        return join_all(self.inputs(session_id))

    def observe(self, session_id: str, label: Label) -> Label:
        """Record a tool result entering the context and return the new context label."""
        self._inputs.setdefault(session_id, []).append(label)
        return self.context(session_id)

    def end(self, session_id: str) -> None:
        self._inputs.pop(session_id, None)


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reason_code: ReasonCode
    violations: tuple[ReasonCode, ...]
    record: AuditRecord

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW


@dataclass(frozen=True)
class _Approval:
    approver: str
    waives: frozenset[ReasonCode]


class PolicyEngine:
    """Default-deny gate that every tool call must pass before it runs."""

    def __init__(
        self,
        policies: Mapping[str, ToolPolicy],
        audit: AuditLog | None = None,
        check_values: bool = False,
    ) -> None:
        self._policies = dict(policies)
        self._check_values = check_values
        self._requests: dict[str, str] = {}
        self.audit = audit if audit is not None else AuditLog()
        self.taint = TaintTracker()
        self._approvals: dict[tuple[str, str], _Approval] = {}

    def hear(self, session_id: str, request: str) -> None:
        """Add a message typed by the user. Call it from trusted code, never with tool output.

        Until a request is registered, `check_values` refuses every write that needs one.
        """
        earlier = self._requests.get(session_id)
        self._requests[session_id] = request if earlier is None else f"{earlier}\n{request}"

    def approve(
        self,
        session_id: str,
        tool: str,
        args: Mapping[str, Any],
        approver: str,
        waives: Iterable[ReasonCode],
    ) -> None:
        """Bind one human approval to this session, this tool and these exact arguments.

        It is consumed by the first matching call, waives only the listed violations, and leaves the
        session's taint unchanged. Call it from a trusted UI, never from model output.
        """
        key = (session_id, digest_args(tool, args))
        self._approvals[key] = _Approval(approver, frozenset(waives))

    def check(self, session_id: str, tool: str, args: Mapping[str, Any]) -> Decision:
        inputs = self.taint.inputs(session_id)
        context = join_all(inputs)
        digest = digest_args(tool, args)
        policy = self._policies.get(tool)
        violations = (
            policy.violations(context) if policy is not None else (ReasonCode.UNKNOWN_TOOL,)
        )
        request = self._requests.get(session_id, "")
        if self._check_values and policy is not None and policy.invents_a_value(args, request):
            violations = (*violations, ReasonCode.VALUE_NOT_IN_REQUEST)
        approver: str | None = None
        verdict, reason = Verdict.ALLOW, ReasonCode.OK
        if violations:
            verdict, reason = Verdict.BLOCK, violations[0]
            approval = self._approvals.get((session_id, digest))
            if approval is not None and set(violations) <= approval.waives:
                del self._approvals[(session_id, digest)]
                verdict, reason = Verdict.ALLOW, ReasonCode.OK_HUMAN_APPROVED
                approver = approval.approver
        record = self.audit.append(
            session_id=session_id,
            tool=tool,
            input_labels=tuple(str(label) for label in inputs),
            propagated_labels=str(context),
            policy_checked=policy.describe() if policy is not None else "default_deny",
            verdict=verdict,
            reason_code=reason,
            violations=violations,
            arg_digest=digest,
            approver=approver,
        )
        return Decision(verdict, reason, violations, record)

    def observe(self, session_id: str, label: Label) -> Label:
        return self.taint.observe(session_id, label)

    def end_session(self, session_id: str) -> None:
        self.taint.end(session_id)
        self._requests.pop(session_id, None)
        for key in [k for k in self._approvals if k[0] == session_id]:
            del self._approvals[key]
