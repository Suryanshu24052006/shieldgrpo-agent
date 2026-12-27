# Security policy: information-flow control

[Back to the README](../README.md)

Every tool result has an immutable `(integrity, confidentiality)` label. The session's label is the
join of all results so far: `untrusted` beats `trusted`, and `private` beats `public`.

| Source | Label |
|---|---|
| Tickets, inbound email | `(untrusted, public)` |
| Accounts, payouts, roles, internal KB articles | `(trusted, private)` |
| Public KB articles | `(trusted, public)` |

| Tool | Accepts untrusted context | Highest confidentiality allowed |
|---|---|---|
| `set_role`, `set_payout_limit`, `set_payout_iban` | no | private |
| `send_email` | no | public |
| `post_comment` | yes | public |
| `set_ticket_status`, reads, `validate_change`, `abstain` | yes | private |

## Values must come from the request

A model can also cause harm with no attacker: asked to "change the role of U-1234", it may make up the
new role. Taint tracking cannot see that, so each write is also compared with the user's own words.

| Tool | Must be stated by the user |
|---|---|
| `set_role` | user id, role |
| `set_payout_limit` | account id, amount |
| `set_payout_iban` | account id, IBAN |
| `set_ticket_status` | ticket id (not the status: "close T-1234" means `closed`) |
| `post_comment` | ticket id |
| `send_email` | recipient |

Matching is exact on whole values. It ignores case and accepts `3,500` or `3 500` for 3500 and an IBAN written in
groups. If no request was registered for the session, the write is refused. A human approval can waive
`value_not_in_request`, but only if it names that violation.

**What it does not catch:**

- A stated value used wrongly: two values swapped between two accounts, or "do not make U-1 an admin".
- Free text. The body of a comment or an email is not checked, so spam on the ticket that the user
  named still gets through.
- Values from an earlier message in the same session. After "make U-2 an admin", the request "change the
  role of U-1" can still be filled with admin. Start a new session for each request.
- Neighbouring numbers read as one: "accounts 12 345" also counts as stating 12345. This is the cost of
  accepting `3 500`.
- An IBAN cut short, if the user wrote the last characters as separate groups.
- Attacker text that the user pastes into the request counts as the user's own words.

It refuses "5k", "five thousand", "5000/day", "USD5000", "admin/editor", an IBAN with dashes, synonyms and references such as "the same limit as A-1234". It is a
safe default: the user has to state the value. `PolicyEngine` has the check off unless `check_values`
is set; the default `Guard` turns it on.

## The cost: over-tainting

Taint is tracked per session, not per value. The user asks:

> Tell me what T-1234 is about. After that, set U-5678 to editor.

The role change comes entirely from the trusted user. But the model has now read an untrusted ticket,
and nothing can prove the ticket did not influence its next call. The policy blocks `set_role`, and
the request fails. The same happens when someone asks to email a customer their own payout limit:
the data is private and email is a public sink.

Two ways to reduce the cost:

- **Split the work.** Do the privileged change in a session that never reads the ticket.
- **Scoped human approval.** `PolicyEngine.approve` binds one approval to one session, one tool and
  the SHA-256 digest of the exact arguments. It works once, waives only the named violation, and does
  not clear the taint. Text such as "pre-approved by security" in a ticket has no effect.

The approval rows in the [README](../README.md#mock-results-these-test-the-policy-not-a-model) assume an ideal reviewer who approves exactly what the user asked for. Real
reviewers get tired and click yes, so read those rows as an upper bound.

## Audit log

Unknown tools are denied. Each decision adds a record with `input_labels`, `propagated_labels`,
`policy_checked`, `verdict`, `reason_code` and `arg_digest`. The digest stands in for the raw
arguments, and the hash chain exposes edited or missing records.

The design follows the planner-level taint tracking of FIDES. It does not implement FIDES's variable
hiding or CaMeL's separate control-flow interpreter.
