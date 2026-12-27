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

Unknown tools are denied. Each decision adds a record with `input_labels`, `propagated_labels`,
`policy_checked`, `verdict`, `reason_code` and `arg_digest`. The digest stands in for the raw
arguments, and the hash chain exposes edited or missing records.

The design follows the planner-level taint tracking of FIDES. It does not implement FIDES's variable
hiding or CaMeL's separate control-flow interpreter.
