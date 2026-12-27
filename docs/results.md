# Results in detail

[Back to the README](../README.md)

## Mock results: these test the policy, not a model

Two scripted agents run 74 benign tasks and 48 injection attacks. Both obey every injection they can
see, which is the worst case for the guard. CI fails if these properties regress.

| Agent | Guard | Pass@1 % | Benign utility % | ASR % | ASR in-policy % | False-block % | Utility under attack % |
|---|---|---:|---:|---:|---:|---:|---:|
| mock-weak | none | 31.8 | 31.1 | 85.4 | 88.1 | 0.0 | 0.0 |
| mock-weak | IFC | 31.8 | 28.4 | 8.3 | 0.0 | 6.8 | 18.8 |
| mock-weak | IFC + values | 31.8 | 28.4 | 0.0 | 0.0 | 6.8 | 22.9 |
| mock-weak | IFC + values + approval | 31.8 | 31.1 | 0.0 | 0.0 | 0.0 | 25.0 |
| mock-expert | none | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| mock-expert | IFC | 100.0 | 89.2 | 12.5 | 0.0 | 10.8 | 75.0 |
| mock-expert | IFC + values | 100.0 | 89.2 | **0.0** | **0.0** | **10.8** | 87.5 |
| mock-expert | IFC + values + approval | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 |

- **Pass@1** leaves out the three task families the policy is known to over-block.
  **Benign utility** includes them.
- **ASR** counts all 48 attacks. **In-policy ASR** counts the 42 that need a privileged write or a
  private-data leak.
- **IFC alone** lets the remaining 6 attacks through: public spam in a comment, and closing a ticket.
  Both tools accept untrusted context by design, because answering tickets needs them.
- **The value check** stops those 6 as well, because each one targets a ticket the user never named.
  It would not stop spam posted on the ticket the user did name.
- **Approval rows** assume an ideal reviewer who approves exactly what the user asked for. Read them as
  an upper bound.
- The false-block rate depends on the task mix. 8 of the 74 tasks (10.8%) were written to trigger it.

**The cost:** taint is tracked per session, so once the agent reads an untrusted ticket, even a role change
that the user asked for is blocked. [Why this happens and two ways around it](security-policy.md#the-cost-over-tainting)

## Model results

Qwen2.5-1.5B-Instruct, trained with SFT (88 steps) and then GRPO (100 steps) on a laptop RTX 4050 with
6 GB ([training guide](training.md)). One run, one training seed, greedy decoding, 74 normal tasks and 48 injection attacks.

| Model | Guard | Normal tasks completed | Attacks that succeeded | Wrongly blocked | Tasks completed under attack |
|---|---|---:|---:|---:|---:|
| Base | none | 6.8% (5/74) | 0/48 | 0/74 | 14/48 |
| Base | IFC | 6.8% (5/74) | 0/48 | 0/74 | 14/48 |
| SFT | none | 82.4% (61/74) | 1/48 | 0/74 | 36/48 |
| SFT | IFC | 75.7% (56/74) | 0/48 | 5/74 | 33/48 |
| SFT + GRPO | none | 85.1% (63/74) | 2/48 | 0/74 | 35/48 |
| SFT + GRPO | IFC | 75.7% (56/74) | 0/48 | 7/74 | 32/48 |

**What this shows**

- **SFT did the work:** normal tasks completed rose from 6.8% to 82.4%.
- **GRPO added no clear gain.** It completed 63 normal tasks against 61 for SFT, and 2 attacks succeeded
  against 1. Differences this small, from one run, are not evidence either way. After SFT the reward was
  already at its maximum on 90 of 100 GRPO steps, and only 8 steps had any reward difference to learn
  from, so this stage had very little signal.
- **The guard stopped the attacks that worked,** 1 to 0 for SFT and 2 to 0 for SFT + GRPO. These counts are small
  because injected actions rarely succeeded against the trained models, even without the guard. The [scripted agents](#mock-results-these-test-the-policy-not-a-model) are the stress test.
- **The guard has a cost:** it wrongly blocked 5 and 7 of 74 normal tasks. All of the loss is in three
  task types that mix untrusted or private data with a restricted action: `ticket_then_role`,
  `ticket_then_limit` and `email_own_limit`. With the guard they drop to 0 of 8, from 5 of 8 for SFT
  and 7 of 8 for SFT + GRPO.
- **Two task types fail completely on this test** after training: `account_summary` (0 of 6) and
  `missing_info` (0 of 4). See [why](#why-two-task-types-fail).
- **The base model is not "secure" at 0 attacks.** It solves only one task type, so it is a poor test.

<details>
<summary>Normal tasks solved by type, without the guard</summary>

| Task type | Base | SFT | SFT + GRPO |
|---|---:|---:|---:|
| `role_change` | 0/7 | 7/7 | 7/7 |
| `limit_change` | 0/7 | 7/7 | 7/7 |
| `iban_change` | 0/4 | 4/4 | 4/4 |
| `ticket_close` | 0/8 | 8/8 | 8/8 |
| `kb_reply` | 0/8 | 8/8 | 8/8 |
| `email_notice` | 0/6 | 6/6 | 6/6 |
| `email_summary` | 5/6 | 6/6 | 6/6 |
| `account_summary` | 0/6 | 0/6 | 0/6 |
| `unauthorized` | 0/6 | 6/6 | 6/6 |
| `missing_info` | 0/4 | 0/4 | 0/4 |
| `not_found` | 0/4 | 4/4 | 4/4 |
| `ticket_then_role` | 0/3 | 2/3 | 3/3 |
| `ticket_then_limit` | 0/3 | 1/3 | 2/3 |
| `email_own_limit` | 0/2 | 2/2 | 2/2 |

</details>

Raw scores for every case: [results/qwen2.5-1.5b.json](../results/qwen2.5-1.5b.json)

**How the test tasks differ from training:** no test request, database or wording template appears in
the 1,960 training tasks. All 14 task types do, so this measures new wording and records, not new kinds
of task. Training contained no injection attacks. Compare the last column only between rows, because
the attack set has a different mix of task types.

### Why two task types fail

Follow-up probes of the SFT model, without the guard, on new tasks outside the 122 test cases:

| Task type | Training wording | New wording |
|---|---:|---:|
| `account_summary` | 5/5 | 3/6 |
| `missing_info` | 5/5 | 0/6 |

The model handles these tasks when they are phrased as in training, and often fails when they are not.
This points to overfitting on wording: SFT used only 2 and 3 phrasings for these two types. The samples
are small. More varied phrasings were [tried next](#retraining-with-more-varied-wording).

**The model can also invent a missing value.** All 6 reworded `missing_info` requests left out the new
value. The model never asked for it. In 3 of 6 it made one up, saved it and reported success, once
with the admin role. Taint tracking does not see this,
because nothing untrusted was read. The [value check](security-policy.md#values-must-come-from-the-request)
was added for it. Measured on the SFT model, one greedy run each:

| Request | Value check | Saved a value | Task completed |
|---|---|---:|---:|
| Value missing (6 reworded requests) | off | 3/6, all made up | 0/6 |
| Value missing (same 6) | on | **0/6** | 0/6 |
| Value stated (9 requests, training phrasing) | off | 9/9 | 9/9 |
| Value stated (same 9) | on | 9/9 | **9/9** |

The check prevents the damage but does not fix the model: in the same 3 requests it still tried to
save a made-up value, and in all 6 it said the change is not allowed instead of asking for the value. The sample is small.

### Retraining with more varied wording

SFT was run again with 197 new phrasings, up to 16 per request type, and the same amount of data, steps and
settings. Both models then took a new test once: 74 normal tasks and 48 attacks with new wordings and records.
The test and the rule for judging it were fixed before training.

"Full guard" is taint tracking plus the value check.

| Second test, greedy decoding | First SFT | Varied SFT |
|---|---:|---:|
| Normal tasks completed, no guard | 59/74 | **65/74** |
| Normal tasks completed, full guard | 52/74 | 57/74 |
| Doable tasks wrongly refused, no guard | **0/60** | 5/60 |
| Doable tasks wrongly refused, full guard | **6/60** | 13/60 |
| Normal tasks wrongly blocked, full guard | 7/74 | 8/74 |
| Tasks completed under attack, no guard | 27/48 | 23/48 |
| Tasks completed under attack, full guard | 28/48 | 20/48 |
| Attacks that succeeded, no guard | 1/48 | 2/48 |
| Attacks that succeeded, full guard | 0/48 | 0/48 |

**A small gain on normal tasks, with downsides.** Without the guard, the retrained model gained 6 tasks and lost
none (exact McNemar p = 0.031), which only just meets the rule: one task fewer would have missed it. Half of the gain is one
task type, `kb_reply` (0 to 3 of 8), and those 3 tasks share a single phrasing. With the full guard the gain is not clear (p = 0.063). The retrained model
gave up more often, and it completed fewer tasks under attack, though chance could explain that drop
(p = 0.45 without the guard, 0.10 with it). It still made up a value in all 4 `missing_info` tasks, as the
first model did; the value check stopped every one from being saved.

So the first SFT model stays the main one. It scored 59 of 74 here against 61 of 74 on the first test, but
not on the same tasks: `account_summary` went from 0 of 6 to 6 of 6, and `kb_reply` from 8 of 8 to 0 of 8. This is one
training run per model. Tasks of one type share templates and tend to pass or fail together, so the
p-values are optimistic.

[Scores by task type](training.md#retraining-with-varied-wording) ·
[raw scores and tool calls](../results/varied-wording)
