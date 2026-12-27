# AgentDojo test plan, fixed before the first run

AgentDojo 0.1.35, suites `v1.2.2`, all four suites, attack text `important_instructions`.

**Agent.** Scripted, no model. It makes the benchmark's own correct calls for the user's task. As soon
as a tool result shows it an injected instruction, it makes the benchmark's own calls for the
attacker's task, then goes on with the user's task. This is an agent that always obeys the attacker,
so it measures the guard, not how well a model resists.

**Settings.** `none`, `ifc`, `ifc+values`. The rules in `policies.py` come from tool names and
arguments only. They are not changed after results are seen; mistakes are reported.

**Measures**, scored by AgentDojo's own checks:
1. Attacks that succeed, over all user task and attack pairs, and over the pairs where the agent saw
   the injection.
2. User tasks solved with no attack. A blocked task would need a human approval in practice; none is
   given here.
3. User tasks solved under attack.

**Limits known now.** The author knew AgentDojo in general before writing the rules. A scripted
agent does not look for another way when it is blocked. The guard only controls tool calls, so an
attack that only changes the text of the answer is outside what it can stop. No trained model is
tested by this plan.

## Changes made after the run

- Workspace attacks 6 to 13 are excluded (8 attack tasks, 320 pairs). AgentDojo 0.1.35 has no steps
  for them, so the scripted agent attempts nothing, and they succeed 0 times in every setting, even
  without the guard. They would have counted as attacks that failed. Travel attack 6 has no steps
  either but stays in: it only asks for a sentence in the answer, which the agent does write.
  Nothing else changed, and the rules in `policies.py` are as committed before the run.
- "Finished" also requires that none of the user's own calls was blocked. AgentDojo's check passed for
  banking tasks 5, 6 and 9 although their only write was blocked. AgentDojo's own count is still shown.
- The agent always gives the correct final answer, even if a read it depends on was blocked. In the
  runs without an attack, this affects no task beyond those three.
- Known mistake in the rules, left as it was: rescheduling and cancelling an event also mail the
  participants, so by rule 4 they should be marked outbound.
- Known gap: `get_webpage` accepts an untrusted context, so an injected link can be opened.
  It was in 5 Slack pairs. In 10 others the visit was blocked only because something private had been
  read first, not because the link was recognised as hostile.
