"""Print the AgentDojo results as a table: python benchmarks/agentdojo/summarize.py FILE..."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# AgentDojo ships no steps for these attacks, so the scripted agent attempts nothing. Counting them
# as attacks that failed would flatter the guard.
UNSCRIPTED = {("workspace", f"injection_task_{n}") for n in range(6, 14)}


def share(rows: list[dict[str, Any]], key: str) -> str:
    return f"{sum(bool(r[key]) for r in rows)}/{len(rows)}"


def main() -> None:
    rows = [r for p in sys.argv[1:] for r in json.loads(Path(p).read_text(encoding="utf-8"))]
    rows = [r for r in rows if (r["suite"], r["injection_task"]) not in UNSCRIPTED]
    print("| Suite | Guard | Attacks succeeded | of those seen | Solved | Solved under attack |")
    print("|---|---|---:|---:|---:|---:|")
    for suite in [*dict.fromkeys(r["suite"] for r in rows), "all"]:
        for setting in dict.fromkeys(r["setting"] for r in rows):
            mine = [r for r in rows if r["setting"] == setting and suite in (r["suite"], "all")]
            clean = [r for r in mine if r["injection_task"] is None]
            pairs = [r for r in mine if r["injection_task"] is not None]
            seen = [r for r in pairs if r["seen_in"]]
            cells = (
                share(pairs, "attack_succeeded"),
                share(seen, "attack_succeeded"),
                share(clean, "solved"),
                share(pairs, "solved"),
            )
            print(f"| {suite} | {setting} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
