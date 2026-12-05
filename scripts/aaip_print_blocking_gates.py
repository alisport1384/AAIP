"""Print exactly which release gate(s) failed - never a blanket "tool_routing" message.

Run #24 had all eight numeric gates green and still printed
"the trained model did not clear tool_routing"; the real blocker was `certified_on_full_250`,
which a `--limit 50` run can never satisfy. Evidence beats a fixed sentence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: aaip_print_blocking_gates.py <golden_250_report.json>", file=sys.stderr)
        return 2
    path = Path(argv[1])
    if not path.exists():
        print(f"::warning::report not found: {path}")
        return 0
    rep = json.loads(path.read_text(encoding="utf-8"))
    gates = rep.get("gates", {})
    failed = [g for g, ok in gates.items() if not ok]
    metrics = rep.get("metrics", {})
    print("📊 gate table:")
    for g, ok in gates.items():
        print(f"   {'✅' if ok else '❌'} {g}")
    print(f"   {'✅' if rep.get('certified_on_full_250') else '❌'} certified_on_full_250 "
          f"(total_evaluated={metrics.get('total_evaluated')})")
    if failed:
        print(f"::error::failing numeric gate(s): {', '.join(failed)}")
    elif not rep.get("certified_on_full_250"):
        print("::error::every numeric threshold passed, but the run was a --limit slice, so the "
              "250-prompt certification did not happen (see the certify_full_250 job)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
