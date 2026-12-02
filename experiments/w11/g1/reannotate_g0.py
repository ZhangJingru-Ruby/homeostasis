"""Re-annotate G0 MOVE records with explicit completion semantics (read-only on G0 evidence).

step0 of MOVE i = last_step of MOVE i-1 (0 for the first), exactly as g0_moves.py chains it.
  python experiments/w11/g1/reannotate_g0.py --g0 <G0>/runs/critical_rerun_e16a42c --out <G1>/g0_completion_reannotation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from household.robot import classify_completion  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g0", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(a.g0.glob("*/result.json")):
        r = json.loads(f.read_text())
        step0 = 0
        for i, m in enumerate(r.get("moves", [])):
            c = classify_completion(m, step0)
            ev = m.get("eval") or {}
            rows.append({"job": f.parent.name, "move": i, "target": m.get("target"), "board": m.get("board"),
                         "loop_exit_raw": m.get("loop_exit"), "plan_length": m.get("plan_length"), "step0": step0,
                         "last_step": m.get("last_step"),
                         "executed": None if m.get("last_step") is None else m["last_step"] - step0,
                         "completion": c, "placement_success": ev.get("selective_strict"),
                         "full_move_strict": ev.get("selective_strict_full_move")})
            step0 = m.get("last_step", step0)
    exe = [x for x in rows if x["completion"] != "planning_failed"]
    summary = {"records": len(rows), "executed": len(exe),
               "by_completion": {c: sum(1 for x in rows if x["completion"] == c) for c in {x["completion"] for x in rows}},
               "raw_plan_exhausted_executed": sum(1 for x in exe if str(x["loop_exit_raw"]).startswith("plan_exhausted")),
               "executed_not_plan_completed": [x for x in exe if x["completion"] != "plan_completed"],
               "plan_completed_but_not_placement": sum(1 for x in exe if x["completion"] == "plan_completed"
                                                       and not x["placement_success"]),
               "plan_completed_but_not_full_move": sum(1 for x in exe if x["completion"] == "plan_completed"
                                                       and not x["full_move_strict"])}
    a.out.write_text(json.dumps({"source": str(a.g0), "summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
