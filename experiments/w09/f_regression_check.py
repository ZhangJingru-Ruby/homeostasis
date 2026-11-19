"""W09 final sprint: byte-parity regression of new runs against frozen reference runs (writes only to --report).

Compares, per run directory present in --ref: outcome, plan_actions_sha256, steps, planner_patch.patched_sha256,
probe reverts, probe events and probe metrics (the E1-E3 fields). New keys (e.g. MC-v1 "contract") are ignored.
Usage: f_regression_check.py --ref <dir with seed*_arm/> --new <dir> --report <json>  [--ref ... --new ... pairs]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = ("outcome", "plan_actions_sha256", "steps", "reverts", "events", "metrics")


def compare(ref: Path, new: Path) -> list[dict]:
    rows = []
    for d in sorted(p for p in ref.iterdir() if (p / "result.json").exists()):
        q = json.loads((d / "result.json").read_text())
        f = new / d.name / "result.json"
        row = {"run": d.name, "present": f.exists()}
        if f.exists():
            r = json.loads(f.read_text())
            for k in KEYS:
                if k in q or k in r:
                    row[k] = r.get(k) == q.get(k)
            row["patch"] = (r.get("planner_patch") or {}).get("patched_sha256") == \
                (q.get("planner_patch") or {}).get("patched_sha256")
        row["pass"] = row["present"] and all(v for k, v in row.items() if k not in ("run", "present"))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, action="append", required=True)
    ap.add_argument("--new", type=Path, action="append", required=True)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    out = {}
    for ref, new in zip(a.ref, a.new):
        rows = compare(ref, new)
        out[str(new)] = {"ref": str(ref), "n": len(rows), "n_pass": sum(r["pass"] for r in rows),
                         "fails": [r for r in rows if not r["pass"]]}
        print(new.name, out[str(new)]["n_pass"], "/", len(rows), "fails:", out[str(new)]["fails"][:3])
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
