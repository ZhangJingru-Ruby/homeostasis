"""W11 Phase IV: copy SMALL receipt summaries from the app run directory (gitignored) into the workspace receipts folder,
with sha256 + byte size of every full source file (full files stay in experiments/w11/p4/runs/).
  python experiments/w11/p4/package_receipts.py --runs experiments/w11/p4/runs --dest <weeks/W11_*/experiments/P4>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path


def sha(p: Path) -> dict:
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}


def main(runs: Path, dest: Path):
    code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    for d in ("WP1", "WP2", "WP3", "WP4", "WP5", "WP6", "figures", "media", "regression"):
        (dest / d).mkdir(parents=True, exist_ok=True)
    src = {}
    # WP6
    shutil.copy(runs / "wp6" / "receipt_table.json", dest / "WP6" / "receipt_table.json")
    s = json.loads((runs / "wp6" / "summary.json").read_text())
    (dest / "WP6" / "design_and_cells.json").write_text(json.dumps({"design": s["design"], "n_rows": s["n_rows"],
                                                                    "seeds": s["seeds"], "wall_s": s["wall_s"]}, indent=1))
    src["WP6"] = [sha(runs / "wp6" / "rows.jsonl"), sha(runs / "wp6" / "summary.json")]
    v1 = runs / "wp6_v1_delayed_from_release" / "summary.json"
    if v1.exists():
        src["WP6_v1_delayed_from_release"] = [sha(v1)]
    # WP3
    shutil.copy(runs / "wp3" / "wp3_examples.json", dest / "WP3" / "wp3_examples.json")
    # WP4
    d4 = json.loads((runs / "wp45" / "wp4_feedback.json").read_text())
    (dest / "WP4" / "wp4_aggregate.json").write_text(json.dumps({"aggregate": d4["aggregate"],
                                                                 "example_trace": d4["example_trace"]}, indent=1, default=str))
    src["WP4"] = [sha(runs / "wp45" / "wp4_feedback.json")]
    # WP5
    d5 = json.loads((runs / "wp45" / "wp5_deployment.json").read_text())
    agg = defaultdict(list)
    for r in d5["rows"]:
        agg[(r["hid"], r["robot"], r["search"])].append(r)
    tab = []
    for (h, rb, se), rs in sorted(agg.items()):
        tab.append({"household": h, "robot": rb, "search": se, "deployments": len(rs),
                    "C_H_obs_mean": round(st.mean(x["C_H_obs_s"] for x in rs), 1),
                    "C_H_exe_mean": round(st.mean(x["C_H_exe_s"] for x in rs), 1),
                    "M_h_exe_mean": round(st.mean(x["M_h_exe_mean"] for x in rs), 4),
                    "obs_moves_executed": sum(x["obs_moves_executed"] for x in rs),
                    "obs_moves_blocked": sum(x["obs_moves_blocked"] for x in rs),
                    "exe_moves_placed": sum(x["exe_moves_placed"] for x in rs),
                    "feedback_delivered": sum(x["feedback_delivered"] for x in rs),
                    "simulated_days": sum(len(x["days"]) for x in rs),
                    "observation_acquisitions": sum(x["observations"] for x in rs),
                    "completed_of_activities": f"{sum(x['completed'] for x in rs)}/{sum(x['activities'] for x in rs)}",
                    "days_with_carry_over": sum(x["n_days_with_carry"] for x in rs),
                    "continuity_ok": all(x["continuity_ok"] for x in rs),
                    "held_across_sessions": any(x["held_across_sessions"] for x in rs)})
    ex = next(r for r in d5["rows"] if r["robot"] == "Never" and r["cross_session_carry"])
    (dest / "WP5" / "wp5_aggregate.json").write_text(json.dumps({
        "protocol": d5["rows"][0]["protocol"], "n_deployments": len(d5["rows"]),
        "n_sessions": sum(len(r["days"]) for r in d5["rows"]),
        "guard_putdowns": sum(len(x.get("end_of_day_putdown_guard", [])) for r in d5["rows"] for x in r["days"]),
        "table": tab, "cross_session_example": {k: ex[k] for k in ("hid", "robot", "search", "seed", "cross_session_carry")}},
        indent=1, default=str))
    src["WP5"] = [sha(runs / "wp45" / "wp5_deployment.json")]
    # WP2 controls + loop rows
    shutil.copy(runs / "wp2_controls" / "wp2_controls.json", dest / "WP2" / "wp2_controls.json")
    for t in ("priv", "sens_distinct", "sens_lookalike"):
        p = runs / "wp2" / t / "rows.json"
        if p.exists():
            rows = json.loads(p.read_text())
            keep = ("tag", "tier", "policy", "household", "future", "seed", "appearance", "occupancy", "C_H_s", "M_h",
                    "intentions_sha", "attempted", "executed", "strict", "move_detail", "move_eval", "sensor_eval",
                    "completion", "error", "wall_total_s")
            (dest / "WP2" / f"loop_{t}.json").write_text(json.dumps([{k: r.get(k) for k in keep} for r in rows], indent=1,
                                                                    default=str))
            src[f"WP2_{t}"] = [sha(p)]
    # WP1
    shutil.copy(runs / "static" / "static.json", dest / "WP1" / "static.json")
    for ap in ("lookalike", "distinct"):
        p = runs / f"tl_{ap}" / "timeline_summary.json"
        if p.exists():
            sm = json.loads(p.read_text())
            for s_ in sm:
                for c in s_["configs"].values():
                    c.pop("events", None)
            (dest / "WP1" / f"timeline_summary_{ap}.json").write_text(json.dumps(sm, indent=1))
            src[f"WP1_{ap}"] = [sha(p)] + [sha(q) for q in sorted((runs / f"tl_{ap}").glob("timeline_*.json"))]
    # embodied extras
    if (runs / "side_counter" / "side_counter_audit.json").exists():
        shutil.copy(runs / "side_counter" / "side_counter_audit.json", dest / "WP1" / "side_counter_audit.json")
    if (runs / "wp6_embodied" / "rows.json").exists():
        rows = json.loads((runs / "wp6_embodied" / "rows.json").read_text())
        keep = ("household", "future", "seed", "arm", "status", "C_H_s", "M_h", "symbolic_C_H", "symbolic_M_h", "moves",
                "move_eval", "by_cat", "intentions_sha", "error")
        (dest / "WP6" / "embodied_where_probes.json").write_text(json.dumps([{k: r.get(k) for k in keep} for r in rows],
                                                                            indent=1, default=str))
    if (runs / "wp5_embodied" / "wp5_embodied.json").exists():
        shutil.copy(runs / "wp5_embodied" / "wp5_embodied.json", dest / "WP5" / "wp5_embodied.json")
    # figures
    for f in sorted((runs / "figures").glob("*.png")):
        shutil.copy(f, dest / "figures" / f.name)
    (dest / "SOURCES.json").write_text(json.dumps({"app_code_sha": code, "full_files": src}, indent=1))
    print("packaged", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args()
    main(a.runs, a.dest)
