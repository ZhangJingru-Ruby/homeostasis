"""Compact per-MOVE table from G0 run directories (reads result.json only).

  python experiments/w11/g0/summarize.py <G0>/runs/critical [<more run dirs>] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def rows(run_dirs: list[Path]) -> list[dict]:
    out = []
    for d in run_dirs:
        for f in sorted(d.glob("*/result.json")):
            r = json.loads(f.read_text())
            base = {"job": r["name"], "num_cubes": r["config"]["num_cubes"], "seed": r["config"]["seed"],
                    "agent_mode": r["config"].get("agent_mode"), "wall_clock_s": r.get("wall_clock_s"),
                    "error": r.get("error"), "env_terminated_after_moves": r.get("env_terminated_after_moves"),
                    "post_terminal_noop": r.get("post_terminal_noop"), "path": str(f.parent)}
            if not r.get("moves"):
                out.append({**base, "move": None})
            for k, m in enumerate(r.get("moves", [])):
                e = m.get("eval") or {}
                mc = e.get("A1e_mc_v1_dest") or {}
                out.append({**base, "move": k, "target": m["target"], "destination": e.get("destination"),
                            "board": m.get("board"), "plan_found": m.get("plan_found"),
                            "exception": m.get("exception"), "planning_time_s": m.get("planning_time_s"),
                            "exec_time_s": m.get("exec_time_s"), "steps": e.get("steps"),
                            "loop_exit": m.get("loop_exit"), "gdr": (m.get("gdr") or {}).get("end"),
                            "A1a": (e.get("A1a_grasp_identity") or {}).get("pass"),
                            "held": (e.get("A1a_grasp_identity") or {}).get("held_objects"),
                            "A1b": (e.get("A1b_destination") or {}).get("pass"),
                            "region": (e.get("A1b_destination") or {}).get("target_region"),
                            "A1c": (e.get("A1c_nontarget") or {}).get("pass"),
                            "nontarget_max_mm": max([v["max_translation_mm"] for v in
                                                     (e.get("A1c_nontarget") or {}).get("nontargets", {}).values()],
                                                    default=None),
                            "nontarget_max_deg": max([v["max_rotation_deg"] for v in
                                                      (e.get("A1c_nontarget") or {}).get("nontargets", {}).values()],
                                                     default=None),
                            "A1d_prev_end": ((m.get("A1d_continuity") or {}).get("prev_end_vs_pre_plan") or {}).get("max_abs_diff"),
                            "A1d_planning": ((m.get("A1d_continuity") or {}).get("planning_vs_real_env") or {}).get("max_abs_diff"),
                            "mc_version": mc.get("version"), "gap_mm": (mc.get("final") or {}).get("bottom_minus_board2_top_mm"),
                            "support_margin_mm": (mc.get("final") or {}).get("support_margin_mm"),
                            "mc_full_cat": mc.get("failure_category"),
                            "mc_w09_cat": (e.get("A1e_mc_v1_dest_w09_window") or {}).get("failure_category"),
                            "revert_steps": e.get("revert_steps"), "release_step": (e.get("events") or {}).get("release_step"),
                            "grasp_step": (e.get("events") or {}).get("grasp_step"),
                            "cube_cube_pen": mc.get("cube_cube_penetration_mm"),
                            "selective_strict": e.get("selective_strict"),
                            "selective_strict_full_move": e.get("selective_strict_full_move"),
                            "env_terminated": m.get("env_terminated")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    R = rows(a.dirs)
    cols = ("job", "move", "target", "destination", "plan_found", "steps", "held", "region", "A1a", "A1b", "A1c",
            "nontarget_max_mm", "A1d_prev_end", "A1d_planning", "gap_mm", "mc_w09_cat", "mc_full_cat", "release_step",
            "revert_steps", "gdr", "selective_strict", "selective_strict_full_move", "planning_time_s", "exec_time_s",
            "env_terminated")
    for r in R:
        print(" | ".join(f"{c}={r.get(c)}" for c in cols if r.get(c) is not None or c in ("job",)),
              ("EXC " + r["exception"][:160]) if r.get("exception") else "", ("ERR " + r["error"][:200]) if r.get("error") else "")
    if a.json:
        a.json.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
