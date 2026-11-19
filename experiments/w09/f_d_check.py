"""W09 final Phase D analysis (reads run dirs only; writes --report json). Spec amendment v1.2/v1.3.

Inputs: --hybrid <dir with seed<N>_<R1|R2>/summary.json (+ exec_gdr/result.json)> ; --kgdr <run_episode dir with
seed<N>_<R1|R2>/result.json> (K+GDR0) ; --p3 <P3 split runs dir> for the K plan-sha consistency check.
Arms: K (KinDER bilevel, from ref.json), H-nat (hybrid cuTAMP, native margins), H-nat+GDR0, H-sym (--hybrid-sym:
v1.3 compensation variant), K+GDR0. Never collapsed into one score.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

FLAGS = ("grasp_success", "carry_success", "release_success", "on_target_layer", "strict_clean")


def row_from_contract(c: dict | None, plan_found: bool, official: bool | None, steps, latency) -> dict:
    c = c or {}
    r = {"plan_found": bool(plan_found), "official": bool(official), "steps": steps, "latency_s": latency,
         "reverts": c.get("n_reverts_manip"), "category": c.get("failure_category") or ("no_plan" if not plan_found
                                                                                          else "not_executed"),
         "gap_mm": (c.get("final") or {}).get("bottom_minus_board2_top_mm") if c.get("release_success") else None,
         "min_arm_z_mm": c.get("min_arm_aabb_z_mm"),
         "gap_at_first_open_mm": (c.get("at_first_open") or {}).get("bottom_minus_board2_top_mm")}
    for f in FLAGS:
        r[f] = bool(c.get(f))
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", type=Path, required=True)
    ap.add_argument("--kgdr", type=Path)
    ap.add_argument("--hybrid-sym", type=Path)
    ap.add_argument("--p3", type=Path)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    rows: dict = {}
    sha_check = {"n": 0, "equal": 0, "diff": []}
    for d in sorted(a.hybrid.glob("seed*_R*")):
        m = re.match(r"seed(\d+)_(R\d)", d.name)
        if not m or not (d / "summary.json").exists():
            continue
        seed, mode = int(m.group(1)), m.group(2)
        s = json.loads((d / "summary.json").read_text())
        ref = json.loads((d / "ref" / "ref.json").read_text())
        rows[("K", mode, seed)] = row_from_contract((ref.get("K_probe") or {}).get("contract"), ref.get("K_plan_found"),
                                                    ref.get("K_success"), ref.get("K_steps"), ref.get("K_planning_time_s"))
        ex = s.get("exec") or {}
        lat = s.get("cutamp_planning_wall_s")
        rows[("H-nat", mode, seed)] = row_from_contract(ex.get("contract"), s.get("plan_found"), ex.get("success"),
                                                        ex.get("steps"), lat)
        rows[("H-nat", mode, seed)]["stop"] = s.get("stop")
        rows[("H-nat", mode, seed)]["nav2_planning_s"] = s.get("nav2_planning_time_s")
        g = d / "exec_gdr" / "result.json"
        if g.exists():
            r = json.loads(g.read_text())
            rows[("H-nat+GDR0", mode, seed)] = row_from_contract(r.get("contract"), s.get("plan_found"),
                                                                 r.get("success"), r.get("steps"), lat)
            rows[("H-nat+GDR0", mode, seed)]["gdr"] = (r.get("gdr") or {}).get("end")
        elif s.get("plan_found") is False or "undefined" in str(s.get("stop")):
            rows[("H-nat+GDR0", mode, seed)] = rows[("H-nat", mode, seed)]
        if a.p3 is not None:
            q = a.p3 / f"seed{seed}_{mode}" / "result.json"
            if q.exists() and ref.get("K_plan_sha256"):
                sha_check["n"] += 1
                if json.loads(q.read_text()).get("plan_actions_sha256") == ref["K_plan_sha256"]:
                    sha_check["equal"] += 1
                else:
                    sha_check["diff"].append(f"seed{seed}_{mode}")
    if a.hybrid_sym is not None:
        for d in sorted(a.hybrid_sym.glob("seed*_R*")):
            m = re.match(r"seed(\d+)_(R\d)", d.name)
            if not m or not (d / "summary.json").exists():
                continue
            s = json.loads((d / "summary.json").read_text())
            ex = s.get("exec") or {}
            rows[("H-sym", m.group(2), int(m.group(1)))] = row_from_contract(
                ex.get("contract"), s.get("plan_found"), ex.get("success"), ex.get("steps"), s.get("cutamp_planning_wall_s"))
            rows[("H-sym", m.group(2), int(m.group(1)))]["stop"] = s.get("stop")
    if a.kgdr is not None:
        for f in sorted(a.kgdr.glob("seed*_R*/result.json")):
            m = re.match(r"seed(\d+)_(R\d)", f.parent.name)
            r = json.loads(f.read_text())
            rows[("K+GDR0", m.group(2), int(m.group(1)))] = row_from_contract(
                r.get("contract"), r.get("plan_found", True), r.get("success"), r.get("steps"), r.get("planning_time_s"))
    table = {}
    for arm in ("K", "K+GDR0", "H-sym", "H-nat", "H-nat+GDR0"):
        for mode in ("R1", "R2"):
            rs = [v for (a2, m2, _), v in sorted(rows.items()) if a2 == arm and m2 == mode]
            if not rs:
                continue
            lat = [r["latency_s"] for r in rs if r["latency_s"] is not None and r["plan_found"]]
            steps = [r["steps"] for r in rs if r["steps"] and r["plan_found"]]
            cats: dict = {}
            for r in rs:
                cats[r["category"]] = cats.get(r["category"], 0) + 1
            table[f"{arm}|{mode}"] = {
                "n": len(rs), "plan_found": sum(r["plan_found"] for r in rs),
                **{f: sum(r[f] for r in rs) for f in FLAGS}, "official": sum(r["official"] for r in rs),
                "any_revert": sum(bool(r["reverts"]) for r in rs),
                "latency_s_median": round(st.median(lat), 2) if lat else None,
                "latency_s_max": round(max(lat), 2) if lat else None,
                "steps_median": st.median(steps) if steps else None, "categories": cats,
                "gaps_mm": [r["gap_mm"] for r in rs]}
    out = {"table": table, "k_plan_sha_equals_p3": sha_check,
           "rows": {f"{k[0]}|{k[1]}|seed{k[2]}": v for k, v in sorted(rows.items())}}
    a.report.write_text(json.dumps(out, indent=1, default=str))
    print("K plan sha == P3:", sha_check)
    for k, t in table.items():
        print(k.ljust(10), f"n {t['n']} plan {t['plan_found']} grasp {t['grasp_success']} carry {t['carry_success']} "
              f"release {t['release_success']} on_layer {t['on_target_layer']} STRICT {t['strict_clean']} "
              f"official {t['official']} rev {t['any_revert']} lat {t['latency_s_median']}/{t['latency_s_max']} "
              f"steps {t['steps_median']} {t['categories']}")


if __name__ == "__main__":
    main()
