"""W09 final Phase C/D orchestrator (homeostasis .venv): one HYBRID cuTAMP-Kinova Shelf3D episode, end to end.

ref (KinDER bilevel reference, venv) -> P1 cuTAMP pick (pixi) -> exec stage 1 (nav-1 + P1 + nav-2, venv)
-> P2 cuTAMP held-start place (pixi) -> exec full (venv, MC-v1, optional video / GDR) -> summary.json.
Every subprocess command, exit code and wall time is logged in summary.json["commands"]. Frozen method settings are in
METHOD (written to summary.json); change them only through a spec amendment.
Usage: f_c_run.py --seed N --arm R1|R2 --cache-root <P3 split dir> --out <dir> [--video] [--gdr] [--skip-ref]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WS = REPO.parents[1]
VENV_PY = REPO / ".venv" / "bin" / "python"
PIXI = ["pixi", "run", "--frozen", "--manifest-path", str(WS / "references" / "tiptop" / "pixi.toml"), "python",
        "-X", "faulthandler"]
# v1.5: native cuTAMP collision margins (bottom_comp 0); KinDER's 5 mm release band is met by execution-layer GDR0
METHOD = {"frame": "S", "bottom_comp_mm": 0.0, "comp_mode": "sym", "support_tol_m": 0.003, "max_loop_s": 30.0,
          "cutamp_seed": 0,
          "placement_check": "obb", "p1_floor_drop_m": 0.015, "max_motion_refine_attempts": 25,
          "grasps": "standing_grasps (6: 2 finger flips x 3 offsets)"}  # v1.3 floor 0.008->0.015, refine cap 25; v1.4 comp_mode bottom


def run(cmd: list[str], cwd: Path, log: Path, rows: list) -> int:
    t0 = time.time()
    with log.open("w") as f:
        rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
    rows.append({"cmd": " ".join(map(str, cmd)), "cwd": str(cwd), "rc": rc, "wall_s": round(time.time() - t0, 2),
                 "log": str(log)})
    return rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="R1", choices=["R1", "R2"])
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--gdr", action="store_true")
    ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--variant", choices=["native", "sym"], default="native",
                    help="native = v1.5 METHOD; sym = v1.3 method (symmetric 5 mm sphere-padding compensation)")
    ap.add_argument("--also-gdr", action="store_true", help="re-execute the same frozen plans with GDR0 -> exec_gdr/")
    a = ap.parse_args()
    o = a.out
    o.mkdir(parents=True, exist_ok=True)
    method = dict(METHOD, **({"bottom_comp_mm": 5.0, "comp_mode": "sym"} if a.variant == "sym" else {}))
    cmds: list = []
    summ = {"seed": a.seed, "arm": a.arm, "variant": a.variant, "method": method, "gdr": a.gdr, "commands": cmds,
            "label": "HYBRID cuTAMP-Kinova + shared KinDER navigation"}
    kin = [str(VENV_PY), str(HERE / "f_c_kinder.py")]
    cu = PIXI + ["cutamp_shelf.py"]
    common = ["--frame", method["frame"], "--bottom-comp-mm", str(method["bottom_comp_mm"]), "--comp-mode",
              method["comp_mode"], "--support-tol",
              str(method["support_tol_m"]), "--max-loop", str(method["max_loop_s"]), "--floor-drop-p1",
              str(method["p1_floor_drop_m"]), "--max-refine", str(method["max_motion_refine_attempts"])]
    if not (a.skip_ref and (o / "ref" / "ref.json").exists()):
        run(kin + ["ref", "--seed", str(a.seed), "--arm", a.arm, "--cache-root", str(a.cache_root), "--out",
                   str(o / "ref")], REPO, o / "ref.log", cmds)
    ref = json.loads((o / "ref" / "ref.json").read_text())
    summ["K"] = {k: ref.get(k) for k in ("K_plan_found", "K_success", "K_steps", "K_planning_time_s", "K_plan_sha256")}
    summ["K"]["contract"] = (ref.get("K_probe") or {}).get("contract")
    if not ref.get("K_plan_found") or "B" not in ref:
        summ["stop"] = "no KinDER reference plan: base poses A/B undefined (hybrid not run)"
        (o / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        print(json.dumps({"seed": a.seed, "stop": summ["stop"]}))
        return
    run(cu + ["p1", "--ref", str(o / "ref"), "--out", str(o / "p1"), "--seeds", str(method["cutamp_seed"])] + common,
        HERE / "s2", o / "p1.log", cmds)
    p1 = json.loads((o / "p1" / "p1.json").read_text())[0] if (o / "p1" / "p1.json").exists() else {}
    summ["P1"] = {k: p1.get(k) for k in ("num_satisfying", "motion_plan_found", "failure_reason", "wall_s",
                                          "exception")}
    p1dir = o / "p1" / f"seed{method['cutamp_seed']}"
    if not p1.get("motion_plan_found"):
        summ["stop"] = "P1 (pick) no plan"
    else:
        run(kin + ["exec", "--ref", str(o / "ref"), "--cache-root", str(a.cache_root), "--p1", str(p1dir), "--out",
                   str(o / "exec_p1")], REPO, o / "exec_p1.log", cmds)
        if not (o / "exec_p1" / "b_state.json").exists():
            r1 = json.loads((o / "exec_p1" / "result.json").read_text())
            summ["stop"] = f"stage 1 execution: {r1.get('stop')}"
            summ["exec"] = {k: r1.get(k) for k in ("stop", "steps", "success")} | {"contract": r1.get("contract")}
        else:
            run(cu + ["p2", "--ref", str(o / "ref"), "--bstate", str(o / "exec_p1" / "b_state.json"), "--out",
                      str(o / "p2"), "--seeds", str(method["cutamp_seed"])] + common, HERE / "s2", o / "p2.log", cmds)
            p2 = json.loads((o / "p2" / "p2.json").read_text())[0] if (o / "p2" / "p2.json").exists() else {}
            summ["P2"] = {k: p2.get(k) for k in ("num_satisfying", "motion_plan_found", "failure_reason", "wall_s",
                                                  "exception")}
            if not p2.get("motion_plan_found"):
                summ["stop"] = "P2 (place) no plan"
            else:
                x = kin + ["exec", "--ref", str(o / "ref"), "--cache-root", str(a.cache_root), "--p1", str(p1dir),
                           "--p2", str(o / "p2" / "held" / f"seed{method['cutamp_seed']}"), "--out", str(o / "exec")]
                run(x + (["--video"] if a.video else []) + (["--gdr"] if a.gdr else []), REPO, o / "exec.log", cmds)
                r = json.loads((o / "exec" / "result.json").read_text())
                summ["exec"] = {k: r.get(k) for k in ("stop", "steps", "success", "nav2_planning_time_s", "gdr")}
                summ["exec"]["contract"] = r.get("contract")
                summ["stop"] = r.get("stop")
                if a.also_gdr:  # H+GDR0: identical frozen plans, execution-layer guarded descent after a refused release
                    run(kin + ["exec", "--ref", str(o / "ref"), "--cache-root", str(a.cache_root), "--p1", str(p1dir),
                               "--p2", str(o / "p2" / "held" / f"seed{method['cutamp_seed']}"), "--out",
                               str(o / "exec_gdr"), "--gdr"] + (["--video"] if a.video else []), REPO, o / "exec_gdr.log",
                        cmds)
                    rg = json.loads((o / "exec_gdr" / "result.json").read_text())
                    summ["exec_gdr"] = {k: rg.get(k) for k in ("stop", "steps", "success", "gdr")} | {
                        "contract": rg.get("contract")}
    e1 = o / "exec_p1" / "result.json"
    if e1.exists():
        summ["nav2_planning_time_s"] = json.loads(e1.read_text()).get("nav2_planning_time_s")
    summ["cutamp_planning_wall_s"] = round(sum((summ.get(k) or {}).get("wall_s") or 0 for k in ("P1", "P2")), 2)
    summ["plan_found"] = bool((summ.get("P1") or {}).get("motion_plan_found") and (summ.get("P2") or {}).get(
        "motion_plan_found"))
    (o / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    c = (summ.get("exec") or {}).get("contract") or {}
    cg = (summ.get("exec_gdr") or {}).get("contract") or {}
    print(json.dumps({"seed": a.seed, "arm": a.arm, "plan_found": summ["plan_found"], "stop": summ.get("stop"),
                      "MC_gdr": cg.get("failure_category"), "gap_gdr": (cg.get("final") or {}).get("bottom_minus_board2_top_mm"),
                      "MC": c.get("failure_category"), "gap": (c.get("final") or {}).get("bottom_minus_board2_top_mm"),
                      "reverts": c.get("n_reverts_manip"), "cutamp_s": summ["cutamp_planning_wall_s"],
                      "K_MC": (summ["K"].get("contract") or {}).get("failure_category")}))


if __name__ == "__main__":
    main()
