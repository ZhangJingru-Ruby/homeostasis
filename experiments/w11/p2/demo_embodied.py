"""W11 Phase II G5.1 / G6.3: embodied Shelf3D+ episodes with the hh2 engine + W03-layout frames from actual execution.

Frames are rendered from the live KinDER scene (visualization cameras) at every resident action (walks interpolated
along the declared route: visual approximation, not collision-checked) and every 6th env step of a robot MOVE.
Panel fields come from live engine state; EVAL fields (activity labels, commitments, effort categories, burden) are
evaluator annotations and are drawn muted. Robot fields are its own observation / decision.
  python experiments/w11/p2/demo_embodied.py --household H_AA --program cooking --variant future_B \
      --policies Never WaitK --seed 100 --out <dir> [--no-render]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hh2 import render as R  # noqa: E402
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.resident import EFFORT_CATS  # noqa: E402
from hh2.shelf_env import EmbodiedObserver, ShelfWorld  # noqa: E402

PROG_NAME = {"reading": "Reading", "cooking": "Interrupted Cooking"}
STATUS = {"start": "ACTIVE", "suspend": "SUSPENDED", "resume": "RESUMED", "complete": "COMPLETE",
          "abandon": "ABANDONED"}
CAT_COL = {"find": R.EFFORT, "retrieve": (255, 160, 120), "clear": (255, 200, 90), "recover": (230, 120, 200),
           "tidy": (130, 140, 155)}


class Demo:
    def __init__(self, world, binding, profile, it, policy_name, render=True, cams=None, prov=None) -> None:
        self.w, self.b, self.p, self.it, self.pol = world, binding, profile, it, policy_name
        self.render = render
        self.cams = cams or (R.OVERVIEW_SHELF3D, R.CLOSEUPS_SHELF3D)
        self.prov = prov or ["decision: visibility_filtered (seg px; sim identity)",
                             "planning: privileged · resident proxy non-colliding"]
        self.frames, self.holds, self.n_seen = [], [], 0
        self.last_obs, self.last_dec, self.moving, self.move_k = None, None, None, 0
        self.res = self.rec = None

    # ---- hooks
    def created(self, res, rec, hist):
        self.res, self.rec = res, rec
        res.listeners.append(self.on_change)

    def decision(self, t, obs, a):
        self.last_obs, self.last_dec = obs, {"t": t, **a}
        if a["action"] == "MOVE":
            self.moving, self.move_k = a, 0
            self.snap(t, hold=12, note=f"robot decides MOVE {a['target']} -> {a['dest']}")

    def after_move(self, t, rep):
        self.moving = None
        self.snap(t, hold=22, note=f"MOVE result: {rep['completion']}, placed={rep['placed']}, "
                                   f"strict={rep.get('full_move_strict')}")

    def move_frame(self):
        self.move_k += 1
        if self.move_k % 10 == 0:
            self.snap(self.last_dec["t"], hold=1, note=f"MOVE executing (env step {self.move_k})")

    def on_change(self, t):
        new = self.res.records[self.n_seen:]
        self.n_seen = len(self.res.records)
        for r in new:
            if r["prim"] == "navigate" and self.render:
                self._walk(r)
            hold = {"take": 10, "put_down": 10, "inspect": 8, "inspect_region": 12, "use": 8, "wait": 6}.get(r["prim"], 4)
            if r["category"] in EFFORT_CATS:
                hold += 8
            self.snap(r["t_end"], hold=hold, note=self._act_txt(r), rec=r)

    def _walk(self, r):
        import math
        zf, zt = r["zone_from"], r["zone_to"]
        n = 6 if "AWAY" not in (zf, zt) else 4
        held = list(self.res.holding)
        for k in range(1, n):
            f = k / n
            x, y = self.b.point_on_route(zf, zt, f)
            x2, y2 = self.b.point_on_route(zf, zt, min(1.0, f + 0.05))
            yaw = math.atan2(y2 - y, x2 - x) - math.pi / 2
            self.w.place_proxy_xy(x, y, yaw)
            if held:
                h = math.atan2(y2 - y, x2 - x)
                self.w._write("resident_executor", {o: [x + 0.3 * math.cos(h) + 0.12 * i, y + 0.3 * math.sin(h), 1.0,
                                                        0, 0, 0, 1] for i, o in enumerate(sorted(held))}, r["t_start"])
            self.snap(r["t_start"] + f * r["duration_s"], hold=1, note=f"walking {zf} -> {zt} ({r['category']})",
                      rec=r, restore=False)
        self.w.set_resident_zone(zt)
        for o in held:
            self.w.resident_carry(o, zt, r["t_end"])

    @staticmethod
    def _act_txt(r):
        o = f" {r['obj']}" if r["obj"] else ""
        pl = f" @{r['placement']}" if r["placement"] else ""
        ok = "" if r["success"] else "  -> NOT FOUND" if r["prim"] == "inspect" else "  -> failed"
        return f"{r['prim']}{o}{pl}{ok}"

    # ---- frame
    def snap(self, t, hold=4, note="", rec=None, restore=True):
        if not self.render or self.res is None:
            return
        res = self.res
        acts = [e for e in res.events if e["kind"] in STATUS]
        status, actname = "IDLE", "not started"
        if acts:
            a = acts[-1]
            status = STATUS[a["kind"]]
            prog = res.program_of.get(a["activity"].split(":")[0], "")
            actname = f"{PROG_NAME.get(prog, prog)} ({self.it['activities'][0]['params']['variant']})"
        step = next(iter(res.current_step.values()), "") if res.current_step else ""
        eff = {}
        for r in res.records:
            eff[r["category"]] = eff.get(r["category"], 0.0) + r["duration_s"]
        c_h = sum(eff.get(c, 0.0) for c in EFFORT_CATS)
        area = 0.0
        sn = [s for s in self.rec.snaps if s["t"] <= t]
        for i, s in enumerate(sn):
            t1 = sn[i + 1]["t"] if i + 1 < len(sn) else t
            area += self.rec.d_of(s)[0] * max(0.0, t1 - s["t"])
        objs = []
        for o in self.w.objects:
            pl = self.w.placement_of(o)
            tag = "in use" if res.needed(o) or o in res.holding else ("ok" if self.p.acceptable(o, pl, res.context())
                                                                      else "off-Θ")
            objs.append((f"{o:<6} {pl:<8} EVAL: {tag}", R.WHITE if tag != "off-Θ" else (255, 170, 150)))
        ro = self.last_obs
        seen = ", ".join(f"{o}@{v}" for o, v in (ro or {}).get("objects", {}).items() if v) if ro else "-"
        hz = [z for z, v in (ro or {}).get("human", {}).items() if v == "detected"] if ro else []
        dec = self.last_dec
        if self.moving:
            rline = f"MOVE {self.moving['target']} -> {self.moving['dest']}  (executing)"
        elif dec:
            rline = f"{dec['action']}" + (f" {dec.get('target')} -> {dec.get('dest')}" if dec["action"] == "MOVE" else "")
        else:
            rline = "-"
        panel = {"clock": f"t = {t / 60:5.1f} min", "activity": actname, "status": status, "step": step,
                 "sections": [
                     ("RESIDENT  (hh2 engine; categories EVAL)", [f"@{res.zone}  holding: {', '.join(res.holding) or '-'}",
                                                                  note[:52]]),
                     ("OBJECTS  (cube proxies; placement = sim truth)", objs),
                     (f"ROBOT  ({self.pol}; own observation + decision)",
                      [rline, (f"why: {(dec or {}).get('why', '')}"[:52], R.MUTED),
                       (f"sees: {seen}"[:52], R.MUTED), (f"human seen at: {', '.join(hz) or 'nowhere'}", R.MUTED)]),
                     ("PROVENANCE", [(x, R.MUTED) for x in self.prov]),
                     ("HUMAN OUTCOMES (W07 meter, EVAL, simulated s)",
                      [f"C_H {c_h:5.1f} s  (find {eff.get('find', 0):.0f} · retr {eff.get('retrieve', 0):.0f}"
                       f" · clear {eff.get('clear', 0):.0f} · recov {eff.get('recover', 0):.0f})",
                       f"tidy {eff.get('tidy', 0):.0f} s (not in eq.1) · ∫D dt {area:6.0f} s"])]}
        T = self.p.horizon_s
        segs, cur, t0 = [], None, 0.0
        for e in acts:
            if e["t"] > t:
                break
            if cur:
                segs.append((t0, e["t"], R.STATUS_COLOR[cur], cur))
            cur, t0 = STATUS[e["kind"]], e["t"]
        if cur:
            segs.append((t0, t, R.STATUS_COLOR[cur], cur))
        effs = [(r["t_start"], r["t_end"] + 25, CAT_COL[r["category"]], "") for r in res.records
                if r["category"] in CAT_COL and r["t_start"] <= t]
        moves = [(d["t"], R.ROBOT, "MOVE") for d in getattr(self, "decs", []) if d["t"] <= t]
        if dec and dec["action"] == "MOVE" and (dec["t"], R.ROBOT, "MOVE") not in moves:
            moves.append((dec["t"], R.ROBOT, "MOVE"))
            self.decs = getattr(self, "decs", []) + [dec]
        tl = {"t_max": T, "t_now": t, "t_now_label": f"{t / 60:.1f} min",
              "rows": [("activity (EVAL)", segs), ("human effort", effs),
                       ("robot MOVE", [(m[0] - 20, m[0] + 20, R.ROBOT, "") for m in moves])],
              "markers": moves,
              "legend": "effort: red find · orange retrieve · yellow clear · pink recover · grey tidy (not eq.1)"}
        scene = R.scene_with_insets(self.w.cid, *self.cams)
        self.frames.append(R.compose(scene, panel, tl))
        self.holds.append(hold)


def run_one(household, program, variant, policy, seed, out: Path, render=True, awareness="unaware", forced=None,
            env="shelf3d"):
    if env == "prpl":
        from hh2.prpl_env import CLOSEUPS_PRPL, OVERVIEW_PRPL, PrplPrivilegedObserver, PrplWorld
        b = SceneBinding.load("prpl_lab3d_p2")
        p = HouseholdProfile.from_config(load_households("households_prpl_p2"), household)
    else:
        b = SceneBinding.load()
        p = HouseholdProfile.from_config(load_households(), household)
    fz = {"params": {"variant": variant, **(forced or {})}}
    it = draw_intentions(p, rng_streams(household, seed)["intentions"], program=program, forced=fz)
    t0 = time.time()
    if env == "prpl":
        w = PrplWorld(b, p.objects, seed)
        obs = PrplPrivilegedObserver(b)
        demo = Demo(w, b, p, it, policy, render=render, cams=(OVERVIEW_PRPL, CLOSEUPS_PRPL),
                    prov=["observation: PRIVILEGED (sim truth; no PrplLab3D poses)",
                          "planning: privileged · floor->counter only (G1-A)"])
    else:
        w = ShelfWorld(b, p.objects, seed)
        obs = EmbodiedObserver(w)
        demo = Demo(w, b, p, it, policy, render=render)
    pol = POLICIES[policy](b.robot["destinations"], b.robot["default_where"], k=2 if policy == "ProbeMove" else 5,
                           workspace=b.roles["workspace"], workspace_zone=b.roles["workspace_zone"])
    tag = f"{'PRPL_' if env == 'prpl' else ''}{household}_{program}-{variant}_{policy}_s{seed}" + \
        ("" if awareness == "unaware" else f"_{awareness}")
    r = run_episode(p, b, w, pol, HouseholdBelief(household, b.roles["workspace"], b.roles["workspace_zone"]),
                    seed=seed, observer=obs, intentions=it, awareness=awareness, out=out / tag,
                    hooks={"created": demo.created, "decision": demo.decision, "after_move": demo.after_move,
                           "move_frame": demo.move_frame})
    r.pop("_objects")
    r["guard"] = w.guard.summary()
    if hasattr(obs, "diag"):
        r["observer_diag"] = {"n": len(obs.diag), "unreached": sum(len(d["unreached"]) for d in obs.diag),
                              "obs_wall_s_mean": round(sum(d["wall_s"] for d in obs.diag) / max(1, len(obs.diag)), 3)}
    r["move_eval"] = [{k: m.get(k) for k in ("target", "dest", "completion", "placement_success", "full_move_strict",
                                             "outcome", "plan_length", "reverted_steps", "grasped_sequence",
                                             "nontarget_displacement_mm")} for m in w.moves_full]
    r["cube_map"] = w.cube_of
    r["episode_wall_s"] = round(time.time() - t0, 1)
    if demo.frames:
        r["gif"] = R.save_gif(demo.frames, demo.holds, out / tag / f"{tag}.gif")
        for k in (0, len(demo.frames) // 3, 2 * len(demo.frames) // 3, len(demo.frames) - 1):
            demo.frames[k].save(out / tag / f"frame_{k:03d}.png")
    (out / tag / "summary_embodied.json").write_text(json.dumps(r, indent=1, default=str))
    w.close()
    row = {"tag": tag, "policy": policy, "C_H_s": r["effort"]["C_H_s"], "by_cat": r["effort"]["by_category_s"],
           "M_h": r["burden"]["M_h"], "completion": r["completion"], "intentions_sha": r["intentions_sha"],
           "moves": [(m["target"], m["dest"], m["completion"], m.get("full_move_strict")) for m in r["moves"]],
           "guard_violations": r["guard"]["violations"], "history_problems": r["history_problems"],
           "wall_s": r["episode_wall_s"]}
    return r, row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--household", default="H_AA")
    ap.add_argument("--program", default="cooking")
    ap.add_argument("--variant", default="future_B")
    ap.add_argument("--policies", nargs="+", default=["Never", "WaitK"])
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--awareness", default="unaware")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--env", default="shelf3d", choices=["shelf3d", "prpl"])
    a = ap.parse_args()
    for pn in a.policies:
        _, row = run_one(a.household, a.program, a.variant, pn, a.seed, a.out, not a.no_render, a.awareness,
                         env=a.env)
        print(json.dumps(row, default=str), flush=True)


if __name__ == "__main__":
    main()
