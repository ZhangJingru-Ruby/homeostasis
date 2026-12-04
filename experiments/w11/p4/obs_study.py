"""W11 Phase IV WP1: kitchen observation feasibility on actual PrplLab3D RGB-D renders (REPLAY study).

Two parts:
  static    declared scenes (resident absent / at 3 standing positions; objects apart / adjacent / held near the
            resident; island candidate) x every declared view -> evaluator geometric visibility (segmentation pixels,
            EVALUATOR-ONLY) and the implemented observer's output (A5 + A4 via hh2.perception_core).
  timeline  timestamp-aware acquisition REPLAY of resident traces (hh2 T1 runs, Never policy) and one declared
            use-and-return micro-trace. Every capture renders the replayed world AT ITS OWN TIMESTAMP (robot pose from
            the config's routine with declared kinematics; objects + resident proxy from the trace). Per config:
            person / object / event observability at three levels (geometric, informative, recognised) and the
            observation-cost proxies.
Not a concurrent simulation: the resident trace is fixed (recorded without the robot's observation motion), the robot is
teleported between declared poses for rendering, and its motion cost comes from the declared kinematics. Proxy is
non-colliding: no safety claim.
  python experiments/w11/p4/obs_study.py --part static --out <dir>
  python experiments/w11/p4/obs_study.py --part timeline --out <dir> [--configs O0,O1,...] [--seeds 100,101]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kitchen_rig as kr  # noqa: E402  (sets sys.path)
import obs_configs as oc  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.history import PublicHistory  # noqa: E402
from hh2.perception_core import PerceptionCore, declared_zone_volumes  # noqa: E402

BINDING = "prpl_lab3d_p3_counter"
HOUSEHOLDS = "households_prpl_p3_counter"
OBJECTS = ["spice", "bowl"]
S0 = {"spice": ("COUNTER_RIGHT", "a"), "bowl": ("COUNTER_RIGHT", "b")}
TAU_PERSON_PX, TAU_OBJ_PX = 500, 30          # evaluator geometric-visibility thresholds (declared)
NEAR_M = 1.0                                  # potential-interference proxy radius (declared)
STANDING = {"front_left": (0.05, 1.00, math.pi / 2), "front_mid": (0.15, 1.02, math.pi / 2),
            "front_right": (0.45, 1.00, math.pi / 2), "sink": (1.18, 1.00, math.pi / 2)}
TIER = "T3-prpl-sg (replay; A5 humans + A4 depth instances; declared S0 identity seed, declared backgrounds)"


# ------------------------------------------------------------------ scene helpers
def slot_xyz(b, pl, s):
    return b.resting_pose(pl, s)[:3]


def held_xyz(xyyaw, k):
    x, y, yaw = xyyaw
    return [x + 0.3 * math.cos(yaw) + 0.12 * k * math.sin(yaw), y + 0.3 * math.sin(yaw) - 0.12 * k * math.cos(yaw), 1.0]


class Rig:
    """Per-config view production + per-view background calibration (declared empty scene: objects removed, proxy away)."""

    def __init__(self, sc: kr.KitchenScene) -> None:
        self.sc, self.bg = sc, {}

    def views(self, pose: str | None = None, ext: str | None = None) -> list[dict]:
        if pose is not None:
            base, arm = oc.POSES[pose]
            self.sc.set_robot(base, arm)
            return self.sc.onboard_views(pose)
        return [self.sc.external_view(ext, oc.EXTERNAL[ext])]

    def calibrate(self, poses, exts) -> None:
        saved = {o: kr.HIDDEN for o in OBJECTS}
        for o in OBJECTS:
            self.sc.set_object(o, saved[o])
        self.sc.set_proxy(None)
        for p in poses:
            for v in self.views(pose=p):
                self.bg[v["view"]] = v["depth"]
        for e in exts:
            for v in self.views(ext=e):
                self.bg[v["view"]] = v["depth"]


# ------------------------------------------------------------------ traces
def hh2_trace(hid: str, seed: int, program: str | None = None, forced: dict | None = None) -> dict:
    from hh2.episode import run_episode
    from hh2.policy import POLICIES
    from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams
    from hh2.world import SymbolicWorld
    b = SceneBinding.load(BINDING)
    prof = HouseholdProfile.from_config(load_households(HOUSEHOLDS), hid)
    it = draw_intentions(prof, rng_streams(hid, seed)["intentions"], program=program, forced=forced)
    w = SymbolicWorld(b, prof.objects)
    pol = POLICIES["Never"](b.robot["destinations"], b.robot["default_where"])
    r = run_episode(prof, b, w, pol, None, seed=seed, intentions=it)
    res = r["_objects"]["resident"]
    return {"name": f"{hid}_s{seed}_{it['activities'][0]['params']['variant']}", "hid": hid, "seed": seed,
            "T": prof.horizon_s, "zone_track": res.zone_track, "change_log": w.change_log, "records": res.records,
            "events": res.events, "intentions_sha": it["sha"], "kind": "hh2 T1 run (Never), replayed"}


def micro_use_and_return() -> dict:
    """DECLARED micro-trace: resident walks to the counter, takes the spice from its prep slot, uses it for 20 s, puts it
    back in the SAME slot, leaves. Spans 0-300 s; the interaction lies between two 60 s epochs (t = 133-162 s)."""
    zt = [(0.0, "AWAY", "AWAY", 0.0), (100.0, "AWAY", "COUNTER_FRONT", 130.0), (175.0, "COUNTER_FRONT", "AWAY", 205.0)]
    cl = [{"t": 0.0, "obj": "spice", "placement": "COUNTER_LEFT", "slot": "prep", "actor": "setup"},
          {"t": 0.0, "obj": "bowl", "placement": "COUNTER_LEFT", "slot": "park", "actor": "setup"},
          {"t": 136.0, "obj": "spice", "placement": "HELD", "slot": None, "actor": "resident"},
          {"t": 159.0, "obj": "spice", "placement": "COUNTER_LEFT", "slot": "prep", "actor": "resident"}]
    rec = [{"prim": "take", "category": "activity", "obj": "spice", "placement": "COUNTER_LEFT", "t_start": 133.0,
            "t_end": 136.0, "activity": "micro#1", "zone_from": "COUNTER_FRONT", "zone_to": "COUNTER_FRONT"},
           {"prim": "use", "category": "activity", "obj": "spice", "placement": None, "t_start": 136.0, "t_end": 156.0,
            "activity": "micro#1", "zone_from": "COUNTER_FRONT", "zone_to": "COUNTER_FRONT"},
           {"prim": "put_down", "category": "activity", "obj": "spice", "placement": "COUNTER_LEFT", "t_start": 156.0,
            "t_end": 159.0, "activity": "micro#1", "zone_from": "COUNTER_FRONT", "zone_to": "COUNTER_FRONT"},
           {"prim": "navigate", "category": "activity", "obj": None, "placement": None, "t_start": 175.0,
            "t_end": 205.0, "activity": "micro#1", "zone_from": "COUNTER_FRONT", "zone_to": "AWAY"}]
    return {"name": "micro_use_and_return", "hid": "declared", "seed": None, "T": 300.0, "zone_track": zt,
            "change_log": cl, "records": rec, "events": [], "kind": "declared micro-trace (replay)",
            "s0": {"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_LEFT", "park")}}


def world_at(tr: dict, b, t: float) -> dict:
    """Replayed truth at household time t (evaluator side): resident pose (or None), object placement/slot/xyz."""
    pos, facing = None, None
    zone = "AWAY"
    for (t0, a, z, t1) in tr["zone_track"]:
        if t0 <= t < t1 and a != z:
            f = (t - t0) / max(1e-9, t1 - t0)
            x, y = b.point_on_route(a, z, f)
            x2, y2 = b.point_on_route(a, z, min(1.0, f + 0.02))
            pos, facing, zone = (x, y), math.atan2(y2 - y, x2 - x), f"{a}->{z}"
            break
        if t >= t1:
            zone = z
    if pos is None and zone in b.zones and zone != "AWAY":
        pos, facing = tuple(b.zones[zone][:2]), b.zones[zone][2]
    objs = {}
    for e in tr["change_log"]:
        if e["t"] <= t + 1e-9:
            objs[e["obj"]] = (e["placement"], e["slot"])
    xyz, k = {}, 0
    for o, (pl, s) in sorted(objs.items()):
        if pl == "HELD":
            xyz[o] = held_xyz((*pos, facing), k) if pos else kr.HIDDEN
            k += 1
        else:
            xyz[o] = slot_xyz(b, pl, s)
    return {"resident": None if pos is None else (pos[0], pos[1], facing), "zone": zone, "objects": objs, "xyz": xyz}


def apply(sc, st):
    sc.set_proxy(st["resident"])
    for o, p in st["xyz"].items():
        sc.set_object(o, p)


def gt_events(tr: dict, b) -> list[dict]:
    """Evaluator ground-truth human-object events (GO list) from resident action records."""
    ws, wz, aw = b.roles["workspace"], b.roles["workspace_zone"], b.roles["away_zone"]
    susp = [e["t"] for e in tr.get("events", []) if e["kind"] == "suspend"]
    out = []
    for r in tr["records"]:
        p, c, pl = r["prim"], r["category"], r.get("placement")
        objs = [o for o in (r.get("obj") or "").split(",") if o]
        if p == "take":
            ty = ({"clear": "clear", "recover": "relocate", "tidy": "put-back"}.get(c) or
                  ("resume" if pl == ws and any(s < r["t_start"] for s in susp) else
                   "retrieve" if pl != ws else "pick-up(ws)"))
            fam = "pickup"
        elif p == "put_down":
            ty = {"clear": "clear", "recover": "relocate", "tidy": "put-back"}.get(c) or ("park" if pl == ws else "put-back")
            fam = "putdown"
        elif p == "use":
            ty, fam = "use", "use"
        elif p == "navigate" and r.get("zone_from") == wz and r.get("zone_to") == aw:
            ty, fam, objs = "leave", "leave", [None]
        else:
            continue
        for o in objs:
            out.append({"type": ty, "family": fam, "obj": o, "placement": pl, "t0": r["t_start"], "t1": r["t_end"]})
    return out


# ------------------------------------------------------------------ capture schedule (declared kinematics)
def schedule(cfg: dict, T: float, start_pose: str | None) -> list[dict]:
    """Static part of the routine. O2's adaptive extra views are decided online (see run_config)."""
    caps, cur = [], start_pose
    t = 0.0
    k = 0
    while t <= T + 1e-9:
        if cfg["routine"]:
            order = sorted(cfg["routine"], key=lambda p: oc.travel_cost(cur, p)["t_s"] if cur else 0.0)
            tc = t
            for p in order:
                c = oc.travel_cost(cur, p) if cur else {"base_m": 0.0, "rot_rad": 0.0, "arm_rad": 0.0, "t_s": 0.0}
                tc += c["t_s"]
                caps.append({"t": tc + oc.KIN["t_capture_s"], "poses": [p], "ext": [], "epoch": k, "move": c,
                             "t_move0": tc - c["t_s"]})
                tc += oc.KIN["t_capture_s"]
                cur = p
        else:
            caps.append({"t": t + oc.KIN["t_capture_s"] * (1 if cfg["onboard"] else 0), "poses": list(cfg["onboard"]),
                         "ext": list(cfg["external"]), "epoch": k, "move": None, "t_move0": t})
        k += 1
        t = k * cfg["every_s"]
    return caps


def robot_pos_at(path: list[tuple], t: float):
    """path = [(t0, t1, xy0, xy1)] piecewise motion; stationary between segments."""
    xy = path[0][2]
    for (t0, t1, a, c) in path:
        if t < t0:
            break
        if t0 <= t < t1:
            f = (t - t0) / max(1e-9, t1 - t0)
            return (a[0] + f * (c[0] - a[0]), a[1] + f * (c[1] - a[1])), True
        xy = c
    return xy, False


def run_config(name: str, tr: dict, sc, rig: Rig, b, save_views: Path | None = None) -> dict:
    cfg = oc.CONFIGS[name]
    start = (cfg["onboard"] or cfg["routine"] or [None])[0]
    caps = schedule(cfg, tr["T"], start)
    s0 = tr.get("s0", S0)
    zones = declared_zone_volumes(b, [b.roles["workspace_zone"]])
    core = PerceptionCore(b, s0, zones, rig.bg, TIER)
    hist = PublicHistory(b, tr["hid"], 0)
    cost = {"base_m": 0.0, "rot_rad": 0.0, "arm_rad": 0.0, "captures": 0, "views": 0, "viewpoint_changes": 0,
            "obs_motion_s": 0.0, "capture_s": 0.0, "processing_wall_s": 0.0, "extra_views_o2": 0}
    path = [(0.0, 0.0, oc.POSES[start][0][:2], oc.POSES[start][0][:2])] if start else [(0.0, 0.0, None, None)]
    rows, last_known = [], {o: s0[o][0] for o in s0}
    budget = (cfg.get("adaptive") or {}).get("budget", 0)
    i = 0
    queue = list(caps)
    while queue:
        cp = queue.pop(0)
        if cp["move"]:
            m = cp["move"]
            cost["base_m"] += m["base_m"]
            cost["rot_rad"] += m["rot_rad"]
            cost["arm_rad"] += m["arm_rad"]
            cost["obs_motion_s"] += m["t_s"]
            if m["base_m"] > 1e-9 or m["rot_rad"] > 1e-9:
                cost["viewpoint_changes"] += 1
                a = path[-1][3]
                path.append((cp["t_move0"], cp["t_move0"] + m["t_s"], a, oc.POSES[cp["poses"][0]][0][:2]))
        st = world_at(tr, b, cp["t"])
        apply(sc, st)
        t_w = time.time()
        views = []
        for p in cp["poses"]:
            views += rig.views(pose=p)
        for e in cp["ext"]:
            views += rig.views(ext=e)
        obs = core.observe(views, cp["t"], tag=f"{name}:{'+'.join(cp['poses'] + cp['ext'])}")
        cost["processing_wall_s"] += time.time() - t_w
        cost["captures"] += 1
        cost["views"] += len(views)
        cost["capture_s"] += oc.KIN["t_capture_s"] if cp["poses"] else 0.0
        hist.append_observation(obs)
        px = {}
        for v in views:
            for k_, n in v["_eval_pixels"].items():
                px[k_] = max(px.get(k_, 0), n)
        for o, pl in obs["objects"].items():
            if pl is not None:
                last_known[o] = pl
        rows.append({"t": round(cp["t"], 3), "epoch": cp["epoch"], "poses": cp["poses"], "ext": cp["ext"],
                     "obs": {k_: obs[k_] for k_ in ("human", "objects", "object_state")}, "eval_px": px,
                     "truth": {"zone": st["zone"], "objects": {o: v[0] for o, v in st["objects"].items()},
                               "resident_xy": st["resident"][:2] if st["resident"] else None}})
        if save_views is not None and (cp["epoch"] % 1 == 0):
            save_views.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_views / f"{name}_{i:04d}_t{int(cp['t'])}.npz",
                                **{v["view"]: v["rgb"] for v in views})
        i += 1
        ad = cfg.get("adaptive")
        if ad and budget > 0 and cp["poses"] == cfg["onboard"]:
            trig = oc.o2_trigger(obs, last_known, core.last["age_s"], ad["stale_s"], b.roles["workspace_zone"])
            if trig and trig[1] in ad["side_of"]:
                side = ad["side_of"][trig[1]]
                go, back = oc.travel_cost(cfg["onboard"][0], side), oc.travel_cost(side, cfg["onboard"][0])
                t1 = cp["t"] + go["t_s"] + oc.KIN["t_capture_s"]
                nxt = queue[0]["t"] if queue else tr["T"]
                if t1 + back["t_s"] < nxt:
                    budget -= 1
                    cost["extra_views_o2"] += 1
                    queue.insert(0, {"t": t1, "poses": [side], "ext": [], "epoch": cp["epoch"], "move": go,
                                     "t_move0": cp["t"], "trigger": trig})
                    queue.insert(1, {"t": t1 + back["t_s"], "poses": [], "ext": [], "epoch": cp["epoch"], "_return": True,
                                     "move": back, "t_move0": t1, "skip_capture": True})
                    rows[-1]["o2_trigger"] = list(trig)
        if queue and queue[0].get("skip_capture"):
            r = queue.pop(0)
            m = r["move"]
            cost["base_m"] += m["base_m"]
            cost["rot_rad"] += m["rot_rad"]
            cost["arm_rad"] += m["arm_rad"]
            cost["obs_motion_s"] += m["t_s"]
            cost["viewpoint_changes"] += 1
            a = path[-1][3]
            path.append((r["t_move0"], r["t_move0"] + m["t_s"], a, oc.POSES[cfg["onboard"][0]][0][:2]))
    # potential-interference proxies (1 s sampling): robot base within NEAR_M of the resident
    near_ops, near_all = 0.0, 0.0
    if start:
        for s in np.arange(0.0, tr["T"], 1.0):
            st = world_at(tr, b, float(s))
            if st["resident"] is None:
                continue
            xy, moving = robot_pos_at(path, float(s))
            if math.dist(xy, st["resident"][:2]) < NEAR_M:
                near_all += 1.0
                near_ops += 1.0 if moving else 0.0
    cost.update(near_resident_during_obs_motion_s=near_ops, near_resident_any_s=near_all,
                declared_observation_s=round(cost["obs_motion_s"] + cost["capture_s"], 2))
    cost = {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in cost.items()}
    return {"config": name, "rows": rows, "public_events": hist.events, "cost": cost, "diag": core.diag}


# ------------------------------------------------------------------ observability levels
PUB = {"pickup": {"disappeared", "held_inferred", "relocated"}, "putdown": {"appeared", "put_down_inferred", "relocated"},
       "leave": {"resident_left"}}


def levels(ev: dict, rows: list[dict], pub: list[dict], b) -> dict:
    ts = [r["t"] for r in rows]
    inside = [r for r in rows if ev["t0"] <= r["t"] <= ev["t1"]]
    o = ev["obj"]
    geo = any(r["eval_px"].get("resident", 0) >= TAU_PERSON_PX and (o is None or r["eval_px"].get(o, 0) >= TAU_OBJ_PX)
              for r in inside)
    before = [r for r in rows if r["t"] <= ev["t0"]]
    after = [r for r in rows if r["t"] >= ev["t1"]]
    info = geo
    if not info and before and after and o is None:          # leave: person seen before, workspace zone empty after
        info = before[-1]["eval_px"].get("resident", 0) >= TAU_PERSON_PX and \
            after[0]["truth"]["zone"] != b.roles["workspace_zone"]
    if not info and before and after and o is not None:
        a, c = before[-1], after[0]
        changed = a["truth"]["objects"].get(o) != c["truth"]["objects"].get(o)
        vis = a["eval_px"].get(o, 0) >= TAU_OBJ_PX or c["eval_px"].get(o, 0) >= TAU_OBJ_PX
        info = changed and vis
    if ev["family"] == "use":
        rec = None                      # no implemented use recogniser: unsupported
    else:
        t_hi = after[0]["t"] if after else float("inf")
        fam = PUB[ev["family"]]
        rec = any(e["type"] in fam and ev["t0"] < e["t"] <= t_hi + 1e-9 and
                  (e.get("obj") == o if o else e.get("zone") == b.roles["workspace_zone"]) for e in pub)
    return {"geometric": geo, "informative": info, "recognised": rec, "n_captures_inside": len(inside),
            "next_capture_t": after[0]["t"] if after else None, "prev_capture_t": before[-1]["t"] if before else None}


def summarize(tr, runs, b) -> dict:
    evs = gt_events(tr, b)
    out = {"trace": tr["name"], "kind": tr["kind"], "n_events": len(evs), "configs": {}}
    for name, r in runs.items():
        rows = r["rows"]
        pres = [x for x in rows if x["truth"]["resident_xy"] is not None and x["truth"]["zone"] == "COUNTER_FRONT"]
        person_geo = sum(x["eval_px"].get("resident", 0) >= TAU_PERSON_PX for x in pres)
        person_det = sum(x["obs"]["human"].get("COUNTER_FRONT") == "detected" for x in pres)
        absent = [x for x in rows if x["truth"]["zone"] == "AWAY"]
        fp = sum(x["obs"]["human"].get("COUNTER_FRONT") == "detected" for x in absent)
        ob = {}
        for o in OBJECTS:
            rest = [x for x in rows if x["truth"]["objects"].get(o) not in (None, "HELD")]
            ob[o] = {"resting_captures": len(rest),
                     "geometric": sum(x["eval_px"].get(o, 0) >= TAU_OBJ_PX for x in rest),
                     "detected_correct": sum(x["obs"]["objects"].get(o) == x["truth"]["objects"].get(o) for x in rest),
                     "detected_wrong": sum(x["obs"]["objects"].get(o) not in (None, x["truth"]["objects"].get(o))
                                           for x in rest),
                     "ambiguous": sum(x["obs"]["object_state"].get(o) == "ambiguous" for x in rest)}
        lv = [dict(ev, **levels(ev, rows, r["public_events"], b)) for ev in evs]
        by = {}
        for e in lv:
            d = by.setdefault(e["type"], {"n": 0, "geometric": 0, "informative": 0, "recognised": 0, "unsupported": 0})
            d["n"] += 1
            d["geometric"] += e["geometric"]
            d["informative"] += e["informative"]
            if e["recognised"] is None:
                d["unsupported"] += 1
            else:
                d["recognised"] += e["recognised"]
        out["configs"][name] = {"person": {"captures_resident_at_counter": len(pres), "geometric": person_geo,
                                           "detected": person_det, "false_detected_when_away": fp,
                                           "captures_away": len(absent)},
                                "objects": ob, "events_by_type": by, "events": lv, "cost": r["cost"],
                                "n_public_events": len(r["public_events"])}
    return out


# ------------------------------------------------------------------ static scenes
def static_part(out: Path) -> dict:
    from PIL import Image
    b = SceneBinding.load(BINDING)
    sc = kr.KitchenScene(b, OBJECTS, seed=100, egl=False)
    rig = Rig(sc)
    rig.calibrate(list(oc.POSES), list(oc.EXTERNAL))
    zones = declared_zone_volumes(b, ["COUNTER_FRONT"])
    arr = {"apart": {"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_RIGHT", "a")},
           "adjacent": {"spice": ("COUNTER_LEFT", "prep"), "bowl": ("COUNTER_LEFT", "side")},
           "both_prep_side": {"spice": ("COUNTER_LEFT", "park"), "bowl": ("COUNTER_LEFT", "prep")}}
    scenes = []
    for an, a in arr.items():
        scenes.append({"scene": f"{an}|absent", "arr": a, "res": None, "held": None})
        for sn, xy in STANDING.items():
            scenes.append({"scene": f"{an}|{sn}", "arr": a, "res": xy, "held": None})
    scenes.append({"scene": "held_spice|front_mid", "arr": {"bowl": ("COUNTER_LEFT", "prep")}, "res": STANDING["front_mid"],
                   "held": "spice"})
    rows = []
    (out / "static_views").mkdir(parents=True, exist_ok=True)
    for scn in scenes:
        for o in OBJECTS:
            sc.set_object(o, kr.HIDDEN)
        for o, (pl, s) in scn["arr"].items():
            sc.set_object(o, slot_xyz(b, pl, s))
        sc.set_proxy(scn["res"])
        if scn["held"]:
            sc.set_object(scn["held"], held_xyz(scn["res"], 0))
        for vp in list(oc.POSES) + [f"ext:{e}" for e in oc.EXTERNAL]:
            views = rig.views(ext=vp[4:]) if vp.startswith("ext:") else rig.views(pose=vp)
            s0 = {o: scn["arr"][o] for o in scn["arr"]}
            core = PerceptionCore(b, s0, zones, rig.bg, TIER)
            obs = core.observe(views, 0.0)
            for v in views:
                rows.append({"scene": scn["scene"], "viewpoint": vp, "view": v["view"], "eval_px": v["_eval_pixels"]})
            rows.append({"scene": scn["scene"], "viewpoint": vp, "view": "OBSERVER(all views of this viewpoint)",
                         "human": obs["human"].get("COUNTER_FRONT"), "objects": obs["objects"],
                         "object_state": obs["object_state"], "n_instances": core.last and len(core.last["instances"])})
            for v in views:
                Image.fromarray(v["rgb"]).save(out / "static_views" / f"{scn['scene'].replace('|', '__')}__{v['view']}.png")
    # island candidate (render-only box; geometry-only visibility study)
    isl = {"center": (0.9, -0.75, 0.415), "half": (0.45, 0.3, 0.415)}
    sc.add_box("island", isl["center"], isl["half"])
    top = isl["center"][2] + isl["half"][2]
    for o in OBJECTS:
        sc.set_object(o, kr.HIDDEN)
    sc.set_object("spice", [0.80, -0.75, top + 0.025])
    sc.set_object("bowl", [1.00, -0.75, top + 0.025])
    island_rows = []
    for sn, res in {"absent": None, "resident_south": (0.9, -1.25, math.pi / 2)}.items():
        sc.set_proxy(res)
        for vpn, (base, arm) in {"robot_north": ((0.9, -0.05, -math.pi / 2), oc.ARM_OBSERVE_BACK),
                                 "robot_east": ((1.75, -0.75, math.pi), oc.ARM_OBSERVE_BACK)}.items():
            sc.set_robot(base, arm)
            for v in sc.onboard_views(f"island_{vpn}"):
                island_rows.append({"scene": f"island|{sn}", "view": v["view"],
                                    "eval_px": {k: v["_eval_pixels"][k] for k in ("resident", "spice", "bowl")}})
                Image.fromarray(v["rgb"]).save(out / "static_views" / f"island__{sn}__{v['view']}.png")
        v = sc.external_view("island_ceiling", {"eye": (0.9, -0.2, 2.4), "target": (0.9, -0.75, 0.83), "fov": 60})
        island_rows.append({"scene": f"island|{sn}", "view": v["view"],
                            "eval_px": {k: v["_eval_pixels"][k] for k in ("resident", "spice", "bowl")}})
        Image.fromarray(v["rgb"]).save(out / "static_views" / f"island__{sn}__{v['view']}.png")
    res = {"rows": rows, "island": {"declared": isl, "rows": island_rows,
                                    "note": "render-only box, not in KinDER collision set; visibility only"}}
    (out / "static.json").write_text(json.dumps(res, indent=1, default=str))
    sc.close()
    return res


APPEAR = {"spice": (1.0, 0.55, 0.15), "bowl": (0.25, 0.55, 1.0)}   # declared distinct object appearance (variant)


def recolour(sc, appearance: str) -> None:
    """appearance 'lookalike' = KinDER default (identical orange cubes, the identity stress case); 'distinct' =
    declared per-object colours (a household whose objects look different). Applied before calibration."""
    import pybullet as p
    if appearance == "distinct":
        for o, c in APPEAR.items():
            p.changeVisualShape(sc.inner._cubes[sc.w.cube_of[o]], -1, rgbaColor=[*c, 1.0], physicsClientId=sc.cid)


def timeline_part(out: Path, configs: list[str], seeds: list[int], hids: list[str], appearance: str = "lookalike") -> dict:
    b = SceneBinding.load(BINDING)
    sc = kr.KitchenScene(b, OBJECTS, seed=100, egl=False)
    recolour(sc, appearance)
    rig = Rig(sc)
    rig.calibrate(list(oc.POSES), list(oc.EXTERNAL))
    traces = [micro_use_and_return()] + [hh2_trace(h, s) for h in hids for s in seeds]
    allres = []
    for tr in traces:
        runs = {}
        for c in configs:
            t0 = time.time()
            runs[c] = run_config(c, tr, sc, rig, b, save_views=(out / "views" / tr["name"]) if tr["name"].startswith(
                "micro") else None)
            runs[c]["wall_s"] = round(time.time() - t0, 1)
            print(tr["name"], c, runs[c]["cost"], runs[c]["wall_s"], flush=True)
        sm = summarize(tr, runs, b)
        sm["appearance"] = appearance
        (out / f"timeline_{tr['name']}.json").write_text(json.dumps(
            {"summary": sm, "runs": {c: {k: v for k, v in r.items() if k != "diag"} for c, r in runs.items()},
             "trace": {k: tr[k] for k in ("name", "kind", "hid", "seed", "T", "zone_track", "change_log", "records")}},
            default=str))
        allres.append(sm)
    (out / "timeline_summary.json").write_text(json.dumps(allres, indent=1, default=str))
    sc.close()
    return allres


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("static", "timeline"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", default="O0,O1,O2,O3,O3-5s,O4")
    ap.add_argument("--seeds", default="100,101")
    ap.add_argument("--hids", default="H_AA,H_BB")
    ap.add_argument("--appearance", choices=("lookalike", "distinct"), default="lookalike")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.part == "static":
        static_part(a.out)
    else:
        from hh2 import check_seed
        seeds = [check_seed(int(s)) for s in a.seeds.split(",")]
        timeline_part(a.out, a.configs.split(","), seeds, a.hids.split(","), a.appearance)
