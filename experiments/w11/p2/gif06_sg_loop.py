"""W11 Phase II GIF 06: the verified W11 sensor-grounded loop (sg_full+recon; V1-SG case) re-rendered in the standard
W03 layout. The E0 runner + A5/A4/RECON code run unchanged (this branch == w11-integration f0974f1 outside p2); only two
visualization wrappers are installed in-process: EvaluatorLite.record (capture one overview frame per tick, after the
robot action) and runner.move (pass a frame callback every 10 env steps). The reproduced run is compared with the
frozen demo run in weeks/W11_*/experiments/RECON/demo/run before rendering.
  python experiments/w11/p2/gif06_sg_loop.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
W11 = HERE.parent
sys.path[:0] = [str(W11 / "e0"), str(HERE)]
FROZEN = Path("/home/robin/Ruby/homeostasis-workspace/weeks/W11_2026-12-07_closing-the-human-loop/experiments/RECON/demo/run")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case", default="H0:S-Pause-visible:p2:c4")
    ap.add_argument("--policy", default="Immediate")
    a = ap.parse_args()
    import e0core  # noqa: F401
    import e0core.runner as RN
    from e0core.cases import all_cases
    from e0core.config import load_e0
    from hh2 import render as R

    caps, state = [], {"cid": None, "t": 0}
    BaseLite = RN.EvaluatorLite

    class CapLite(BaseLite):
        def __init__(self, binding, behavior, emb):
            super().__init__(binding, behavior, emb)
            state["cid"] = binding.inner.physics_client_id

        def record(self, t, rr, action, mrec, holding):
            row = super().record(t, rr, action, mrec, holding)
            caps.append({"tick": t, "kind": "tick", "scene": R.scene_with_insets(state["cid"]), "row": row})
            return row

    base_move = RN.move

    def move(*args, **kw):
        k = {"n": 0}

        def fr():
            k["n"] += 1
            if k["n"] % 10 == 0:
                caps.append({"tick": state["t"], "kind": "move", "scene": R.scene_with_insets(state["cid"]), "row": None})
        kw["frame"] = fr
        return base_move(*args, **kw)

    base_step = RN.Resident.step

    def step(self, t):
        state["t"] = t
        return base_step(self, t)

    RN.EvaluatorLite, RN.move, RN.Resident.step = CapLite, move, step
    case = {c["case_id"]: c for c in all_cases(load_e0())}[a.case]
    run_dir = a.out / "reproduced_run"
    r = RN.run_case(case, a.policy, "unaware", run_dir, mode="sg_full+recon", save_frames=False)
    fz = json.loads((FROZEN / "summary.json").read_text())
    keys = ("tick", "target", "dest", "completion", "full_move_strict")
    check = {"moves_equal": [{k: m.get(k) for k in keys} for m in r["moves"]] == [{k: m.get(k) for k in keys} for m in fz["moves"]],
             "history_equal": (run_dir / "history.jsonl").read_text() == (FROZEN / "history.jsonl").read_text(),
             "a4_equal": json.dumps(r["e0"]["a4"], sort_keys=True) == json.dumps(fz["e0"]["a4"], sort_keys=True)}
    obs = {}
    for x in (run_dir / "observations.jsonl").read_text().splitlines():
        o = json.loads(x)
        if o["tag"] == "obs":
            obs[o["tick"]] = o
    refused = {x["tick"] for x in r.get("recon_log", []) if "failure" in x}
    moved = {m["tick"] for m in r["moves"]}
    T = int(r.get("T", max(obs) + 1))
    frames, holds = [], []
    tick_rows = {c["tick"]: c["row"] for c in caps if c["kind"] == "tick"}
    for c in caps:
        t = c["tick"]
        row = c["row"] or tick_rows.get(t) or {}
        o = obs.get(t, {})
        hum = [f"{z}: {v.replace('not_detected_covered', 'not seen').replace('unobserved', 'not covered')}"
               for z, v in o.get("human", {}).items()]
        objs = [f"{k}: {v.get('detected')}" for k, v in o.get("objects", {}).items()] or ["(none)"]
        act = ("MOVE executing (planned in the RECONSTRUCTED world)" if c["kind"] == "move" else
               "MOVE (planned in perceived world)" if t in moved else
               "WAIT: reconstruction refused (count mismatch)" if t in refused else "WAIT")
        panel = {"clock": f"t = {15 * t} min  (tick {t})", "activity": f"{a.case.split(':')[1]} (G1/E0 resident)",
                 "status": "ACTIVE" if row.get("committed") else ("COMPLETE" if row.get("released") else "IDLE"),
                 "step": f"phase {row.get('phase_after', '')}",
                 "sections": [("ROBOT OBSERVATION (own RGB-D; A5 detector)", hum[:3]),
                              ("OBJECTS (A4 tracker labels on robot frames)", objs[:3]),
                              (f"ROBOT ACTION ({a.policy})", [(act, R.ROBOT if t in moved else R.WHITE)]),
                              ("PROVENANCE", [("decision: sg_full (human + objects from robot sensors)", R.MUTED),
                                              ("planning: reconstructed (perceived poses + declared priors)", R.MUTED)]),
                              ("EVAL-ONLY TRUTH", [(f"resident @{row.get('resident_zone')} · holding {row.get('holding') or '-'}",
                                                    R.MUTED), (f"placements {row.get('placements')}"[:52], R.MUTED)])]}
        tl = {"t_max": T, "t_now": t + (0.5 if c["kind"] == "move" else 0), "t_now_label": f"tick {t}",
              "rows": [("robot MOVE", [(m - 0.0, m + 0.9, R.ROBOT, "MOVE") for m in sorted(moved) if m <= t]),
                       ("recon refused", [(m, m + 0.9, R.ABANDONED, "") for m in sorted(refused) if m <= t])],
              "markers": [], "legend": "yellow: MOVE planned in the perceived world · red: reconstruction refused -> WAIT"}
        frames.append(R.compose(c["scene"], panel, tl))
        holds.append(1 if c["kind"] == "move" else (16 if (t in moved or t in refused) else 8))
    a.out.mkdir(parents=True, exist_ok=True)
    info = R.save_gif(frames, holds, a.out / "GIF06_sensor_grounded_loop.gif")
    for k in (0, len(frames) // 2, len(frames) - 1):
        frames[k].save(a.out / f"frame_{k:03d}.png")
    rec = {"case": a.case, "policy": a.policy, "mode": "sg_full+recon", "reproduction_check": check,
           "moves": sorted(moved), "refused": sorted(refused), "tier": r.get("tier"), "gif": info,
           "frozen_reference": str(FROZEN)}
    (a.out / "receipt.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
