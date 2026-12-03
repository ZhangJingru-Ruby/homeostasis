"""W11 Phase II G1-B: standard W03-layout GIF from a REPRODUCED frozen G1 rollout.

The G1 loop code (experiments/w11/g1/household, identical to tag w11-g1-frozen) and config g1_v1 run unchanged; only
its visualization sinks are swapped in-process: `viz_strip` -> hh2.render.scene_with_insets (overview + close-ups,
visualization cameras), `_caption` -> frame collector, `witness_closeups` -> no-op. The reproduced summary/history are
compared with the frozen rollout in weeks/W11_*/experiments/G1/rollouts/<run> before anything is rendered.
  python experiments/w11/p2/g1b_standard_gif.py --run S-Pause-away_Immediate_s0 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2] / "src"), str(HERE.parents[0] / "g0"), str(HERE.parents[0] / "g1"), str(HERE)]
WS = Path("/home/robin/Ruby/homeostasis-workspace/weeks/W11_2026-12-07_closing-the-human-loop/experiments/G1/rollouts")

PHASE_STATUS = {"fetch": "ACTIVE", "use1": "ACTIVE", "put1": "ACTIVE", "pause": "SUSPENDED", "resume": "RESUMED",
                "access_search": "RESUMED", "use2": "RESUMED", "put2": "RESUMED", "away_wait": "COMPLETE",
                "cleanup": "COMPLETE", "cleanup_put": "COMPLETE", "cleanup_search": "COMPLETE", "done": "COMPLETE"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="S-Pause-away_Immediate_s0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import numpy as np
    import household.scheduler as S
    from household.scene import load_config
    from hh2 import render as R

    scen, pol, s = a.run.rsplit("_", 2)
    seed = int(s[1:])
    cap = []

    def viz(env):
        return R.scene_with_insets(S.inner_env(env).physics_client_id) if hasattr(S, "inner_env") else \
            R.scene_with_insets(env.unwrapped._object_centric_env.physics_client_id)

    def caption(img, lines):
        cap.append({"scene": img, "lines": list(lines)})
        return np.zeros((16, 16, 3), np.uint8)

    S.viz_strip, S._caption, S.witness_closeups = viz, caption, (lambda *x, **k: None)
    cfg = load_config("g1_v1")
    tmp = a.out / "reproduced_rollout"
    res = S.run_rollout(cfg, scen, pol, seed, "visibility_filtered", tmp, gif=True)
    frozen = json.loads((WS / a.run / "summary.json").read_text())
    keys = ("tick", "target", "dest", "completion", "household_consequence", "plan_length")
    check = {"intention_sha": res["intention_sha"] == frozen["intention_sha"],
             "metrics_equal": json.dumps(res["metrics"], sort_keys=True) == json.dumps(frozen["metrics"], sort_keys=True),
             "moves_equal": [{k: m.get(k) for k in keys} for m in res["moves"]] ==
                            [{k: m.get(k) for k in keys} for m in frozen["moves"]],
             "history_equal": (tmp / "history.jsonl").read_text() == (WS / a.run / "history.jsonl").read_text()}
    rows = [json.loads(x) for x in (tmp / "trace.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((tmp / "loop_frames.json").read_text())
    T = res["T"]
    # timeline rows from the trace (EVAL: phase labels are private resident state)
    segs, cur, t0 = [], None, 0
    for r in rows + [None]:
        st = PHASE_STATUS.get(r["phase_after"], "IDLE") if r else None
        if st != cur:
            if cur is not None:
                segs.append((t0, r["tick"] if r else T, R.STATUS_COLOR.get(cur, R.IDLE), cur))
            cur, t0 = st, (r["tick"] if r else T)
    moves = [(m["tick"] + 0.5, R.ROBOT, "MOVE") for m in res["moves"]]
    effm = [(r["tick"] + 0.5, R.EFFORT, "search") for r in rows if r["resident"]["intent"]["purpose"] in ("retrieve", "cleanup_search")]
    frames, holds = [], []
    counters = {"access_failures": 0, "search_inspections": 0}
    for i, c in enumerate(cap):
        m = meta[i] if i < len(meta) else {"tick": rows[-1]["tick"], "kind": "obs"}
        r = rows[m["tick"]]
        it, oo = r["resident"]["intent"], r["resident"]["outcome"]
        if m["kind"] == "obs":
            counters["access_failures"] += int(it["purpose"] == "access" and not oo.get("took"))
            counters["search_inspections"] += len(oo["inspected"]) if it["purpose"] in ("retrieve", "cleanup_search") else 0
        robot = r["robot"]
        mv = next((x for x in res["moves"] if x["tick"] == m["tick"]), None)
        panel = {"clock": f"t = {15 * m['tick']} min  (tick {m['tick']})",
                 "activity": f"{scen}  ·  object cube1", "status": PHASE_STATUS.get(r["phase_after"], "IDLE"),
                 "step": f"phase {r['phase_after']}",
                 "sections": [
                     ("RESIDENT  (scripted G1 resident)", [f"@{r['resident_zone']}  {it['kind']} ({it['purpose']})",
                                                           f"holding: {r['holding'] or '-'}"]),
                     ("OBJECTS  (cube proxies; end-of-tick evaluator truth)",
                      [f"{o}: {p}" for o, p in sorted(r["placements"].items())] +
                      [(f"EVAL commitment: {'active' if r['committed'] else 'released' if r['released'] else '-'}", R.MUTED)]),
                     ("ROBOT  (own decision: policy " + pol + ")",
                      [f"{robot['action']}" + (f" {robot.get('target')} -> {robot.get('dest')}" if robot["action"] == "MOVE" else ""),
                       (f"MOVE executing ({m['kind']} frame)" if m["kind"] == "move" else
                        f"MOVE result: {mv['completion']}, full-MOVE strict {mv['full_move_strict']}" if mv else "observing (2 fixed poses)")]),
                     ("PROVENANCE", [("decision: visibility_filtered (sim identity)", R.MUTED),
                                     ("planning: privileged (true obs vector)", R.MUTED),
                                     ("turn-based 15-min ticks; resident paused in MOVE", R.MUTED)]),
                     ("HUMAN OUTCOMES (G1 EvaluatorLite counts)",
                      [f"access failures {counters['access_failures']} · search inspections {counters['search_inspections']}"])]}
        tl = {"t_max": T, "t_now": m["tick"] + (0.5 if m["kind"] == "move" else 0.0), "t_now_label": f"tick {m['tick']}",
              "rows": [("cube1 activity", segs), ("robot", [(mm[0] - 0.4, mm[0] + 0.4, R.ROBOT, "") for mm in moves])],
              "markers": moves + effm, "legend": "yellow = robot MOVE · red = resident search (EVAL) · phases are EVAL labels"}
        frames.append(R.compose(c["scene"], panel, tl))
        key = m["kind"] == "obs" and (it["purpose"] in ("access", "retrieve") or oo.get("put") or oo.get("took"))
        holds.append(1 if m["kind"] == "move" else (18 if key else 7))
    a.out.mkdir(parents=True, exist_ok=True)
    info = R.save_gif(frames, holds, a.out / f"GIF00_G1_{a.run}.gif")
    for k in (0, len(frames) // 2, len(frames) - 1):
        frames[k].save(a.out / f"frame_{k:03d}.png")
    receipt = {"run": a.run, "reproduction_check": check, "frames": len(frames), "gif": info,
               "code": "experiments/w11/g1/household (== w11-g1-frozen) + hh2.render", "config": "g1_v1",
               "tier": res["tier"], "wall_clock_s": res["wall_clock_s"]}
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
