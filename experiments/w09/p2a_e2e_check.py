"""W09 P2a independent end-to-end check (main thread, not the P2a library method).
Usage: .venv/bin/python experiments/w09/p2a_e2e_check.py <out.json>

Real env.step scan with the cube placed IN the scene at critical positions (yaw 0,
the only Shelf3D spawn yaw). Counts oracle cube pixels per captured view and
records achieved base yaw + final cube pose (does the rotating base disturb or get
blocked by a cube next to it?). Dev seed 0 only. Evaluator-side oracle use only.
"""
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pybullet as p

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
sys.path[:0] = [ROOT + "/src", ROOT + "/experiments/w09"]

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
POSITIONS = {"N_0+0.30": (0.0, 0.30), "N_+.05-0.30": (0.05, -0.30), "N_+.10+0.30": (0.10, 0.30),
             "C_+1+1": (1.0, 1.0), "C_-.95-.95": (-0.95, -0.95), "C_+1-.95": (1.0, -0.95),
             "M_+.6+.4": (0.6, 0.4)}


def protocols():
    from homeostasis.perception.scan import W09_P2_D6R2, ScanProtocol, full_sweep, make_protocol
    return {
        "P1": ScanProtocol(),
        "D6r2=b_pre3_k16": W09_P2_D6R2,
        "b_pre0_k32": make_protocol("b_pre0_k32", (full_sweep("S1_base_sweep", 0, 32),
                                                   full_sweep("S2_wrist_lookup", 8, 16))),
        "c_mid4_k8": make_protocol("c_mid4_k8", (full_sweep("S1_base_sweep", 0, 16),
                                                 full_sweep("S1b_wrist_mid", 4, 8),
                                                 full_sweep("S2_wrist_lookup", 4, 16))),
    }


def run(job):
    pname, posname = job
    from pybullet_helpers.geometry import Pose, set_pose
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics
    from homeostasis.adapters.kinder_rgbd import evaluator_segmentation
    from homeostasis.perception.scan import run_active_scan, view_mask
    from p1_scan_fusion import LABELS, Oracle

    cube_label = LABELS.index("cube")
    t0 = time.time()
    ad, kin = KinderEnvironmentAdapter(ENV_ID), PinnedRobotKinematics()
    ad.reset(0)
    orc = Oracle(ad)
    x, y = POSITIONS[posname]
    set_pose(orc.cube, Pose((x, y, 0.025), (0, 0, 0, 1)), orc.client)
    per_view = []

    def on_view(v):
        for cam in ("base", "wrist"):
            lab, _ = orc.labels(evaluator_segmentation(ad, cam))
            cm = lab == cube_label
            per_view.append((v.phase, v.checkpoint, cam, int(cm.sum()), int((cm & view_mask(v, cam)).sum())))

    b = run_active_scan(ad, kin, protocols()[pname], on_view=on_view)
    pos, _ = p.getBasePositionAndOrientation(orc.cube, physicsClientId=orc.client)
    best = max(per_view, key=lambda t: t[3])
    out = {"protocol": pname, "pos": posname, "xy": (x, y), "views": len(per_view) // 2,
           "env_steps": b.controls["env_steps"],
           "achieved_yaw": {k: round(v, 4) for k, v in b.controls.items() if "achieved_yaw" in k},
           "cube_moved_m": float(np.hypot(pos[0] - x, pos[1] - y)),
           "best_px": best[3], "best_px_validdepth": max(t[4] for t in per_view),
           "best_view": best[:3], "n_views_ge200": sum(t[3] >= 200 for t in per_view),
           "s": round(time.time() - t0, 1)}
    ad.close()
    kin.close()
    return out


if __name__ == "__main__":
    jobs = [(pn, ps) for pn in protocols() for ps in POSITIONS]
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(run, jobs)
    out = sys.argv[1]
    json.dump(res, open(out, "w"), indent=1)
    for r in res:
        print(f"{r['protocol']:16} {r['pos']:12} views={r['views']:2} steps={r['env_steps']:3} "
              f"best={r['best_px']:5} (valid {r['best_px_validdepth']:5}) n>=200={r['n_views_ge200']:2} "
              f"moved={r['cube_moved_m']:.3f} yaw={r['achieved_yaw']}")
