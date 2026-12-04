"""W11 P4 WP1: declared "observe" arm configuration for the wrist camera (small FK grid, no renders, no tuning loop).

For each candidate robot park pose, scan a coarse grid over (shoulder j2, elbow j4, wrist j6) with the other joints at the
PrplLab3D home values, compute the wrist camera pose by FK (PinnedRobotKinematics, the robot-side camera model), and
score how many declared counter slot centres (z = support top + half height) project inside the image with a 40 px
margin; ties -> higher camera. The selected configuration is DECLARED (recorded in obs_configs.py); renders verify it.
  python experiments/w11/p4/observe_pose_scan.py
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "src"), str(Path(__file__).resolve().parents[1] / "p2")]
from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, SimulatedProprioception  # noqa: E402
from homeostasis.adapters.kinder_rgbd import calibration_to_matrices  # noqa: E402

HOME = [0.0, -0.35, -math.pi, -2.5, 0.0, -0.87, math.pi / 2]


def project(X, K, T, w=640, h=360, margin=40):
    Pc = (np.linalg.inv(T) @ np.c_[X, np.ones(len(X))].T).T[:, :3]
    d = -Pc[:, 2]
    u = K[0, 0] * Pc[:, 0] / d + K[0, 2]
    v = -K[1, 1] * Pc[:, 1] / d + K[1, 2]
    return (d > 0.2) & (u > margin) & (u < w - margin) & (v > margin) & (v < h - margin)


def scan(park, targets, kin):
    best = None
    for j2, j4, j6 in itertools.product(np.linspace(-0.35, 0.9, 6), np.linspace(-2.5, -0.9, 9), np.linspace(-0.87, 1.2, 10)):
        q = list(HOME)
        q[1], q[3], q[5] = float(j2), float(j4), float(j6)
        cal = {c.camera_id: calibration_to_matrices(c) for c in kin.camera_calibration(SimulatedProprioception(*park, tuple(q)))}
        K, T = cal["wrist"]
        n = int(project(targets, K, T).sum())
        key = (n, round(T[2, 3], 2))
        if best is None or key > best[0]:
            best = (key, q, T[:3, 3].round(3).tolist())
    return best


if __name__ == "__main__":
    kin = PinnedRobotKinematics()
    slots = {"COUNTER_LEFT": [(0.03, 1.60), (0.16, 1.60), (0.26, 1.60)], "COUNTER_RIGHT": [(0.41, 1.60), (0.55, 1.60)]}
    X = np.array([[x, y, 0.8526] for v in slots.values() for x, y in v])
    parks = {"P_back": (0.3, 0.2, math.pi / 2), "P_right": (0.95, 0.75, 2.45), "P_left": (-0.45, 0.65, 0.85)}
    out = {}
    for k, park in parks.items():
        (n, z), q, pos = scan(park, X, kin)
        out[k] = {"base": park, "joints": [round(v, 4) for v in q], "slots_in_view": n, "of": len(X), "cam_xyz": pos}
        print(k, out[k])
    Path(sys.argv[1] if len(sys.argv) > 1 else "/dev/null").write_text(json.dumps(out, indent=1))
