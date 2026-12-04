"""W11 Phase IV WP1.B: DECLARED observation configurations for the PrplLab3D kitchen (no learned observation actions).

Robot poses (base x, y, yaw; arm = declared observe configuration from observe_pose_scan.py: elbow j4 raised so the
wrist camera looks at the countertop; FK grid, not tuned on renders):
  P_back   (0.30, 0.20, pi/2)  1 m behind the resident's counter position (0.15, 1.02), facing the counter
  P_left   (-0.45, 0.65, 0.85) left of the resident, next to the pantry, looking diagonally at the counter
  P_right  (0.95, 0.75, 2.45)  right of the resident, in front of the sink, looking diagonally at the counter
External RGB-D (declared deployment infrastructure; fixed mounts; K, T = declared calibration):
  corner   high on the pantry side wall, (-0.12, 1.05, 1.95) -> counter centre (0.30, 1.60, 0.83), 60 deg
  ceiling  ceiling mount in front of the counter, (0.30, 0.90, 2.45) -> (0.30, 1.55, 0.83), 60 deg
Configurations:
  O0 fixed onboard      robot parked at P_back; base + wrist captured every epoch; no observation motion
  O1 fixed multi-view   every epoch visit P_left and P_right (nearest first), capture at each (current-approach analogue)
  O2 bounded adaptive   O0 + at most ONE extra side view per epoch, only on a PUBLIC trigger (see `o2_trigger`);
                        budget 20 extra views per 80 min; the robot returns to P_back afterwards
  O3 external           corner camera captured every epoch (O3) or every 5 s (O3-5s, stream-like), no robot motion
  O4 combined           O0 + O3 captured at the same instant (fused as one capture)
Declared robot kinematics for observation cost (replay; NOT a controller): base 0.5 m/s, rotation 1.0 rad/s, arm
reconfiguration 2.0 s per change, capture 0.5 s per view set.
"""

from __future__ import annotations

import math

ARM_OBSERVE_BACK = [0.0, -0.35, -math.pi, -1.3, 0.0, -0.87, math.pi / 2]
ARM_OBSERVE_SIDE = [0.0, -0.35, -math.pi, -1.5, 0.0, -0.87, math.pi / 2]
POSES = {"P_back": ((0.30, 0.20, math.pi / 2), ARM_OBSERVE_BACK),
         "P_left": ((-0.45, 0.65, 0.85), ARM_OBSERVE_SIDE),
         "P_right": ((0.95, 0.75, 2.45), ARM_OBSERVE_SIDE)}
EXTERNAL = {"corner": {"eye": (-0.12, 1.05, 1.95), "target": (0.30, 1.60, 0.83), "fov": 60, "w": 640, "h": 360},
            "ceiling": {"eye": (0.30, 0.90, 2.45), "target": (0.30, 1.55, 0.83), "fov": 60, "w": 640, "h": 360}}
KIN = {"v_base_mps": 0.5, "w_base_rps": 1.0, "t_arm_s": 2.0, "t_capture_s": 0.5, "source": "declared (replay cost model)"}
CONFIGS = {
    "O0": {"onboard": ["P_back"], "routine": [], "external": [], "every_s": 60.0},
    "O1": {"onboard": [], "routine": ["P_left", "P_right"], "external": [], "every_s": 60.0},
    "O2": {"onboard": ["P_back"], "routine": [], "external": [], "every_s": 60.0, "adaptive": {
        "side_of": {"COUNTER_LEFT": "P_left", "COUNTER_RIGHT": "P_right"}, "budget": 20, "stale_s": 300.0}},
    "O3": {"onboard": [], "routine": [], "external": ["corner"], "every_s": 60.0},
    "O3-5s": {"onboard": [], "routine": [], "external": ["corner"], "every_s": 5.0},
    "O4": {"onboard": ["P_back"], "routine": [], "external": ["corner"], "every_s": 60.0},
}


def travel_cost(a: str, b: str) -> dict:
    (x0, y0, r0), q0 = POSES[a]
    (x1, y1, r1), q1 = POSES[b]
    d = math.dist((x0, y0), (x1, y1))
    dr = abs((r1 - r0 + math.pi) % (2 * math.pi) - math.pi)
    arm = sum(abs(u - v) for u, v in zip(q0, q1))
    t = d / KIN["v_base_mps"] + dr / KIN["w_base_rps"] + (KIN["t_arm_s"] if arm > 1e-9 else 0.0)
    return {"base_m": d, "rot_rad": dr, "arm_rad": arm, "t_s": t}


def o2_trigger(obs: dict, last_known: dict, age_s: dict, stale_s: float, workspace_zone: str) -> tuple[str, str] | None:
    """PUBLIC trigger for one extra viewpoint (inputs: the robot's own observation + its own tracker memory only):
    (i) the resident is detected at the workspace zone while a tracked object last known on a counter placement is
        now unobserved or ambiguous (occlusion / merging), or
    (ii) such an object's last positive detection is older than stale_s.
    Returns (object, last-known placement) or None. Never reads true positions, future events or evaluator visibility."""
    res = obs["human"].get(workspace_zone) == "detected"
    for o, st in sorted(obs["object_state"].items()):
        pl = last_known.get(o)
        if pl is None:
            continue
        if res and st in ("unobserved", "ambiguous"):
            return o, pl
        if st != "detected" and age_s.get(o, 0.0) > stale_s:
            return o, pl
    return None
