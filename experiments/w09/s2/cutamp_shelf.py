"""W09 final Phase C (TiPToP pixi env): cuTAMP-Kinova sub-problems for the Shelf3D layer-2 task. No upstream edits.

P1  pick at KinDER base A: goal {Holding(cube0)}. Planner world floor lowered by FLOOR_DROP_P1 (the attached cube's
    5 mm surface spheres would otherwise start the final retract in collision: S2 v1.1 failure); MC-v1 floor_ok
    checks the consequence in execution.
P2  place at KinDER base B from a HELD start: goal {On(cube0, shelf_board_2), HandEmpty}. Surfaces = {board 2} only
    (the open top board is never a goal surface). Held start = runtime shim (3 patches, below).
Object frame (--frame): "K" = KinDER's cube frame (x = long axis; the book lies flat and cuTAMP's 4-DoF place keeps
    it flat). "S" = the same cuboid re-parameterised standing (S z = K x, K_from_S = Ry(+90 deg)), so cuTAMP's upright
    4-DoF placement stands the book on its end on board 2, as KinDER's own place skill does; a world-top-down pick of
    the lying book is then a horizontal front insertion at place. Geometry is identical; only the resting frame differs.
Grasps: passed through cuTAMP's official provided-grasp (M2T2) interface (config.m2t2_grasps=True): parallel-jaw
    grasps with the pads on the cube's +-y faces, approach pitched by theta in the object x-z plane, tool origin
    GRASP_DEPTH inside the surface along the approach axis (theta = 0 equals cuTAMP's own 4-DoF top grasp).
Held-start shim (patches 4-6, on top of kinova_shim's 1-3; all runtime, upstream untouched):
  4. TAMPWorld.initial_state  -> {Holding(cube0), HoldingWithGrasp(cube0, grasp_held)} instead of HandEmpty /
     HasNotPickedUp(cube0)
  5. ParticleInitializer.__call__: particles start with {"q0", "grasp_held"} (the held grasp, n x 4 x 4)
  6. motion_solver.solve_curobo: attach the held object at q0 right after the per-plan reset (mirrors the Pick branch)
World inputs: the planner BELIEF (ref.json: privileged obs or P2c scene) and the robot's own state (b_state.json:
base, joints, grasp_tf). Labelled privileged/perceived by the caller.
Usage:
  python cutamp_shelf.py p1   --ref ref.json --out DIR [--thetas ...] [--seeds 0]
  python cutamp_shelf.py p2   --ref ref.json --bstate b_state.json --out DIR [--support-tol 0.003]
  python cutamp_shelf.py diag --ref ref.json --out DIR --thetas ...   (synthetic held start at B with q_init)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import random
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
from curobo.geom.types import Cuboid
from curobo.types.base import TensorDeviceType

import kinova_shim as ks

BASE_TO_ARM = (0.1199, 0.0, 0.3948)
TIDYBOT_BOX = dict(dims=[0.548, 0.508, 0.365], z=0.1825)
FLOOR_DROP_P1 = 0.008
GRASP_DEPTH = 0.02
HELD_GRASP = "grasp_held"
TARGET = "shelf_board_2"
K_FROM_S = np.array([[0.0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])  # Ry(+90 deg): S z -> K x


# ---------------------------------------------------------------- geometry helpers
def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_wxyz(R: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def T(R=np.eye(3), t=(0, 0, 0)) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def world_from_arm(base) -> np.ndarray:
    x, y, th = base
    Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    return T(Rz, (x, y, 0.0)) @ T(t=BASE_TO_ARM)


def pitched_grasps(half, thetas_deg) -> np.ndarray:
    """obj_from_grasp (n,4,4): pads on +-y faces, tool z (away from fingertips) = Ry(theta) z, both x-sides."""
    out = []
    for th in thetas_deg:
        for side in (0.0, math.pi):
            R = T(np.array([[math.cos(side), -math.sin(side), 0], [math.sin(side), math.cos(side), 0], [0, 0, 1]])) \
                @ T(np.array([[math.cos(math.radians(th)), 0, math.sin(math.radians(th))], [0, 1, 0],
                              [-math.sin(math.radians(th)), 0, math.cos(math.radians(th))]]))
            u = R[:3, 2]
            s = min(half[0] / abs(u[0]) if abs(u[0]) > 1e-9 else math.inf,
                    half[2] / abs(u[2]) if abs(u[2]) > 1e-9 else math.inf)
            G = R.copy()
            G[:3, 3] = (s - GRASP_DEPTH) * u
            out.append(G)
    return np.stack(out)


def model_offset(bottom_comp: float, comp_mode: str) -> np.ndarray:
    """true_obj_from_model: the planner model's centre sits +bottom_comp/2 along object z in comp_mode "bottom"."""
    return T(t=(0.0, 0.0, bottom_comp / 2)) if comp_mode == "bottom" else np.eye(4)


def standing_grasps(half_K, offsets=(-0.015, 0.0, 0.015)) -> np.ndarray:
    """obj_from_grasp in the S frame: world-top-down on the LYING book (tool z = -S x = K z), pads on the +-y faces,
    tool origin GRASP_DEPTH inside the K-top face, shifted along the book length (S z) by `offsets`."""
    Ry_m90 = np.array([[0.0, 0, -1], [0, 1, 0], [1, 0, 0]])  # tool z -> -S x
    Rz_pi = np.diag([-1.0, -1.0, 1.0])                        # same approach, fingers swapped (tool y -> -y)
    out = []
    for R in (Ry_m90, Ry_m90 @ Rz_pi):
        for dz in offsets:
            G = np.eye(4)
            G[:3, :3] = R
            G[:3, 3] = (-(half_K[2] - GRASP_DEPTH), 0.0, dz)
            out.append(G)
    return np.stack(out)


# ---------------------------------------------------------------- world
def build_env(ref: dict, base, goal: str, floor_drop: float = 0.0, cube_world=None, frame: str = "K",
              bottom_comp: float = 0.0, comp_mode: str = "sym"):
    """TAMPEnvironment in the arm base_link frame at `base`; cube at its belief pose (P1) or `cube_world` (P2)."""
    from cutamp.envs import TAMPEnvironment
    from cutamp.tamp_domain import HandEmpty, Holding, On
    f, pc = ref["plan_obs_fields"], ref["planner_config"]
    W = world_from_arm(base)
    A_W = np.linalg.inv(W)

    def box(name, dims, world_T):
        M = A_W @ world_T
        return Cuboid(name=name, dims=list(map(float, dims)), pose=[*map(float, M[:3, 3]), *R_to_wxyz(M[:3, :3])])

    x, y = base[0], base[1]
    floor = box("floor", [8.0, 8.0, 0.02], T(t=(x, y, -0.01 - floor_drop)))
    tb = Cuboid(name="tidybot_base", dims=TIDYBOT_BOX["dims"],
                pose=[-BASE_TO_ARM[0], 0.0, TIDYBOT_BOX["z"] - BASE_TO_ARM[2], 1.0, 0.0, 0.0, 0.0])
    (sx, sy, sz), sq = pc["shelf_pose"]
    W_S = T(quat_xyzw_to_R(sq), (sx, sy, sz))
    w, d, h, sp, sw, nl = (pc["shelf_width"], pc["shelf_depth"], pc["shelf_height"], pc["shelf_spacing"],
                           pc["shelf_support_width"], int(pc["shelf_num_layers"]))
    statics, boards = [floor, tb], {}
    for i in range(nl):
        boards[i] = box(f"shelf_board_{i}", [w, d, h], W_S @ T(t=(0, 0, i * (sp + h))))
    sup_h = (nl - 1) * sp + nl * h
    sups = [box(f"shelf_support_{s}", [sw, d, sup_h], W_S @ T(t=(o * (w / 2 + sw / 2), 0, sup_h / 2 - h / 2)))
            for s, o in (("left", -1), ("right", 1))]
    half = [f[f"cube0.half_extent_{k}"] for k in "xyz"]
    if cube_world is None:
        cube_world = T(quat_xyzw_to_R([f[f"cube0.pose_q{k}"] for k in "xyzw"]),
                       (f["cube0.pose_x"], f["cube0.pose_y"], f["cube0.pose_z"]))
        if frame == "S":
            cube_world = cube_world @ K_FROM_S
        cube_world = cube_world @ model_offset(bottom_comp, comp_mode)  # true centre -> planner-model centre
    dims = [2 * v for v in half] if frame == "K" else [2 * half[2], 2 * half[1], 2 * half[0]]
    # C1 sphere-padding compensation: cuTAMP's cube spheres protrude bottom_comp below the box (measured 5.0 mm,
    # diag_place_gap.py), so its sphere-contact sits bottom_comp above true contact. Shrink the planner model's
    # vertical (object z) extent by 2*bottom_comp (centre unchanged) so the sphere bottom == the true box bottom.
    # v1.4 comp_mode "bottom": shrink only at the support face (dims_z -= bottom_comp, model centre +bottom_comp/2),
    # so cuTAMP keeps its 5 mm sphere margin on every other face (dev R2 seed 1: the symmetric shrink removed the top
    # margin and a +3 mm perceived shelf bias let the cube top hit board 3; diag in EXEC_LOG).
    dims[2] -= 2 * bottom_comp if comp_mode == "sym" else bottom_comp
    cube = box("cube0", dims, cube_world)
    if goal == "holding":
        surfaces, gs = [floor], frozenset({Holding.ground("cube0")})
        statics += list(boards.values()) + sups
    else:
        surfaces, gs = [boards[2]], frozenset({On.ground("cube0", TARGET), HandEmpty.ground()})
        statics += [b for i, b in boards.items() if i != 2] + sups + [boards[2]]
    env = TAMPEnvironment(name=f"w09F_{goal}", movables=[cube], statics=statics,
                          type_to_objects={"Movable": [cube], "Surface": surfaces}, goal_state=gs)
    return env, W, half


# ---------------------------------------------------------------- held-start shim (patches 4-6)
_HELD: dict = {}


def _exec_patch(func, old: str, new: str, mod):
    raw = textwrap.dedent(inspect.getsource(func))
    if raw.count(old) != 1:
        raise RuntimeError(f"held-start shim: anchor not found exactly once in {func.__qualname__}")
    src = raw.replace(old, new)
    ns: dict = {}
    exec(compile(src, f"<w09F_held_start:{mod.__file__}>", "exec"), mod.__dict__, ns)  # noqa: S102
    return ns[func.__name__], hashlib.sha256(raw.encode()).hexdigest()


def install_held_start() -> dict:
    import cutamp.algorithm as alg
    import cutamp.motion_solver as ms
    import cutamp.particle_initialization as pi
    import cutamp.tamp_world as tw
    from cutamp.tamp_domain import HandEmpty, HasNotPickedUp, Holding, HoldingWithGrasp
    if getattr(tw.TAMPWorld, "_w09F_held", False):
        return tw.TAMPWorld._w09F_held
    orig_prop = tw.TAMPWorld.initial_state

    def initial_state(self):
        st = orig_prop.fget(self)
        if not _HELD:
            return st
        o = _HELD["obj"]
        st = (set(st) - {HandEmpty.ground(), HasNotPickedUp.ground(o)}) | {
            Holding.ground(o), HoldingWithGrasp.ground(o, HELD_GRASP)}
        return frozenset(st)

    tw.TAMPWorld.initial_state = property(initial_state)
    pi.__dict__["_w09F_held_particles"] = lambda self: (
        {HELD_GRASP: _HELD["grasp"].to(self.q_init.device).expand(self.config.num_particles, 4, 4).clone(),
         f"{HELD_GRASP}_confidences": torch.ones(self.config.num_particles, device=self.q_init.device)}
        if _HELD else {})
    new_call, sha_pi = _exec_patch(pi.ParticleInitializer.__call__, 'particles = {"q0": self.q_init.clone()}',
                                   'particles = {"q0": self.q_init.clone(), **_w09F_held_particles(self)}', pi)
    pi.ParticleInitializer.__call__ = new_call
    ms.__dict__["_w09F_attach_held"] = _attach_held
    new_solve, sha_ms = _exec_patch(ms.solve_curobo, '    last_q_name = "q0"\n',
                                    '    last_q_name = "q0"\n    _w09F_attach_held(motion_gen, world, obj_to_current_pose, last_js)\n', ms)
    ms.solve_curobo = new_solve
    alg.solve_curobo = new_solve
    info = {"patches": ["TAMPWorld.initial_state", "ParticleInitializer.__call__", "solve_curobo (+algorithm ref)"],
            "orig_sha256": {"ParticleInitializer.__call__": sha_pi, "solve_curobo": sha_ms}}
    tw.TAMPWorld._w09F_held = info
    return info


def _attach_held(motion_gen, world, obj_to_current_pose, last_js) -> None:
    """Mirror of motion_solver's Pick-branch attach (sphere override + attach_objects_to_robot) for the held object."""
    if not _HELD:
        return
    from curobo.geom.sphere_fit import SphereFitType
    from curobo.geom.types import Sphere
    from curobo.types.math import Pose
    obj = _HELD["obj"]
    obstacle = motion_gen.world_model.get_obstacle(obj)
    old = obstacle.get_bounding_spheres

    def get_bounding_spheres(self, *args, **kwargs):
        spheres = world.get_collision_spheres(obj)
        pts, rad = spheres[:, :3].cpu().numpy(), spheres[:, 3].cpu().numpy()
        obj_pose = Pose.from_matrix(obj_to_current_pose[obj])
        pre = kwargs.get("pre_transform_pose")
        if pre is not None:
            obj_pose = pre.multiply(obj_pose)
        pts = obj_pose.transform_points(self.tensor_args.to_device(pts)).cpu().view(-1, 3).numpy()
        return [Sphere(name=f"{self.name}_sph_{i}", pose=[*pts[i], 1, 0, 0, 0], radius=rad[i]) for i in range(len(pts))]

    obstacle.get_bounding_spheres = get_bounding_spheres.__get__(obstacle)
    try:
        motion_gen.attach_objects_to_robot(last_js, object_names=[obj], surface_sphere_radius=0.005,
                                           sphere_fit_type=SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
                                           voxelize_method="subdivide")
    finally:
        obstacle.get_bounding_spheres = old


# ---------------------------------------------------------------- solve
def solve(env, q_init, out: Path, seed: int, grasps: np.ndarray | None, support_tol: float, max_loop: float,
          max_refine: int | None = None) -> dict:
    from cutamp.algorithm import run_cutamp
    from cutamp.config import TAMPConfiguration
    from cutamp.constraint_checker import ConstraintChecker
    from cutamp.cost_reduction import CostReducer
    from cutamp.robots import load_robot_container
    from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
    from cutamp.tamp_domain import StablePlacement  # noqa: F401
    from cutamp.tamp_world import TAMPWorld
    from cutamp.utils.common import get_world_cfg
    ta = TensorDeviceType()
    container = load_robot_container(ks.NAME, ta)
    probe = TAMPWorld(env, ta, robot=container, q_init=ta.to_device(q_init),
                      ik_solver=ks.make_ik_solver(get_world_cfg(env, include_movables=False), ta))
    n_att = max(len(sp) for sp in probe._obj_to_spheres.values())
    del probe
    torch.manual_seed(seed), np.random.seed(seed), random.seed(seed)
    # placement_check="obb": the default "aabb" builds a Cuboid surface's AABB from its two transformed corners
    # (upstream TODO in utils/common.py approximate_goal_aabb), which is unsorted for a board rotated 90 deg in the
    # arm frame -> in_xy is never satisfied (2026-11-19 diag). "obb" is cuTAMP's own rotation-aware option.
    config = TAMPConfiguration(robot=ks.NAME, grasp_dof=4, m2t2_grasps=grasps is not None, curobo_plan=True,
                               max_loop_dur=max_loop, enable_visualizer=False, rr_spawn=False,
                               experiment_root=str(out), placement_check="obb",
                               max_motion_refine_attempts=max_refine)
    tol = {k: (dict(v) if isinstance(v, dict) else v) for k, v in default_constraint_to_tol.items()}
    from cutamp.tamp_domain import StablePlacement as SP
    tol[SP.type][f"{TARGET}_in_xy"] = 1e-3
    tol[SP.type][f"{TARGET}_support"] = support_tol
    g = None
    if grasps is not None:
        gt = torch.tensor(grasps, dtype=torch.float32, device=ta.device)
        g = {"cube0": {"grasps_obj": gt, "confidences_pt": torch.ones(len(gt), device=ta.device)}}
    ik = ks.make_ik_solver(get_world_cfg(env, include_movables=False), ta)
    mg = ks.make_motion_gen(env, n_att, collision_activation_distance=config.world_activation_distance)
    t0 = time.time()
    row = {"seed": seed, "support_tol": support_tol, "n_grasps": None if grasps is None else len(grasps)}
    try:
        plan, n_sat, reason = run_cutamp(env, config, CostReducer(default_constraint_to_mult.copy()),
                                         ConstraintChecker(tol), q_init=q_init, experiment_id=f"seed{seed}",
                                         ik_solver=ik, grasps=g, motion_gen=mg, experiment_dir=out)
        row.update(num_satisfying=int(n_sat), failure_reason=reason, motion_plan_found=plan is not None)
        if plan is not None:
            trajs, events = {}, []
            for k, e in enumerate(plan):
                if e["type"] == "trajectory":
                    trajs[f"{k:02d}_{e['label']}"] = e["plan"].position.cpu().numpy()
                    events.append({"k": k, "type": "trajectory", "label": e["label"], "dt": float(e["dt"]),
                                   "n": int(e["plan"].position.shape[0])})
                else:
                    events.append({"k": k, **{kk: e[kk] for kk in ("type", "action", "label")}})
            np.savez(out / "trajectories.npz", **trajs)
            (out / "events.json").write_text(json.dumps(events, indent=1))
            row["events"] = events
    except Exception as e:  # noqa: BLE001 - record, never retry silently
        row.update(exception=f"{type(e).__name__}: {e}"[:600], motion_plan_found=False)
    row["wall_s"] = round(time.time() - t0, 2)
    m = out / "overall_metrics.json"
    if not m.exists():
        cand = list(out.glob("**/overall_metrics.json"))
        m = cand[0] if cand else m
    if m.exists():
        row["overall_metrics"] = json.loads(m.read_text())
    del mg, ik
    torch.cuda.empty_cache()
    return row


def fk_arm_from_ee(q) -> np.ndarray:
    from cutamp.robots import load_robot_container
    ta = TensorDeviceType()
    c = load_robot_container(ks.NAME, ta)
    st = c.kin_model.get_state(ta.to_device([q]))
    from curobo.types.math import Pose
    return Pose(st.ee_position, st.ee_quaternion).get_matrix()[0].cpu().numpy().astype(np.float64), \
        c.tool_from_ee.cpu().numpy().astype(np.float64)


def main() -> None:
    from cutamp.scripts.utils import setup_logging
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["p1", "p2", "diag"])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--bstate", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0, 15, 30, 45, 60, 75, 90])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--support-tol", type=float, default=0.003)
    ap.add_argument("--max-loop", type=float, default=30.0)
    ap.add_argument("--frame", choices=["K", "S"], default="K")
    ap.add_argument("--bottom-comp-mm", type=float, default=0.0)
    ap.add_argument("--comp-mode", choices=["sym", "bottom"], default="sym")
    ap.add_argument("--floor-drop-p1", type=float, default=FLOOR_DROP_P1)
    ap.add_argument("--max-refine", type=int, default=None, help="cuTAMP max_motion_refine_attempts (budget)")
    a = ap.parse_args()
    setup_logging()
    ks.register()
    ref = json.loads((a.ref / "ref.json").read_text() if a.ref.is_dir() else a.ref.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.cmd == "p1":
        half = [ref["plan_obs_fields"][f"cube0.half_extent_{k}"] for k in "xyz"]
        grasps = pitched_grasps(half, a.thetas) if a.frame == "K" else standing_grasps(half)
        grasps = np.linalg.inv(model_offset(a.bottom_comp_mm / 1000, a.comp_mode)) @ grasps  # model_from_grasp
        for s in a.seeds:
            env, W, _ = build_env(ref, ref["A"], "holding", floor_drop=a.floor_drop_p1, frame=a.frame,
                                  bottom_comp=a.bottom_comp_mm / 1000, comp_mode=a.comp_mode)
            o = a.out / f"seed{s}"
            o.mkdir(parents=True, exist_ok=True)
            r = solve(env, ref["q_init"], o, s, grasps, a.support_tol, a.max_loop, a.max_refine)
            r.update(frame=a.frame, thetas=a.thetas if a.frame == "K" else None, n_grasps=len(grasps),
                     floor_drop=a.floor_drop_p1, max_refine=a.max_refine, base=ref["A"], q_init=ref["q_init"])
            rows.append(r)
    else:
        install_held_start()
        arm_from_ee, tool_from_ee = None, None
        if a.cmd == "p2":
            b = json.loads(a.bstate.read_text())
            base, q = b["base"], b["q"]
            arm_from_ee, tool_from_ee = fk_arm_from_ee(q)
            g = b["grasp_tf_robot_field"]  # robot's own grasp transform: ee_from_obj (KinDER EE == cuRobo ee_link, G1)
            ee_from_obj = T(quat_xyzw_to_R(g[3:]), g[:3])  # KinDER cube frame K
            if a.frame == "S":
                ee_from_obj = ee_from_obj @ K_FROM_S
            ee_from_obj = ee_from_obj @ model_offset(a.bottom_comp_mm / 1000, a.comp_mode)  # -> planner model frame
            cases = [("held", ee_from_obj)]
        else:
            base, q = ref["B"], ref["q_init"]
            arm_from_ee, tool_from_ee = fk_arm_from_ee(q)
            half = [ref["plan_obs_fields"][f"cube0.half_extent_{k}"] for k in "xyz"]
            cases = []
            if a.frame == "K":
                for th in a.thetas:
                    G = pitched_grasps(half, [th])[0]
                    cases.append((f"theta{int(th)}", np.linalg.inv(G @ tool_from_ee)))
            else:
                for i, G in enumerate(standing_grasps(half)):
                    cases.append((f"standing{i}", np.linalg.inv(G @ tool_from_ee)))
        for name, ee_from_obj in cases:
            obj_from_grasp = np.linalg.inv(ee_from_obj) @ np.linalg.inv(tool_from_ee)
            W = world_from_arm(base)
            cube_world = W @ arm_from_ee @ ee_from_obj
            _HELD.clear()
            _HELD.update(obj="cube0", grasp=torch.tensor(obj_from_grasp, dtype=torch.float32))
            for s in a.seeds:
                env, _, _ = build_env(ref, base, "board2", cube_world=cube_world, frame=a.frame,
                                      bottom_comp=a.bottom_comp_mm / 1000, comp_mode=a.comp_mode)
                o = a.out / name / f"seed{s}"
                o.mkdir(parents=True, exist_ok=True)
                r = solve(env, q, o, s, None, a.support_tol, a.max_loop, a.max_refine)
                r.update(case=name, base=base, q_init=q, obj_from_grasp=obj_from_grasp.tolist(),
                         held_cube_world=cube_world.tolist())
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("case", "seed", "num_satisfying", "motion_plan_found",
                                                        "failure_reason", "wall_s", "exception")}), flush=True)
    (a.out / f"{a.cmd}.json").write_text(json.dumps(rows, indent=1, default=str))
    for r in rows:
        print(json.dumps({k: r.get(k) for k in ("case", "seed", "num_satisfying", "motion_plan_found",
                                                "failure_reason", "wall_s", "exception")}))


if __name__ == "__main__":
    main()
