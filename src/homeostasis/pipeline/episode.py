"""run_episode(EpisodeConfig, out_dir): one W09 closed-loop episode (spec 2026-11-18 s1).

Stages (each a function; frozen modules are reused unchanged):
  scan    replay_cached: the cached D6r2 action log is replayed in a fresh env (P3 protocol)
          live:          perception.scan.run_active_scan with W09_P2_D6R2 -> data/seed<N>/ (P3 layout), then replay
  detect  cached: detections.json + sam_masks.npz from cache_root; live: pixi p2c_detect.py subprocess (PAID; refused
          unless allow_paid=True)
  scene   perception.scene.estimate_scene, P2c v1.1 (v1.0 for R2f), D3a shelf prior; optional depth noise (E3)
  state   privileged obs, or perception.perceived_state (robot fields only from the obs); optional belief deltas (E1)
  plan+execute  KinDER bilevel planner (+ D1 patch per arm), open-loop execution in the REAL env
  evaluate      eval.kinder_probe (evaluator-only: reverts, release gap, on_top, clean)
Privilege boundary: only eval.kinder_probe, the live-scan evaluator exports and the result's truth comparisons read
simulator internals; the planner input is built only from the obs (privileged arms) or the perceived scene.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from homeostasis.pipeline.config import PERCEIVED_ARMS, SHELF_DIM_FIELDS, EpisodeConfig

ENV_ID = "kinder/KinematicShelf3D-o1-v0"
AGENT_KWARGS = dict(max_abstract_plans=10, samples_per_step=3, max_skill_horizon=1000,
                    heuristic_name="hff", planning_timeout=60.0)  # == P0 / P3 / E1
MAX_EVAL_STEPS, NUM_OBJECTS, VIDEO_FPS = 500, 1, 20
H, W = 360, 640
REPO = Path(__file__).resolve().parents[3]
PIXI_PY = REPO.parents[1] / "references" / "tiptop" / ".pixi" / "envs" / "default" / "bin" / "python"
POSE_AXES = {"x": 0, "y": 1, "z": 2}
CUBE_AXES = {"hx": 0, "hy": 1, "hz": 2}
CUBE_CENTER = {"cx": "pose_x", "cy": "pose_y", "cz": "pose_z"}  # E1c: cube center belief (obs only)
DIM_PARAMS = {"s": "shelf_spacing", "h": "shelf_height", "w": "shelf_width", "d": "shelf_depth",
              "support": "shelf_support_width"}


# ------------------------------------------------------------------ env / config
def real_env_config(cfg: EpisodeConfig):
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from pybullet_helpers.geometry import Pose
    kw = dict(cfg.env_overrides)
    if "shelf_pose" in kw:
        sp = kw["shelf_pose"]
        kw["shelf_pose"] = Pose(tuple(sp["position"]), tuple(sp.get("quat_xyzw", (0, 0, 0, 1))))
    return Shelf3DEnvConfig(**kw)


def make_env(cfg: EpisodeConfig):
    import kinder
    kinder.register_all_environments()
    extra = {"config": real_env_config(cfg)} if cfg.env_overrides else {}  # no kwarg at all == P3 call
    return kinder.make(ENV_ID, render_mode="rgb_array", **extra)


# ------------------------------------------------------------------ scan
def live_scan(cfg: EpisodeConfig, data_dir: Path) -> dict:
    """D6r2 active scan in a fresh env; writes the P3 layout. Evaluator exports (masks, gt, true obs) go to evaluator/."""
    from homeostasis.adapters.kinder import KinderEnvironmentAdapter
    from homeostasis.adapters.kinder_proprioception import PinnedRobotKinematics, extract_simulated_proprioception
    from homeostasis.adapters.kinder_rgbd import evaluator_segmentation
    from homeostasis.perception.scan import W09_P2_D6R2, run_active_scan
    import pybullet as p
    sys.path.insert(0, str(REPO / "experiments" / "w09"))
    from p1_scan_fusion import Oracle  # evaluator-only labels / GT boxes

    (data_dir / "views").mkdir(parents=True, exist_ok=True)
    (data_dir / "evaluator").mkdir(parents=True, exist_ok=True)
    actions, last = [], {}

    class Rec(KinderEnvironmentAdapter):
        def reset(self, seed: int) -> None:  # == adapter.reset, plus the episode's real-env config
            self.env = make_env(cfg)
            vector, _ = self.env.reset(seed=seed)
            self.robot_state = extract_simulated_proprioception(vector, self.env.observation_space)

        def step_robot(self, action):  # == adapter.step_robot, plus the action log and the evaluator-only last vector
            actions.append(np.asarray(action, dtype=np.float32).copy())
            vector, _, terminated, truncated, _ = self.env.step(action)
            last["obs"] = np.asarray(vector).copy()
            self.robot_state = extract_simulated_proprioception(vector, self.env.observation_space)
            return self.robot_state, terminated, truncated

    ad, kin = Rec(ENV_ID), PinnedRobotKinematics()
    ad.reset(cfg.seed)
    orc = Oracle(ad)

    def on_view(v):
        for cam, f in v.frames.items():
            if not (v.phase == "S1_base_sweep" or cam == "wrist"):
                continue
            vid = f"{v.index:02d}_{v.phase}_{cam}"
            np.savez_compressed(data_dir / "views" / f"{vid}.npz", rgb=f.rgb, depth=f.depth_m, K=f.intrinsics,
                                T=f.cam_to_world, camera=f.camera_id, self_mask=v.self_masks[cam])
            (data_dir / "views" / f"{vid}.json").write_text(json.dumps(
                {"phase": v.phase, "checkpoint": v.checkpoint, "env_step": v.env_step, "camera": cam,
                 "proprioception": dataclasses.asdict(v.proprioception)}))
            lab, _ = orc.labels(evaluator_segmentation(ad, cam))
            np.savez_compressed(data_dir / "evaluator" / f"{vid}.npz", cube=lab == 1, shelf=lab == 2)

    bundle = run_active_scan(ad, kin, W09_P2_D6R2, on_view=on_view)
    np.save(data_dir / "scan_actions.npy", np.stack(actions))
    (data_dir / "post_scan_proprioception.json").write_text(json.dumps(dataclasses.asdict(ad.robot_state)))
    boxes = orc.boxes()
    sp, sq = p.getBasePositionAndOrientation(orc.shelf, physicsClientId=orc.client)
    gt = {"cube0": [{"center": list(map(float, c)), "rot": np.asarray(r).tolist(), "half": list(map(float, h))}
                    for c, r, h in boxes["cube0"]],
          "shelf_links": [{"link": int(lk), "center": list(map(float, c)), "rot": np.asarray(r).tolist(),
                           "half": list(map(float, h))} for lk, (c, r, h) in boxes["shelf"]],
          "shelf_base_pose": {"position": list(sp), "quat_xyzw": list(sq)}}
    (data_dir / "evaluator" / "gt.json").write_text(json.dumps(gt))
    np.save(data_dir / "evaluator" / "true_post_scan_obs.npy", last["obs"])
    ad.close()
    kin.close()
    return {"env_steps": bundle.controls["env_steps"], "n_actions": len(actions)}


def scan_stage(cfg: EpisodeConfig, out_dir: Path) -> tuple[Path | None, dict]:
    if cfg.scan == "none":
        return None, {}
    if cfg.scan == "replay_cached":
        d = Path(cfg.cache_root) / "data" / f"seed{cfg.seed}"
        if not (d / "scan_actions.npy").exists():
            raise FileNotFoundError(f"no cached scan for seed {cfg.seed} under {cfg.cache_root}")
        return d, {"scan_source": str(d)}
    d = out_dir / "data" / f"seed{cfg.seed}"
    return d, {"scan_source": "live", **live_scan(cfg, d)}


# ------------------------------------------------------------------ detect
def live_detection_command(root: Path, cap_usd: float) -> list[str]:
    return [str(PIXI_PY), str(REPO / "experiments" / "w09" / "p2c_detect.py"), "--root", str(root), "--no-cache",
            "--cap", f"{cap_usd:.2f}"]


def _rgb_digest(view_dir: Path) -> dict:
    return {f.stem: hashlib.sha256(np.load(f)["rgb"].tobytes()).hexdigest() for f in sorted(view_dir.glob("*.npz"))}


def detect_stage(cfg: EpisodeConfig, data_dir: Path, out_dir: Path, allow_paid: bool = False,
                 cap_usd: float = 0.0) -> Path:
    """Returns the directory holding detections.json + sam_masks.npz for this episode's views."""
    if cfg.detection == "live":
        cmd = live_detection_command(out_dir, cap_usd)
        if not allow_paid:
            raise PermissionError(f"live detection is a paid API call; refused (command: {' '.join(cmd)})")
        import subprocess
        subprocess.run(cmd, check=True, cwd=REPO)
        return data_dir
    d = Path(cfg.cache_root) / "data" / f"seed{cfg.seed}"
    if d != data_dir and _rgb_digest(d / "views") != _rgb_digest(data_dir / "views"):
        raise ValueError("cached detections do not match this episode's RGB views; use detection='live'")
    return d


# ------------------------------------------------------------------ scene
def shelf_prior():
    """D3(a) known-furniture prior: DEFAULT Shelf3DEnvConfig dims (== p2c_run.shelf_model_from_config)."""
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from homeostasis.perception.scene import ShelfModel
    c = Shelf3DEnvConfig()
    return ShelfModel(c.shelf_width, c.shelf_depth, c.shelf_height, c.shelf_spacing, c.shelf_support_width,
                      c.shelf_num_layers)


def load_inputs(view_dir: Path, det_dir: Path):
    """== p2c_run.load_unit, with views and detections allowed to live in different directories."""
    views = []
    for f in sorted(view_dir.glob("*.npz")):
        z = np.load(f)
        views.append({"id": f.stem, "depth": z["depth"], "K": z["K"], "T": z["T"], "self_mask": z["self_mask"]})
    dets = json.loads((det_dir / "detections.json").read_text())
    z = np.load(det_dir / "sam_masks.npz")
    masks = {k: np.unpackbits(z[k])[: H * W].reshape(H, W).astype(bool) for k in z.files}
    return views, dets, masks


def add_depth_noise(views: list[dict], noise) -> list[dict]:
    """E3 hook. Noise on valid depth pixels only, views in sorted id order, one generator per episode."""
    if noise is None:
        return views
    rng = np.random.default_rng(noise.seed)
    out = []
    for v in views:
        d = v["depth"].astype(np.float64)
        ok = np.isfinite(d) & (d > 0)
        dv = np.where(ok, d, 0.0)  # invalid pixels never get noise; avoid inf * 0
        sig = np.full(d.shape, noise.sigma_mm / 1000.0) if noise.model == "iid" else noise.k_mm_per_m2 / 1000.0 * dv ** 2
        eps = rng.standard_normal(d.shape) * sig
        nd = np.where(ok, d + eps, d).astype(v["depth"].dtype)
        out.append({**v, "depth": nd})
    return out


def scene_stage(cfg: EpisodeConfig, data_dir: Path, det_dir: Path, out_dir: Path) -> dict:
    from homeostasis.perception.scene import SceneParams, estimate_scene
    views, dets, masks = load_inputs(data_dir / "views", det_dir)
    views = add_depth_noise(views, cfg.depth_noise)
    prm = SceneParams() if cfg.scene_params == "v1.1" else SceneParams(shelf_front_rule=False)
    sc = estimate_scene(views, dets, masks, prm, shelf_prior())
    path = out_dir / "scene.json"
    path.write_text(json.dumps(sc, indent=1, default=float))  # same serialization as P3; the planner reads it back
    return json.loads(path.read_text())


# ------------------------------------------------------------------ state
def planner_belief(cfg: EpisodeConfig, obs: np.ndarray, space, real_config, scene: dict | None):
    """(plan_obs, planner-sim config, state_source). Perceived arms use only robot fields of obs (perceived_state)."""
    from homeostasis.perception.perceived_state import build_perceived_obs, field_index, perceived_config
    from pybullet_helpers.geometry import Pose
    if cfg.arm in PERCEIVED_ARMS:
        plan_obs, base, src = build_perceived_obs(obs, space, scene), perceived_config(scene), \
            "perceived (P2c scene.json) + proprioception"
    else:
        plan_obs, base, src = np.array(obs, copy=True), real_config, "privileged_object_centric_observation"
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    dims_src = real_config if cfg.planner_dims == "true" else Shelf3DEnvConfig()
    base = dataclasses.replace(base, **{f: getattr(dims_src, f) for f in SHELF_DIM_FIELDS})
    if not cfg.planner_belief_delta_mm:
        return plan_obs, base, src
    idx = field_index(space)
    pos, half, repl = list(base.shelf_pose.position), list(base.block_half_extents), {}
    for prm, mm in cfg.planner_belief_delta_mm.items():
        d = mm / 1000.0
        if prm in POSE_AXES:
            pos[POSE_AXES[prm]] += d
            plan_obs[idx[("shelf", f"pose_{prm}")]] += d
        elif prm in CUBE_AXES:
            half[CUBE_AXES[prm]] += d
            plan_obs[idx[("cube0", f"half_extent_{'xyz'[CUBE_AXES[prm]]}")]] += d
        elif prm in CUBE_CENTER:
            plan_obs[idx[("cube0", CUBE_CENTER[prm])]] += d
        elif prm in DIM_PARAMS:
            repl[DIM_PARAMS[prm]] = getattr(base, DIM_PARAMS[prm]) + d
        else:
            raise KeyError(prm)
    if any(k in POSE_AXES for k in cfg.planner_belief_delta_mm):
        repl["shelf_pose"] = Pose(tuple(pos), base.shelf_pose.orientation)
    if any(k in CUBE_AXES for k in cfg.planner_belief_delta_mm):
        repl["block_half_extents"] = tuple(half)
    return plan_obs, dataclasses.replace(base, **repl), src + " + belief deltas (E1)"


def belief_vs_truth(plan_obs, obs, space, planner_config, real_config) -> dict:
    """Evaluator log: every planner-input field that differs from the truth (for R2 this is the perception error)."""
    from homeostasis.perception.perceived_state import field_index
    idx = field_index(space)
    cfg_diff = {f.name: [repr(getattr(real_config, f.name)), repr(getattr(planner_config, f.name))]
                for f in dataclasses.fields(real_config) if getattr(real_config, f.name) != getattr(planner_config, f.name)}
    obs_diff = {f"{o}.{k}": [float(obs[i]), float(plan_obs[i])] for (o, k), i in idx.items()
                if not np.isclose(plan_obs[i], obs[i], rtol=0, atol=1e-9)}
    return {"config": cfg_diff, "obs": obs_diff}


# ------------------------------------------------------------------ Phase B: guarded-descent release
def _grasping(obs, env) -> bool:
    from homeostasis.perception.perceived_state import field_index
    return bool(obs[field_index(env.observation_space)[("robot", "grasp_active")]] > 0.5)


def guarded_descent_release(env, obs, n: int, probe, gdr, frame=None, max_steps: int = MAX_EVAL_STEPS):
    """After a refused planned release: {descend step_mm, open} until released or max_descent_mm.

    Reads only the robot's own fields (base pose, joints, grasp_active). A descent step whose achieved joints differ
    from the commanded ones (KinDER reverted it: contact without release) ends GDR without pushing further.
    Returns (n, obs, terminated, truncated, info).
    """
    from homeostasis.perception.perceived_state import field_index
    from homeostasis.planning.place_refinement import DescentIK, robot_fields
    idx = field_index(env.observation_space)
    ik = DescentIK()
    info = {"params": dataclasses.asdict(gdr), "triggered": True, "trigger_step": n, "steps": [], "released": False}
    total, term, trunc = 0.0, False, False
    try:
        while total + gdr.step_mm <= gdr.max_descent_mm + 1e-9 and n + 2 <= max_steps:
            base, q, _ = robot_fields(obs, idx)
            qt, ik_err = ik.descend(base, q, gdr.step_mm / 1000.0)
            act = np.zeros(env.action_space.shape, dtype=np.float32)
            act[3:10] = qt - q
            n += 1
            probe.set_step(n)
            before = obs
            obs, _, term, trunc, _ = env.step(act)
            probe.after_step(n, act, before, obs)
            if frame:
                frame()
            _, qa, _ = robot_fields(obs, idx)
            blocked = bool(np.max(np.abs(qa - qt)) > 1e-5)
            total += gdr.step_mm
            row = {"n": n, "descent_mm": total, "ik_err_mm": round(ik_err * 1000, 4), "blocked": blocked}
            if blocked or term or trunc:
                info["steps"].append(row)
                info["end"] = "descent_blocked" if blocked else "terminated_during_descent"
                break
            act = np.zeros(env.action_space.shape, dtype=np.float32)
            act[-1] = 1.0
            n += 1
            probe.set_step(n)
            before = obs
            obs, _, term, trunc, _ = env.step(act)
            probe.after_step(n, act, before, obs)
            if frame:
                frame()
            row["released"] = not _grasping(obs, env)
            info["steps"].append(row)
            if row["released"] or term or trunc:
                info["released"] = row["released"]
                info["end"] = "released" if row["released"] else "terminated"
                break
        else:
            info["end"] = "max_descent" if total + gdr.step_mm > gdr.max_descent_mm + 1e-9 else "step_budget"
    finally:
        ik.close()
    info["total_descent_mm"] = total
    return n, obs, term, trunc, info


# ------------------------------------------------------------------ episode
def run_episode(cfg: EpisodeConfig, out_dir: Path, frame_fn=None, allow_paid: bool = False) -> dict:
    """One episode in THIS process. Unpatched arms refuse to run in a process where D1 is already applied."""
    from homeostasis.eval.kinder_probe import KinderProbe
    from homeostasis.planning.kinder_patch import apply, is_applied

    cfg = cfg.resolved()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"seed": cfg.seed, "arm": cfg.arm, "config": cfg.to_dict(), "config_hash": cfg.config_hash(),
           "agent": {**AGENT_KWARGS, "seed": cfg.seed}}
    gdr = None
    if cfg.place_refinement is not None:
        from homeostasis.planning.place_refinement import GDRParams, apply_raise
        gdr = GDRParams.from_dict(cfg.place_refinement)
        if gdr.raise_mm and not cfg.planner_patch:
            raise ValueError("place raise requires the D1-patched planner")
        res["gdr"] = {"params": dataclasses.asdict(gdr), "triggered": False}
    if cfg.planner_patch:
        res["planner_patch"] = apply_raise(gdr.raise_mm) if (gdr is not None and gdr.raise_mm) else apply()
    elif is_applied():
        raise RuntimeError("unpatched arm requested in a process that already applied D1; use one episode per process")
    res["patched"] = bool(cfg.planner_patch)
    env, writer, probe, t0 = None, None, None, time.time()
    success = None
    try:
        data_dir, scan_info = scan_stage(cfg, out_dir)
        res["scan"] = scan_info
        scene = None
        if cfg.arm in PERCEIVED_ARMS:
            det_dir = detect_stage(cfg, data_dir, out_dir, allow_paid=allow_paid)
            scene = scene_stage(cfg, data_dir, det_dir, out_dir)
        real_config = real_env_config(cfg)
        env = make_env(cfg)
        probe = KinderProbe(env)  # evaluator-only; installed before reset (as in E1)
        probe.step_budget = MAX_EVAL_STEPS
        res["real_env_config_is_default"] = not cfg.env_overrides
        obs, info = env.reset(seed=cfg.seed)
        if data_dir is not None:
            from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception
            for a in np.load(data_dir / "scan_actions.npy"):
                obs, _, term, trunc, info = env.step(a)
                assert not (term or trunc), "episode ended during scan replay"
            pr = dataclasses.asdict(extract_simulated_proprioception(obs, env.observation_space))
            want = json.loads((data_dir / "post_scan_proprioception.json").read_text())
            assert all(np.allclose(pr[k], want[k], atol=1e-6) for k in
                       ("base_x_m", "base_y_m", "base_yaw_rad", "arm_joints_rad")), "replay mismatch"
            res["replay_matches_true_obs"] = bool(np.allclose(
                obs, np.load(data_dir / "evaluator" / "true_post_scan_obs.npy"), atol=1e-6))
        plan_obs, planner_config, res["state_source"] = planner_belief(cfg, obs, env.observation_space,
                                                                       real_config, scene)
        res["planner_belief_vs_truth"] = belief_vs_truth(plan_obs, obs, env.observation_space, planner_config,
                                                         real_config)
        from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
        from kinder_bilevel_planning.env_models import create_bilevel_planning_models
        models = create_bilevel_planning_models("shelf3d", env.observation_space, env.action_space,
                                                num_objects=NUM_OBJECTS, config=planner_config)
        agent = BilevelPlanningAgent(models, seed=cfg.seed, **AGENT_KWARGS)
        if cfg.video and frame_fn is not None:
            import imageio.v2 as imageio
            writer = imageio.get_writer(out_dir / "overview_base_wrist.mp4", fps=VIDEO_FPS, codec="libx264",
                                        quality=7, macro_block_size=8)
            writer.append_data(frame_fn(env))
        t_plan = time.time()
        try:
            agent.reset(plan_obs, info)
            res["plan_found"] = True
        except BaseException as e:  # noqa: BLE001 (AgentFailure derives from BaseException)
            res.update(plan_found=False, outcome="planning", exception=f"{type(e).__name__}: {e}"[:500])
            return res
        finally:
            res["planning_time_s"] = round(time.time() - t_plan, 3)
        res["plan_length"] = len(agent._current_plan)
        probe.start_plan_exec(env.observation_space)
        terminated = truncated = False
        reason, n = "max_eval_steps", 0
        for n in range(1, MAX_EVAL_STEPS + 1):
            try:
                action = agent.step()
            except AgentFailure as e:
                reason = f"plan_exhausted: {e}"
                break
            probe.set_step(n)
            before = obs
            obs, _, terminated, truncated, info = env.step(action)
            agent.update(obs, 0.0, terminated or truncated, info)  # open-loop agent: update cannot alter the plan
            probe.after_step(n, action, before, obs)
            if writer is not None:
                writer.append_data(frame_fn(env))
            if terminated or truncated:
                reason = "terminated" if terminated else "truncated"
                break
            if gdr is not None and action[-1] > 0.5 and _grasping(before, env) and _grasping(obs, env):
                n, obs, terminated, truncated, res["gdr"] = guarded_descent_release(
                    env, obs, n, probe, gdr, (lambda: writer.append_data(frame_fn(env))) if writer else None)
                reason = f"gdr_{res['gdr']['end']}"
                break
        res["plan_actions_sha256"] = hashlib.sha256(np.stack(agent._planned_actions).tobytes()).hexdigest() \
            if agent._planned_actions else None
        success = bool(terminated)
        res.update(steps=n, terminated=bool(terminated), truncated=bool(truncated), loop_exit=reason,
                   success=success, outcome="success" if terminated else "execution")
    except BaseException as e:  # noqa: BLE001
        res.update(outcome="env_error", exception=f"{type(e).__name__}: {e}"[:500],
                   traceback=traceback.format_exc()[-2000:])
    finally:
        if probe is not None:
            res.update(probe.finalize(success))
        res["wall_clock_s"] = round(time.time() - t0, 2)
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()
        (out_dir / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return res
