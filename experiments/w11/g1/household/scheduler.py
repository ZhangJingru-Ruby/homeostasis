"""Turn-based persistent household scheduler (D3): ONE env instance for all T ticks; no reset between MOVEs.

Per tick: resident.step -> observer.observe -> history.append -> policy.act -> [MOVE: executor (resident paused) ->
observer.observe (post-MOVE feedback)] -> evaluator.record. The env's `terminated` / `truncated` flags (Shelf3D
goal = all cubes up, gripper not open) are LOGGED, never used for control. Household ticks != sim steps != wall-clock.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .evaluator import EvaluatorLite
from .guard import StateWriteGuard, refresh_obs
from .history import PublicHistory
from .observer import Observer, TruthAccess
from .policy import POLICIES
from .resident import (HumanEmbodiment, Resident, ResidentBehavior, ResidentExecutor, ResidentMemory,
                       ResidentObservation)
from .resident.behavior import rng_streams
from .robot import StepCounter, move, robot_side_report
from .scene import SceneBinding


PANELS = "overview (viz) | robot base camera | robot wrist camera | witness camera at DESK (viz only, not a robot sensor)"


def witness_view(inner) -> np.ndarray:
    """External visualization camera aimed at the DESK zone. Evaluator/visualization only: never an observation."""
    import pybullet as p
    v = p.computeViewMatrix([0.2, -0.6, 1.6], [-1.2, 0.8, 0.8], [0, 0, 1])
    pr = p.computeProjectionMatrixFOV(50, 16 / 9, 0.05, 20)
    w, h, rgb, _, _ = p.getCameraImage(640, 360, v, pr, physicsClientId=inner.physics_client_id)
    return np.asarray(rgb, dtype=np.uint8).reshape(h, w, 4)[..., :3]


def witness_closeups(inner, out: Path, t: int) -> None:
    """Full-resolution close-ups of the resident zones (visualization only, never an observation)."""
    import pybullet as p
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    for name, eye, tgt in (("desk", [-0.3, 0.05, 1.45], [-1.1, 0.75, 0.45]),
                           ("shelf", [1.75, 1.35, 1.45], [2.45, 2.3, 0.9])):
        v = p.computeViewMatrix(eye, tgt, [0, 0, 1])
        pr = p.computeProjectionMatrixFOV(55 if name == "desk" else 45, 16 / 9, 0.05, 20)
        w, h, rgb, _, _ = p.getCameraImage(960, 540, v, pr, physicsClientId=inner.physics_client_id)
        Image.fromarray(np.asarray(rgb, dtype=np.uint8).reshape(h, w, 4)[..., :3]).save(out / f"t{t:02d}_{name}.png")


def viz_strip(env) -> np.ndarray:
    from homeostasis.eval.kinder_probe import camera_strip
    inner = env.unwrapped._object_centric_env
    s = np.asarray(camera_strip(env))[..., :3]
    return np.concatenate([s, witness_view(inner)[: s.shape[0]]], axis=1)


def _caption(img: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8))
    lines = (list(lines) + ["", "", ""])[:3] + [PANELS]  # fixed caption height -> equal frame shapes
    font = ImageFont.load_default(size=26)
    pad = Image.new("RGB", (im.width, 32 * len(lines) + 10), (20, 20, 20))
    d = ImageDraw.Draw(pad)
    for i, s in enumerate(lines):
        d.text((10, 5 + 32 * i), s, fill=(235, 235, 235) if i < 3 else (170, 170, 170), font=font)
    out = Image.new("RGB", (im.width, im.height + pad.height))
    out.paste(pad, (0, 0))
    out.paste(im, (0, pad.height))
    return np.asarray(out.resize((out.width // 2, out.height // 2)))


def run_rollout(cfg: dict, scenario: str, policy_name: str, seed: int, mode: str, out: Path,
                save_frames: bool = False, gif: bool = False, ticks: int | None = None) -> dict:
    import shelfplus as sp
    out.mkdir(parents=True, exist_ok=True)
    t_wall = time.time()
    T = int(ticks or cfg["time"]["ticks"])
    res = {"scenario": scenario, "policy": policy_name, "seed": seed, "observer_mode": mode, "T": T,
           "config_version": cfg["version"], "tier": "T2-embodied, decision=" + mode + ", planning=privileged",
           "turn_based": True}
    res["patch"] = sp.apply_layer_place_patch()
    env = sp.make_env(2, allow_state_access=True)
    obs, info = env.reset(seed=seed)
    inner = sp.inner_env(env)
    guard = StateWriteGuard(inner)
    binding = SceneBinding(cfg, inner)
    streams = rng_streams(seed)
    behavior = ResidentBehavior(scenario, cfg["resident"], streams["intentions"])
    res["intention_sha"] = behavior.intention_sha()
    guard.set_cube_poses("scenario_setup", {o: binding.resting_pose(p) for o, p in cfg["initial"].items()}, tick=-1)
    rc = cfg["resident"]
    emb = HumanEmbodiment(inner.physics_client_id, binding.zones, rc["held_offset_m"], rc["held_z_m"])
    emb.set_zone("SHELF_SIDE")
    mon = sp.MultiObjectMonitor(env)
    counter = StepCounter()
    state = {"obs": refresh_obs(env)}

    def refresh():
        state["obs"] = refresh_obs(env)

    robs = ResidentObservation(binding)
    executor = ResidentExecutor(guard, binding, robs, emb, refresh)
    resident = Resident(behavior, ResidentMemory(rc["theta"], dict(cfg["initial"])), robs, executor, emb)
    truth = TruthAccess(binding, emb)
    oc = cfg["observation"]
    frames, cur, fmeta = [], {"lines": []}, []

    def strip_sink(t, tag, pose):
        if gif and pose == tuple(oc["poses"][0]):
            frames.append(_caption(viz_strip(env), cur["lines"] + [f"robot: observing ({tag}) from fixed pose"]))
            fmeta.append({"frame": len(frames) - 1, "tick": t, "kind": tag})

    observer = Observer(env, counter, mon, [tuple(p) for p in oc["poses"]], mode, truth,
                        {"proxy": emb.body, **inner._cubes}, list(binding.zones),
                        oc["coverage_human"], oc["coverage_objects"], int(oc["tau_px"]),
                        frame_dir=(out / "frames") if save_frames else None, strip_sink=strip_sink)
    policy = POLICIES[policy_name](cfg["robot"]["where"], int(cfg["policy"]["history_v0_m"]))
    history = PublicHistory(int(cfg["time"]["tick_household_min"]))
    ev = EvaluatorLite(binding, behavior, emb)
    moves, obs_log = [], []
    for t in range(T):
        rr = resident.step(t)
        if gif:
            witness_closeups(inner, out / "witness", t)
        it, oo = rr["intent"], rr["outcome"]
        cur["lines"] = [f"{scenario} | {policy_name} | seed {seed} | tick {t} (+{15 * t} household-min) | "
                        f"decision obs: {mode} | turn-based, resident paused during MOVE",
                        f"resident @{oo['zone']}: {it['kind']} ({it['purpose']})"
                        + (f" took {oo['took']} from {oo['took_from']}" if oo.get("took") else "")
                        + (f" put {oo['put'][0]} on {oo['put'][1]}" if oo.get("put") else "")
                        + (f" NOT FOUND at {oo['not_found_at']}" if oo.get("not_found_at") and not oo.get("took")
                           and not oo.get("seen") and it["kind"] != "put" else "")]
        oe = observer.observe(t, "obs")
        obs_log.append(oe)
        history.append_observation(oe)
        action = policy.act(history)
        mrec = None
        if action["action"] == "MOVE":
            cur["lines"] = cur["lines"][:2] + [f"robot: MOVE {action['target']} -> {action['dest']} (embodied, "
                                               f"privileged planning)"]
            fr = None
            if gif:
                k = {"n": 0}

                def fr():
                    k["n"] += 1
                    if k["n"] % 8 == 0:
                        frames.append(_caption(viz_strip(env), cur["lines"]))
                        fmeta.append({"frame": len(frames) - 1, "tick": t, "kind": "move"})
            mrec, o2, info = move(env, observer.obs, info, mon, counter, action["target"], action["dest"], seed,
                                  gdr=bool(cfg["robot"]["gdr"]), frame=fr)
            mrec["tick"] = t
            moves.append(mrec)
            post = observer.observe(t, "post")
            obs_log.append(post)
            history.attach_robot(action, robot_side_report(mrec), post)
        else:
            history.attach_robot(action)
        ev.record(t, rr, action, mrec, executor.holding)
    for mv, c in zip(moves, ev.consequences(moves)):
        mv["household_consequence"] = c
    res["metrics"] = ev.summary(moves, T)
    res["moves"] = [{k: mv.get(k) for k in ("tick", "target", "dest", "completion", "loop_exit_raw", "plan_found",
                                            "plan_length", "step0", "last_step", "placement_success",
                                            "full_move_strict", "household_consequence", "outcome", "exception",
                                            "planning_time_s", "exec_time_s", "wall_s")} for mv in moves]
    res["history_problems"] = history.validate()
    res["state_writes"] = guard.summary()
    res["env_flags"] = {"terminated_seen_first": counter.terminated_seen[:3], "n_terminated_steps":
                        len(counter.terminated_seen), "truncated_seen": counter.truncated_seen[:3],
                        "env_steps_total": counter.n, "first_move_step0": moves[0]["step0"] if moves else None,
                        "moves_after_termination": sum(1 for mv in moves if counter.terminated_seen
                                                       and counter.terminated_seen[0] < mv["step0"])}
    res["observation_wall_s"] = [o["_diag"]["wall_s"] for o in obs_log]
    res["unreached_poses"] = sum(len(o["_diag"]["unreached"]) for o in obs_log)
    res["intentions"] = behavior.intentions   # private; evaluator output only (never in history)
    res["wall_clock_s"] = round(time.time() - t_wall, 2)
    (out / "history.jsonl").write_text(history.to_jsonl())
    (out / "trace.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in ev.rows) + "\n")
    (out / "moves_full.json").write_text(json.dumps(moves, default=str))
    (out / "observations.jsonl").write_text("\n".join(json.dumps(o, default=str) for o in obs_log) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    if gif and frames:
        import imageio.v2 as imageio
        imageio.mimsave(out / "loop.gif", frames, duration=0.35, loop=0)
        (out / "loop_frames.json").write_text(json.dumps(fmeta))
        imageio.mimsave(out / "loop.mp4", [f[: f.shape[0] // 2 * 2, : f.shape[1] // 2 * 2] for f in frames],
                        fps=4, codec="libx264", quality=7, macro_block_size=2)
    env.close()
    return res
