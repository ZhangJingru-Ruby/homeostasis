"""W11 Phase III WP2: run one embodied hh2 episode (same code path and configuration as P2 demo_embodied.run_one) and
save a dense render trace (record.py). The episode itself is the p2-v1 protocol; the recorder is read-only.
  python experiments/w11/p3/hdvideo/run_trace.py --household H_AA --program cooking --variant future_B \
      --policy WaitK --seed 100 --out <dir> [--env shelf3d|prpl]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "p2"), str(HERE.parents[1] / "p3")]

from record import TraceDemo  # noqa: E402
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402


def sha():
    return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def run(household, program, variant, policy, seed, out: Path, env="shelf3d", binding=None, households=None,
        world_factory=None, observer_factory=None, prov=None, footer=None, forced=None, awareness="unaware",
        intentions=None, cleanup_reaction="search", policy_obj=None):
    b = SceneBinding.load(binding) if binding else SceneBinding.load()
    p = HouseholdProfile.from_config(load_households(households) if households else load_households(), household)
    it = intentions or draw_intentions(p, rng_streams(household, seed)["intentions"], program=program,
                                       forced={"params": {"variant": variant, **(forced or {})}})
    t0 = time.time()
    if world_factory:
        w = world_factory(b, p, seed)
        obs = observer_factory(w, b)
    elif env == "prpl":
        from hh2.prpl_env import PrplPrivilegedObserver, PrplWorld
        w, obs = PrplWorld(b, p.objects, seed), PrplPrivilegedObserver(b)
    elif env == "prpl_counter":
        from hh2.prpl_env import PrplCounterWorld, PrplPrivilegedObserver
        w, obs = PrplCounterWorld(b, p.objects, seed), PrplPrivilegedObserver(b)
    else:
        from hh2.shelf_env import EmbodiedObserver, ShelfWorld
        w = ShelfWorld(b, p.objects, seed)
        obs = EmbodiedObserver(w)
    tag = f"{env}_{household}_{program}-{variant}_{policy}_s{seed}"
    meta = {"env": env, "binding": binding, "households": households, "objects": p.objects, "seed": seed,
            "household": household, "program": program, "variant": variant, "policy": policy,
            "cube_of": getattr(w, "cube_of", {}), "code_sha": sha(), "tag": tag,
            "footer": footer or (f"{tag} · app {sha()} · hh2 p2-v1 · obs: {obs.tier[:60]} · planning privileged · "
                                 "resident proxy visual-only")}
    demo = TraceDemo(w, b, p, it, policy, prov=prov, meta=meta)
    pol = policy_obj or POLICIES[policy](b.robot["destinations"], b.robot["default_where"],
                                         k=2 if policy == "ProbeMove" else 5,
                                         workspace=b.roles["workspace"], workspace_zone=b.roles["workspace_zone"])
    r = run_episode(p, b, w, pol, HouseholdBelief(household, b.roles["workspace"], b.roles["workspace_zone"]),
                    seed=seed, observer=obs, intentions=it, awareness=awareness, out=out / tag,
                    cleanup_reaction=cleanup_reaction,
                    hooks={"created": demo.created, "decision": demo.decision, "after_move": demo.after_move,
                           "move_frame": demo.move_frame})
    r.pop("_objects")
    r["move_eval"] = [{k: m.get(k) for k in ("target", "dest", "completion", "full_move_strict", "plan_length", "hand_empty", "max_nontarget_disp_mm",
                                             "reverted_steps", "grasped_sequence", "nontarget_displacement_mm")}
                      for m in getattr(w, "moves_full", [])]
    r["episode_wall_s"] = round(time.time() - t0, 1)
    r["n_states"], r["n_items"] = len(demo.states), len(demo.items)
    demo.save(out / tag / "trace.pkl", r)
    (out / tag / "summary_trace.json").write_text(json.dumps(r, indent=1, default=str))
    w.close()
    row = {"tag": tag, "C_H_s": r["effort"]["C_H_s"], "M_h": r["burden"]["M_h"], "intentions_sha": r["intentions_sha"],
           "moves": [(m["target"], m["dest"], m["completion"], m.get("full_move_strict")) for m in r["move_eval"]],
           "completion": r["completion"], "n_states": r["n_states"], "wall_s": r["episode_wall_s"]}
    return out / tag / "trace.pkl", row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--household", default="H_AA")
    ap.add_argument("--program", default="cooking")
    ap.add_argument("--variant", default="future_B")
    ap.add_argument("--policy", default="WaitK")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--env", default="shelf3d", choices=["shelf3d", "prpl", "prpl_counter"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    bnd = {"prpl": ("prpl_lab3d_p2", "households_prpl_p2"),
           "prpl_counter": ("prpl_lab3d_p3_counter", "households_prpl_p3_counter")}.get(a.env, (None, None))
    _, row = run(a.household, a.program, a.variant, a.policy, a.seed, a.out, env=a.env, binding=bnd[0],
                 households=bnd[1])
    print(json.dumps(row, default=str))


if __name__ == "__main__":
    main()
