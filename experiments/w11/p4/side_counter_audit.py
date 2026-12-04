"""W11 Phase IV WP1.A bounded audit (<= 30 min, NO new skill): can EXISTING skills reach the second countertop right of
the sink (SIDE_COUNTER, Countertop1 x in [1.64, 2.25], top 0.83 m) as a second embodied WHERE destination?

Mechanism under test = the P3 application-side region models + CounterPick pick, with ONE added symbolic region
(OnSideCounter: x > counter centre + 1.0) whose place controller is the UNCHANGED upstream Place with x offsets in
[1.40, 1.80] from the counter centre (the upstream Place already parameterises the target relative to the lab fixture).
Privileged planning (true vector), strict contract on truth, PrplCounterWorld scoring. Dev seeds 100-102.
  python experiments/w11/p4/side_counter_audit.py --out <dir>
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p2"), str(HERE.parents[0] / "p3"), str(HERE.parents[0] / "g0"),
                str(HERE.parents[0] / "g1"), str(HERE.parents[2] / "src")]
import prpl_audit as pa  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.prpl_env import PrplCounterWorld  # noqa: E402

SIDE_X = (1.40, 1.80)
_ORIG_WITH_GOAL = pa.with_goal


def side_models(env, n):
    from bilevel_planning.structs import LiftedOperator, LiftedParameterizedController, LiftedSkill, RelationalAbstractState
    from gymnasium.spaces import Box
    from kinder.envs.kinematic3d.object_types import Kinematic3DCuboidType, Kinematic3DFixtureType
    from kinder.envs.kinematic3d.prpl3d import Kinematic3DRobotType
    from relational_structs import GroundAtom, LiftedAtom, Predicate, Variable
    from counter_skill import counter_models
    m, P = counter_models(env, n)
    OnSide = Predicate("OnSideCounter", [Kinematic3DCuboidType])
    place = next(s for s in m.skills if s.operator.name == "PlaceRight")
    PlaceCls = place.controller.controller_cls.__mro__[1]           # upstream place class (PlaceSub's parent)

    class PlaceSide(PlaceCls):
        def sample_parameters(self, x, rng):
            return np.array([rng.uniform(*SIDE_X), rng.uniform(-0.1, 0.1)])
    base_abs = m.state_abstractor

    def abstractor(x):
        a = base_abs(x)
        lab = x.get_objects(Kinematic3DFixtureType)[0]
        cx = x.get(lab, "pose_x") + pa.COUNTER_DX
        atoms = set()
        for at in a.atoms:
            if at.predicate.name == "OnCounterRight" and x.get(at.objects[0], "pose_x") > cx + 1.0:
                atoms.add(GroundAtom(OnSide, [at.objects[0]]))
            else:
                atoms.add(at)
        return RelationalAbstractState(atoms, a.objects)
    r, t, f = (Variable("?robot", Kinematic3DRobotType), Variable("?target", Kinematic3DCuboidType),
               Variable("?fixture", Kinematic3DFixtureType))
    OnFixture = P["OnFixture"]
    holding = next(iter(place.operator.preconditions)).predicate
    op = LiftedOperator("PlaceSide", [r, t, f], preconditions={LiftedAtom(holding, [r, t])},
                        add_effects={LiftedAtom(P["HandEmpty"], [r]), LiftedAtom(OnFixture, [t, f]), LiftedAtom(OnSide, [t])},
                        delete_effects={LiftedAtom(holding, [r, t])})
    sk = LiftedSkill(op, LiftedParameterizedController([r, t, f], PlaceSide, Box(np.array([SIDE_X[0], -0.1]),
                                                                                    np.array([SIDE_X[1], 0.1]))))
    m2 = dataclasses.replace(m, predicates=set(m.predicates) | {OnSide}, state_abstractor=abstractor,
                             skills=set(m.skills) | {sk})
    P2 = dict(P, OnSide=OnSide)
    return m2, P2


def with_goal_side(models, P, target, goal, keep=None):
    if goal != "SIDE_COUNTER":
        return _ORIG_WITH_GOAL(models, P, target, goal, keep)
    GA, RAG = P["GroundAtom"], P["RelationalAbstractGoal"]

    def goal_deriver(x):
        robot, cube = x.get_object_from_name("robot"), x.get_object_from_name(target)
        return RAG({GA(P["HandEmpty"], [robot]), GA(P["OnSide"], [cube])}, models.state_abstractor)
    return dataclasses.replace(models, goal_deriver=goal_deriver)


class SideWorld(PrplCounterWorld):
    tier = "T2-prpl-side (PRIVILEGED planning; CounterPick + upstream Place with an added side-counter region)"

    def _models(self):
        return side_models(self.env, len(self.objects))


def main(out: Path):
    pa.with_goal = with_goal_side
    b = SceneBinding.load("prpl_kitchen_p4")
    b.robot["sources"], b.robot["destinations"] = ["COUNTER_LEFT"], ["COUNTER_RIGHT", "SIDE_COUNTER"]
    rows = []
    for seed in (100, 101, 102):
        for src_slot in ("prep",):
            t0 = time.time()
            w = SideWorld(b, ["spice", "bowl"], seed)
            w.setup({"spice": ("COUNTER_LEFT", src_slot), "bowl": ("COUNTER_LEFT", "park")})
            w.set_resident_zone("AWAY")
            try:
                rep = w.robot_move("spice", "SIDE_COUNTER", 0.0)
            except Exception as e:  # noqa: BLE001
                rep = {"completion": f"exception {type(e).__name__}: {e}"[:200]}
            rows.append({"seed": seed, "source": src_slot, **{k: rep.get(k) for k in (
                "completion", "placed", "final_placement", "full_move_strict", "grasped_sequence", "max_nontarget_disp_mm",
                "reverted_steps", "hand_empty", "plan_length", "planning_time_s", "exception")},
                "wall_s": round(time.time() - t0, 1)})
            print(rows[-1], flush=True)
            w.close()
    pa.with_goal = _ORIG_WITH_GOAL
    (out / "side_counter_audit.json").write_text(json.dumps({"doc": __doc__, "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    main(a.out)
