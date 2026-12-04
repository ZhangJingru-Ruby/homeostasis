"""W11 Phase IV WP6 target: matched EMBODIED WHERE probes on the actual PrplLab3D countertop with TWO verified robot
destinations (COUNTER_RIGHT and the second countertop SIDE_COUNTER, side_counter_audit.py: 3/3 strict). Privileged
observation/planning tier (labelled), CounterPick + upstream Place, kitchen binding prpl_kitchen_p4 (2 cube proxies:
spice, bowl), households_kitchen_p4 v1.1, cooking. Arms = evaluator-specified probes (probes.py) identical to the
symbolic WP6 matrix; the symbolic T1 counterpart is run on the same intentions for a tier-consistency check.
Render traces are saved for the HD pipeline. Dev seeds 141 (future A for K_AA/K_AB) and 141/146 (future B for K_BA/K_BB).
  python experiments/w11/p4/wp6_embodied.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[0] / "p3" / "hdvideo"), str(HERE.parents[0] / "p2"), str(HERE.parents[0] / "p3"), str(HERE)]
import prpl_audit as pa  # noqa: E402
import side_counter_audit as sca  # noqa: E402
from probes import Probe  # noqa: E402
from run_trace import run  # noqa: E402
from wp3_examples import first_seed  # noqa: E402

CASES = [("K_AA", "future_A"), ("K_AA", "future_B"), ("K_AB", "future_A"), ("K_AB", "future_B")]
ARMS = [None, ("timely", "habitual"), ("timely", "non_acceptable"), ("timely", "acceptable_nonhabitual")]


def main(out: Path):
    pa.with_goal = sca.with_goal_side
    from hh2.binding import SceneBinding
    from hh2.episode import run_episode
    from hh2.policy import POLICIES
    from hh2.prpl_env import PrplPrivilegedObserver
    from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams
    from hh2.world import SymbolicWorld
    rows = []
    for hid, fut in CASES:
        seed = first_seed(hid, fut, 140, 180)
        b = SceneBinding.load("prpl_kitchen_p4")
        p = HouseholdProfile.from_config(load_households("households_kitchen_p4"), hid)
        it = draw_intentions(p, rng_streams(hid, seed)["intentions"], program="cooking")
        for arm in ARMS:
            name = "Never" if arm is None else f"{arm[0]}|{arm[1]}"
            mk = (lambda: POLICIES["Never"](b.robot["destinations"], b.robot["default_where"])) if arm is None else \
                (lambda arm=arm: Probe(*arm, "spice", b.robot["destinations"], b.roles["workspace"], b.roles["workspace_zone"]))
            pol = mk()
            if arm is not None:
                from probes import where_classes
                if arm[1] not in where_classes(p, "spice", b.robot["destinations"]):
                    rows.append({"household": hid, "future": fut, "seed": seed, "arm": name, "status": "not applicable"})
                    continue
            # symbolic counterpart (same intentions)
            ws = SymbolicWorld(b, ["spice", "bowl"])
            rs = run_episode(p, b, ws, mk(), None, seed=seed, intentions=it)      # memory_first = run_trace default
            try:
                _, row = run(hid, "cooking", fut, name.replace("|", "-"), seed, out, env="prpl_counter",
                             binding="prpl_kitchen_p4", households="households_kitchen_p4", intentions=it, policy_obj=pol,
                             world_factory=lambda b_, p_, s_: sca.SideWorld(b_, ["spice", "bowl"], s_),
                             observer_factory=lambda w_, b_: PrplPrivilegedObserver(b_),
                             footer=f"P4 WP6 embodied WHERE probe · {hid} {fut} s{seed} · {name} · PRIVILEGED tier")
                summ = json.loads((out / row["tag"] / "summary_trace.json").read_text())
                row.update(household=hid, future=fut, seed=seed, arm=name, by_cat=summ["effort"]["by_category_s"],
                           move_eval=summ.get("move_eval"), symbolic_C_H=rs["effort"]["C_H_s"], symbolic_M_h=rs["burden"]["M_h"],
                           moves=[(m.get("dest"), m.get("placed")) for m in summ.get("moves", [])])
            except Exception as e:  # noqa: BLE001
                row = {"household": hid, "future": fut, "seed": seed, "arm": name, "error": f"{type(e).__name__}: {e}"[:300]}
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("household", "future", "seed", "arm", "C_H_s", "M_h", "symbolic_C_H",
                                                      "symbolic_M_h", "moves", "error", "status")}, default=str), flush=True)
            (out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    main(a.out)
