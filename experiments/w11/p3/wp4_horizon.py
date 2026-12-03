"""W11 Phase III WP4: horizon-accounting audit on the G4_v2 scenario set (4 households x seeds 100-119, the SAME dev seeds
and matched intentions as G4/G4_v2; reused, not fresh) for Never / Immediate / WaitK / OracleRelease(-capable).
Reports, per policy, how many episodes end with an action in progress at T and the uncharged elapsed effort.
Also checks that the default p2-v1 outputs are unchanged by the audit flag (C_H, M_h identical).
  python experiments/w11/p3/wp4_horizon.py --out <json>
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "p2"))
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.history import SymbolicObserver  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
b, cfg = SceneBinding.load(), load_households()
out = {"seeds": [100, 119], "households": ["H_AA", "H_AB", "H_BA", "H_BB"], "policies": {}}
for pn in ("Never", "Immediate", "WaitK", "OracleRelease", "OracleRelease-capable"):
    n, inprog, cats, unch, same = 0, 0, Counter(), 0.0, True
    for h in out["households"]:
        p = HouseholdProfile.from_config(cfg, h)
        for s in range(100, 120):
            it = draw_intentions(p, rng_streams(h, s)["intentions"])
            mk = lambda: POLICIES[pn](b.robot["destinations"], b.robot["default_where"], k=5)  # noqa: E731
            r = run_episode(p, b, SymbolicWorld(b, p.objects), mk(), HouseholdBelief(h), seed=s, intentions=it,
                            observer=SymbolicObserver(b), horizon_audit=True)
            r0 = run_episode(p, b, SymbolicWorld(b, p.objects), mk(), HouseholdBelief(h), seed=s, intentions=it,
                             observer=SymbolicObserver(b))
            same &= (r["effort"] == r0["effort"] and r["burden"] == r0["burden"])
            n += 1
            hz = r["horizon"]
            if hz["in_progress"]:
                inprog += 1
                cats[hz["in_progress"]["category"]] += 1
                unch += hz["elapsed_effort_uncharged_s"]
    out["policies"][pn] = {"episodes": n, "action_in_progress_at_T": inprog, "categories": dict(cats),
                           "uncharged_effort_s_total": round(unch, 3), "p2v1_outputs_unchanged": same}
    print(pn, out["policies"][pn], flush=True)
a.out.write_text(json.dumps(out, indent=1))
