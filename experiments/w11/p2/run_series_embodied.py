"""W11 Phase II G5.1/G3: embodied EpisodeSeries on Shelf3D+ (one household, persistent memory across real episodes) +
cross-tier check against the symbolic G3 series (same household, seeds, policies).
  python experiments/w11/p2/run_series_embodied.py --household H_BB --seeds 100 105 --out <dir> [--symbolic <series.json>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hh2.belief import BeliefStore  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402
from hh2.shelf_env import EmbodiedObserver, ShelfWorld  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--household", default="H_BB")
    ap.add_argument("--seeds", type=int, nargs=2, default=[100, 105])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--symbolic", type=Path)
    a = ap.parse_args()
    b, p = SceneBinding.load(), HouseholdProfile.from_config(load_households(), a.household)
    seeds = list(range(a.seeds[0], a.seeds[1] + 1))
    res = {"household": a.household, "seeds": seeds, "tier": "T2-embodied Shelf3D+ (vf decision, privileged planning)"}
    for pol in ("BeliefRef-observe2", "Never"):
        store, rows = BeliefStore(), []
        for k, s in enumerate(seeds):
            w = ShelfWorld(b, p.objects, s)
            r = run_episode(p, b, w, POLICIES[pol](b.robot["destinations"], b.robot["default_where"], k=5),
                            store.get(a.household), seed=s, episode_id=k, observer=EmbodiedObserver(w),
                            out=a.out / pol / f"e{k}_s{s}")
            r.pop("_objects")
            rows.append({"episode": k, "seed": s, "intentions_sha": r["intentions_sha"],
                         "program": r["intentions"]["activities"][0]["program"],
                         "variant": r["intentions"]["activities"][0]["params"]["variant"],
                         "C_H_s": r["effort"]["C_H_s"], "M_h": r["burden"]["M_h"],
                         "completion": list(r["completion"].values())[0]["status"],
                         "moves": [{k2: m.get(k2) for k2 in ("t", "target", "dest", "completion", "placed",
                                                             "full_move_strict", "policy_why")} for m in r["moves"]],
                         "belief_where": {o: dict(c) for o, c in store.get(a.household).where.items()},
                         "guard_violations": w.guard.summary()["violations"], "history_problems": r["history_problems"]})
            w.close()
            print(json.dumps(rows[-1], default=str)[:500], flush=True)
        res[pol] = rows
    if a.symbolic:
        sym = json.loads(a.symbolic.read_text())["households"][a.household]
        res["cross_tier"] = {pol: [{"seed": e["seed"], "sha_equal": e["intentions_sha"] == s2["intentions_sha"],
                                    "C_H": (e["C_H_s"], s2["C_H_s"]), "M_h": (round(e["M_h"], 6), round(s2["M_h"], 6)),
                                    "moves": ([(m["target"], m["dest"]) for m in e["moves"]],
                                              [(m[0], m[1]) for m in s2["moves"]])}
                                   for e, s2 in zip(res[pol], sym[pol])] for pol in ("BeliefRef-observe2", "Never")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "series_embodied.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
