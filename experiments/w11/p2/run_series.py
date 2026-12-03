"""W11 Phase II G3: repeated household experiences (EpisodeSeries) for the 4 households (timing x placement), symbolic
tier (T1), persistent per-household memory (BeliefStore), reference accumulator, provenance trace evidence -> belief
-> later decision. Baseline series (Never / WaitK) use the same seeds (matched exogenous scenarios per episode).
  python experiments/w11/p2/run_series.py --out <dir> --episodes 6 --seed0 100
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
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402
from hh2.series import run_series  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

HH = ("H_AA", "H_AB", "H_BA", "H_BB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--coverage", default="calibrated", choices=["declared", "calibrated"])   # Ruby §6b 2026-12-03
    a = ap.parse_args()
    from hh2.history import SymbolicObserver
    b = SceneBinding.load()
    COV = None if a.coverage == "calibrated" else "declared"          # None -> binding default (calibrated)
    assert ("calibrated" in SymbolicObserver(b, COV).tier) == (a.coverage == "calibrated")
    cfg = load_households()
    seeds = list(range(a.seed0, a.seed0 + a.episodes))
    out = {"seeds": seeds, "tier": "T1-symbolic", "coverage": a.coverage, "households": {}}
    for pol in ("BeliefRef-observe2", "BeliefRef", "WaitK", "Never"):
        store = BeliefStore()                      # one store per policy family; households isolated inside it
        for h in HH:
            p = HouseholdProfile.from_config(cfg, h)
            rows = run_series(p, b, lambda: SymbolicWorld(b, p.objects),
                              lambda: POLICIES[pol](b.robot["destinations"], b.robot["default_where"], k=5), store,
                              seeds, out=(a.out / "episodes" / pol) if pol.startswith("BeliefRef") else None,
                              observer=SymbolicObserver(b, COV))
            hh = out["households"].setdefault(h, {"timing": p.timing_id, "placement": p.placement_id})
            hh[pol] = [{"episode": r["episode_id"], "seed": r["seed"], "program": r["intentions"]["activities"][0]["program"],
                        "variant": r["intentions"]["activities"][0]["params"]["variant"],
                        "intentions_sha": r["intentions_sha"], "C_H_s": r["effort"]["C_H_s"],
                        "tidy_s": r["effort"]["tidy_s_not_in_eq1"], "M_h": r["burden"]["M_h"],
                        "completion": list(r["completion"].values())[0]["status"],
                        "moves": [(m["target"], m["dest"], m["completion"], m.get("policy_why")) for m in r["moves"]],
                        "first_obs": r["_objects"]["history"].entries[0]["obs"]["objects"],
                        "belief_after": r["belief_after"], "history_problems": r["history_problems"]} for r in rows]
            if pol.startswith("BeliefRef"):
                hh[f"belief_updates_{pol}"] = store.get(h).updates
    # derived checks
    chk = {}
    for h in HH:
        br = out["households"][h]["BeliefRef-observe2"]
        for k in ("WaitK", "Never"):
            assert [e["intentions_sha"] for e in br] == [e["intentions_sha"] for e in out["households"][h][k]], "unmatched"
        chk[h] = {"censored_by_robot": len(br[-1]["belief_after"]["censored"]), "where_final": br[-1]["belief_after"]["where"], "when_final": {o: {"returns": len(v["returns"]),
                  "put_back": v["put_back"], "no_return_by_end": v["no_return_by_end"]}
                  for o, v in br[-1]["belief_after"]["when"].items()},
                  "moves_using_where_evidence": [(e["episode"], m) for e in br for m in e["moves"]
                                                 if m[3] and "WHERE" in m[3] and "from" in m[3]],
                  "moves_using_when_evidence": [(e["episode"], m) for e in br for m in e["moves"]
                                                if m[3] and "P(return" in m[3]],
                  "leak_problems": sum(len(e["history_problems"]) for e in br)}
    first = [out["households"][h]["BeliefRef-observe2"][0]["first_obs"] for h in HH]
    chk["identical_first_observation_across_households"] = all(f == first[0] for f in first)
    out["checks"] = chk
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "series.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(chk, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
