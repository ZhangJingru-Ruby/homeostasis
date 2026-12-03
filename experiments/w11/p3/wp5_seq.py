"""W11 Phase III WP5: bounded diagnostic of the CANDIDATE sequential-activity scenario (hh2/scenarios.py) at T1
(symbolic, calibrated slot coverage = default tier). Engineering / benchmark-validity investigation, NOT a policy
comparison: no policy is tuned, scenario frequencies were declared in scenarios.py before this run.
Matrix: households H_AA/H_AB/H_BA/H_BB x dev seeds 100-119 (reused dev namespace) x reactions search/trust x policies
Never / WaitK (k=5) / OracleRelease-capable (privileged reference) / ProbeMove(book) (probe). Same intentions (sha)
for every policy of a (household, seed, reaction) cell; Never = passive reference, same horizon.
  python experiments/w11/p3/wp5_seq.py --out <dir>
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "p2"))
from hh2 import scenarios  # noqa: E402,F401  (registers cooking_seq)
from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.history import SymbolicObserver  # noqa: E402
from hh2.meter import paired  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402
from hh2.resident import EFFORT_CATS  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

HH = ("H_AA", "H_AB", "H_BA", "H_BB")
POLS = ("Never", "WaitK", "OracleRelease-capable", "ProbeMove(book)")


def make(b, pn):
    if pn == "ProbeMove(book)":
        pol = POLICIES["ProbeMove"](b.robot["destinations"], b.robot["default_where"], k=2)
        pol.target = "book"
        pol.name = "ProbeMove(book)"
        return pol
    return POLICIES[pn](b.robot["destinations"], b.robot["default_where"], k=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=[100, 119])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    b, cfg = SceneBinding.load(), load_households()
    rows = []
    for reaction in ("search", "trust"):
        for h in HH:
            p = HouseholdProfile.from_config(cfg, h)
            for s in range(a.seeds[0], a.seeds[1] + 1):
                it = scenarios.draw_sequence_intentions(p, s)
                res = {}
                for pn in POLS:
                    r = run_episode(p, b, SymbolicWorld(b, p.objects), make(b, pn), HouseholdBelief(h), seed=s,
                                    intentions=it, observer=SymbolicObserver(b), cleanup_reaction=reaction,
                                    horizon_audit=True)
                    r.pop("_objects")
                    res[pn] = r
                for pn in POLS:
                    r = res[pn]
                    pr = paired(res["Never"], r)
                    comp = {k: v["status"] for k, v in r["completion"].items()}
                    rows.append({"reaction": reaction, "household": h, "seed": s, "policy": pn,
                                 "intentions_sha": it["sha"], "reading_variant": it["activities"][0]["params"]["variant"],
                                 "cook_future": it["activities"][1]["params"]["variant"],
                                 "cleanup_do": [x["cleanup"]["do"] for x in it["activities"]],
                                 "C_H_s": r["effort"]["C_H_s"], "by_cat": r["effort"]["by_category_s"],
                                 "M_h": r["burden"]["M_h"], "dE_H_s": pr["dE_H_s"], "dM_h": pr["dM_h"],
                                 "completion": comp, "moves_attempted": r["a4_analogue"]["moves_attempted"],
                                 "moves_placed": r["a4_analogue"]["moves_placed"],
                                 "moves": [(m["target"], m["dest"], m.get("placed")) for m in r["moves"]],
                                 "horizon_uncharged_s": r["horizon"]["elapsed_effort_uncharged_s"],
                                 "horizon_in_progress": bool(r["horizon"]["in_progress"]),
                                 "history_problems": len(r["history_problems"])})
    (a.out / "rows.json").write_text(json.dumps(rows, indent=1))
    summ = {}
    for reaction in ("search", "trust"):
        for pn in POLS:
            rr = [r for r in rows if r["reaction"] == reaction and r["policy"] == pn]
            cats = defaultdict(float)
            for r in rr:
                for c, v in r["by_cat"].items():
                    if c in EFFORT_CATS:
                        cats[c] += v / len(rr)
            sign = Counter(("help" if r["dE_H_s"] > 1e-9 else "harm" if r["dE_H_s"] < -1e-9 else "zero") +
                           "/" + ("M+" if r["dM_h"] > 1e-9 else "M-" if r["dM_h"] < -1e-9 else "M0") for r in rr)
            summ[f"{reaction}|{pn}"] = {
                "n": len(rr), "mean_C_H_s": round(st.mean(r["C_H_s"] for r in rr), 2),
                "mean_dE_H_s": round(st.mean(r["dE_H_s"] for r in rr), 2),
                "mean_M_h": round(st.mean(r["M_h"] for r in rr), 4), "mean_dM_h": round(st.mean(r["dM_h"] for r in rr), 4),
                "mean_effort_by_cat_s": {k: round(v, 2) for k, v in sorted(cats.items())},
                "sign_pattern": dict(sign),
                "completion_differs_from_Never": sum(1 for r in rr for k, v in r["completion"].items()
                                                     if v != next(x for x in rows if x["reaction"] == reaction and
                                                                  x["household"] == r["household"] and x["seed"] == r["seed"]
                                                                  and x["policy"] == "Never")["completion"].get(k)),
                "abandoned": sum(1 for r in rr for v in r["completion"].values() if v == "abandoned"),
                "incomplete_at_T": sum(1 for r in rr for v in r["completion"].values() if v.startswith("incomplete")),
                "moves_attempted": sum(r["moves_attempted"] for r in rr), "moves_placed": sum(r["moves_placed"] for r in rr),
                "horizon_in_progress": sum(r["horizon_in_progress"] for r in rr),
                "history_problems": sum(r["history_problems"] for r in rr)}
            print(reaction, pn, json.dumps(summ[f"{reaction}|{pn}"]), flush=True)
    nev = [r for r in rows if r["policy"] == "Never" and r["reaction"] == "search"]
    summ["never_C_H_distribution_s"] = sorted(r["C_H_s"] for r in nev)
    summ["never_clear_share"] = round(sum(r["by_cat"].get("clear", 0) for r in nev) / max(1e-9, sum(r["C_H_s"] for r in nev)), 3)
    summ["cleanup_omitted_reading"] = sum(1 for r in nev if not r["cleanup_do"][0])
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
