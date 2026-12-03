"""W11 Phase II G4: bounded matched Effort / Burden comparison (symbolic tier T1) + TimeModel sensitivity.
Engineering validation of the meter, NOT a policy-superiority experiment (D10). Dev seeds only (100-199).
Paired: every policy run reuses the Never run's intentions (same sha, same T); Delta E_H = C_H(Never) - C_H(pi).
  python experiments/w11/p2/run_meter.py --out <dir> --seeds 100 119 [--coverage calibrated|declared] [--reaction search|trust]
Coverage default = the binding's calibrated slot coverage (Ruby §6b, 2026-12-03); "declared" reproduces v1 (G4).
--reaction: the resident's declared reaction when self-cleanup finds the object missing (sensitivity, default search).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.meter import paired  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.resident import EFFORT_CATS, TimeModel  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402
from hh2.history import SymbolicObserver  # noqa: E402

HH = ("H_AA", "H_AB", "H_BA", "H_BB")
POLS = ("Never", "Immediate", "WaitK", "OracleRelease")                      # default set (G4, G4_v2)
ALL_POLS = POLS + ("OracleRelease-capable",)                                 # --policies may add the capable oracle
TM_VARIANTS = {"base": {}, "v_walk=0.7": {"v_walk_mps": 0.7}, "v_walk=1.4": {"v_walk_mps": 1.4},
               "t_inspect=2": {"t_inspect_s": 2.0}, "t_inspect=8": {"t_inspect_s": 8.0},
               "handling=5": {"t_take_s": 5.0, "t_put_s": 5.0}}


def sign(x, eps=1e-9):
    return "+" if x > eps else "-" if x < -eps else "0"


def run_block(b, cfg, seeds, tm_over=None, pols=POLS, cov=None, reaction="search"):
    rows = []
    for h in HH:
        p = HouseholdProfile.from_config(cfg, h)
        tm = TimeModel.from_dict({**p.time_model, **(tm_over or {})})
        for s in seeds:
            it = draw_intentions(p, rng_streams(h, s)["intentions"])
            res = {}
            for pn in pols:
                pol = POLICIES[pn](b.robot["destinations"], b.robot["default_where"], k=5)
                r = run_episode(p, b, SymbolicWorld(b, p.objects), pol, HouseholdBelief(h), seed=s, intentions=it, tm=tm,
                                observer=SymbolicObserver(b, cov), cleanup_reaction=reaction)
                r.pop("_objects")
                res[pn] = r
            for pn in pols:
                r = res[pn]
                pr = paired(res["Never"], r)
                st_ = list(r["completion"].values())[0]["status"]
                rows.append({"household": h, "seed": s, "policy": pn, "program": it["activities"][0]["program"],
                             "variant": it["activities"][0]["params"]["variant"], "intentions_sha": it["sha"],
                             "C_H_s": r["effort"]["C_H_s"], "by_cat": r["effort"]["by_category_s"],
                             "tidy_s": r["effort"]["tidy_s_not_in_eq1"], "M_h": r["burden"]["M_h"],
                             "dE_H_s": pr["dE_H_s"], "dM_h": pr["dM_h"], "completion": st_,
                             "completion_never": list(res["Never"]["completion"].values())[0]["status"],
                             "moves_placed": r["a4_analogue"]["moves_placed"], "mess_s": r["a4_analogue"]["mess_s"],
                             "search_inspections": r["a4_analogue"]["search_inspections"],
                             "overlap_s": r["effort"]["overlap_s"], "leak": len(r["history_problems"])})
    return rows


def summarize(rows):
    out = {}
    for pn in ALL_POLS:
        R = [r for r in rows if r["policy"] == pn]
        if not R:
            continue
        cats = {c: round(st.mean(r["by_cat"].get(c, 0.0) for r in R), 2) for c in EFFORT_CATS}
        signs = {}
        for r in R:
            k = f"dE{sign(r['dE_H_s'])}/dM{sign(r['dM_h'])}"
            signs[k] = signs.get(k, 0) + 1
        out[pn] = {"n": len(R), "mean_C_H_s": round(st.mean(r["C_H_s"] for r in R), 2), "mean_by_cat_s": cats,
                   "mean_tidy_s": round(st.mean(r["tidy_s"] for r in R), 2),
                   "mean_dE_H_s": round(st.mean(r["dE_H_s"] for r in R), 2),
                   "mean_M_h": round(st.mean(r["M_h"] for r in R), 4), "mean_dM_h": round(st.mean(r["dM_h"] for r in R), 4),
                   "sign_pattern_dE_dM": dict(sorted(signs.items())),
                   "completed": sum(r["completion"] == "completed" for r in R),
                   "abandoned": sum(r["completion"] == "abandoned" for r in R),
                   "incomplete": sum(r["completion"].startswith("incomplete") for r in R),
                   "completion_worse_than_never": sum(r["completion"] != r["completion_never"] for r in R),
                   "mean_moves_placed": round(st.mean(r["moves_placed"] for r in R), 2),
                   "mean_mess_s": round(st.mean(r["mess_s"] for r in R), 1),
                   "max_overlap_s": max(r["overlap_s"] for r in R), "leak": sum(r["leak"] for r in R)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=[100, 119])
    ap.add_argument("--coverage", default="calibrated", choices=["declared", "calibrated"])
    ap.add_argument("--reaction", default="search", choices=["search", "trust"])
    ap.add_argument("--policies", nargs="+", default=list(POLS), choices=list(ALL_POLS))
    a = ap.parse_args()
    assert a.policies[0] == "Never", "Never first (pairing reference)"
    b, cfg = SceneBinding.load(), load_households()
    COV = None if a.coverage == "calibrated" else "declared"          # None -> binding default (calibrated)
    assert ("calibrated" in SymbolicObserver(b, COV).tier) == (a.coverage == "calibrated")
    seeds = list(range(a.seeds[0], a.seeds[1] + 1))
    rows = run_block(b, cfg, seeds, cov=COV, reaction=a.reaction, pols=tuple(a.policies))
    res = {"tier": "T1-symbolic", "coverage": a.coverage, "seeds": seeds, "households": HH, "summary": summarize(rows),
           "by_household": {h: summarize([r for r in rows if r["household"] == h]) for h in HH},
           "by_program_variant": {}}
    for pv in sorted({(r["program"], r["variant"]) for r in rows}):
        res["by_program_variant"]["/".join(pv)] = summarize([r for r in rows if (r["program"], r["variant"]) == pv])
    sens = {}
    for name, over in TM_VARIANTS.items():
        rr = run_block(b, cfg, seeds, over, pols=("Never", "WaitK"), cov=COV, reaction=a.reaction)
        sm = summarize(rr)
        sens[name] = {"Never_mean_C_H_s": sm["Never"]["mean_C_H_s"], "WaitK_mean_C_H_s": sm["WaitK"]["mean_C_H_s"],
                      "WaitK_mean_dE_H_s": sm["WaitK"]["mean_dE_H_s"], "WaitK_mean_dM_h": sm["WaitK"]["mean_dM_h"],
                      "WaitK_sign_pattern": sm["WaitK"]["sign_pattern_dE_dM"]}
    res["timemodel_sensitivity"] = sens
    if a.reaction != "search":                                        # v1/v2 outputs carry no key (= search)
        res["cleanup_reaction"] = a.reaction
    if tuple(a.policies) != POLS:
        res["policies"] = a.policies
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "meter_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (a.out / "meter_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"summary": res["summary"], "sensitivity": sens}, indent=1)[:7000])


if __name__ == "__main__":
    main()
