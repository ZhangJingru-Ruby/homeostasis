"""W11 P2 reaction-variant sensitivity, decomposition (Ruby go 2026-12-03). Symbolic tier T1, calibrated coverage
(binding default), dev seeds. For each resident cleanup reaction (search | trust) and policy: per-object seconds an
object is released and off-theta (the burden integrand), and robot placements by object x acceptability under the
household's default-context theta. Explains WHERE the eq.-1 / burden difference between the reactions comes from.
  python experiments/w11/p2/analyze_reaction.py --out <dir> --seeds 100 119
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.binding import SceneBinding  # noqa: E402
from hh2.episode import run_episode  # noqa: E402
from hh2.policy import POLICIES  # noqa: E402
from hh2.profile import HouseholdProfile, draw_intentions, load_households, rng_streams  # noqa: E402
from hh2.world import SymbolicWorld  # noqa: E402

HH = ("H_AA", "H_AB", "H_BA", "H_BB")
POLS = ("Never", "Immediate", "WaitK", "OracleRelease")
ALL_POLS = POLS + ("OracleRelease-capable",)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=[100, 119])
    ap.add_argument("--policies", nargs="+", default=list(POLS), choices=list(ALL_POLS))
    a = ap.parse_args()
    pols = tuple(a.policies)
    b, cfg = SceneBinding.load(), load_households()
    seeds = list(range(a.seeds[0], a.seeds[1] + 1))
    off, placed = defaultdict(list), Counter()
    for h in HH:
        p = HouseholdProfile.from_config(cfg, h)
        for s in seeds:
            it = draw_intentions(p, rng_streams(h, s)["intentions"])
            for rx in ("search", "trust"):
                for pn in pols:
                    pol = POLICIES[pn](b.robot["destinations"], b.robot["default_where"], k=5)
                    r = run_episode(p, b, SymbolicWorld(b, p.objects), pol, HouseholdBelief(h), seed=s, intentions=it,
                                    cleanup_reaction=rx)
                    for o, v in r["burden"]["off_theta_released_s"].items():
                        off[(rx, pn, o)].append(v)
                    for m in r["moves"]:
                        if m["placed"]:
                            ok = "acceptable" if p.acceptable(m["target"], m["dest"], "default") else "unacceptable"
                            placed[(rx, pn, m["target"], ok)] += 1
    objs = sorted({k[2] for k in off})
    res = {"tier": "T1-symbolic", "coverage": "calibrated (binding default)", "seeds": seeds, "households": HH,
           "robot_destinations": b.robot["destinations"],
           "mean_off_theta_released_s": {rx: {pn: {o: round(st.mean(off[(rx, pn, o)]), 1) for o in objs} for pn in pols}
                                         for rx in ("search", "trust")},
           "robot_placements": {rx: {pn: {f"{o}:{ok}": n for (r_, p_, o, ok), n in sorted(placed.items())
                                          if r_ == rx and p_ == pn} for pn in pols} for rx in ("search", "trust")}}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "decomposition.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
