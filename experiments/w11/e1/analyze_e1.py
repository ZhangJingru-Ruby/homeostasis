"""E1 analysis, predeclared in sessions/2026-12-02_spec_e1-information-ablation.md (Analysis 1-6). No scalar, no weights.
  python experiments/w11/e1/analyze_e1.py --runs <E1>/runs_heldout --out <E1>/results_heldout [--pairs]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
sys.path.insert(0, str(HERE))
import e0core  # noqa: E402,F401
from analyze import hist_of, load_runs  # noqa: E402
from e0core.evaluator import pareto_vector  # noqa: E402
from e1_policies import GRID  # noqa: E402

COMP = ("access_failures", "mess_ticks", "search_inspections", "transports", "task_trips", "resumption_delay",
        "self_cleanup_actions", "robot_moves")
PAIRS_PA_AR = ((1, 2, 2), (1, 4, 4), (3, 2, 4), (3, 4, 6))
BOOT, RNG = 10_000, 0


def vec(s: dict) -> dict:
    v = dict(pareto_vector(s["e0"]))
    m = s["e0"]["a4"]["4"]["metrics"]
    v["robot_moves"] = m["robot_moves"]
    v["hits"], v["misses"] = m["hits"], m["misses"]
    return v


def family(s: dict) -> str:
    return s["family"]


def base_case(s: dict) -> str:
    return s["case_id"]


def totals(rs: list[dict]) -> dict:
    vs = [vec(s) for s in rs]
    t = {k: int(sum(v[k] for v in vs)) for k in COMP}
    h, m = sum(v["hits"] for v in vs), sum(v["misses"] for v in vs)
    t["SR_G4"] = round(h / (h + m), 4) if h + m else None
    t["hits"], t["misses"], t["n_cases"] = h, m, len(vs)
    return t


def boot_ci(d: np.ndarray, rng) -> list[float]:
    if len(d) == 0:
        return [None, None]
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    means = d[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def contrast(by_pol: dict, pa: str, pb: str, rng, fam: str | None = None) -> dict:
    """Paired per-case difference pa - pb on identical intentions (same case id)."""
    a = {base_case(s): s for s in by_pol.get(pa, []) if fam is None or family(s) == fam}
    b = {base_case(s): s for s in by_pol.get(pb, []) if fam is None or family(s) == fam}
    common = sorted(set(a) & set(b))
    out = {"n": len(common)}
    for k in COMP:
        d = np.array([vec(a[c])[k] - vec(b[c])[k] for c in common], dtype=float)
        out[k] = {"mean": round(float(d.mean()), 3) if len(d) else None, "ci95": boot_ci(d, rng),
                  "lower": int((d < 0).sum()), "higher": int((d > 0).sum()), "equal": int((d == 0).sum())}
    return out


def fronts(tot: dict) -> dict:
    pts = defaultdict(list)
    for pol, t in tot.items():
        if pol.startswith("E1-"):
            pts[pol[3]].append({"policy": pol, "AF": t["access_failures"], "Mess": t["mess_ticks"],
                                "search": t["search_inspections"], "moves": t["robot_moves"]})
    never = tot.get("Never")
    maxb = max([p["AF"] for ps in pts.values() for p in ps] + [0])
    curves = {}
    for c, ps in pts.items():
        cand = ps + ([{"policy": "Never", "AF": never["access_failures"], "Mess": never["mess_ticks"]}] if never else [])
        curves[c] = []
        for b in range(0, maxb + 1):
            ok = [p for p in cand if p["AF"] <= b]
            best = min(ok, key=lambda p: (p["Mess"], p["AF"])) if ok else None
            curves[c].append({"AF_budget": b, "min_Mess": best["Mess"] if best else None,
                              "policy": best["policy"] if best else None})
    return {"points": dict(pts), "M_X_of_b": curves,
            "note": "Never (AF 0, max Mess) is included in every condition's candidate set (WAIT is always available)"}


def leakage_pairs(runs: dict, pols: list[str]) -> list[dict]:
    out = []
    for s_, c, p in PAIRS_PA_AR:
        ca, cb = f"H0:S-Pause-away:p{p}:c{c}", f"H0:S-Away-Release:s{s_}:c{c}"
        for pol in pols:
            ra, rb = runs.get(f"{ca}|{pol}|unaware"), runs.get(f"{cb}|{pol}|unaware")
            if not (ra and rb):
                continue
            ha, hb = hist_of(ra), hist_of(rb)
            d = next((t for t in range(min(len(ha), len(hb))) if json.dumps({k: ha[t][k] for k in ("human", "objects")},
                     sort_keys=True) != json.dumps({k: hb[t][k] for k in ("human", "objects")}, sort_keys=True)),
                     min(len(ha), len(hb)))
            same = [e["robot"]["action"] for e in ha[:d]] == [e["robot"]["action"] for e in hb[:d]]
            out.append({"pair": f"PA p{p} c{c} ~ AR s{s_} c{c}", "policy": pol, "obs_divergence_tick": d,
                        "predicted": 5 + p, "actions_identical_before": same})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", action="store_true", help="dev only: Pause-away ~ Away-Release leakage control")
    a = ap.parse_args()
    runs = load_runs(a.runs)
    rng = np.random.default_rng(RNG)
    by_pol = defaultdict(list)
    for s in runs.values():
        by_pol[s["policy"]].append(s)
    tot = {p: totals(rs) for p, rs in sorted(by_pol.items())}
    fams = sorted({family(s) for s in runs.values()})
    tot_fam = {f: {p: totals([s for s in rs if family(s) == f]) for p, rs in sorted(by_pol.items())} for f in fams}
    con = {}
    for k in GRID["C"]:
        con[f"D{k}-C{k}"] = contrast(by_pol, f"E1-D{k}", f"E1-C{k}", rng)
    for k in GRID["A"]:
        con[f"B{k}-A{k}"] = contrast(by_pol, f"E1-B{k}", f"E1-A{k}", rng)
    con_fam = {f: {f"D{k}-C{k}": contrast(by_pol, f"E1-D{k}", f"E1-C{k}", rng, f) for k in GRID["C"]} for f in fams}
    mv = [m for s in runs.values() for m in s["moves"]]
    res = {"n_runs": len(runs), "n_cases": len({base_case(s) for s in runs.values()}),
           "intention_sha_per_case_unique": all(len({s["intention_sha"] for s in runs.values() if base_case(s) == c}) == 1
                                                for c in {base_case(s) for s in runs.values()}),
           "history_problems": sum(bool(s["history_problems"]) for s in runs.values()),
           "robot_side_writes": sum(s["state_writes"]["robot_side_writes"] for s in runs.values()),
           "move_execution": {"n": len(mv), "plan_completed": sum(m["completion"] == "plan_completed" for m in mv),
                              "placement": sum(bool(m["placement_success"]) for m in mv),
                              "full_move": sum(bool(m["full_move_strict"]) for m in mv)},
           "totals": tot, "totals_by_family": tot_fam, "fronts": fronts(tot),
           "fronts_by_family": {f: fronts(tot_fam[f]) for f in fams},
           "contrasts": con, "contrasts_by_family": con_fam}
    if a.pairs:
        res["leakage_pairs"] = leakage_pairs(runs, [p for p in by_pol if p != "E1-E1"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "e1_results.json").write_text(json.dumps(res, indent=1, default=str))
    print("runs", res["n_runs"], "cases", res["n_cases"], "sha-unique", res["intention_sha_per_case_unique"],
          "hist-problems", res["history_problems"], "writes", res["robot_side_writes"], "moves", res["move_execution"])
    for p, t in tot.items():
        print(f"{p:8s} AF {t['access_failures']:3d} Mess {t['mess_ticks']:4d} search {t['search_inspections']:3d} "
              f"transp {t['transports']:3d} self-cl {t['self_cleanup_actions']:3d} moves {t['robot_moves']:3d} SR4 {t['SR_G4']}")
    for c, cur in res["fronts"]["M_X_of_b"].items():
        print("front", c, [(x["AF_budget"], x["min_Mess"]) for x in cur])
    for k, v in con.items():
        print(k, {c: (v[c]["mean"], v[c]["ci95"]) for c in ("access_failures", "mess_ticks", "search_inspections")})
    if a.pairs:
        bad = [r for r in res["leakage_pairs"] if not r["actions_identical_before"]]
        print("leakage pairs", len(res["leakage_pairs"]), "violations", len(bad))


if __name__ == "__main__":
    main()
