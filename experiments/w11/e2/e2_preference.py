"""E2 preference-estimator comparison (spec weeks/W11_*/sessions/2026-12-02_spec_e2-preference-evidence.md).
Three evidence levels, never mixed:
  (a) OFFLINE REPLAY on embodied E0 public histories (Never, Unaware; H0/H2/H3/H4)
  (b) ABSTRACT T1 generator sweep over evidence regimes (no simulator; declared generative model below)
  (c) EMBODIED consequence of a wrong WHERE: E0 H2 (theta = L3, MOVE -> L4) vs H4 (theta = L4) contender runs
Estimators (public information only; theta used only for scoring): convention (WHERE = L4), remember-initial
(declared x0, or the first observed shelf placement), frequency (most observed placement incl. DESK_FLOOR),
return-event (destination of the last observed resident put-back onto a shelf layer; fallback = convention).
  python experiments/w11/e2/e2_preference.py --e0 <E0> --out <E2>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
LAYERS = ("L2", "L3", "L4")
CONV = "L4"


# ----------------------------------------------------------------------------------------------- estimators
def est_frequency(seq: list) -> str:
    c = Counter(p for p in seq if p in LAYERS + ("DESK_FLOOR",))
    return c.most_common(1)[0][0] if c else CONV


def est_return_event(seq: list) -> str:
    """Last observed transition (non-layer or unseen) -> layer, i.e. something put the object onto a shelf layer."""
    last, prev = None, None
    for p in seq:
        if p in LAYERS and prev is not None and prev not in LAYERS:
            last = p
        if p is not None:
            prev = p
    return last or CONV


def est_initial(x0_obs: str | None) -> str:
    return x0_obs if x0_obs in LAYERS else CONV


# ----------------------------------------------------------------------------------------------- (b) generator
def generate(rng, theta: str, init: str, n_act: int, dwell: int, r_return: float, o_obs: float) -> dict:
    """Ticks: [init at shelf] then per activity: fetch (held 2 ticks) -> DESK_FLOOR for `dwell` ticks -> with prob
    r_return the resident puts it back to theta, else it stays at DESK_FLOOR until the next fetch. Observation per tick
    with prob o_obs (the robot sees the object's placement, 'held' shown as None-placement 'HELD')."""
    truth = [init]
    cur = init
    for _ in range(n_act):
        truth += ["HELD", "HELD"] + ["DESK_FLOOR"] * dwell
        cur = theta if rng.random() < r_return else "DESK_FLOOR"
        if cur == theta:
            truth += [theta, theta]
        else:
            truth += ["DESK_FLOOR"]
    seen = [p if rng.random() < o_obs else None for p in truth]
    seq = [None if p == "HELD" else p for p in seen]
    return {"truth": truth, "seq": seq, "x0_obs": seen[0]}


def sweep(seed: int = 0, n_hh: int = 300) -> dict:
    rng = np.random.default_rng(seed)
    grid = {"o_obs": (1.0, 0.5, 0.2), "r_return": (0.0, 0.5, 1.0), "dwell": (1, 4, 8), "n_act": (1, 3)}
    rows = []
    for o in grid["o_obs"]:
        for r in grid["r_return"]:
            for d in grid["dwell"]:
                for n in grid["n_act"]:
                    acc = Counter()
                    for _ in range(n_hh):
                        theta = LAYERS[rng.integers(3)]
                        init = theta if rng.random() < 0.5 else LAYERS[rng.integers(3)]
                        g = generate(rng, theta, init, n, d, r, o)
                        e = {"convention": CONV, "remember_initial": est_initial(g["x0_obs"]),
                             "frequency": est_frequency(g["seq"]), "return_event": est_return_event(g["seq"])}
                        for k, v in e.items():
                            acc[k] += v == theta
                    rows.append({"o_obs": o, "r_return": r, "dwell": d, "n_act": n, "n": n_hh,
                                 **{k: round(acc[k] / n_hh, 3) for k in ("convention", "remember_initial", "frequency",
                                                                         "return_event")}})
    return {"grid": grid, "n_households_per_cell": n_hh, "seed": seed, "theta_prior": "uniform over L2/L3/L4",
            "init_prior": "init = theta w.p. 0.5, else uniform over layers (may equal theta)", "rows": rows}


# ----------------------------------------------------------------------------------------------- (a) replay
def replay(e0: Path) -> dict:
    import e0core  # noqa: F401
    from analyze import hist_of, load_runs
    from e0core.config import load_e0
    cfg = load_e0("e0_dev_v2")
    out = defaultdict(lambda: Counter())
    rows = []
    for d in ("runs", "runs_v2"):
        for s in load_runs(e0 / d).values():
            if s["policy"] != "Never" or s["awareness"] != "unaware" or s["case_kind"] != "grid":
                continue
            hh = s["household"]
            th = cfg["households"][hh]["theta"]["cube1"]
            h = hist_of(s)
            t0 = s["intervention_start"] or len(h)          # H0: no observation phase -> use the whole Never history
            seq = [e["objects"]["cube1"]["detected"] for e in h[:t0]]
            seq = [p if p in LAYERS + ("DESK_FLOOR",) else None for p in seq]
            e = {"convention": CONV, "remember_initial": cfg["households"][hh]["initial"]["cube1"],
                 "frequency": est_frequency(seq), "return_event": est_return_event(seq)}
            for k, v in e.items():
                out[hh][k] += v == th
            out[hh]["n"] += 1
            rows.append({"run": s["run_id"], "household": hh, "theta": th, **e,
                         "window": "observation phase (ticks < 8)" if s["intervention_start"] else "full Never history"})
    return {"by_household": {h: {k: (round(c[k] / c["n"], 3) if k != "n" else c[k]) for k in
                                 ("n", "convention", "remember_initial", "frequency", "return_event")} for h, c in sorted(out.items())},
            "rows": rows}


# ----------------------------------------------------------------------------------------------- (c) embodied
def embodied(e0: Path) -> dict:
    from analyze import load_runs
    from e0core.evaluator import pareto_vector
    allr = load_runs(e0 / "runs") | load_runs(e0 / "runs_v2")
    out = {}
    for hh in ("H2", "H4"):
        for aw in ("unaware", "witnessed", "informed"):
            for pol in ("Immediate", "History-v0"):
                rs = [s for s in allr.values() if s["household"] == hh and s["awareness"] == aw and s["policy"] == pol]
                if not rs:
                    continue
                v = Counter()
                for s in rs:
                    for k, x in pareto_vector(s["e0"]).items():
                        v[k] += x
                    v["corrective_relocations"] += s["e0"]["effort"]["episode"]["corrective_relocations"]
                    v["robot_moves"] += len(s["moves"])
                    v["full_move_ok"] += sum(bool(m["full_move_strict"]) for m in s["moves"])
                    v["hits"] += s["e0"]["a4"]["4"]["metrics"]["hits"]
                    v["misses"] += s["e0"]["a4"]["4"]["metrics"]["misses"]
                out[f"{hh}|{pol}|{aw}"] = {"n_cases": len(rs), **dict(v)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {"a_offline_replay_embodied_histories": replay(a.e0), "b_abstract_sweep": sweep(),
           "c_embodied_wrong_where": embodied(a.e0)}
    (a.out / "e2_results.json").write_text(json.dumps(res, indent=1, default=str))
    print("(a)", json.dumps(res["a_offline_replay_embodied_histories"]["by_household"]))
    for r in res["b_abstract_sweep"]["rows"]:
        print("(b)", {k: r[k] for k in ("o_obs", "r_return", "dwell", "n_act")},
              {k: r[k] for k in ("convention", "remember_initial", "frequency", "return_event")})
    for k, v in res["c_embodied_wrong_where"].items():
        print("(c)", k, v)


if __name__ == "__main__":
    main()
