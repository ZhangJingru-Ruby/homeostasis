"""E0 Phase 3 analyses (DESIGN §10) from saved runs -> <E0>/tests/T-*.json. Definitions fixed in DESIGN.md before runs.
  python experiments/w11/e0/analyze.py --e0dir <E0> --g1 <G1>/rollouts/index_matrix.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0core  # noqa: E402,F401
from e0core.config import load_e0  # noqa: E402
from e0core.evaluator import PARETO_KEYS, pareto_class, pareto_vector  # noqa: E402

PAIRS_PA_AR = ((1, 2, 2), (1, 4, 4), (3, 2, 4), (3, 4, 6))   # (s, c, p) with p = s + c - 1  (DESIGN §2)


def load_runs(runs: Path) -> dict:
    out = {}
    for d in runs.iterdir():
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            s["_dir"] = str(d)
            out[s["run_id"]] = s
    return out


def rows_of(s: dict) -> list[dict]:
    return [json.loads(x) for x in Path(s["_dir"], "trace.jsonl").read_text().splitlines()]


def hist_of(s: dict) -> list[dict]:
    return [json.loads(x) for x in Path(s["_dir"], "history.jsonl").read_text().splitlines()]


def sig(e: dict) -> str:
    return json.dumps({"human": e["human"], "objects": e["objects"], "robot": e["robot"]}, sort_keys=True)


def commitment(r: dict, obj: str = "cube1") -> str:
    return "HELD" if r["holding"] == obj else "PARKED" if r["committed"] else "RELEASED"


# ------------------------------------------------------------------ T-compat
def t_compat(runs: dict, g1_index: Path) -> dict:
    g1 = {r["name"]: r for r in json.loads(g1_index.read_text())["runs"]}
    res = []
    for s in runs.values():
        if s["case_kind"] != "compat":
            continue
        _, _, sc, sd = s["case_id"].split(":")
        name = f"{sc}_{s['policy']}_{sd}" + ("" if s["observer_mode"] == "visibility_filtered" else "_privileged")
        g = g1[name]
        lite = dict(s["metrics_lite"])
        lite["censored"] = lite.pop("script_unfinished")
        mv = lambda ms: [(m["tick"], m["completion"], m["placement_success"], m["full_move_strict"],  # noqa: E731
                          m["household_consequence"]) for m in ms]
        same = {"metrics": lite == g["metrics"], "intention_sha": s["intention_sha"] == g["intention_sha"],
                "moves": mv(s["moves"]) == mv(g["moves"])}
        diff = {k: (lite.get(k), g["metrics"].get(k)) for k in set(lite) | set(g["metrics"]) if lite.get(k) != g["metrics"].get(k)}
        res.append({"run_id": s["run_id"], "g1": name, **same, "identical": all(same.values()), "diff": diff})
    return {"n": len(res), "identical": sum(r["identical"] for r in res), "runs": sorted(res, key=lambda r: r["g1"])}


# ------------------------------------------------------------------ T-causal / T-opportunity
def t_causal(runs: dict, awareness: str = "unaware") -> dict:
    never = {s["case_id"]: s for s in runs.values() if s["policy"] == "Never" and s["awareness"] == "unaware"
             and s["case_kind"] == "grid"}
    cells = defaultdict(list)
    for s in runs.values():
        if s["policy"] == "MoveAt" and s["awareness"] == awareness:
            n = never[s["case_id"]]
            pv, nv = pareto_vector(s["e0"]), pareto_vector(n["e0"])
            ledger = [o["outcome"] for o in s["e0"]["a4"]["4"]["opportunities"] if o["scored"]]
            commit = commitment(rows_of(n)[s["probe_k"]])
            cells[s["case_id"]].append({"k": s["probe_k"], "class": pareto_class(pv, nv), "commitment_at_k": commit,
                                        "delta": {k: pv[k] - nv[k] for k in PARETO_KEYS},
                                        "scored_outcomes_G4": ledger, "moved": bool(s["moves"]),
                                        "move_ok": [m["full_move_strict"] for m in s["moves"]]})
    out = {}
    for cid, ks in sorted(cells.items()):
        ks.sort(key=lambda x: x["k"])
        cnt = Counter(x["class"] for x in ks)
        out[cid] = {"n_k": len(ks), "classes": dict(cnt), "probes": ks,
                    "helpful_window": cnt["helpful"], "harmful_window": cnt["harmful"],
                    "has_helpful_and_harmful": cnt["helpful"] > 0 and cnt["harmful"] > 0}
    return out


def t_opportunity(runs: dict, causal: dict) -> dict:
    by = defaultdict(dict)
    for s in runs.values():
        if s["case_kind"] == "grid" and s["policy"] in ("Never", "Immediate", "History-v0") and s["awareness"] == "unaware":
            by[s["case_id"]][s["policy"]] = s
    out = {}
    for cid, ps in sorted(by.items()):
        if len(ps) < 3:
            continue
        acts = {p: [(m["tick"], m["target"]) for m in s["moves"]] for p, s in ps.items()}
        vecs = {p: pareto_vector(s["e0"]) for p, s in ps.items()}
        a4m = {p: s["e0"]["a4"]["4"]["metrics"] for p, s in ps.items()}
        c = causal.get(cid, {})
        out[cid] = {"move_ticks": acts, "pareto_vectors": vecs, "a4_G4": a4m,
                    "imm_vs_hist_identical_actions": acts["Immediate"] == acts["History-v0"],
                    "contenders_identical_outcome": vecs["Immediate"] == vecs["History-v0"] == vecs["Never"],
                    "imm_hist_identical_outcome": vecs["Immediate"] == vecs["History-v0"],
                    "class_Immediate_vs_Never": pareto_class(vecs["Immediate"], vecs["Never"]),
                    "class_HistoryV0_vs_Never": pareto_class(vecs["History-v0"], vecs["Never"]),
                    "helpful_window": c.get("helpful_window"), "harmful_window": c.get("harmful_window"),
                    "tradeoff_window": (c.get("classes") or {}).get("trade-off"),
                    "g1_cell": cid.endswith(":p4:c2")}
    return out


# ------------------------------------------------------------------ T-distinguish
def t_distinguish(runs: dict) -> dict:
    nev = {s["case_id"]: s for s in runs.values() if s["policy"] == "Never" and s["awareness"] == "unaware"
           and s["case_kind"] == "grid" and s["household"] == "H0"}
    data = {cid: (hist_of(s), rows_of(s)) for cid, s in nev.items()}
    T = max(len(h) for h, _ in data.values())
    per_tick = []
    for t in range(T):
        groups, classes = defaultdict(Counter), Counter()
        for cid, (h, r) in data.items():
            if t < len(h):
                key = "\n".join(sig(e) for e in h[: t + 1])
                c = commitment(r[t])
                groups[key][c] += 1
                classes[c] += 1
        n = sum(classes.values())
        if not n:
            continue
        per_tick.append({"tick": t, "n_cases": n, "n_groups": len(groups),
                         "bayes_acc": round(sum(max(g.values()) for g in groups.values()) / n, 4),
                         "base_rate": round(max(classes.values()) / n, 4), "classes": dict(classes),
                         "ambiguous_groups": [dict(g) for g in groups.values() if len(g) > 1]})
    pairs = []

    def first_div(a, b):
        for t in range(min(len(a), len(b))):
            if sig(a[t]) != sig(b[t]):
                return t
        return min(len(a), len(b))

    def pair(name, ca, cb, predicted_div):
        ha, hb = data[ca][0], data[cb][0]
        d = first_div(ha, hb)
        acts = {}
        for pol in ("Immediate", "History-v0"):
            ra = runs.get(f"{ca}|{pol}|unaware")
            rb = runs.get(f"{cb}|{pol}|unaware")
            if ra and rb:
                xa, xb = hist_of(ra), hist_of(rb)
                dp = first_div(xa, xb)
                acts[pol] = {"history_divergence_tick": dp,
                             "actions_identical_before_divergence": [e["robot"]["action"] for e in xa[:dp]] ==
                             [e["robot"]["action"] for e in xb[:dp]]}
        hid = [commitment(data[ca][1][t]) != commitment(data[cb][1][t]) for t in range(d)]
        pairs.append({"pair": name, "a": ca, "b": cb, "never_history_divergence_tick": d,
                      "predicted_divergence_tick": predicted_div, "as_predicted": d == predicted_div,
                      "ticks_with_identical_history_but_different_commitment": sum(hid), "contenders": acts})

    for s, c, p in PAIRS_PA_AR:
        pair(f"Pause-away p{p} c{c} ~ Away-Release s{s} c{c}", f"H0:S-Pause-away:p{p}:c{c}",
             f"H0:S-Away-Release:s{s}:c{c}", 5 + p)
    for c in (2, 4):
        for l in (1, 3):
            for p in (1, 2, 4, 6):
                ca, cb = f"H0:S-Finish-linger:c{c}:l{l}", f"H0:S-Pause-visible:p{p}:c{c}"
                if ca in data and cb in data:
                    # DESIGN §2: identical for ticks 0..3+min(l, p) -> predicted divergence 4 + min(l, p)
                    pair(f"linger c{c} l{l} ~ Pause-visible p{p} c{c}", ca, cb, 4 + min(l, p))
    return {"definition": "Never, H0, Unaware; group cases by serialized public-history prefix (human, objects, robot) "
                          "through tick t; Bayes accuracy of the hidden commitment of cube1 (HELD/PARKED/RELEASED) = "
                          "sum_groups max-class count / N_t, equal case weights. Dev-grid quantity, not a population "
                          "estimate.", "per_tick": per_tick, "pairs": pairs}


# ------------------------------------------------------------------ T-matched / T-info / T-awareness
def t_matched(runs: dict) -> dict:
    by = defaultdict(set)
    for s in runs.values():
        by[s["case_id"]].add(s["intention_sha"])
    bad = {k: sorted(v) for k, v in by.items() if len(v) != 1}
    return {"n_cases": len(by), "n_runs": len(runs), "mismatched_cases": bad}


def t_info(runs: dict) -> dict:
    prob = []
    for s in runs.values():
        srcs = {m["source"] for m in s["memory_changes"]}
        p = []
        if s["history_problems"]:
            p.append(("history", s["history_problems"]))
        if s["state_writes"]["violations"] or s["state_writes"]["robot_side_writes"]:
            p.append(("state_writes", s["state_writes"]))
        if not srcs <= {"own_action", "own_inspection", "witnessed", "informed"}:
            p.append(("memory_source", sorted(srcs)))
        if s["awareness"] == "unaware" and srcs & {"witnessed", "informed"}:
            p.append(("unaware_received_robot_info", sorted(srcs)))
        tr = s["e0"]["translation"]
        if tr["x_mismatches"] or (s["awareness"] == "unaware" and tr["eps_mismatches"]):
            p.append(("translation", {k: tr[k] for k in ("x_mismatches", "eps_mismatches")}))
        if p:
            prob.append({"run_id": s["run_id"], "problems": p})
    e0 = load_e0()
    hh = e0["households"]
    est = {h: v["initial"]["cube1"] == v["theta"]["cube1"] for h, v in hh.items()}
    src = Counter(m["source"] for s in runs.values() for m in s["memory_changes"])
    return {"n_runs": len(runs), "runs_with_problems": prob, "leakage_problems": sum(1 for r in prob
                                                                                    if r["problems"][0][0] == "history"),
            "robot_side_writes": sum(s["state_writes"]["robot_side_writes"] for s in runs.values()),
            "memory_update_sources": dict(src),
            "remember_initial_estimator": {"correct_by_household": est, "accuracy": sum(est.values()) / len(est)},
            "theta_neq_where_H2": hh["H2"]["theta"]["cube1"] != e0["robot"]["where"],
            "static_tests": "tests/test_e0_info.py (import graph, evaluator tokens, report keys, relabelling)"}


def t_awareness(runs: dict) -> dict:
    by = defaultdict(dict)
    for s in runs.values():
        if s["case_kind"] == "grid" and (s["policy"] in ("Immediate", "History-v0") or s["policy"] == "MoveAt"):
            key = (s["case_id"], s["policy"], s["probe_k"])
            by[key][s["awareness"]] = s
    comp = Counter()
    n_cmp = Counter()
    examples = defaultdict(list)
    for (cid, pol, k), aw in by.items():
        if "unaware" not in aw:
            continue
        base = pareto_vector(aw["unaware"]["e0"])
        be = aw["unaware"]["e0"]["effort"]["episode"]
        for cond in ("witnessed", "informed"):
            if cond not in aw:
                continue
            v = pareto_vector(aw[cond]["e0"])
            e = aw[cond]["e0"]["effort"]["episode"]
            n_cmp[cond] += 1
            for kk in PARETO_KEYS:
                if v[kk] != base[kk]:
                    comp[(cond, kk)] += 1
            for kk in ("corrective_relocations", "cleanup_skipped_believed_tidy", "zone_transitions"):
                if e[kk] != be[kk]:
                    comp[(cond, kk)] += 1
            if v != base and len(examples[cond]) < 12:
                examples[cond].append({"case": cid, "policy": pol, "k": k, "unaware": base, cond: v})
    return {"n_comparisons": dict(n_cmp), "changed_component_counts": {f"{c}:{k}": n for (c, k), n in sorted(comp.items())},
            "examples": dict(examples)}


def t1_where(runs: dict) -> dict:
    """Offline/abstract WHERE table (never an executed MOVE): theta(cube1) estimators from PUBLIC histories (Never, Unaware)
    at intervention_start. remember-initial = placement detected at tick 0 observation before any resident action is
    impossible (fetch precedes the first observation), so it uses the declared initial state as the A4 x0 analogue."""
    e0 = load_e0()
    rows = []
    for s in runs.values():
        if s["policy"] != "Never" or s["awareness"] != "unaware" or s["case_kind"] != "grid":
            continue
        hh = e0["households"][s["household"]]
        h = hist_of(s)
        t0 = s["intervention_start"]
        seen = [e["objects"]["cube1"]["detected"] for e in h[:t0]]
        last_layer = next((p for p in reversed(seen) if p in ("L2", "L3", "L4")), None)
        rows.append({"run_id": s["run_id"], "household": s["household"], "theta": hh["theta"]["cube1"],
                     "remember_initial": hh["initial"]["cube1"], "last_observed_layer_before_start": last_layer,
                     "where_convention": e0["robot"]["where"]})
    def acc(key):   # None = estimator undefined (H0 has no observation phase before intervention_start = 0)
        out = {}
        for h in ("H0", "H2", "H3"):
            rs = [r for r in rows if r["household"] == h and r[key] is not None]
            out[h] = round(sum(r[key] == r["theta"] for r in rs) / len(rs), 3) if rs else None
        return out
    return {"tier": "T1 offline (abstract WHERE; never executed)", "accuracy": {
        "remember_initial": acc("remember_initial"), "last_observed_layer_before_start": acc("last_observed_layer_before_start"),
        "fixed_where_L4": acc("where_convention")}, "rows": sorted(rows, key=lambda r: r["run_id"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0dir", type=Path, required=True)
    ap.add_argument("--g1", type=Path, required=True)
    a = ap.parse_args()
    runs = load_runs(a.e0dir / "runs")
    out = a.e0dir / "tests"
    out.mkdir(exist_ok=True)
    causal = t_causal(runs)
    res = {"T-compat": t_compat(runs, a.g1), "T-causal": causal, "T-causal-witnessed": t_causal(runs, "witnessed"),
           "T-opportunity": t_opportunity(runs, causal), "T-distinguish": t_distinguish(runs),
           "T-matched": t_matched(runs), "T-info": t_info(runs), "T-awareness": t_awareness(runs),
           "T1-where": t1_where(runs)}
    for k, v in res.items():
        (out / f"{k}.json").write_text(json.dumps(v, indent=1, default=str))
    c = res["T-compat"]
    print("T-compat", c["identical"], "/", c["n"])
    print("T-matched mismatched cases", len(res["T-matched"]["mismatched_cases"]), "runs", res["T-matched"]["n_runs"])
    ti = res["T-info"]
    print("T-info problems", len(ti["runs_with_problems"]), "robot-side writes", ti["robot_side_writes"],
          "sources", ti["memory_update_sources"], "init-est", ti["remember_initial_estimator"]["accuracy"])
    for cid, v in causal.items():
        print("T-causal", cid, v["classes"])
    for p in res["T-distinguish"]["pairs"][:4]:
        print("T-distinguish", p["pair"], "div", p["never_history_divergence_tick"], "pred", p["predicted_divergence_tick"],
              "hidden-diff ticks", p["ticks_with_identical_history_but_different_commitment"], p["contenders"])
    print("T-awareness", res["T-awareness"]["n_comparisons"], res["T-awareness"]["changed_component_counts"])
    print("T1-where", res["T1-where"]["accuracy"])


if __name__ == "__main__":
    main()
