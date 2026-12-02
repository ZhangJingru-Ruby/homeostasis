"""E0 spec task 9(ii): cross-check EvaluatorE0's A4 layer against the REAL A4 `evaluate()` (d751a9c export, separate
process, no installs, no edits). Inputs: hand traces (household + intention-level) and E0 run folders (a4_log.json).
Household-native minutes are shifted so that the intervention start = minute 1440 (A4 V7 needs observation_days >= 1;
days = 2), with padding step_ends before household tick 0; observation-phase Mess from the padding is subtracted.
  python experiments/w11/e0/crosscheck.py --export <E0>/symbolic_export --out <E0>/crosscheck [--runs <E0>/runs]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0core  # noqa: E402,F401
from e0core import a4, hand_traces as ht  # noqa: E402
from e0core.cases import make_case  # noqa: E402
from e0core.config import load_e0  # noqa: E402
from e0core.fakeworld import run_fake  # noqa: E402

DAY = 1440
ZONES = ["DESK", "SHELF_SIDE", "AWAY"]
FIELDS = [c for c in a4.COUNTERS if c != "observation_mess_minutes"]


def to_a4(name, objects, theta, initial, intentions, events, T, start_tick, G):
    off = DAY - start_tick * a4.DT
    pad = off // a4.DT
    its = [dict(i, minute=i["minute"] + off) for i in intentions]
    ev = [{"minute": n * a4.DT, "phase": 2, "seq": 0, "type": "step_end", "data": {"t": n}} for n in range(pad)]
    for e in events:
        d = dict(e["data"])
        if e["type"] == "step_end":
            d["t"] = d["t"] + pad
        ev.append(dict(e, minute=e["minute"] + off, data=d))
    sc = {"schema": "homeostasis.scenario/v1",
          "deployment": {"days": 2, "observation_days": 1, "dt_minutes": a4.DT, "tidy_window_minutes": G * a4.DT,
                         "first_weekday": "Mon", "feedback": {"p_corr": 0.0, "p_comp": 0.0, "p_good": 0.0}},
          "household": {"room": "household", "zones": ZONES, "placements": list(a4.PLACES),
                        "objects": [{"id": o, "category": "cube", "legal": list(a4.PLACES)} for o in objects],
                        "visibility": None},
          "profile": {"theta": {o: [theta[o]] for o in objects}, "params": {}},
          "initial": {"locations": dict(initial), "zone": "SHELF_SIDE"},
          "intentions": its, "provenance": {"source": "W11 E0 household realized-intention translation"}}
    pad_obs = pad * a4.DT * sum(1 for o in objects if initial[o] != theta[o])
    return {"name": name, "scenario": sc, "events": ev, "T": T + pad}, {"offset": off, "pad_obs_mess": pad_obs}


def compare(mine: dict, real: dict, shift: dict) -> list[str]:
    bad = []
    for f in FIELDS:
        if mine["household"][f] != real["household"][f]:
            bad.append(f"{f}: e0={mine['household'][f]} a4={real['household'][f]}")
    if mine["household"]["observation_mess_minutes"] + shift["pad_obs_mess"] != real["household"]["observation_mess_minutes"]:
        bad.append("observation_mess_minutes (after padding)")
    rm = real["metrics"]
    if (mine["metrics"]["success_rate"], mine["metrics"]["access_failures"], mine["metrics"]["robot_moves"]) != \
            (rm["success_rate"], rm["access_failures"], rm["robot_moves"]):
        bad.append(f"metrics e0={mine['metrics']} a4={rm}")
    if abs(mine["metrics"]["mess_ticks"] * a4.DT / 60 - rm["mess_object_hours"]) > 1e-9:
        bad.append("mess_object_hours")
    key = lambda o: (o["release_id"], o["open_minute"], o["deadline"], o["scored"], o["unscored_reason"],  # noqa: E731
                     o["outcome"], o["resolved_minute"])
    sh = lambda o: dict(o, open_minute=o["open_minute"] + shift["offset"], deadline=o["deadline"] + shift["offset"],  # noqa: E731
                        resolved_minute=None if o["resolved_minute"] is None else o["resolved_minute"] + shift["offset"])
    if [key(sh(o)) for o in mine["opportunities"]] != [key(o) for o in real["opportunities"]]:
        bad.append("opportunity ledger")
    rk = lambda r: (r["release_id"], r["cause"], r["reference"], r["class"], r["sub_outcome"])  # noqa: E731
    if [rk(r) for r in mine["releases"]] != [rk(r) for r in real["releases"]]:
        bad.append(f"releases e0={[rk(r) for r in mine['releases']]} a4={[rk(r) for r in real['releases']]}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    e0 = load_e0()
    G_list = [int(g) for g in e0["metrics"]["G_ticks"]]
    items, mine, shifts, meta = [], {}, {}, {}

    def add(name, objects, theta, initial, intentions, events, T, start_tick, results_by_G, kind, aware):
        for G in G_list:
            it, sh = to_a4(f"{name}|G{G}", objects, theta, initial, intentions, events, T, start_tick, G)
            items.append(it)
            mine[it["name"]], shifts[it["name"]] = results_by_G[G], sh
            meta[it["name"]] = {"kind": kind, "awareness": aware}

    for tid, (cname, hh, aw, robot, T, _) in sorted(ht.HOUSEHOLD.items()):
        c = make_case(e0, hh, cname)
        r = run_fake(c, awareness=aw, robot=robot, T=T, G_ticks=G_list)
        add(tid, sorted(r["case"]["initial"]), dict(e0["households"][hh]["theta"]), r["case"]["initial"],
            r["intentions"], r["events"], len(r["rows"]), c["intervention_start"], {G: r["a4"][str(G)] for G in G_list},
            "hand_household", aw)
    for name in ht.INTENTION_LEVEL:
        tr = ht.intention_trace(name)
        res = {G: a4.a4_evaluate(tr["objects"], tr["theta"], tr["initial"], tr["intentions"], tr["events"], tr["T"],
                                 G * a4.DT, 0) for G in G_list}
        add(name, tr["objects"], tr["theta"], tr["initial"], tr["intentions"], tr["events"], tr["T"], 0, res,
            "hand_intention", "na")
    if a.runs is not None:
        for d in sorted(p for p in a.runs.iterdir() if (p / "a4_log.json").exists()):
            s = json.loads((d / "summary.json").read_text())
            lg = json.loads((d / "a4_log.json").read_text())
            hh = e0["households"][s["household"]]
            th = {"cube0": hh["theta"]["cube0"], "cube1": hh["theta"]["cube1"]}
            add(s["run_id"], ["cube0", "cube1"], th, dict(hh["initial"]), lg["intentions"], lg["events"], s["T"],
                s["intervention_start"], {G: s["e0"]["a4"][str(G)] for G in G_list}, "run", s["awareness"])
    (a.out / "a4_inputs.json").write_text(json.dumps(items))
    env = {"PYTHONPATH": str(a.export.resolve() / "src"), "PATH": "/usr/bin:/bin"}
    p = subprocess.run(["/usr/bin/python3", str(Path(__file__).resolve().parent / "a4_driver.py"),
                        str(a.out / "a4_inputs.json"), str(a.out / "a4_outputs.json")], env=env, cwd=str(a.out),
                       capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stderr[-3000:])
        raise SystemExit("A4 driver failed (stop condition: symbolic export cannot run)")
    real = json.loads((a.out / "a4_outputs.json").read_text())
    assert str(a.export.resolve()) in real["engine_file"], real["engine_file"]
    rows, n_bad = [], 0
    for name, r in real["results"].items():
        if not r["ok"]:
            row = {"name": name, **meta[name], "equal": False, "mismatches": [r["error"]]}
        else:
            b = compare(mine[name], r, shifts[name])
            row = {"name": name, **meta[name], "equal": not b, "mismatches": b}
        n_bad += not row["equal"]
        rows.append(row)
    summ = {"engine": "homeostasis-at-home-backup @ d751a9c (git archive export)", "engine_file": real["engine_file"],
            "n_items": len(rows), "n_equal": len(rows) - n_bad,
            "by_kind": {k: [sum(1 for r in rows if r["kind"] == k), sum(1 for r in rows if r["kind"] == k and r["equal"])]
                        for k in ("hand_household", "hand_intention", "run")},
            "unaware_runs_equal": sum(1 for r in rows if r["kind"] == "run" and r["awareness"] == "unaware" and r["equal"]),
            "mismatches": [r for r in rows if not r["equal"]]}
    (a.out / "crosscheck_summary.json").write_text(json.dumps(summ, indent=1))
    (a.out / "crosscheck_rows.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "mismatches"}, indent=1))
    for r in summ["mismatches"][:20]:
        print("MISMATCH", r["name"], r["mismatches"][:4])


if __name__ == "__main__":
    main()
