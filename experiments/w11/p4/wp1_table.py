"""W11 P4 WP1: compact per-configuration table from the replay summaries (both appearances) -> JSON + markdown rows.
  python experiments/w11/p4/wp1_table.py --runs experiments/w11/p4/runs --out <json>
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

CONFIGS = ["O0", "O1", "O2", "O3", "O3-5s", "O4"]


def table(runs: Path, ap: str):
    sm = []
    for f in sorted((runs / f"tl_{ap}").glob("timeline_*.json")):
        if f.name == "timeline_summary.json":
            continue
        d = json.loads(f.read_text())
        for c, v in d["summary"]["configs"].items():     # leave-event 'informative' fix applied post hoc (same rule as
            rows = d["runs"][c]["rows"]                   # obs_study.levels after 2026-12-04 23:50 CST)
            for e in v["events"]:
                if e["type"] == "leave" and not e["informative"]:
                    bef = [r for r in rows if r["t"] <= e["t0"]]
                    aft = [r for r in rows if r["t"] >= e["t1"]]
                    if bef and aft and bef[-1]["eval_px"].get("resident", 0) >= 500 and aft[0]["truth"]["zone"] != "COUNTER_FRONT":
                        e["informative"] = True
                        v["events_by_type"]["leave"]["informative"] += 1
        sm.append(d["summary"])
    hh = [s for s in sm if not s["trace"].startswith("micro")]
    micro = next(s for s in sm if s["trace"].startswith("micro"))
    out = {}
    for c in CONFIGS:
        a = defaultdict(float)
        evt = defaultdict(lambda: defaultdict(int))
        for s in hh:
            v = s["configs"][c]
            p = v["person"]
            a["pres"] += p["captures_resident_at_counter"]; a["pgeo"] += p["geometric"]; a["pdet"] += p["detected"]
            a["fp"] += p["false_detected_when_away"]
            for o in v["objects"].values():
                a["rest"] += o["resting_captures"]; a["ocorr"] += o["detected_correct"]; a["owrong"] += o["detected_wrong"]
                a["amb"] += o["ambiguous"]
            for ty, e in v["events_by_type"].items():
                for k in ("n", "geometric", "informative", "recognised", "unsupported"):
                    evt[ty][k] += e[k]
            for k, x in v["cost"].items():
                if isinstance(x, (int, float)):
                    a["cost_" + k] += x / len(hh)
        nonuse = {k: sum(evt[t][k] for t in evt if t != "use") for k in ("n", "geometric", "informative", "recognised")}
        mv = micro["configs"][c]["events_by_type"]
        out[c] = {"person_detected": f"{int(a['pdet'])}/{int(a['pres'])}", "person_visible": f"{int(a['pgeo'])}/{int(a['pres'])}",
                  "person_false_pos": int(a["fp"]), "obj_identified": f"{int(a['ocorr'])}/{int(a['rest'])}",
                  "obj_wrong": int(a["owrong"]), "obj_ambiguous": int(a["amb"]),
                  "events_nonuse": nonuse, "events_by_type": {t: dict(v) for t, v in evt.items()},
                  "micro_use_and_return": {t: dict(e) for t, e in mv.items()},
                  "cost_mean_per_80min": {k[5:]: round(v, 2) for k, v in a.items() if k.startswith("cost_")}}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {apx: table(a.runs, apx) for apx in ("lookalike", "distinct")}
    a.out.write_text(json.dumps(res, indent=1))
    for apx, t in res.items():
        print("==", apx)
        for c, v in t.items():
            e = v["events_nonuse"]
            cm = v["cost_mean_per_80min"]
            print(f"{c:6s} person {v['person_detected']:7s} (vis {v['person_visible']}, fp {v['person_false_pos']}) obj {v['obj_identified']:9s} "
                  f"wrong {v['obj_wrong']} amb {v['obj_ambiguous']:3d} | events n={e['n']} geo {e['geometric']} info {e['informative']} rec {e['recognised']} "
                  f"| base {cm.get('base_m')} m, obs {cm.get('declared_observation_s')} s, near {cm.get('near_resident_any_s')} s, "
                  f"views {cm.get('views')}, extra {cm.get('extra_views_o2')}, proc {cm.get('processing_wall_s')} s "
                  f"| micro take/use/put geo {[v['micro_use_and_return'][t]['geometric'] for t in v['micro_use_and_return']]}")
