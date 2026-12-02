"""A5 Stage 3 analysis: sg_human vs visibility_filtered on matched cases (same intentions, same env seed).
  python experiments/w11/a5/stage3_analyze.py --e0runs <E0>/runs --sg <A5>/integration/runs --out <A5>/integration
Per sg run: per-tick human agreement with the vf value computed on the SAME world state (`_diag`, eval-only); object
channel identity vs the matched vf run up to the first action divergence; action divergence tick and its cause;
A4 G4 + Pareto effort vector vs the matched vf run and vs Never. Stress runs (visual-only bodies) vs nominal vf.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
import e0core  # noqa: E402,F401
from analyze import hist_of, load_runs  # noqa: E402
from e0core.evaluator import pareto_class, pareto_vector  # noqa: E402


def obs_of(s: dict) -> list[dict]:
    return [json.loads(x) for x in Path(s["_dir"], "observations.jsonl").read_text().splitlines()]


def first_action_div(ha: list, hb: list) -> int | None:
    for t in range(min(len(ha), len(hb))):
        if ha[t]["robot"]["action"] != hb[t]["robot"]["action"]:
            return t
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0runs", type=Path, required=True)
    ap.add_argument("--sg", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    vf, sg = load_runs(a.e0runs), load_runs(a.sg)
    agree, per_zone, rows = Counter(), Counter(), []
    for rid, s in sorted(sg.items()):
        mode = s["observer_mode"]
        base_id = rid.rsplit("|", 1)[0]                       # matched nominal vf run (E0 matrix)
        v = vf.get(base_id)
        never = vf.get(f"{s['case_id']}|Never|unaware")
        ob = obs_of(s)
        dis = []
        if mode.startswith("sg_human"):
            for o in ob:
                vh = o["_diag"]["sg_human"]["vf_human_for_eval_only"]
                for z, val in o["human"].items():
                    ok = val == vh[z]
                    agree[ok] += 1
                    per_zone[(z, vh[z], val)] += 1
                    if not ok:
                        dis.append({"tick": o["tick"], "tag": o["tag"], "zone": z, "vf": vh[z], "sg": val,
                                    "det": o["_diag"]["sg_human"]["detector"].get(z)})
        hs, hv = hist_of(s), (hist_of(v) if v else None)
        div = first_action_div(hs, hv) if hv else None
        upto = div if div is not None else len(hs)
        obj_same = hv is not None and all(hs[t]["objects"] == hv[t]["objects"] for t in range(min(upto, len(hv))))
        hum_same_prefix = hv is not None and all(hs[t]["human"] == hv[t]["human"] for t in range(min(upto, len(hv))))
        pv = pareto_vector(s["e0"])
        row = {"run_id": rid, "mode": mode, "scene_condition": s.get("scene_condition"), "policy": s["policy"],
               "case_id": s["case_id"], "intention_sha_matches_vf": bool(v) and s["intention_sha"] == v["intention_sha"],
               "history_problems": s["history_problems"], "robot_side_writes": s["state_writes"]["robot_side_writes"],
               "n_human_disagreements": len(dis), "disagreements": dis[:12],
               "objects_identical_to_vf_before_action_divergence": obj_same,
               "human_identical_to_vf_before_action_divergence": hum_same_prefix,
               "first_action_divergence_tick": div,
               "moves_sg": [m["tick"] for m in s["moves"]], "moves_vf": [m["tick"] for m in v["moves"]] if v else None,
               "a4_G4": s["e0"]["a4"]["4"]["metrics"], "a4_G4_vf": v["e0"]["a4"]["4"]["metrics"] if v else None,
               "pareto": pv, "pareto_vf": pareto_vector(v["e0"]) if v else None,
               "class_vs_never": pareto_class(pv, pareto_vector(never["e0"])) if never else None,
               "class_vf_vs_never": pareto_class(pareto_vector(v["e0"]), pareto_vector(never["e0"])) if v and never else None}
        rows.append(row)
    nom = [r for r in rows if r["mode"] == "sg_human"]
    summ = {"n_runs": len(rows), "n_sg_nominal": len(nom),
            "human_value_agreement_sg_vs_vf_same_state": {"agree": agree[True], "disagree": agree[False]},
            "confusion_vf_to_sg": {f"{z}:{a}->{b}": n for (z, a, b), n in sorted(per_zone.items()) if a != b},
            "nominal_objects_identical": sum(r["objects_identical_to_vf_before_action_divergence"] for r in nom),
            "nominal_action_sequences_identical": sum(r["first_action_divergence_tick"] is None for r in nom),
            "nominal_outcomes_identical": sum(r["pareto"] == r["pareto_vf"] and r["a4_G4"] == r["a4_G4_vf"] for r in nom),
            "intention_sha_matches": sum(r["intention_sha_matches_vf"] for r in rows),
            "history_problems": sum(bool(r["history_problems"]) for r in rows),
            "robot_side_writes": sum(r["robot_side_writes"] for r in rows),
            "stress": [{k: r[k] for k in ("run_id", "n_human_disagreements", "moves_sg", "moves_vf",
                                          "first_action_divergence_tick", "class_vs_never", "class_vf_vs_never",
                                          "a4_G4", "a4_G4_vf")} for r in rows if "+" in r["mode"]]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "stage3_rows.json").write_text(json.dumps(rows, indent=1, default=str))
    (a.out / "stage3_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: v for k, v in summ.items() if k != "stress"}, indent=1))
    for r in summ["stress"]:
        print(r["run_id"], "dis", r["n_human_disagreements"], "moves sg/vfnom", r["moves_sg"], r["moves_vf"],
              "cls", r["class_vs_never"], "(nominal", r["class_vf_vs_never"], ")")


if __name__ == "__main__":
    main()
