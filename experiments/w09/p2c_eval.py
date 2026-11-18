"""W09 P2c evaluator (venv): scene.json vs evaluator/gt.json; targets from the spec (PROPOSED, Q5 ok).

Usage: .venv/bin/python experiments/w09/p2c_eval.py --root <P2c>
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from homeostasis.perception.scene import head_noun  # noqa: E402

TARGETS = {"cube_found_N": 3, "cube_found_S_min": 7, "cube_center_median_mm": 20, "cube_center_max_mm": 40,
           "cube_yaw_deg": 10, "cube_extent_mm": 10, "shelf_pos_mm": 20, "shelf_yaw_deg": 3, "layer1_top_mm": 10,
           "phantoms": 0}


def yaw_of(rot) -> float:
    r = np.asarray(rot)
    return math.atan2(r[1, 0], r[0, 0])


def ang_mod(a: float, period: float) -> float:
    d = abs(a) % period
    return min(d, period - d)


def eval_unit(udir: Path, scene_name: str) -> dict:
    sc = json.loads((udir / scene_name).read_text())
    gt = json.loads((udir / "evaluator" / "gt.json").read_text())
    cube = gt["cube0"][0]
    gc, gyaw, gh = np.array(cube["center"]), yaw_of(cube["rot"]), np.array(cube["half"])
    sb = np.array(gt["shelf_base_pose"]["position"])
    q = gt["shelf_base_pose"]["quat_xyzw"]
    syaw = 2 * math.atan2(q[2], q[3])
    l1 = next(b for b in gt["shelf_links"] if b["link"] == 1)
    l1_top = l1["center"][2] + l1["half"][2]
    shelf_lo = np.min([np.array(b["center"]) - np.abs(np.array(b["rot"])) @ np.array(b["half"]) for b in gt["shelf_links"]], 0)
    shelf_hi = np.max([np.array(b["center"]) + np.abs(np.array(b["rot"])) @ np.array(b["half"]) for b in gt["shelf_links"]], 0)
    r = {"unit": udir.name, "goal": sc["goal"] and sc["goal"]["args"]}
    c = sc.get("cube")
    if c:
        e = np.array(c["pose"]["position"]) - gc
        long_gt = int(np.argmax(gh[:2]))
        r |= {"cube_found": bool(np.linalg.norm(e) < 0.10), "cube_center_mm": float(np.linalg.norm(e) * 1e3),
              "cube_err_xyz_mm": (e * 1e3).round(1).tolist(),
              "cube_yaw_deg": math.degrees(ang_mod(c["yaw"] - (gyaw + (math.pi / 2 if long_gt == 1 else 0)), math.pi)),
              "cube_extent_err_mm": (np.abs(np.array(c["half_extents"]) -
                                            np.array([gh[:2].max(), gh[:2].min(), gh[2]])) * 1e3).round(1).tolist()}
    else:
        r["cube_found"] = False
    s = sc.get("shelf")
    if s:
        r |= {"shelf_pos_mm": float(np.linalg.norm(np.array(s["pose"]["position"]) - sb) * 1e3),
              "shelf_err_xyz_mm": ((np.array(s["pose"]["position"]) - sb) * 1e3).round(1).tolist(),
              "shelf_yaw_deg": math.degrees(ang_mod(s["yaw"] - syaw, math.pi)),
              "shelf_yaw_mod2pi_deg": math.degrees(ang_mod(s["yaw"] - syaw, 2 * math.pi)),
              "layer1_top_mm": abs(s["layers"][1]["top_z"] - l1_top) * 1e3,
              "icp_residual_mm": s["icp_mean_residual_m"] * 1e3, "icp_inlier": s["icp_inlier_frac_1cm"]}
    # phantoms: surviving hypotheses matching neither GT object
    ph = []
    for h in sc["hypotheses"]:
        if h["rejected"]:
            continue
        cen = np.array(h["centroid"])
        on_cube = np.linalg.norm(cen - gc) < 0.15
        on_shelf = bool(np.all(cen > shelf_lo - 0.2) and np.all(cen < shelf_hi + 0.2))
        if not (on_cube or on_shelf):
            ph.append({"noun": h["noun"], "role": h["role"], "centroid": [round(x, 2) for x in h["centroid"]],
                       "n_views": h["n_views"], "extent_m": round(h["extent_m"], 2)})
    r["phantoms"] = ph
    r["n_hyp"], r["n_alive"] = len(sc["hypotheses"]), sum(not h["rejected"] for h in sc["hypotheses"])
    # grounding: goal on(movable, fixture) bound to the true cube and true shelf
    bound_ok = False
    if sc["goal"] and c and s:
        bound_ok = r["cube_found"] and r["shelf_pos_mm"] < 200
    r["grounding_ok"] = bool(sc["goal"] and sc["goal"]["args"] == ["book", "shelf"] and bound_ok)
    return r


def per_view_atom_accuracy(udir: Path) -> dict:
    d = json.loads((udir / "detections.json").read_text())
    with_atoms = [v for v in d.values() if v.get("atoms")]
    ok = sum(any(a["predicate"] == "on" and [head_noun(x) for x in a["args"]] == ["book", "shelf"] for a in v["atoms"])
             and all(a["predicate"] == "on" for a in v["atoms"]) for v in with_atoms)
    return {"views_with_atoms": len(with_atoms), "views_all_atoms_correct": ok}


def summarize(rows: list[dict]) -> dict:
    N = [r for r in rows if r["unit"].startswith("N_")]
    S = [r for r in rows if r["unit"].startswith("S_")]
    found = [r for r in rows if r.get("cube_found")]
    cen = [r["cube_center_mm"] for r in found]
    s = {"cube_found_N": sum(r["cube_found"] for r in N), "cube_found_S": sum(r["cube_found"] for r in S),
         "n_N": len(N), "n_S": len(S),
         "cube_center_median_mm": float(np.median(cen)) if cen else None, "cube_center_max_mm": max(cen) if cen else None,
         "cube_yaw_max_deg": max(r["cube_yaw_deg"] for r in found) if found else None,
         "cube_extent_max_mm": max(max(r["cube_extent_err_mm"]) for r in found) if found else None,
         "shelf_pos_max_mm": max(r.get("shelf_pos_mm", 1e9) for r in rows),
         "shelf_yaw_max_deg": max(r.get("shelf_yaw_deg", 1e9) for r in rows),
         "layer1_top_max_mm": max(r.get("layer1_top_mm", 1e9) for r in rows),
         "phantoms_total": sum(len(r["phantoms"]) for r in rows),
         "grounding_ok": sum(r["grounding_ok"] for r in rows)}
    t = TARGETS
    s["pass"] = {"cube_found": s["cube_found_N"] >= t["cube_found_N"] and s["cube_found_S"] >= t["cube_found_S_min"],
                 "cube_center": bool(cen) and s["cube_center_median_mm"] <= t["cube_center_median_mm"] and s["cube_center_max_mm"] <= t["cube_center_max_mm"],
                 "cube_yaw": s["cube_yaw_max_deg"] is not None and s["cube_yaw_max_deg"] <= t["cube_yaw_deg"],
                 "cube_extent": s["cube_extent_max_mm"] is not None and s["cube_extent_max_mm"] <= t["cube_extent_mm"],
                 "shelf_pos": s["shelf_pos_max_mm"] <= t["shelf_pos_mm"], "shelf_yaw": s["shelf_yaw_max_deg"] <= t["shelf_yaw_deg"],
                 "layer1": s["layer1_top_max_mm"] <= t["layer1_top_mm"], "phantoms": s["phantoms_total"] <= t["phantoms"],
                 "grounding": s["grounding_ok"] == len(rows)}
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    data = args.root / "data"
    units = sorted(d.name for d in data.iterdir() if d.is_dir())
    out = {"targets": TARGETS}
    for name in ("scene.json", "scene_nofilter.json", "scene_noclean.json", "scene_noclean_nofilter.json"):
        rows = [eval_unit(data / u, name) for u in units]
        out[name] = {"per_unit": rows, "summary": summarize(rows)}
    out["per_view_atoms"] = {u: per_view_atom_accuracy(data / u) for u in units}
    (args.root / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    for r in out["scene.json"]["per_unit"]:
        print(f"{r['unit']:12} cube {r.get('cube_center_mm', float('nan')):6.1f} mm yaw {r.get('cube_yaw_deg', float('nan')):5.1f}° "
              f"ext {r.get('cube_extent_err_mm')} | shelf {r.get('shelf_pos_mm', float('nan')):6.1f} mm "
              f"yaw {r.get('shelf_yaw_deg', float('nan')):4.1f}° L1 {r.get('layer1_top_mm', float('nan')):5.1f} mm "
              f"| alive {r['n_alive']}/{r['n_hyp']} phantoms {len(r['phantoms'])} ground {r['grounding_ok']}")
    for name in ("scene.json", "scene_nofilter.json", "scene_noclean.json", "scene_noclean_nofilter.json"):
        print(name, json.dumps(out[name]["summary"]))
    print("per-view atoms:", {u: f"{v['views_all_atoms_correct']}/{v['views_with_atoms']}" for u, v in out["per_view_atoms"].items()})


if __name__ == "__main__":
    main()
