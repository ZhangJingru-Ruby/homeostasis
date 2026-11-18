"""W09 S1 acceptance checks + H6 table (reads result files only; no simulation).

Usage: python experiments/w09/s1_check.py --x <W09>/experiments   -> <x>/S1/results.json (+ printed summary)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("R0", "R1", "R2", "R1u", "R2f")
SPLITS = {"dev": ((0, 1, 2), "P3/dev/runs_v2"), "heldout": (tuple(range(10, 20)), "P3/heldout/runs_v3")}
E1_CELLS = ("ctrl", "z+5", "z-3", "s-10", "hx-3", "y-50")


def load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def max_abs_diff(a, b) -> float:
    """Structural equality required; returns the max abs numeric difference (inf if structure differs)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return float("inf")
        return max([max_abs_diff(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max([max_abs_diff(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return 0.0 if a == b else float("inf")
    return abs(float(a) - float(b))


def a1(x: Path) -> dict:
    rows, fails = [], []
    for split, (seeds, ref) in SPLITS.items():
        for s in seeds:
            for arm in ARMS:
                r = load(x / "S1" / "regression" / split / f"seed{s}_{arm}" / "result.json")
                q = load(x / ref / f"seed{s}_{arm}" / "result.json")
                row = {"split": split, "seed": s, "arm": arm, "present": r is not None}
                if r is not None:
                    row.update(outcome=r["outcome"] == q["outcome"],
                               sha=r.get("plan_actions_sha256") == q.get("plan_actions_sha256"),
                               steps=r.get("steps") == q.get("steps"),
                               patch=(r.get("planner_patch") or {}).get("patched_sha256")
                               == (q.get("planner_patch") or {}).get("patched_sha256"))
                    if arm in ("R2", "R2f"):
                        cached = x / ref.split("/runs")[0] / "data" / f"seed{s}" / ("scene.json" if arm == "R2" else "scene_v10.json")
                        row["scene_max_abs_diff"] = max_abs_diff(load(x / "S1" / "regression" / split / f"seed{s}_{arm}" / "scene.json"),
                                                                 load(cached))
                ok = row["present"] and all(row.get(k, True) for k in ("outcome", "sha", "steps", "patch")) \
                    and row.get("scene_max_abs_diff", 0.0) <= 1e-9
                row["pass"] = ok
                rows.append(row)
                if not ok:
                    fails.append(row)
    return {"n": len(rows), "n_pass": sum(r["pass"] for r in rows), "fails": fails,
            "max_scene_diff": max((r.get("scene_max_abs_diff", 0.0) for r in rows), default=0.0)}


def a2(x: Path) -> dict:
    out = {}
    for c in E1_CELLS:
        r, q = load(x / "S1" / "e1_parity" / f"{c}_seed0" / "result.json"), load(x / "E1" / "runs" / f"{c}_seed0" / "result.json")
        if r is None:
            out[c] = None
            continue
        out[c] = {"sha": r.get("plan_actions_sha256") == q.get("plan_actions_sha256"),
                  "outcome": r.get("outcome_detail", r["outcome"]) == q["outcome"],
                  "reverts": r.get("reverts") == q.get("reverts"), "events": r.get("events") == q.get("events")}
    return {"cells": out, "pass": all(v and all(v.values()) for v in out.values())}


def a3(x: Path) -> dict:
    live = x / "S1" / "smoke" / "live_scan_R1" / "data" / "seed0"
    ref = x / "P3" / "dev" / "data" / "seed0"
    if not live.exists():
        return {"pass": None}
    acts = np.array_equal(np.load(live / "scan_actions.npy"), np.load(ref / "scan_actions.npy"))
    names = sorted(f.name for f in (ref / "views").glob("*.npz"))
    same_names = names == sorted(f.name for f in (live / "views").glob("*.npz"))
    arrays = same_names and all(all(np.array_equal(np.load(live / "views" / n)[k], np.load(ref / "views" / n)[k])
                                    for k in np.load(ref / "views" / n).files) for n in names)
    r1 = load(x / "S1" / "smoke" / "live_scan_R1" / "result.json")
    r2 = load(x / "S1" / "smoke" / "live_scan_R2_cached_det" / "result.json")
    q1, q2 = load(x / "P3/dev/runs_v2/seed0_R1/result.json"), load(x / "P3/dev/runs_v2/seed0_R2/result.json")
    sha1 = r1 is not None and r1.get("plan_actions_sha256") == q1["plan_actions_sha256"]
    sha2 = r2 is not None and r2.get("plan_actions_sha256") == q2["plan_actions_sha256"]
    return {"actions_equal": acts, "n_views": len(names), "view_arrays_equal": arrays, "R1_sha_equal": sha1,
            "R2_cached_det_sha_equal": sha2, "pass": acts and arrays and sha1 and sha2}


def a4(x: Path) -> dict:
    sm = x / "S1" / "smoke"
    base, zero = load(sm / "noise_none_R2" / "result.json"), load(sm / "noise_sigma0_R2" / "result.json")
    s0 = max_abs_diff(load(sm / "noise_none_R2" / "scene.json"), load(sm / "noise_sigma0_R2" / "scene.json")) if base else None
    s2 = load(sm / "noise_sigma2_R2" / "result.json")
    ov = load(sm / "env_spacing029_R1_live" / "result.json")
    return {"none_vs_sigma0_scene_diff": s0,
            "none_vs_sigma0_sha_equal": bool(base and zero and base.get("plan_actions_sha256") == zero.get("plan_actions_sha256")),
            "sigma2_ran": bool(s2 and s2["outcome"] != "env_error"),
            "sigma2": {k: s2.get(k) for k in ("outcome", "steps")} | {"metrics": s2.get("metrics")} if s2 else None,
            "env_override_ran": bool(ov and ov["outcome"] != "env_error"),
            "env_override": {k: ov.get(k) for k in ("outcome", "steps", "real_env_config_is_default")}
                            | {"metrics": ov.get("metrics")} if ov else None}


def h6(x: Path) -> list[dict]:
    rows = []
    for split, (seeds, ref) in SPLITS.items():
        for s in seeds:
            g = {arm: load(x / "S1" / "regression" / split / f"seed{s}_{arm}" / "result.json") for arm in ("R1", "R1u", "R2")}
            sc = load(x / "S1" / "regression" / split / f"seed{s}_R2" / "scene.json")
            g0 = (g["R1"].get("metrics") or {}).get("release_gap_mm")
            dz = (sc["shelf"]["pose"]["position"][2] - 0.02) * 1000
            dhx = (sc["cube"]["half_extents"][0] - 0.05) * 1000
            m2 = g["R2"].get("metrics") or {}
            pred = None if g0 is None else round(g0 + dz + dhx, 3)
            meas = m2.get("release_gap_mm")
            rows.append({"split": split, "seed": s, "R1_gap": g0, "R1u_gap": (g["R1u"].get("metrics") or {}).get("release_gap_mm"),
                         "R1_reverts": (g["R1"].get("metrics") or {}).get("n_reverts_plan_exec"),
                         "R2_pred_gap": pred, "R2_gap": meas,
                         "residual_mm": None if pred is None or meas is None else round(meas - pred, 3),
                         "R2_reverts": m2.get("n_reverts_plan_exec"), "R2_on_top": m2.get("on_top"), "R2_clean": m2.get("clean"),
                         "R2_margin_to_5mm": None if meas is None else round(5.0 - meas, 3),
                         "perceived_dz_mm": round(dz, 3), "perceived_dhx_mm": round(dhx, 3)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=Path, required=True)
    a = ap.parse_args()
    res = {"code_sha": (a.x / "S1" / "CODE_SHA").read_text().strip(), "A1": a1(a.x), "A2": a2(a.x), "A3": a3(a.x),
           "A4": a4(a.x), "H6": h6(a.x)}
    (a.x / "S1" / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print("A1", res["A1"]["n_pass"], "/", res["A1"]["n"], "max scene diff", res["A1"]["max_scene_diff"])
    for f in res["A1"]["fails"]:
        print("  FAIL", f)
    print("A2", res["A2"]["pass"], res["A2"]["cells"])
    print("A3", res["A3"])
    print("A4", {k: v for k, v in res["A4"].items() if k not in ("sigma2", "env_override")})
    for r in res["H6"]:
        print("H6", r["split"], r["seed"], "R1", r["R1_gap"], "R1u", r["R1u_gap"], "pred", r["R2_pred_gap"], "R2", r["R2_gap"],
              "res", r["residual_mm"], "rev", r["R2_reverts"], "on_top", r["R2_on_top"], "dz", r["perceived_dz_mm"], "dhx", r["perceived_dhx_mm"])


if __name__ == "__main__":
    main()
