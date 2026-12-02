"""E0 run matrix (DESIGN §9; cap 900 rollouts / 3 h wall, jobs = 4 from e0_dev_v1 [budget]). One fresh process per run.

Blocks (run in this order; probes need the Never runs):
  pilot       H0:S-Finish:c2 x {Never, Immediate} + H2:S-Finish:c4 Immediate witnessed (timing + output check)
  compat      G1 scenarios, g1_v1-drawn durations, seeds 0-2, Unaware, H0: Never/Immediate/History-v0 vf (27)
              + History-v0 privileged seed 0 (3)
  never       Never x all 47 cases, Unaware
  never_inv   Never x {H0:S-Finish:c2, H0:S-Pause-visible:p4:c2, H2:S-Finish:c4} x {witnessed, informed}
  contenders  {Immediate, History-v0} x 47 cases x {unaware, witnessed, informed}
  probes      MoveAt(k), H0, Unaware: k over every tick with cube1 detected at DESK_FLOOR in the matched Never run
  probes_w    MoveAt(k), H0, Witnessed: S-Finish-linger c4 (l1, l3) + S-Pause-visible c4 (p1, p2, p4, p6)
  repro       every 10th run of all previous blocks in sorted run-id order -> runs_repro/
  python experiments/w11/e0/run_e0.py --e0dir <E0> --block never
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e0core  # noqa: E402,F401

NEVER_INV = ("H0:S-Finish:c2", "H0:S-Pause-visible:p4:c2", "H2:S-Finish:c4")
PROBES_W = ("H0:S-Finish-linger:c4:l1", "H0:S-Finish-linger:c4:l3", "H0:S-Pause-visible:p1:c4",
            "H0:S-Pause-visible:p2:c4", "H0:S-Pause-visible:p4:c4", "H0:S-Pause-visible:p6:c4")
AWARENESS = ("unaware", "witnessed", "informed")
# A5 Stage 3 (integration branch): declared H0 subset incl. linger and Away-Release; stress = visual-only scene bodies
SG_SUBSET = ("H0:S-Finish:c2", "H0:S-Finish-linger:c4:l1", "H0:S-Finish-linger:c4:l3", "H0:S-Pause-visible:p2:c4",
             "H0:S-Pause-visible:p4:c2", "H0:S-Pause-visible:p4:c4", "H0:S-Pause-away:p4:c2", "H0:S-Away-Release:s1:c2",
             "H0:S-Away-Release:s3:c4")
SG_STRESS_MODES = ("visibility_filtered+occluder_desk", "sg_human+occluder_desk", "visibility_filtered+decoy_shelfside",
                   "sg_human+decoy_shelfside")
TIMING_KEYS = ("wall_clock_s", "planning_time_s", "exec_time_s", "wall_s", "observation_wall_s")


def dirname(run_id: str) -> str:
    return run_id.replace(":", "_").replace("|", "__")


def job(item: dict) -> dict:
    from e0core.runner import run_case
    out = Path(item["out"]) / dirname(item["run_id"])
    try:
        r = run_case(item["case"], item["policy"], item["awareness"], out, mode=item.get("mode", "visibility_filtered"),
                     probe_k=item.get("probe_k"))
        return {k: r.get(k) for k in ("run_id", "case_id", "policy", "probe_k", "awareness", "observer_mode",
                                      "intention_sha", "wall_clock_s", "history_problems", "state_writes")} | {
            "a4_G4": r["e0"]["a4"]["4"]["metrics"], "moves": len(r["moves"])}
    except BaseException as e:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        err = {"run_id": item["run_id"], "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        (out / "error.json").write_text(json.dumps(err, indent=1))
        return err


def never_detection_ticks(runs: Path, case_id: str, obj: str = "cube1") -> list[int]:
    from e0core.runner import run_id
    d = runs / dirname(run_id({"case_id": case_id}, "Never", "unaware"))
    ticks = []
    for line in (d / "history.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["objects"][obj]["placements"].get("DESK_FLOOR") == "detected":
            ticks.append(e["tick"])
    return ticks


def items_for(block: str, e0: dict, runs: Path) -> list[dict]:
    from e0core.cases import all_cases
    from e0core.runner import compat_cases, run_id
    cases = {c["case_id"]: c for c in all_cases(e0)}
    it = []

    def add(case, policy, aw, mode="visibility_filtered", k=None):
        it.append({"case": case, "policy": policy, "awareness": aw, "mode": mode, "probe_k": k,
                   "run_id": run_id(case, policy, aw, k, mode)})

    if block == "pilot":
        add(cases["H0:S-Finish:c2"], "Never", "unaware")
        add(cases["H0:S-Finish:c2"], "Immediate", "unaware")
        add(cases["H2:S-Finish:c4"], "Immediate", "witnessed")
    elif block == "compat":
        for c in compat_cases(e0):
            for p in ("Never", "Immediate", "History-v0"):
                add(c, p, "unaware")
            if c["g1_seed"] == 0:
                add(c, "History-v0", "unaware", mode="privileged")
    elif block == "never":
        for c in cases.values():
            add(c, "Never", "unaware")
    elif block == "never_inv":
        for cid in NEVER_INV:
            for aw in ("witnessed", "informed"):
                add(cases[cid], "Never", aw)
    elif block == "contenders":
        for c in cases.values():
            for p in ("Immediate", "History-v0"):
                for aw in AWARENESS:
                    add(c, p, aw)
    elif block in ("probes", "probes_w"):
        ids = [c for c in cases if c.startswith("H0:")] if block == "probes" else list(PROBES_W)
        aw = "unaware" if block == "probes" else "witnessed"
        for cid in ids:
            for k in never_detection_ticks(runs, cid):
                add(cases[cid], "MoveAt", aw, k=k)
    elif block == "sg_compat":
        for c in compat_cases(e0):
            for p in ("Never", "Immediate", "History-v0"):
                add(c, p, "unaware", mode="sg_human")
    elif block == "sg_subset":
        for cid in SG_SUBSET:
            for p in ("Never", "Immediate", "History-v0"):
                add(cases[cid], p, "unaware", mode="sg_human")
    elif block == "sg_recon":        # W11 sg-loop: reconstructed planning for every MOVE (+ sensor human channel)
        for cid in SG_SUBSET:
            for p in ("Immediate", "History-v0"):
                for m in ("visibility_filtered+recon", "sg_human+recon"):
                    add(cases[cid], p, "unaware", mode=m)
    elif block == "sg_full":         # W11 sg-loop: human + objects from robot sensors, reconstructed planning
        for cid in SG_SUBSET:
            for p in ("Immediate", "History-v0"):
                add(cases[cid], p, "unaware", mode="sg_full+recon")
    elif block == "sg_stress":
        for cid in SG_SUBSET:
            for m in SG_STRESS_MODES:
                add(cases[cid], "History-v0", "unaware", mode=m)
    else:
        raise ValueError(block)
    return it


def run_items(items: list[dict], out: Path, jobs: int, tag: str) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    for i in items:
        i["out"] = str(out)
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(min(jobs, max(len(items), 1)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job, items):
            rows.append(r)
            print(r["run_id"], "ERROR " + r["error"] if "error" in r else
                  f"moves={r['moves']} G4={r['a4_G4']} wall={r['wall_clock_s']}s", flush=True)
    rows.sort(key=lambda r: r["run_id"])
    (out / f"index_{tag}.json").write_text(json.dumps({"wall_clock_s": round(time.time() - t0, 1), "n": len(rows),
                                                       "runs": rows}, indent=1, default=str))
    print(f"[{tag}] {len(rows)} runs, wall {round(time.time() - t0, 1)} s", flush=True)
    return rows


def repro(e0dir: Path, jobs: int) -> None:
    from e0core.cases import all_cases
    from e0core.runner import compat_cases
    runs = e0dir / "runs"
    allrows = []
    for f in sorted(runs.glob("index_*.json")):
        if f.name != "index_pilot.json":
            allrows += json.loads(f.read_text())["runs"]
    ids = sorted(r["run_id"] for r in allrows if "error" not in r)[::10]
    e0 = e0core_config()
    cases = {c["case_id"]: c for c in all_cases(e0)} | {c["case_id"]: c for c in compat_cases(e0)}
    items = []
    for rid in ids:
        cid, pol, aw, *mode = rid.split("|")
        k = int(pol[len("MoveAt"):]) if pol.startswith("MoveAt") else None
        items.append({"case": cases[cid], "policy": "MoveAt" if k is not None else pol, "awareness": aw,
                      "mode": mode[0] if mode else "visibility_filtered", "probe_k": k, "run_id": rid})
    run_items(items, e0dir / "runs_repro", jobs, "repro")
    res = []
    for rid in ids:
        a = json.loads((runs / dirname(rid) / "summary.json").read_text())
        b = json.loads((e0dir / "runs_repro" / dirname(rid) / "summary.json").read_text())
        res.append({"run_id": rid, "identical_excl_timing": strip_timing(a) == strip_timing(b)})
    (e0dir / "tests").mkdir(exist_ok=True)
    (e0dir / "tests" / "T-repro.json").write_text(json.dumps({"n": len(res), "identical": sum(r["identical_excl_timing"]
                                                                                               for r in res),
                                                              "rule": "every 10th run in sorted run-id order; "
                                                                      "timing fields excluded: " + ", ".join(TIMING_KEYS),
                                                              "runs": res}, indent=1))
    print("T-repro", sum(r["identical_excl_timing"] for r in res), "/", len(res))


def strip_timing(x):
    if isinstance(x, dict):
        return {k: strip_timing(v) for k, v in x.items() if k not in TIMING_KEYS}
    if isinstance(x, list):
        return [strip_timing(v) for v in x]
    return x


def e0core_config():
    from e0core.config import load_e0
    return load_e0()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e0dir", type=Path, required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--dry", action="store_true", help="list the run ids only")
    ap.add_argument("--households", default="", help="comma list; keep only these households (v2 H4 runs)")
    ap.add_argument("--runs-subdir", default="runs", help="output dir under --e0dir (v2: runs_v2)")
    a = ap.parse_args()
    e0 = e0core_config()
    jobs = int(e0["budget"]["jobs"])
    if a.block == "repro":
        return repro(a.e0dir, jobs)
    runs = a.e0dir / ("runs_pilot" if a.block == "pilot" else a.runs_subdir)
    items = items_for(a.block, e0, runs)
    if a.households:
        keep = set(a.households.split(","))
        items = [i for i in items if i["case"]["household"] in keep]
    if a.dry:
        print(len(items))
        for i in items:
            print(i["run_id"])
        return
    run_items(items, runs, jobs, a.block)


if __name__ == "__main__":
    main()
