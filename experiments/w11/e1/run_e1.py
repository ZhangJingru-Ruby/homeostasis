"""E1 information ablation runner (spec weeks/W11_*/sessions/2026-12-02_spec_e1-information-ablation.md).
Resumable: a run whose summary.json exists is skipped; manifest_<block>.json lists done / failed / pending.

Blocks
  dev       E0 dev grid, H0 (31 cases, explicit durations, env seed 0) x all E1 policies, Unaware
  heldout   e1_eval_v1 draws: seeds 10-19 x 5 families (durations drawn per (seed, family)), env seed = seed, H0, Unaware
  robust    heldout cases x selected C/D policies x observer {sg_human, sg_human+occluder_desk}
  python experiments/w11/e1/run_e1.py --out <E1>/runs_dev --block dev [--jobs 8] [--dry]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
sys.path.insert(0, str(HERE))


def dirname(run_id: str) -> str:
    return run_id.replace(":", "_").replace("|", "__")


def job(item: dict) -> dict:
    import e0core  # noqa: F401
    from e0core.runner import run_case
    from e1_policies import E1Policy, parse
    out = Path(item["out"]) / dirname(item["run_id"])
    try:
        pol = item["policy"]
        fac = None
        if pol.startswith("E1-"):
            cond, k = parse(pol)
            fac = lambda where, commit_fn: E1Policy(where, cond, k, commit_fn if cond == "E" else None)  # noqa: E731
        r = run_case(item["case"], pol, "unaware", out, mode=item.get("mode", "visibility_filtered"),
                     policy_factory=fac)
        return {"run_id": item["run_id"], "moves": len(r["moves"]), "a4_G4": r["e0"]["a4"]["4"]["metrics"],
                "wall_clock_s": r["wall_clock_s"], "history_problems": r["history_problems"]}
    except BaseException as e:  # noqa: BLE001
        out.mkdir(parents=True, exist_ok=True)
        err = {"run_id": item["run_id"], "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        (out / "error.json").write_text(json.dumps(err, indent=1))
        return err


def items_for(block: str, policies: list[str], modes=("visibility_filtered",)) -> list[dict]:
    import e0core  # noqa: F401
    from e0core.cases import all_cases
    from e0core.config import load_e0
    from e0core.runner import run_id
    from e1_cases import heldout_cases, heldout_cases_onset
    e0 = load_e0()
    if block == "dev":
        cases = [c for c in all_cases(e0) if c["household"] == "H0"]
    elif block in ("heldout", "robust"):
        cases = heldout_cases(e0)
    elif block == "heldout_onset":
        cases = heldout_cases_onset(e0)
    else:
        raise ValueError(block)
    it = []
    for c in cases:
        for p in policies:
            for m in modes:
                it.append({"case": c, "policy": p, "mode": m, "run_id": run_id(c, p, "unaware", None, m)})
    return it


def main() -> None:
    from e1_policies import all_policy_names
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--policies", default="", help="comma list (default: all E1 policies + Never)")
    ap.add_argument("--modes", default="visibility_filtered")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    pols = a.policies.split(",") if a.policies else all_policy_names()
    items = items_for(a.block, pols, tuple(a.modes.split(",")))
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in items if not (a.out / dirname(i["run_id"]) / "summary.json").exists()]
    print(f"[{a.block}] {len(items)} items, {len(items) - len(todo)} already done, {len(todo)} to run", flush=True)
    if a.dry:
        return
    for i in todo:
        i["out"] = str(a.out)
    t0, rows = time.time(), []
    if todo:
        with mp.get_context("spawn").Pool(min(a.jobs, len(todo)), maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(job, todo):
                rows.append(r)
                print(r["run_id"], "ERROR " + r["error"] if "error" in r else f"moves={r['moves']} G4={r['a4_G4']}",
                      flush=True)
    done = sorted(i["run_id"] for i in items if (a.out / dirname(i["run_id"]) / "summary.json").exists())
    failed = sorted(r["run_id"] for r in rows if "error" in r)
    pend = sorted(set(i["run_id"] for i in items) - set(done) - set(failed))
    (a.out / f"manifest_{a.block}.json").write_text(json.dumps({"n_items": len(items), "done": len(done),
                                                                "failed": failed, "pending": pend,
                                                                "wall_s_this_call": round(time.time() - t0, 1)},
                                                               indent=1))
    print(f"[{a.block}] done {len(done)}/{len(items)}, failed {len(failed)}, wall {round(time.time() - t0, 1)} s")


if __name__ == "__main__":
    main()
