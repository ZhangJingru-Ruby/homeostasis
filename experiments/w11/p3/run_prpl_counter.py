"""W11 Phase III WP1 stage F: PrplLab3D Interrupted Cooking on the ACTUAL COUNTERTOP with the shared hh2 engine
(binding prpl_lab3d_p3_counter, world PrplCounterWorld = CounterPick-backed counter->counter MOVEs; observation and
planning PRIVILEGED, labelled). Matrix mirrors P2 G5_prpl: households H_AA/H_AB x futures A/B x Never/WaitK/ProbeMove x
seeds 100-102 (dev; same seeds as G5_prpl -> reused, not fresh). Every attempted run is reported; paired dE_H / dM_h vs
Never on the same intentions. Each run also saves a render trace (hdvideo/record.py).
  python experiments/w11/p3/run_prpl_counter.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "hdvideo"), str(HERE.parents[0] / "p2")]

from run_trace import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    a = ap.parse_args()
    rows = []
    for h in ("H_AA", "H_AB"):
        for var in ("future_A", "future_B"):
            for s in a.seeds:
                base = None
                for pol in ("Never", "WaitK", "ProbeMove"):
                    try:
                        _, row = run(h, "cooking", var, pol, s, a.out, env="prpl_counter",
                                     binding="prpl_lab3d_p3_counter", households="households_prpl_p3_counter")
                        summ = json.loads((a.out / row["tag"] / "summary_trace.json").read_text())
                        row["move_eval"] = [{k: m.get(k) for k in ("target", "dest", "completion", "full_move_strict",
                                                                    "grasped_sequence", "reverted_steps",
                                                                    "max_nontarget_disp_mm", "hand_empty")}
                                            for m in summ.get("move_eval", [])]
                        row["by_cat"] = summ["effort"]["by_category_s"]
                        if pol == "Never":
                            base = row
                        elif base is not None:
                            assert base["intentions_sha"] == row["intentions_sha"]
                            row["dE_H_s"] = round(base["C_H_s"] - row["C_H_s"], 3)
                            row["dM_h"] = round(base["M_h"] - row["M_h"], 6)
                    except Exception as e:  # noqa: BLE001
                        row = {"tag": f"prpl_counter_{h}_cooking-{var}_{pol}_s{s}", "error": f"{type(e).__name__}: {e}"[:300]}
                    rows.append(row)
                    print(json.dumps(row, default=str)[:400], flush=True)
                    (a.out / "rows.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
