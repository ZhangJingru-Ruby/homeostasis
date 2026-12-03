"""W11 Phase III WP5: paired EMBODIED demonstration (Shelf3D+, vf observation, privileged planning) of the candidate
sequential scenario: same intentions, Never vs OracleRelease-capable (privileged reference), declared reaction.
  python experiments/w11/p3/wp5_demo.py --out <dir> --household H_BB --seed 107 --reaction trust
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "hdvideo"), str(HERE.parents[0] / "p2")]
from run_trace import run  # noqa: E402
from hh2 import scenarios  # noqa: E402
from hh2.profile import HouseholdProfile, load_households  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--household", default="H_BB")
ap.add_argument("--seed", type=int, default=107)
ap.add_argument("--reaction", default="trust")
a = ap.parse_args()
p = HouseholdProfile.from_config(load_households(), a.household)
it = scenarios.draw_sequence_intentions(p, a.seed)
rows = []
for pol in ("Never", "OracleRelease-capable"):
    _, row = run(a.household, "seq", "reading_then_cooking", pol, a.seed, a.out, env="shelf3d", intentions=it,
                 cleanup_reaction=a.reaction,
                 footer=f"WP5 candidate scenario (sequential activities) · {a.household} s{a.seed} · reaction {a.reaction} · "
                        f"{pol} · vf observation · planning privileged")
    s = json.loads((a.out / row["tag"] / "summary_trace.json").read_text())
    row["by_cat"] = s["effort"]["by_category_s"]
    rows.append(row)
    print(json.dumps(row, default=str)[:600], flush=True)
rows[1]["dE_H_s"] = round(rows[0]["C_H_s"] - rows[1]["C_H_s"], 3)
rows[1]["dM_h"] = round(rows[0]["M_h"] - rows[1]["M_h"], 6)
(a.out / "pair.json").write_text(json.dumps({"intentions_sha": it["sha"], "rows": rows}, indent=1, default=str))
print("paired", rows[1]["dE_H_s"], rows[1]["dM_h"])
