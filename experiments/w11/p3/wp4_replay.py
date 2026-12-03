"""W11 Phase III WP4: replay the IntervalLedger v1 AND the frozen reference accumulator over saved PUBLIC histories of a
finished series (e.g. P2 G3_v2, BeliefRef-observe2) — read-only on the frozen artifacts; nothing is re-run.
Quantifies how the reference accumulator's limitations L1-L4 (hh2/intervals.py) affected the frozen WHEN counts.
  python experiments/w11/p3/wp4_replay.py --series <.../G3_v2/episodes/BeliefRef-observe2> --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "p2"))

from hh2.belief import HouseholdBelief  # noqa: E402
from hh2.intervals import ledger_from_history  # noqa: E402


class _H:
    def __init__(self, d: Path, hid: str, ep: int):
        self.entries = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines() if x.strip()]
        self.events = json.loads((d / "public_events.json").read_text())
        self.ids = {"household_id": hid, "episode_id": ep}


def ref_replay(h: _H, ref: HouseholdBelief, T: float):
    """Feed the reference accumulator in the same live order as the ledger replay."""
    ref.begin_episode(h.ids["episode_id"])
    seen = [False] * len(h.events)
    for en in h.entries:
        t = en["t"]
        cur = []
        for i, e in enumerate(h.events):
            if not seen[i] and ((e["type"] == "robot_move" and e["t"] < t) or (e["type"] != "robot_move" and e["t"] <= t)):
                cur.append(e)
                seen[i] = True
        ref.ingest(cur, en["obs"])
    ref.end_episode(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--T", type=float, default=4800.0)
    a = ap.parse_args()
    eps = sorted(a.series.iterdir(), key=lambda p: (p.name.split("_e")[0], int(p.name.split("_e")[1].split("_")[0])))
    by_h = defaultdict(list)
    for d in eps:
        hid = d.name.split("_e")[0]
        by_h[hid].append(d)
    out = {"series": str(a.series), "T": a.T, "households": {}}
    for hid, ds in by_h.items():
        ref = HouseholdBelief(hid)
        kinds, recs = Counter(), []
        for d in ds:
            ep = int(d.name.split("_e")[1].split("_")[0])
            h = _H(d, hid, ep)
            led = ledger_from_history(h, t_end=a.T)
            for r in led.records():
                k = r["kind"] + ("" if r["kind"] != "robot_censored" else
                                 "[confirmed]" if r.get("confirmed") else "[unconfirmed]")
                kinds[k] += 1
                recs.append(r)
            ref_replay(h, ref, a.T)
        rc = [r for r in recs if r["kind"] == "robot_censored"]
        ref_c = ref.censored
        out["households"][hid] = {
            "ledger_kinds": dict(kinds),
            "ledger_robot_censored_elapsed_s": sorted(r["elapsed_s"] for r in rc),
            "ledger_robot_censored_resident_present": sum(1 for r in rc if r["resident_present"]),
            "ledger_intervals_with_presence_without_use": sum(1 for r in recs if r["presence"] and
                                                              r["kind"] != "observed_return"),
            "reference_when": {o: {k: (v if k != "returns" else len(v)) for k, v in w.items()}
                               for o, w in ref.when.items()},
            "reference_censored_elapsed_s": sorted(c["elapsed"] for c in ref_c),
            "reference_no_return_total": sum(w["no_return_by_end"] for w in ref.when.values()),
            "ledger_admin_plus_unresolved": kinds["admin_censored_T"] + kinds["unresolved_unobserved"],
            "ledger_unresolved_unobserved": kinds["unresolved_unobserved"],
        }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for hid, v in out["households"].items():
        print(hid, json.dumps(v))


if __name__ == "__main__":
    main()
