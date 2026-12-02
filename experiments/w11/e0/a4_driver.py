"""Runs ONLY inside the symbolic-engine export (separate process): PYTHONPATH=<E0>/symbolic_export/src python3 -I-free.
Reads a JSON list of {name, scenario, events, T} from argv[1]; validates each scenario (V1-V10), replays the events
through the REAL A4 `evaluate()` (homeostasis-at-home-backup @ d751a9c) and writes the EpisodeResult JSON to argv[2].
Never imported by the E0 package (package-name collision with code/homeostasis)."""

import json
import sys

import homeostasis
from homeostasis.benchmark.evaluate import evaluate
from homeostasis.benchmark.model import GroundTruthEvent, scenario_from_json, validate_scenario

items = json.load(open(sys.argv[1]))
out = {"engine_file": homeostasis.__file__, "results": {}}
for it in items:
    try:
        s = scenario_from_json(it["scenario"])
        validate_scenario(s)
        ev = [GroundTruthEvent(e["minute"], e["phase"], e["seq"], e["type"], e["data"]) for e in it["events"]]
        r = evaluate(s, ev, T=it["T"]).to_json()
        out["results"][it["name"]] = {"ok": True, "metrics": r["metrics"], "household": r["household"],
                                      "opportunities": r["opportunities"], "releases": r["releases"]}
    except Exception as e:  # noqa: BLE001
        out["results"][it["name"]] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:500]}
json.dump(out, open(sys.argv[2], "w"))
