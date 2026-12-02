"""W11 G1 household loop (spec weeks/W11_*/sessions/2026-12-01_spec_g1-vertical-slice.md).

Provenance tiers used throughout (every log record carries one):
  privileged            simulator truth (diagnostic only)
  visibility_filtered   simulator truth gated by evaluator segmentation pixel counts in robot views (NOT perception;
                        identity comes from simulator segmentation ids = privileged correspondence)
  sensor_grounded       robot RGB-D frames (no detector in G1; value "not_implemented")
MOVE planning is privileged (true observation vector, as G0), not a reconstructed scene.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for p in (str(REPO / "experiments" / "w11" / "g0"), str(REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

PRIVILEGED, VISIBILITY_FILTERED, SENSOR_GROUNDED = "privileged", "visibility_filtered", "sensor_grounded"
