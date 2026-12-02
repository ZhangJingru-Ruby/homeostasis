"""W11 E0 benchmark-validity package (spec weeks/W11_*/sessions/2026-12-01_spec_e0-validity.md; DESIGN E0/DESIGN.md).

Reuses the frozen G1 household package (tag w11-g1-frozen) by import only: no G1 file is edited. E0 adds subclasses
and its own runner. Provenance tiers are those of G1 (`household.__init__`).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
G1_DIR = HERE.parents[1] / "g1"
if str(G1_DIR) not in sys.path:
    sys.path.insert(0, str(G1_DIR))

import household  # noqa: E402,F401  (adds experiments/w11/g0 and src to sys.path)
