"""W09 P3 runtime patch (D1). Since S1 the implementation lives in homeostasis.planning.kinder_patch;
this module re-exports it so P3/E1 scripts keep working unchanged."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from homeostasis.planning.kinder_patch import DEFAULT_SHELF_Z, NEW, ORIG, apply, is_applied  # noqa: E402,F401
