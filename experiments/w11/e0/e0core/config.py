"""E0 configuration: e0_dev_v1 overlays on the frozen g1_v1 (never edited). One G1-format dict per household."""

from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path

from household.scene import load_config as load_g1

E0_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_e0(name: str | None = None) -> dict:
    """Default e0_dev_v1; env E0_CONFIG selects another version (e.g. e0_dev_v2 for the H4 runs). Additive hook."""
    name = name or os.environ.get("E0_CONFIG", "e0_dev_v1")
    return tomllib.loads((E0_CONFIG_DIR / f"{name}.toml").read_text())


def household_cfg(e0: dict, hh: str) -> dict:
    """G1-format config for household `hh`: g1_v1 with theta / initial overridden (everything else verbatim)."""
    g1 = load_g1(e0["base"])
    cfg = copy.deepcopy(g1)
    h = e0["households"][hh]
    cfg["version"] = f"{e0['version']}/{hh}"
    cfg["initial"] = dict(h["initial"])
    cfg["resident"]["theta"] = dict(h["theta"])
    cfg["household"] = hh
    return cfg
