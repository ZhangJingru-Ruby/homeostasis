"""HouseholdProfile (component 1, PRIVATE) and exogenous intention draws.

A profile = timing habit (activity onsets, durations, interruptions, resumption, futures, self-cleanup) x placement
preference (set-valued, context-dependent Theta_h(o, c), clearing and correction rules) + shared physical/time params.
Intentions are drawn ONCE per (household, episode seed) from the `intentions` RNG stream, so they are identical across
robot policies (matched exogenous scenario omega). Endogenous resident actions (search, clearing, recovery) are NOT
drawn here: they follow from the executed world state.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
STREAMS = ("intentions", "resident_outcomes", "observations", "policy")


def rng_streams(household: str, seed: int) -> dict:
    """Independent streams per (household, episode seed). Household id enters the entropy so that two households
    with the same seed get different exogenous draws."""
    h = int(hashlib.sha256(household.encode()).hexdigest()[:8], 16)
    ss = np.random.SeedSequence([int(seed), h])
    return {n: np.random.default_rng(s) for n, s in zip(STREAMS, ss.spawn(len(STREAMS)))}


def load_households(name: str = "households_p2") -> dict:
    return tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())


@dataclass
class HouseholdProfile:
    hid: str
    timing_id: str
    placement_id: str
    timing: dict
    placement: dict
    objects: list
    reset: dict
    time_model: dict
    horizon_s: float
    robot_epoch_s: float
    start_zone: str
    labels: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict, hid: str) -> "HouseholdProfile":
        h = cfg["households"][hid]
        return cls(hid, h["timing"], h["placement"], dict(cfg["timing"][h["timing"]]),
                   dict(cfg["placement"][h["placement"]]), list(cfg["objects"]),
                   {o: tuple(v) for o, v in cfg["reset"].items()}, dict(cfg["time_model"]), float(cfg["horizon_s"]),
                   float(cfg["robot_epoch_s"]), cfg["start_zone"], dict(cfg.get("object_labels", {})))

    def theta(self, obj: str, context: str = "default") -> list[str]:
        t = self.placement["theta"][obj]
        return list(t.get(context, t["default"]))

    def acceptable(self, obj: str, placement: str, context: str = "default") -> bool:
        return placement in self.theta(obj, context)


def _u(rng, lo_hi, scale=60.0) -> float:
    lo, hi = lo_hi
    return float(rng.uniform(lo, hi) * scale)


def draw_intentions(p: HouseholdProfile, rng: np.random.Generator, program: str | None = None,
                    forced: dict | None = None) -> dict:
    """Exogenous scenario omega for one episode. `program` / `forced` pin choices for matched demonstrations
    (recorded in the intentions dict, so the sha changes and the override is visible)."""
    tm = p.timing
    progs = sorted(tm["repertoire"])
    w = np.array([tm["repertoire"][k] for k in progs], dtype=float)
    choice = progs[int(rng.choice(len(progs), p=w / w.sum()))]
    program = program or choice
    onset = _u(rng, tm["onset_min"])
    if program == "reading":
        r_int, r_mug, r_res = rng.random(), rng.random(), rng.random()
        if r_int >= tm["interrupt_prob"]:
            variant = "finish"
        elif r_mug < tm["mug_prob"]:
            variant = "mug"
        else:
            variant = "pause_resume" if r_res < tm["resume_prob"] else "pause_abandon"
        params = {"variant": variant, "read1_s": _u(rng, tm["read_min"]), "read2_s": _u(rng, tm["read_min"]),
                  "pause_s": _u(rng, tm["pause_min"])}
    elif program == "cooking":
        fut = "A" if rng.random() < tm["future_A_prob"] else "B"
        params = {"variant": f"future_{fut}", "cook1_s": _u(rng, tm["cook1_min"]),
                  "away_s": _u(rng, tm["cook_away_min"]), "cook2_s": _u(rng, tm["cook2_min"])}
    elif program in tm.get("programs", {}):
        # P4 WP3 generic declared program parameters: variants {name: weight}; every `<x>_min` range -> `<x>_s`
        spec = tm["programs"][program]
        vn = sorted(spec["variants"])
        vw = np.array([spec["variants"][k] for k in vn], dtype=float)
        params = {"variant": vn[int(rng.choice(len(vn), p=vw / vw.sum()))]}
        for k in sorted(spec):
            if k.endswith("_min"):
                params[k[:-4] + "_s"] = _u(rng, spec[k])
    else:
        raise ValueError(program)
    cleanup = {"do": bool(rng.random() < tm["cleanup_prob"]), "delay_s": _u(rng, tm["cleanup_delay_min"])}
    if forced:
        params.update(forced.get("params", {}))
        cleanup.update(forced.get("cleanup", {}))
        onset = float(forced.get("onset_s", onset))
    acts = [{"id": f"{program}#1", "program": program, "onset_s": round(onset, 3),
             "params": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in params.items()},
             "cleanup": {"do": cleanup["do"], "delay_s": round(cleanup["delay_s"], 3)}}]
    it = {"household": p.hid, "activities": acts, "forced": bool(forced) or program != choice}
    it["sha"] = hashlib.sha256(json.dumps(it, sort_keys=True).encode()).hexdigest()[:16]
    return it
