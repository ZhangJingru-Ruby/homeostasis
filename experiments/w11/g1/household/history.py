"""PublicHistory: the ONLY input of a household policy.

Whitelisted schema per tick: tick, clock, observer mode, the robot's own observation (objects / human values per
zone/placement), and the robot's own actions with its robot-side MOVE report and post-MOVE observation.
Diagnostics of the observer (`_diag`: pixel counts, timing) are stripped before they reach the policy.
Forbidden anywhere (token test): resident preferences, intentions, commitments, duration draws, RNG state,
resident memory, evaluator fields, simulator body ids.
"""

from __future__ import annotations

import copy
import json

FORBIDDEN_TOKENS = ("theta", "intention", "commit", "durations", "pause", "cleanup", "use_ticks", "rng", "seed",
                    "memory", "last_known", "habitual", "evaluator", "placement_success", "full_move_strict",
                    "household_consequence", "selective_strict", "access_failure", "phase", "body", "_diag",
                    "released", "resident_zone_truth", "S-Finish", "S-Pause")
ENTRY_KEYS = {"tick", "clock_min", "mode", "poses", "human", "objects", "sensor_grounded", "robot"}
OBS_KEYS = {"tick", "tag", "mode", "poses", "human", "objects", "sensor_grounded"}


def strip_obs(entry: dict) -> dict:
    return {k: copy.deepcopy(v) for k, v in entry.items() if k in OBS_KEYS}


class PublicHistory:
    def __init__(self, tick_minutes: int) -> None:
        self.tick_minutes = tick_minutes
        self.entries: list[dict] = []

    def append_observation(self, obs_entry: dict) -> None:
        o = strip_obs(obs_entry)
        e = {"tick": o["tick"], "clock_min": o["tick"] * self.tick_minutes, "mode": o["mode"], "poses": o["poses"],
             "human": o["human"], "objects": o["objects"], "sensor_grounded": o["sensor_grounded"],
             "robot": {"action": None}}
        self.entries.append(e)

    def attach_robot(self, action: dict, report: dict | None = None, post_obs: dict | None = None) -> None:
        r = {"action": action["action"]}
        if action["action"] == "MOVE":
            r.update(target=action["target"], dest=action["dest"], report=dict(report or {}),
                     post_observation=strip_obs(post_obs) if post_obs else None)
        self.entries[-1]["robot"] = r

    def validate(self) -> list[str]:
        """Return a list of schema / leakage problems (empty = OK)."""
        bad = []
        for e in self.entries:
            if set(e) - ENTRY_KEYS:
                bad.append(f"tick {e.get('tick')}: unexpected keys {sorted(set(e) - ENTRY_KEYS)}")
        blob = json.dumps(self.entries)
        for tok in FORBIDDEN_TOKENS:
            if tok in blob:
                bad.append(f"forbidden token {tok!r}")
        return bad

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(e) for e in self.entries) + "\n"
