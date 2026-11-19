"""EpisodeConfig: one closed-loop episode = scan -> detect -> scene -> state -> plan+execute -> evaluate (W09 S1).

Arm defaults reproduce P3 (spec 2026-11-17 p3-closed-loop + D1/D2 amendment):
  R0  privileged, plans from reset (no scan), D1 patched      R1  privileged after scan, D1 patched
  R1u privileged after scan, unpatched                        R2  perceived (P2c v1.1) after scan, D1 patched
  R2f perceived, frozen v1.0 (no shelf front rule), unpatched
Experiment hooks (all default to "off", which is byte-identical to P3):
  planner_belief_delta_mm  E1: perturb the planner's belief only (shelf z/x/y, s/h/w/d/support, cube hx/hy/hz, cube center cx/cy/cz; mm)
  env_overrides            E2: Shelf3DEnvConfig fields of the REAL env (shelf_pose as {"position", "quat_xyzw"})
  planner_dims             "true" (real env dims) | "default" (D3a prior); None = arm default
  depth_noise              E3: noise on the depth images used by scene estimation (perceived arms only)
  place_refinement         W09 final Phase B: guarded-descent release {step_mm, max_descent_mm, raise_mm}; None = off
                           (off is excluded from config_hash, so pre-existing hashes are unchanged)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

ARMS = ("R0", "R1", "R2", "R1u", "R2f")
PRIVILEGED_ARMS = ("R0", "R1", "R1u")
PERCEIVED_ARMS = ("R2", "R2f")
PATCHED_BY_DEFAULT = ("R0", "R1", "R2")
SHELF_DIM_FIELDS = ("shelf_width", "shelf_depth", "shelf_height", "shelf_spacing", "shelf_support_width",
                    "shelf_num_layers")
ENV_OVERRIDE_FIELDS = ("shelf_pose",) + SHELF_DIM_FIELDS


@dataclass(frozen=True)
class DepthNoise:
    model: str = "iid"        # "iid": sigma = sigma_mm ; "z2": sigma = k_mm_per_m2 * z^2 (parametric, not calibrated)
    sigma_mm: float = 0.0
    k_mm_per_m2: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.model not in ("iid", "z2"):
            raise ValueError(f"unknown depth-noise model {self.model}")


@dataclass(frozen=True)
class EpisodeConfig:
    seed: int
    arm: str
    scan: str | None = None            # "replay_cached" | "live" | "none" (R0); None = arm default
    detection: str = "cached"          # "cached" | "live" (paid pixi subprocess; refused unless allow_paid)
    scene_params: str | None = None    # "v1.1" | "v1.0"; None = arm default (R2 v1.1, R2f v1.0)
    planner_patch: bool | None = None  # None = arm default
    planner_belief_delta_mm: dict = field(default_factory=dict)
    env_overrides: dict = field(default_factory=dict)
    planner_dims: str | None = None
    depth_noise: DepthNoise | None = None
    cache_root: str | None = None      # directory with data/seed<N>/ (cached scan + detections)
    place_refinement: dict | None = None  # Phase B GDR; None = off (BASE)
    video: bool = False

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm}")
        if self.scan not in (None, "replay_cached", "live", "none"):
            raise ValueError(f"unknown scan mode {self.scan}")
        if self.detection not in ("cached", "live"):
            raise ValueError(f"unknown detection mode {self.detection}")
        if self.scene_params not in (None, "v1.1", "v1.0"):
            raise ValueError(f"unknown scene params {self.scene_params}")
        if self.planner_dims not in (None, "true", "default"):
            raise ValueError(f"unknown planner_dims {self.planner_dims}")
        bad = set(self.env_overrides) - set(ENV_OVERRIDE_FIELDS)
        if bad:
            raise ValueError(f"env_overrides fields not allowed: {sorted(bad)}")
        if self.place_refinement is not None:
            from homeostasis.planning.place_refinement import GDRParams
            GDRParams.from_dict(self.place_refinement)  # validates keys and step size

    def resolved(self) -> "EpisodeConfig":
        """Fill arm defaults; the resolved config is what gets hashed and logged."""
        a = self.arm
        return dataclasses.replace(
            self,
            scan=self.scan or ("none" if a == "R0" else "replay_cached"),
            scene_params=self.scene_params or ({"R2": "v1.1", "R2f": "v1.0"}.get(a)),
            planner_patch=a in PATCHED_BY_DEFAULT if self.planner_patch is None else self.planner_patch,
            planner_dims=self.planner_dims or ("true" if a in PRIVILEGED_ARMS else "default"))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EpisodeConfig":
        d = dict(d)
        if d.get("depth_noise") is not None:
            d["depth_noise"] = DepthNoise(**d["depth_noise"])
        return cls(**d)

    def config_hash(self) -> str:
        """sha256 of the canonical JSON of the resolved config, excluding I/O-only fields."""
        d = self.resolved().to_dict()
        d.pop("cache_root")
        d.pop("video")
        if d.get("place_refinement") is None:
            d.pop("place_refinement")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
