"""W09 D1 runtime patch of KinDER's shelf place skill (PRPL repo is NOT modified).

Moved here from experiments/w09/p3_planner_patch.py in S1 (code unchanged; that file re-exports this one).

Finding (2026-11-17, dev dry run): GroundPlaceController.step computes the place height
as an ABSOLUTE z, (spacing + height) * 2 + height / 2 + block_half_extents[0], i.e. it
ignores the target shelf's z (only x/y follow the shelf pose). Planning against a shelf
3 mm higher than the default (z = 0.023 vs 0.02) puts the cube inside the layer -> no plan;
the tolerance window is ~1-2 mm.

Patch: add (target_surface_pose.position[2] - 0.02), where 0.02 is the default
Shelf3DEnvConfig shelf z. For the default shelf the computed height is unchanged.
"""

from __future__ import annotations

import hashlib
import inspect
import textwrap

ORIG = "                + self._sim.config.block_half_extents[0]\n            )\n"
NEW = ("                + self._sim.config.block_half_extents[0]\n"
       "                + (target_surface_pose.position[2] - 0.02)  # W09 P3 patch: follow the target shelf z\n"
       "            )\n")
DEFAULT_SHELF_Z = 0.02


def apply() -> dict:
    from kinder.envs.kinematic3d.shelf3d import Shelf3DEnvConfig
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    assert abs(Shelf3DEnvConfig().shelf_pose.position[2] - DEFAULT_SHELF_Z) < 1e-12
    cls = m.GroundPlaceController
    if getattr(cls, "_w09_p3_patch", None):  # idempotent (pool workers may run several jobs)
        return cls._w09_p3_patch
    raw = inspect.getsource(cls.step)
    if raw.count(ORIG) != 1:
        raise RuntimeError("place-height code not found exactly once; KinDER skill changed")
    src = textwrap.dedent(raw.replace(ORIG, NEW))
    ns: dict = {}
    exec(compile(src, f"<w09_p3_patch:{m.__file__}>", "exec"), m.__dict__, ns)  # noqa: S102
    cls.step = ns["step"]
    cls._w09_p3_patch = {"patched": "kinder_models.kinematic3d.shelf3d.parameterized_skills.GroundPlaceController.step",
            "original_sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "patched_sha256": hashlib.sha256(src.encode()).hexdigest()}
    return cls._w09_p3_patch


def is_applied() -> bool:
    """True if this process already runs the patched place skill (unpatched arms must not run here)."""
    from kinder_models.kinematic3d.shelf3d import parameterized_skills as m
    return bool(getattr(m.GroundPlaceController, "_w09_p3_patch", None))
