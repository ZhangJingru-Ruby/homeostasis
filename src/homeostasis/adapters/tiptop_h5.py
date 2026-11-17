"""TiPToP offline-H5 writer/reader for KinDER RGB-D frames (W09 P1).

TiPToP (references/tiptop@d8f5afd) conventions, read from source:
* ``tiptop_offline.load_h5_observation`` (l.165-205): fields rgb, depth (m),
  intrinsic_matrix, pos_w, quat_w_ros [w,x,y,z], q_init (1-D); builds
  world_from_cam from pos_w/quat and then ADDS +0.015 m to z
  (``world_from_cam[:3, 3] -= [0, 0, -0.015]``, "calibration offset for this h5
  format"). We do NOT pre-compensate; consumers must know about it.
* ``tiptop.perception.utils.depth_to_xyz``: OpenCV pinhole, x right, y down,
  z forward, pixel index u (no +0.5), X = (u - cx) Z / fx.

Ours (kinder_rgbd): PyBullet camera, -Z forward, +Y up, +X right, pixel center
u + 0.5 with cx = W/2. Conversion: R_cv = R_gl @ diag(1, -1, -1); cx_cv = cx - 0.5.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

GL_TO_CV = np.diag([1.0, -1.0, -1.0])
TIPTOP_Z_OFFSET_M = 0.015  # added by TiPToP's loader, documented, not compensated


def to_tiptop_fields(frame, q_init) -> dict:
    K = np.array(frame.intrinsics, dtype=np.float64).copy()
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    R_cv = frame.cam_to_world[:3, :3] @ GL_TO_CV
    x, y, z, w = Rotation.from_matrix(R_cv).as_quat()
    return {
        "rgb": np.asarray(frame.rgb, dtype=np.uint8),
        "depth": np.asarray(frame.depth_m, dtype=np.float32),
        "intrinsic_matrix": K.astype(np.float32),
        "pos_w": np.asarray(frame.cam_to_world[:3, 3], dtype=np.float32),
        "quat_w_ros": np.array([w, x, y, z], dtype=np.float32),
        "q_init": np.asarray(q_init, dtype=np.float32).reshape(-1),
    }


def write_view_h5(path: Path, frame, q_init, attrs: dict | None = None) -> None:
    fields = to_tiptop_fields(frame, q_init)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for key, value in fields.items():
            if value.ndim >= 2:
                f.create_dataset(key, data=value, compression="gzip", compression_opts=4)
            else:
                f.create_dataset(key, data=value)
        f.attrs["camera_id"] = frame.camera_id
        f.attrs["depth_source"] = frame.depth_source
        f.attrs["pose_source"] = frame.pose_source
        f.attrs["camera_convention"] = "OpenCV (x right, y down, z forward); pixel-index cx"
        f.attrs["tiptop_loader_z_offset_m"] = TIPTOP_Z_OFFSET_M
        for key, value in (attrs or {}).items():
            f.attrs[key] = value


def read_view_h5(path: Path) -> dict:
    """Our reader: exact inverse of the writer, back to PyBullet convention."""
    with h5py.File(path, "r") as f:
        data = {k: f[k][()] for k in f.keys()}
        attrs = dict(f.attrs)
    w, x, y, z = data["quat_w_ros"]
    R_gl = Rotation.from_quat([x, y, z, w]).as_matrix() @ GL_TO_CV
    T = np.eye(4)
    T[:3, :3] = R_gl
    T[:3, 3] = data["pos_w"]
    K = data["intrinsic_matrix"].astype(np.float64)
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return {"rgb": data["rgb"], "depth_m": data["depth"], "intrinsics": K, "cam_to_world": T,
            "q_init": data["q_init"], "attrs": attrs}
