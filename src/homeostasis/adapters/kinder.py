"""RGB camera access for the W08 KinDER integration check."""

from homeostasis.core.types import ObservedFrame


class KinderEnvironmentAdapter:
    """Acquire camera images from one seeded, pinned KinDER environment."""

    def __init__(self, env_id: str) -> None:
        self.env_id = env_id
        self.env = None

    def reset(self, seed: int) -> None:
        import kinder

        kinder.register_all_environments()
        self.env = kinder.make(self.env_id, render_mode="rgb_array")
        # The vector observation and info may contain privileged simulator state.
        # E1 deliberately discards both; only render_all_cameras is exposed below.
        self.env.reset(seed=seed)

    def acquire_camera_frames(self) -> dict[str, ObservedFrame]:
        if self.env is None:
            raise RuntimeError("Call reset(seed) before camera acquisition")
        camera_env = self.env.unwrapped._object_centric_env
        return {
            camera_id: ObservedFrame(
                image_rgb=rgb,
                depth=None,
                camera_id=camera_id,
                intrinsics=None,
                cam_to_world=None,
                cam_to_world_source="not_extracted_in_E1",
                timestamp=0.0,  # Elapsed simulation seconds at the reset instant.
                frame_convention="unknown",
            )
            # ConstantObjectKinDEREnv exposes only render() publicly. At the pinned
            # KinDER commit, the three-camera method lives on this private inner env.
            for camera_id, rgb in camera_env.render_all_cameras().items()
        }

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
