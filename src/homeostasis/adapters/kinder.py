"""RGB camera access for the W08 KinDER integration check."""

from homeostasis.core.types import ObservedFrame


class KinderEnvironmentAdapter:
    """Acquire camera images from one seeded, pinned KinDER environment."""

    def __init__(self, env_id: str) -> None:
        self.env_id = env_id
        self.env = None
        self.robot_state = None
        self._kinematics = None

    def reset(self, seed: int) -> None:
        import kinder

        kinder.register_all_environments()
        self.env = kinder.make(self.env_id, render_mode="rgb_array")
        # Extract only the approved robot fields; discard mixed vector and info.
        vector, _ = self.env.reset(seed=seed)
        from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception
        self.robot_state = extract_simulated_proprioception(vector, self.env.observation_space)

    def step_robot(self, action):
        """Apply real env control and retain only achieved simulated proprioception."""
        if self.env is None:
            raise RuntimeError("Call reset(seed) first")
        from homeostasis.adapters.kinder_proprioception import extract_simulated_proprioception
        vector, _, terminated, truncated, _ = self.env.step(action)
        self.robot_state = extract_simulated_proprioception(vector, self.env.observation_space)
        return self.robot_state, terminated, truncated

    def acquire_inference_payload(self):
        """Base/wrist RGB plus robot-only camera poses; no private object state."""
        if self.robot_state is None:
            raise RuntimeError("Call reset(seed) first")
        from homeostasis.adapters.kinder_proprioception import (
            PinnedRobotKinematics, make_inference_payload,
        )
        if self._kinematics is None:
            self._kinematics = PinnedRobotKinematics()
        frames = self.acquire_camera_frames()
        return make_inference_payload(
            self.robot_state, {name: frame.image_rgb for name, frame in frames.items()},
            self._kinematics,
        )

    def acquire_camera_frames(self) -> dict[str, ObservedFrame]:
        if self.env is None:
            raise RuntimeError("Call reset(seed) before camera acquisition")
        camera_env = self.env.unwrapped._object_centric_env
        images = {"base": camera_env.render_base_camera(),
                  "wrist": camera_env.render_ee_camera()}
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
            for camera_id, rgb in images.items()
        }

    def acquire_offline_overview(self):
        """Evaluator visualization only; never part of estimator observations."""
        if self.env is None:
            raise RuntimeError("Call reset(seed) before camera acquisition")
        return self.env.unwrapped._object_centric_env.render()

    def offline_calibration_inputs(self) -> dict:
        """Evaluator-only simulator geometry. Never pass this to a scene estimator.

        Reproduces the *executed* KinDER quaternion permutation at 3f57bb6.
        The resulting world poses require simulator robot localization and are
        therefore not deployable extrinsics on a physical robot.
        """
        if self.env is None:
            raise RuntimeError("Call reset(seed) first")
        from scipy.spatial.transform import Rotation
        from pybullet_helpers.geometry import Pose, multiply_poses

        inner = self.env.unwrapped._object_centric_env
        config = inner.config
        base_pose = inner.robot.get_base().to_se3(0.0)
        wrist_pose = inner.robot.arm.get_end_effector_pose()
        result = {}
        for name, parent, offset, euler, fov, width, height in (
            ("base", base_pose, config.base_camera_offset, config.base_camera_euler,
             config.base_camera_fov, config.base_camera_image_width,
             config.base_camera_image_height),
            ("wrist", wrist_pose, config.ee_camera_offset, config.ee_camera_euler,
             config.ee_camera_fov, config.ee_camera_image_width,
             config.ee_camera_image_height),
        ):
            # Match base_env.py:699-706 and :732-739 exactly. SciPy emits xyzw;
            # KinDER permutes to yzwx despite its adjacent comment.
            mount_quat = tuple(Rotation.from_euler("zyx", euler).as_quat()[[1, 2, 3, 0]])
            world_pose = multiply_poses(parent, Pose(offset, mount_quat))
            result[name] = {
                "parent_position": list(parent.position),
                "parent_quaternion_xyzw": list(parent.orientation),
                "mount_position_m": list(offset),
                "mount_euler_zyx_rad": list(euler),
                "mount_quaternion_executed_xyzw": list(mount_quat),
                "world_position_m": list(world_pose.position),
                "world_quaternion_xyzw": list(world_pose.orientation),
                "fov_vertical_deg": float(fov),
                "width_px": width,
                "height_px": height,
            }
        return result

    def offline_target_geometry(self) -> dict:
        """Privileged evaluator-only cube/shelf geometry; never estimator input."""
        if self.env is None:
            raise RuntimeError("Call reset(seed) first")
        from pybullet_helpers.geometry import get_pose

        inner = self.env.unwrapped._object_centric_env
        cube = get_pose(inner._cubes["cube0"], inner.physics_client_id)
        shelf = get_pose(inner._shelf_id, inner.physics_client_id)
        return {
            "cube0": {"position_m": list(cube.position),
                      "quaternion_xyzw": list(cube.orientation),
                      "half_extents_m": list(inner.config.block_half_extents)},
            "shelf": {"position_m": list(shelf.position),
                      "quaternion_xyzw": list(shelf.orientation),
                      "width_m": inner.config.shelf_width,
                      "depth_m": inner.config.shelf_depth,
                      "height_m": inner.config.shelf_height,
                      "spacing_m": inner.config.shelf_spacing},
        }

    def offline_visibility_evidence(self, camera_id: str, calibration: dict,
                                    ordinary_rgb):
        """Evaluator-only PyBullet instance-ID mask aligned to ordinary RGB."""
        if self.env is None or camera_id not in ("base", "wrist"):
            raise ValueError("reset first; expected base or wrist camera")
        import numpy as np
        import pybullet as p
        from scipy.spatial.transform import Rotation

        inner = self.env.unwrapped._object_centric_env
        position = np.asarray(calibration["world_position_m"])
        rotation = Rotation.from_quat(calibration["world_quaternion_xyzw"]).as_matrix()
        view = p.computeViewMatrix(
            cameraEyePosition=position.tolist(),
            cameraTargetPosition=(position - rotation[:, 2]).tolist(),
            cameraUpVector=rotation[:, 1].tolist(),
            physicsClientId=inner.physics_client_id,
        )
        width, height = calibration["width_px"], calibration["height_px"]
        projection = p.computeProjectionMatrixFOV(
            fov=calibration["fov_vertical_deg"], aspect=width / height,
            nearVal=0.1, farVal=100.0, physicsClientId=inner.physics_client_id,
        )
        _, _, rgba, _, segmentation = p.getCameraImage(
            width=width, height=height, viewMatrix=view,
            projectionMatrix=projection, renderer=p.ER_BULLET_HARDWARE_OPENGL,
            flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,
            physicsClientId=inner.physics_client_id,
        )
        rendered_rgb = np.asarray(rgba).reshape(height, width, 4)[:, :, :3]
        if not np.array_equal(rendered_rgb, ordinary_rgb):
            raise RuntimeError("offline mask render differs from saved ordinary RGB")
        ids = np.asarray(segmentation).reshape(height, width) & ((1 << 24) - 1)
        result = {}
        for name, body_id in (("cube0", inner._cubes["cube0"]),
                              ("shelf", inner._shelf_id)):
            ys, xs = np.where(ids == body_id)
            result[name] = {
                "visible_pixels": int(len(xs)),
                "visible_bbox_px": None if len(xs) == 0 else
                    [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "body_id_evaluator_only": int(body_id),
            }
        # create_pybullet_shelf creates layer links 0..3; layer 1 is the first
        # raised placement surface. The segmentation high bits encode link+1.
        shelf_id = inner._shelf_id
        layer_mask = (ids == shelf_id) & ((np.asarray(segmentation).reshape(height, width) >> 24) - 1 == 1)
        ys, xs = np.where(layer_mask)
        result["shelf_first_placement_layer"] = {
            "visible_pixels": int(len(xs)),
            "visible_bbox_px": None if len(xs) == 0 else
                [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "link_index_evaluator_only": 1,
        }
        return result

    def render_offline_marker(self, camera_id: str, world_position: tuple[float, float, float],
                              radius: float = 0.008):
        """Render one temporary evaluator-only magenta sphere."""
        if self.env is None:
            raise RuntimeError("Call reset(seed) first")
        if camera_id not in ("base", "wrist", "overview"):
            raise ValueError(camera_id)
        if radius <= 0:
            raise ValueError("marker radius must be positive")
        import pybullet as p

        inner = self.env.unwrapped._object_centric_env
        client = inner.physics_client_id
        visual = p.createVisualShape(p.GEOM_SPHERE, radius=radius,
                                    rgbaColor=(1, 0, 1, 1), physicsClientId=client)
        body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual,
                                 basePosition=world_position, physicsClientId=client)
        try:
            if camera_id == "base":
                return inner.render_base_camera()
            if camera_id == "wrist":
                return inner.render_ee_camera()
            return inner.render()
        finally:
            p.removeBody(body, physicsClientId=client)

    def offline_rotate_base(self, radians: float, steps: int) -> dict:
        """Evaluator-only control experiment using actual env.step actions."""
        if self.env is None:
            raise RuntimeError("Call reset(seed) first")
        import numpy as np

        inner = self.env.unwrapped._object_centric_env
        before = inner.robot.get_base()
        delta = radians / steps
        if abs(delta) > inner.config.max_action_mag:
            raise ValueError("rotation increment exceeds KinDER action limit")
        for _ in range(steps):
            action = np.zeros(self.env.action_space.shape, dtype=np.float32)
            action[2] = delta
            self.env.step(action)  # discard privileged vector observation and info
        after = inner.robot.get_base()
        return {"command_radians": radians, "steps": steps,
                "command_per_step_radians": delta,
                "before_xytheta": [before.x, before.y, before.rot],
                "after_xytheta": [after.x, after.y, after.rot],
                "achieved_delta_radians": after.rot - before.rot,
                "control_api": "ConstantObjectKinDEREnv.step; no state teleport"}

    def offline_arm_joint_delta(self, joint_index: int, radians: float) -> dict:
        """Evaluator-only one-step arm control probe; no direct joint setting."""
        if self.env is None:
            raise RuntimeError("Call reset(seed) first")
        if not 0 <= joint_index < 7:
            raise ValueError("joint_index must be in 0..6")
        import numpy as np

        inner = self.env.unwrapped._object_centric_env
        if abs(radians) > inner.config.max_action_mag:
            raise ValueError("joint delta exceeds KinDER action limit")
        before = list(inner.robot.arm.get_joint_positions()[:7])
        action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        action[-8 + joint_index] = radians
        self.env.step(action)  # discard privileged vector observation and info
        after = list(inner.robot.arm.get_joint_positions()[:7])
        return {"joint_index_zero_based": joint_index, "command_radians": radians,
                "before_joints_rad": before, "after_joints_rad": after,
                "achieved_delta_radians": after[joint_index] - before[joint_index],
                "control_api": "ConstantObjectKinDEREnv.step; no direct set_joints"}

    def close(self) -> None:
        if self._kinematics is not None:
            self._kinematics.close()
            self._kinematics = None
        if self.env is not None:
            self.env.close()
            self.env = None
        self.robot_state = None
