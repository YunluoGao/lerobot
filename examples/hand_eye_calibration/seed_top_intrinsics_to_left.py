#!/usr/bin/env python
"""Copy TOP intrinsics from right_arm_v1 into left_arm_v1 (same physical camera)."""

from __future__ import annotations

from pathlib import Path

from lerobot.calibration.hand_eye import CameraMount
from lerobot.calibration.io import load_scene_calibration, save_scene_calibration
from lerobot.calibration.scene import CameraCalibration

RIGHT = Path("outputs/hand_eye_calibration/lab_arm_01/right_arm_v1/calibration.npz")
LEFT = Path("outputs/hand_eye_calibration/lab_arm_01/left_arm_v1/calibration.npz")


def main() -> None:
    right = load_scene_calibration(RIGHT)
    left = load_scene_calibration(LEFT)
    if "top" not in right.cameras:
        raise RuntimeError(f"No top camera in {RIGHT}")
    top = right.cameras["top"]
    # Intrinsics only; extrinsic will come from left top_extrinsic_dual.
    left.cameras["top"] = CameraCalibration(
        mount=CameraMount.EYE_TO_HAND,
        width=top.width,
        height=top.height,
        camera_matrix=top.camera_matrix,
        dist_coeffs=top.dist_coeffs,
        reprojection_error=top.reprojection_error,
        T_camera_to_robot=None,
        T_ee_to_camera=None,
    )
    save_scene_calibration(left, LEFT)
    print(f"Seeded top intrinsics into {LEFT}")


if __name__ == "__main__":
    main()
