#!/usr/bin/env python
"""Export TOP + T_baseL_to_baseR into crp-workstation-sim YAML after dual TOP calib.

Reads:
  - right_arm_v1/calibration.npz → top__T_camera_to_robot (CRP right base, mm, OpenCV)
  - dual_scene/T_baseL_to_baseR.json

Writes:
  - ~/crp-workstation-sim/measurements/camera_extrinsics.yaml  (top block)
  - ~/crp-workstation-sim/measurements/robot_base_poses.yaml   (left_base XY; Z kept coplanar)

Convention:
  - OpenCV→OpenGL: T_gl = T_cv @ diag(1,-1,-1)
  - Isaac world z = z_CRP + base_link_z(0.1) + 0.1401
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RIGHT = ROOT / "outputs/hand_eye_calibration/lab_arm_01/right_arm_v1/calibration.npz"
DEFAULT_BRIDGE = ROOT / "outputs/hand_eye_calibration/lab_arm_01/dual_scene/T_baseL_to_baseR.json"
SIM = Path.home() / "crp-workstation-sim" / "measurements"
BASE_LINK_Z = 0.1
CRP_Z = 0.1401


def _repl_top_field(src: str, key: str, val: float, fmt: str) -> str:
    return re.sub(
        rf"(^top:\n(?:.*\n)*?  {key}: )([^\n]+)",
        rf"\g<1>{val:{fmt}}",
        src,
        count=1,
        flags=re.M,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--right-npz", type=Path, default=DEFAULT_RIGHT)
    parser.add_argument("--bridge", type=Path, default=DEFAULT_BRIDGE)
    parser.add_argument("--extrinsics", type=Path, default=SIM / "camera_extrinsics.yaml")
    parser.add_argument("--bases", type=Path, default=SIM / "robot_base_poses.yaml")
    args = parser.parse_args()

    with np.load(args.right_npz, allow_pickle=True) as data:
        T_cv = np.asarray(data["top__T_camera_to_robot"], dtype=np.float64).copy()
        K = np.asarray(data["top__camera_matrix"], dtype=np.float64)
    T_cv[:3, 3] /= 1000.0  # mm → m

    S = np.diag([1.0, -1.0, -1.0, 1.0])
    T_gl = T_cv @ S
    t = T_gl[:3, 3].copy()
    t[2] += BASE_LINK_Z + CRP_Z
    rpy = Rotation.from_matrix(T_gl[:3, :3]).as_euler("XYZ", degrees=True)

    text = args.extrinsics.read_text(encoding="utf-8")
    text = _repl_top_field(text, "x", float(t[0]), ".6f")
    text = _repl_top_field(text, "y", float(t[1]), ".6f")
    text = _repl_top_field(text, "z", float(t[2]), ".6f")
    text = _repl_top_field(text, "roll", float(rpy[0]), ".4f")
    text = _repl_top_field(text, "pitch", float(rpy[1]), ".4f")
    text = _repl_top_field(text, "yaw", float(rpy[2]), ".4f")
    klist = (
        f"[{K[0, 0]:.3f}, 0.0, {K[0, 2]:.3f}, 0.0, {K[1, 1]:.3f}, {K[1, 2]:.3f}, 0.0, 0.0, 1.0]"
    )
    text = re.sub(
        r"(^top:\n(?:.*\n)*?  intrinsic_matrix: )(\[[^\]]+\])",
        rf"\g<1>{klist}",
        text,
        count=1,
        flags=re.M,
    )
    args.extrinsics.write_text(text, encoding="utf-8")

    bridge = json.loads(args.bridge.read_text(encoding="utf-8"))
    T_blr = np.asarray(bridge["T_baseL_to_baseR"], dtype=np.float64)
    transl = T_blr[:3, 3]
    if abs(float(transl[1])) > 10:  # mm
        tx, ty = float(transl[0]) / 1000.0, float(transl[1]) / 1000.0
    else:
        tx, ty = float(transl[0]), float(transl[1])

    bases = args.bases.read_text(encoding="utf-8")
    bases = re.sub(
        r"(left_base:\n(?:.*\n)*?  x: )([^\n]+)",
        rf"\g<1>{tx:.4f}",
        bases,
        count=1,
    )
    bases = re.sub(
        r"(left_base:\n(?:.*\n)*?  y: )([^\n]+)",
        rf"\g<1>{ty:.4f}",
        bases,
        count=1,
    )
    args.bases.write_text(bases, encoding="utf-8")

    print("TOP (Isaac world / OpenGL):")
    print(f"  xyz = ({t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f})")
    print(f"  rpy = ({rpy[0]:.4f}, {rpy[1]:.4f}, {rpy[2]:.4f})")
    print(f"  → {args.extrinsics}")
    print(f"left_base XY = ({tx:.4f}, {ty:.4f}) m (z kept coplanar)")
    print(f"  → {args.bases}")


if __name__ == "__main__":
    main()
