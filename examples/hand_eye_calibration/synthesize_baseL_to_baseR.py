#!/usr/bin/env python
"""Fuse left/right TOP extrinsics → T_baseL_to_baseR (right base as world origin).

Requires:
  - right_arm_v1/calibration.npz with top__T_camera_to_robot (TOP → right base)
  - left_arm_v1/calibration.npz with top__T_camera_to_robot (TOP → left base)

Usage:
  uv run python examples/hand_eye_calibration/synthesize_baseL_to_baseR.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lerobot.calibration.transforms import invert_transform


def _load_T_top_to_robot(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=True) as data:
        if "top__T_camera_to_robot" not in data:
            raise KeyError(
                f"{npz_path} missing top__T_camera_to_robot; "
                "run top_extrinsic_dual for that arm first."
            )
        return np.asarray(data["top__T_camera_to_robot"], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize T_baseL_to_baseR via fixed TOP.")
    parser.add_argument(
        "--right-npz",
        type=Path,
        default=Path("outputs/hand_eye_calibration/lab_arm_01/right_arm_v1/calibration.npz"),
    )
    parser.add_argument(
        "--left-npz",
        type=Path,
        default=Path("outputs/hand_eye_calibration/lab_arm_01/left_arm_v1/calibration.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/hand_eye_calibration/lab_arm_01/dual_scene/T_baseL_to_baseR.json"),
    )
    args = parser.parse_args()

    T_top_to_baseR = _load_T_top_to_robot(args.right_npz)
    T_top_to_baseL = _load_T_top_to_robot(args.left_npz)
    T_baseL_to_baseR = T_top_to_baseR @ invert_transform(T_top_to_baseL)

    out = {
        "description": "Left robot base expressed in right robot base (p_baseR = T @ p_baseL)",
        "right_npz": str(args.right_npz.resolve()),
        "left_npz": str(args.left_npz.resolve()),
        "T_top_to_baseR": T_top_to_baseR.tolist(),
        "T_top_to_baseL": T_top_to_baseL.tolist(),
        "T_baseL_to_baseR": T_baseL_to_baseR.tolist(),
        "T_baseL_to_baseR_translation_mm": T_baseL_to_baseR[:3, 3].tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("T_baseL_to_baseR (left base → right base):")
    print(T_baseL_to_baseR)
    print(f"\nSaved → {args.output.resolve()}")


if __name__ == "__main__":
    main()
