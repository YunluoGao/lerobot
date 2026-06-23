"""Persist / load dual CRP ``z_floor_mm`` from ``HF_LEROBOT_CALIBRATION``."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

logger = logging.getLogger(__name__)

CRP_DUAL_Z_FLOOR_CALIB_FILENAME = "crp_dual_z_floor.json"


def default_z_floor_calib_path() -> Path:
    return HF_LEROBOT_CALIBRATION / CRP_DUAL_Z_FLOOR_CALIB_FILENAME


@dataclass(frozen=True)
class ZFloorCalibData:
    left_z_floor_mm: float
    right_z_floor_mm: float
    left_sampled_z_mm: float | None = None
    right_sampled_z_mm: float | None = None


def _round_mm(value: float) -> float:
    return round(float(value), 1)


def save_z_floor_calib(
    *,
    left_z_floor_mm: float,
    right_z_floor_mm: float,
    left_sampled_z_mm: float | None = None,
    right_sampled_z_mm: float | None = None,
    path: Path | None = None,
) -> Path:
    out_path = path or default_z_floor_calib_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "left_z_floor_mm": _round_mm(left_z_floor_mm),
        "right_z_floor_mm": _round_mm(right_z_floor_mm),
        "left_sampled_z_mm": _round_mm(left_sampled_z_mm) if left_sampled_z_mm is not None else None,
        "right_sampled_z_mm": _round_mm(right_sampled_z_mm) if right_sampled_z_mm is not None else None,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved Z floor calibration to %s", out_path)
    return out_path


def load_z_floor_calib(path: Path | None = None) -> ZFloorCalibData | None:
    p = path or default_z_floor_calib_path()
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read Z floor calibration %s: %s", p, exc)
        return None
    if not isinstance(raw, dict):
        logger.warning("Invalid Z floor calibration (not a JSON object): %s", p)
        return None
    try:
        return ZFloorCalibData(
            left_z_floor_mm=_round_mm(raw["left_z_floor_mm"]),
            right_z_floor_mm=_round_mm(raw["right_z_floor_mm"]),
            left_sampled_z_mm=(
                _round_mm(raw["left_sampled_z_mm"]) if raw.get("left_sampled_z_mm") is not None else None
            ),
            right_sampled_z_mm=(
                _round_mm(raw["right_sampled_z_mm"]) if raw.get("right_sampled_z_mm") is not None else None
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("Invalid Z floor calibration fields in %s: %s", p, exc)
        return None


class DualZFloorCfg(Protocol):
    left: Any
    right: Any
    use_z_floor_calib: bool


def apply_z_floor_calib(cfg: DualZFloorCfg, *, path: Path | None = None) -> bool:
    """Override ``cfg.left/right.z_floor_mm`` when the calib file exists (if enabled)."""
    if not cfg.use_z_floor_calib:
        return False
    calib_path = path or default_z_floor_calib_path()
    data = load_z_floor_calib(calib_path)
    if data is None:
        return False
    cfg.left.z_floor_mm = data.left_z_floor_mm
    cfg.right.z_floor_mm = data.right_z_floor_mm
    logger.debug(
        "Loaded Z floor from %s: left=%.1f mm, right=%.1f mm",
        calib_path,
        data.left_z_floor_mm,
        data.right_z_floor_mm,
    )
    return True
