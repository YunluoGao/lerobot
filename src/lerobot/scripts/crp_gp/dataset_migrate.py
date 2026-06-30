"""In-place migration for CRP dual-arm datasets: observation UI56 -> UI50 (keep UI57/58)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.io_utils import write_info
from lerobot.datasets.utils import DATA_DIR
from lerobot.scripts.crp_gp.config import ACTION_UI_KEYS, OBS_UI_KEYS
from lerobot.utils.constants import ACTION, OBS_STATE

logger = logging.getLogger(__name__)

_LEGACY_OBS_UI56_KEYS = ("left_ui56", "right_ui56")


def _state_name_index(names: list[str]) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(names)}


def migrate_obs_ui56_to_ui50(
    dataset: LeRobotDataset,
    *,
    copy_ui50_from_action: bool = True,
) -> LeRobotDataset:
    """Replace ``left_ui56``/``right_ui56`` in ``observation.state`` with UI50 (in-place).

    For legacy datasets, UI56 position feedback is replaced with UI50 open values.
    When ``copy_ui50_from_action`` is True (default), each frame uses the co-recorded
    ``action`` ``left_ui50``/``right_ui50`` (teleop command at record time). Recomputes
    ``meta/stats.json`` for numeric features afterward.

    Args:
        dataset: Existing CRP dual dataset with legacy UI56 keys in state.
        copy_ui50_from_action: If True, fill obs UI50 from action UI50 per row.

    Returns:
        The same dataset instance with updated files on disk.
    """
    state_feat = dataset.meta.features.get(OBS_STATE)
    if state_feat is None:
        raise ValueError(f"Dataset missing {OBS_STATE}")

    state_names: list[str] = list(state_feat.get("names") or [])
    action_names: list[str] = list(dataset.meta.features.get(ACTION, {}).get("names") or [])

    if "left_ui56" not in state_names:
        if all(k in state_names for k in OBS_UI_KEYS):
            logger.info("Dataset %s already uses obs UI50/57/58 schema; skipping.", dataset.repo_id)
            return dataset
        raise ValueError(
            f"Dataset {OBS_STATE}.names has neither legacy left_ui56 nor new {OBS_UI_KEYS}: {state_names}"
        )

    missing_legacy = [k for k in _LEGACY_OBS_UI56_KEYS if k not in state_names]
    if missing_legacy:
        raise ValueError(
            f"Expected legacy keys {_LEGACY_OBS_UI56_KEYS} in {OBS_STATE}.names; missing {missing_legacy}. "
            f"Current tail: {state_names[12:] if len(state_names) >= 12 else state_names}"
        )

    missing_action = [k for k in ACTION_UI_KEYS if k not in action_names]
    if copy_ui50_from_action and missing_action:
        raise ValueError(f"Dataset action missing {missing_action}; cannot copy UI50 into observation.state")

    state_idx = _state_name_index(state_names)
    action_idx = _state_name_index(action_names)
    ui56_to_ui50 = {
        state_idx["left_ui56"]: action_idx["left_ui50"],
        state_idx["right_ui56"]: action_idx["right_ui50"],
    }

    new_state_names = [
        (name.replace("_ui56", "_ui50") if name.endswith("_ui56") else name) for name in state_names
    ]
    if list(new_state_names[12:18]) != list(OBS_UI_KEYS):
        raise RuntimeError(
            f"Post-migration state tail {new_state_names[12:18]} != expected {list(OBS_UI_KEYS)}"
        )

    root = dataset.root
    data_dir = root / DATA_DIR
    logger.info("Migrating %s: obs UI56 -> UI50 in parquet under %s", dataset.repo_id, data_dir)

    for parquet_path in tqdm(sorted(data_dir.rglob("*.parquet")), desc="Migrating observation.state"):
        df = pd.read_parquet(parquet_path)
        if OBS_STATE not in df.columns:
            continue

        states = np.stack([np.asarray(row, dtype=np.float32) for row in df[OBS_STATE].to_numpy()])
        if copy_ui50_from_action:
            actions = np.stack([np.asarray(row, dtype=np.float32) for row in df[ACTION].to_numpy()])
            for state_i, action_i in ui56_to_ui50.items():
                states[:, state_i] = actions[:, action_i]

        df[OBS_STATE] = [states[i] for i in range(len(states))]
        df.to_parquet(parquet_path, index=False)

    dataset.meta.info.features[OBS_STATE]["names"] = new_state_names
    write_info(dataset.meta.info, root)

    from lerobot.datasets.dataset_tools import recompute_stats

    logger.info("Recomputing stats after UI50 migration...")
    recompute_stats(dataset, skip_image_video=True)

    logger.info("Migration complete: %s now uses obs %s", dataset.repo_id, list(OBS_UI_KEYS))
    return dataset
