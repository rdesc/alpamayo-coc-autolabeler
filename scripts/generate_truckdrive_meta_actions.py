#!/usr/bin/env python3
"""Generate rule-based ego meta-actions for the TruckDrive dataset.

TruckDrive has no trajdata backend and no map/lane-graph data (mirroring the
situation on PAI-AV -- see docs), so this bypasses
``meta_action.data_labeling``'s trajdata ``UnifiedDataset`` path entirely:
it reads each scene's ``poses/gt_trajectory.txt`` directly
(``meta_action.utils.truckdrive.pose_loader``), builds the ego-only kinematic
tensors the classifiers expect, and constructs a ``TemporalScenario`` without
ever touching trajdata (``meta_action.utils.truckdrive.scenario_adapter``).
Ego-only, no ``--use_lane`` equivalent -- TruckDrive has no map/lane-graph
feature to enable it with.

Output format is identical to ``meta_action.data_labeling``'s
(``final_outputs/<scene_id>.txt``, ``Longitudinal``/``Lateral`` categories
only), so downstream tools (``MetaActionLoader``,
``scripts/coc_meta_action_consistency.py``) work unmodified -- just point
``--meta-action-dir`` at this script's ``final_outputs/``.

Usage:
    python scripts/generate_truckdrive_meta_actions.py \\
        --data-root /path/to/TruckDrivePublic \\
        --save-dir /path/to/truckdrive_meta_action_out \\
        --num-workers 16

    # Restrict to the devkit's official split:
    python scripts/generate_truckdrive_meta_actions.py \\
        --data-root /path/to/TruckDrivePublic \\
        --split-metainfo /path/to/TruckDrivePublic/metainfo.json --split train \\
        --save-dir /path/to/truckdrive_meta_action_out
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Sequence

import tqdm

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import meta_action.utils.io as io_utils  # noqa: E402
from meta_action import post_processing  # noqa: E402
from meta_action.data_labeling import get_all_ego_meta_action_names, save_result_clip  # noqa: E402
from meta_action.data_structures.ego_meta_action_wrapper import META_ACTION_MAPPING  # noqa: E402
from meta_action.utils.truckdrive.pose_loader import (  # noqa: E402
    TruckDrivePoses,
    build_ego_agent_trajdata,
)
from meta_action.utils.truckdrive.scenario_adapter import build_truckdrive_scenario  # noqa: E402

logger = logging.getLogger(__name__)

_METAINFO_TRAIN_KEYS = (
    "sequentially_labelled_training_scenes",
    "non_sequentially_labelled_training_scenes",
    "unlabelled_training_scenes",
)


def scenes_from_metainfo(path: str, split: str) -> List[str]:
    """Resolve scene IDs for ``split`` from the devkit's official metainfo.json."""
    with open(path, encoding="utf-8") as f:
        meta = json.load(f)
    if split == "train":
        ids = [s for k in _METAINFO_TRAIN_KEYS for s in meta[k]]
    elif split == "val":
        ids = list(meta["validation_scenes"])
    elif split == "test":
        ids = list(meta["test_scenes"])
    else:
        raise ValueError(f"split={split!r} invalid (use 'train'/'val'/'test')")
    return sorted(set(ids))


def discover_scenes(data_root: Path) -> List[str]:
    return sorted(p.name for p in data_root.iterdir() if p.is_dir() and p.name.startswith("scene_"))


def process_scene(
    scene_id: str,
    data_root: Path,
    pose_file: str,
    save_root: str,
    meta_action_classes: Sequence,
) -> str:
    """Parse one scene's poses and write its meta-action labels."""
    pose_path = data_root / scene_id / pose_file
    text = pose_path.read_text(encoding="utf-8")
    poses = TruckDrivePoses(text)
    agent_trajdata = build_ego_agent_trajdata(poses)
    scenario = build_truckdrive_scenario(scene_id, agent_trajdata)

    results = []
    for meta_action in meta_action_classes:
        results += scenario.get_tag_motions(meta_action)

    save_file = os.path.join(save_root, f"{scene_id}.json")
    save_result_clip(save_file, results)
    return scene_id


def create_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate ego meta-actions for TruckDrive scenes (no trajdata, no maps).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Root dir with scene_* subdirectories.")
    parser.add_argument(
        "--pose-file", type=str, default="poses/gt_trajectory.txt", help="Pose file relative to each scene dir."
    )
    parser.add_argument("--save-dir", type=Path, required=True, help="Output dir for meta-action results.")
    parser.add_argument("--num-workers", type=int, default=16, help="Thread pool size.")
    parser.add_argument("--scene-list", type=Path, default=None, help="Optional explicit scene id allowlist file.")
    parser.add_argument(
        "--split-metainfo", type=Path, default=None, help="Optional devkit metainfo.json for official split selection."
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default=None)
    parser.add_argument(
        "--meta-action-names",
        type=str,
        nargs="+",
        default=["all_ego"],
        help="Meta-action names to compute. Use 'all_ego' for the default ego set (no lane/map data available).",
    )
    return parser


def main() -> None:
    args = create_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    if args.split_metainfo is not None:
        if args.scene_list is not None:
            raise ValueError("pass either --scene-list or --split-metainfo, not both")
        if args.split is None:
            raise ValueError("--split-metainfo requires --split")
        scene_ids = scenes_from_metainfo(str(args.split_metainfo), args.split)
        available = set(discover_scenes(args.data_root))
        missing = [s for s in scene_ids if s not in available]
        scene_ids = [s for s in scene_ids if s in available]
        if missing:
            logger.info(
                "%d official '%s' scenes absent from %s; using %d",
                len(missing), args.split, args.data_root, len(scene_ids),
            )
    elif args.scene_list is not None:
        scene_ids = Path(args.scene_list).read_text(encoding="utf-8").splitlines()
        scene_ids = [s.strip() for s in scene_ids if s.strip()]
    else:
        scene_ids = discover_scenes(args.data_root)

    logger.info("total number of scenes: %d", len(scene_ids))

    if args.meta_action_names[0] == "all_ego":
        meta_action_names = get_all_ego_meta_action_names(use_lane=False)
    else:
        meta_action_names = args.meta_action_names
    meta_action_classes = [META_ACTION_MAPPING[name] for name in meta_action_names]
    logger.info("meta_action_names: %s", meta_action_names)

    save_root = os.path.join(str(args.save_dir), "tmp", "raw_results")
    post_save_root = os.path.join(str(args.save_dir), "final_outputs")
    io_utils.mkdir_if_missing(save_root)

    num_workers = min(args.num_workers, max(1, len(scene_ids)))
    n_ok = 0
    n_failed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                process_scene, scene_id, args.data_root, args.pose_file, save_root, meta_action_classes
            ): scene_id
            for scene_id in scene_ids
        }
        for future in tqdm.tqdm(as_completed(futures), total=len(scene_ids)):
            scene_id = futures[future]
            try:
                future.result()
                n_ok += 1
            except Exception:
                logger.exception("[generate_truckdrive_meta_actions] failed on scene %s", scene_id)
                n_failed += 1

    logger.info("processed %d scenes ok, %d failed", n_ok, n_failed)

    post_processing.process_batch(
        meta_action_dir=save_root,
        save_dir=post_save_root,
        num_workers=num_workers,
    )


if __name__ == "__main__":
    main()
