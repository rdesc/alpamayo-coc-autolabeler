#!/usr/bin/env python3
"""Generate rule-based ego meta-actions for the full PAI-AV dataset.

Two steps, runnable together or separately:

1. ``download``: fetch every ``labels/egomotion/egomotion.chunk_*.zip`` file
   (optionally restricted to a split, since chunks are split-pure -- see
   ``--split``) from the ``nvidia/PhysicalAI-Autonomous-Vehicles`` HF dataset
   repo into ``<data-dir>/labels/egomotion/``. This is the only feature
   needed for ego-only (``all_ego``, no ``--use_lane``) meta-action
   generation -- no video/lidar/radar/map data required.

   The full dataset is ~3146 chunks x ~35 MB = roughly 100+ GB, so this can
   take a long time; downloads are resumable (re-running skips files whose
   size already matches HF's), and safe to run with high --num-workers since
   each file is a separate HTTP request via huggingface_hub.

2. ``run``: invoke the repo's existing ``meta_action.data_labeling`` entry
   point (unmodified) against the downloaded ``data_dir``, generating
   ``final_outputs/<clip_id>.txt`` meta-action files for every clip found.
   No lane-level meta-actions are requested by default, since PAI-AV has no
   map/lane-graph data behind trajdata's ``--use_lane`` path (confirmed:
   ``cache_map``/``cache_maps`` are no-ops in trajdata's PAI backend).

Usage:
    # Download everything, then run meta-action generation over all of it.
    python scripts/generate_pai_meta_actions_full.py all \\
        --data-dir /path/to/pai_data \\
        --cache-dir /path/to/trajdata_cache \\
        --save-dir /path/to/meta_action_out \\
        --num-workers 32

    # Just one split, download only.
    python scripts/generate_pai_meta_actions_full.py download \\
        --data-dir /path/to/pai_data --split train --num-workers 16

    # Meta-action generation only (data already downloaded).
    python scripts/generate_pai_meta_actions_full.py run \\
        --data-dir /path/to/pai_data --cache-dir /path/to/trajdata_cache \\
        --save-dir /path/to/meta_action_out --num-workers 32
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ID = "nvidia/PhysicalAI-Autonomous-Vehicles"
CLIP_INDEX_FILENAME = "clip_index.parquet"


def get_target_chunks(
    clip_index_path: Path, split: str | None, clip_ids: list[str] | None = None
) -> list[int]:
    """Return the sorted list of chunk ids to download.

    Chunks are split-pure (verified against the live clip_index.parquet: no
    chunk mixes train/val/test), so filtering by split at the chunk level is
    exact, not approximate. When ``clip_ids`` is given, returns only the
    chunks that actually contain one of those clips (each chunk holds ~100
    clips, so a small clip subset still needs most chunks unless the clips
    happen to cluster).
    """
    import pandas as pd

    idx = pd.read_parquet(clip_index_path)
    if clip_ids is not None:
        missing = [c for c in clip_ids if c not in idx.index]
        if missing:
            print(
                f"[warn] {len(missing)}/{len(clip_ids)} clip ids not found in clip_index.parquet "
                f"(first few: {missing[:5]})",
                file=sys.stderr,
            )
        idx = idx.loc[idx.index.isin(clip_ids)]
    elif split is not None:
        idx = idx[idx["split"] == split]
    return sorted(int(c) for c in idx["chunk"].unique())


def download_chunk(repo_id: str, chunk_id: int, dst_dir: Path) -> tuple[int, bool, str]:
    """Download one egomotion chunk zip. Returns (chunk_id, ok, message)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    fname = f"egomotion.chunk_{chunk_id:04d}.zip"
    remote_path = f"labels/egomotion/{fname}"
    dst_path = dst_dir / fname
    try:
        cached_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=remote_path)
    except EntryNotFoundError:
        return chunk_id, False, "not_found_on_hub"
    except Exception as exc:  # noqa: BLE001 - report and let caller continue the batch
        return chunk_id, False, f"error:{exc}"

    if not dst_path.exists() or dst_path.stat().st_size != Path(cached_path).stat().st_size:
        shutil.copy(cached_path, dst_path)
    return chunk_id, True, "ok"


def cmd_download(args: argparse.Namespace) -> int:
    from huggingface_hub import hf_hub_download

    clip_index_local = hf_hub_download(
        repo_id=args.repo_id, repo_type="dataset", filename=CLIP_INDEX_FILENAME
    )
    clip_ids = None
    if getattr(args, "clip_list", None) is not None:
        clip_ids = [
            line.strip() for line in Path(args.clip_list).read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    chunks = get_target_chunks(Path(clip_index_local), args.split, clip_ids)
    if args.max_chunks is not None:
        chunks = chunks[: args.max_chunks]
    label = f"clip_list={args.clip_list}" if clip_ids is not None else f"split={args.split or 'all'}"
    print(f"Downloading {len(chunks)} egomotion chunk(s) ({label})", file=sys.stderr)

    dst_dir = args.data_dir / "labels" / "egomotion"
    dst_dir.mkdir(parents=True, exist_ok=True)

    ok_count = 0
    fail_count = 0
    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {
            executor.submit(download_chunk, args.repo_id, chunk_id, dst_dir): chunk_id
            for chunk_id in chunks
        }
        for i, future in enumerate(as_completed(futures), start=1):
            chunk_id, ok, message = future.result()
            if ok:
                ok_count += 1
            else:
                fail_count += 1
                print(f"[warn] chunk {chunk_id:04d} failed: {message}", file=sys.stderr)
            if i % 50 == 0 or i == len(chunks):
                print(f"  {i}/{len(chunks)} chunks processed (ok={ok_count}, failed={fail_count})", file=sys.stderr)

    print(f"Done. ok={ok_count} failed={fail_count} dst={dst_dir}", file=sys.stderr)
    return 0 if fail_count == 0 else 1


def cmd_run(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        "-m",
        "meta_action.data_labeling",
        "--dataset_name",
        "pai",
        "--meta_action_names",
        "all_ego",
        "--data_dir",
        str(args.data_dir),
        "--cache_dir",
        str(args.cache_dir),
        "--save_dir",
        str(args.save_dir),
        "--num_workers",
        str(args.num_workers),
    ]
    if args.scene_list is not None:
        cmd.extend(["--scene_list", str(args.scene_list)])
    print("Running:", " ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd, cwd=str(Path(__file__).resolve().parents[1]))


def cmd_all(args: argparse.Namespace) -> int:
    if getattr(args, "clip_list", None) is not None and args.scene_list is None:
        args.scene_list = args.clip_list
    rc = cmd_download(args)
    if rc != 0:
        print("Download reported failures; continuing to run anyway.", file=sys.stderr)
    return cmd_run(args)


def add_common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="Root dir for trajdata parquet inputs (labels/egomotion/*.zip)."
    )
    parser.add_argument("--repo-id", default=REPO_ID, help="HF dataset repo id.")
    parser.add_argument("--num-workers", type=int, default=16, help="Parallel download / trajdata worker count.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_download = subparsers.add_parser("download", help="Download all egomotion chunk zips.")
    add_common_data_args(p_download)
    p_download.add_argument(
        "--split", choices=("train", "val", "test"), default=None, help="Restrict to one split (default: all)."
    )
    p_download.add_argument(
        "--clip-list",
        type=Path,
        default=None,
        help="Optional file of clip ids (one per line). Downloads only the chunks containing "
        "these clips, instead of --split. Mutually exclusive with --split in practice (--split "
        "is ignored when set).",
    )
    p_download.add_argument("--max-chunks", type=int, default=None, help="Limit to first N chunks (for testing).")
    p_download.set_defaults(func=cmd_download)

    p_run = subparsers.add_parser("run", help="Run meta_action.data_labeling over downloaded data.")
    add_common_data_args(p_run)
    p_run.add_argument("--cache-dir", type=Path, required=True, help="Trajdata cache directory.")
    p_run.add_argument("--save-dir", type=Path, required=True, help="Output dir for meta-action results.")
    p_run.add_argument("--scene-list", type=Path, default=None, help="Optional clip id allowlist file.")
    p_run.set_defaults(func=cmd_run)

    p_all = subparsers.add_parser("all", help="Download then run.")
    add_common_data_args(p_all)
    p_all.add_argument("--split", choices=("train", "val", "test"), default=None)
    p_all.add_argument("--clip-list", type=Path, default=None, help="Same file used for both download filtering and the run's --scene-list, unless --scene-list is also given.")
    p_all.add_argument("--max-chunks", type=int, default=None)
    p_all.add_argument("--cache-dir", type=Path, required=True)
    p_all.add_argument("--save-dir", type=Path, required=True)
    p_all.add_argument("--scene-list", type=Path, default=None)
    p_all.set_defaults(func=cmd_all)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
