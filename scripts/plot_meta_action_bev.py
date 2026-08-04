#!/usr/bin/env python3
"""Plot a bird's-eye-view (BEV) ego trajectory colored by rule-based meta-action.

Loads one clip's meta-action json (produced by `meta_action.data_labeling` /
`scripts/generate_pai_meta_actions_full.py run`), re-derives the ego (x, y)
trajectory for that same clip via trajdata (same code path used to generate
the labels: `get_trajdata_dataset` + `get_scene_batch_from_scene_id_ts` +
`TemporalScenario`), and plots the trajectory colored by longitudinal
meta-action, with lateral meta-action spans annotated separately.

Usage:
    python scripts/plot_meta_action_bev.py \\
        --clip-id <clip_id> \\
        --meta-action-dir /home/rod/datasets/pai_av_ood/meta_action_out \\
        --data-dir /home/rod/datasets/pai_av_ood \\
        --cache-dir /home/rod/datasets/pai_av_ood/trajdata_cache \\
        --out /tmp/bev.png
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

LONGITUDINAL_CLASSES = {
    "GentleAcceleration",
    "StrongAcceleration",
    "GentleDeceleration",
    "StrongDeceleration",
    "MaintainSpeed",
    "Stop",
    "Reverse",
}
LATERAL_CLASSES = {
    "GoStraight",
    "SteerLeft",
    "SteerRight",
    "SharpSteerLeft",
    "SharpSteerRight",
    "ReverseLeft",
    "ReverseRight",
}

_CHUNK_RE = re.compile(r"^(\w+) - Agent:<?(\w+)>?, Start:(\d+), End:(\d+)$")


def parse_meta_action_json(path: Path) -> list[dict]:
    """Parse a `<clip_id>.txt` meta-action file into structured chunks."""
    raw = path.read_text(encoding="utf-8")
    chunks = []
    for entry in raw.splitlines():
        entry = entry.strip()
        if not entry:
            continue
        m = _CHUNK_RE.match(entry)
        if not m:
            print(f"[warn] could not parse entry: {entry!r}", file=sys.stderr)
            continue
        label, agent, start_ts, end_ts = m.groups()
        chunks.append(
            {"label": label, "agent": agent, "start_ts": int(start_ts), "end_ts": int(end_ts)}
        )
    return chunks


def get_ego_xy(clip_id: str, data_dir: Path, cache_dir: Path, num_workers: int = 4):
    """Re-derive the ego (x, y) trajectory for one clip via trajdata."""
    from meta_action.data_structures.scenario import TemporalScenario
    from meta_action.utils.constant import DELTA_TIMESTAMP, HISTORY_SEC
    from meta_action.utils.trajdata.dataloader import (
        get_scene_batch_from_scene_id_ts,
        get_scene_ts_idx_map,
        get_trajdata_dataset,
    )

    dataset = get_trajdata_dataset(
        dataset_name="pai",
        data_dir=str(data_dir),
        cache_dir=str(cache_dir),
        num_workers=num_workers,
        incl_vector_map=False,
    )
    scene_ts_idx_map = get_scene_ts_idx_map(dataset)

    if clip_id + "_0" in scene_ts_idx_map:
        scene_batch = get_scene_batch_from_scene_id_ts(clip_id + "_0", dataset, scene_ts_idx_map)
    else:
        start_frames = int(HISTORY_SEC / DELTA_TIMESTAMP)
        scene_batch = get_scene_batch_from_scene_id_ts(
            clip_id + f"_{start_frames}", dataset, scene_ts_idx_map
        )

    scenario = TemporalScenario(clip_id=clip_id, scene_batch_data=scene_batch, use_lane=False)
    # agent_trajdata is keyed the same way as meta_action/utils/trajdata/agents.py's get_agent_data.
    agent_names = scenario.all_agents_names
    ego_idx = list(agent_names).index("ego")
    ego_xyh = scenario.agent_trajdata["agent_xyh"][ego_idx]  # (T, 3): x, y, heading
    xy = ego_xyh[:, :2]
    try:
        xy = xy.numpy()
    except AttributeError:
        pass
    return xy


def plot_bev(xy, chunks: list[dict], clip_id: str, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    lon_chunks = [c for c in chunks if c["label"] in LONGITUDINAL_CLASSES]
    lat_chunks = [c for c in chunks if c["label"] in LATERAL_CLASSES]

    lon_labels = sorted({c["label"] for c in lon_chunks})
    cmap = plt.get_cmap("tab10")
    color_map = {label: cmap(i % 10) for i, label in enumerate(lon_labels)}

    fig, ax = plt.subplots(figsize=(8, 8))

    # Default: whole trajectory in light gray (covers any timestep not tagged).
    ax.plot(xy[:, 0], xy[:, 1], color="lightgray", linewidth=1.5, zorder=1)

    for c in lon_chunks:
        seg = xy[c["start_ts"] : c["end_ts"] + 1]
        if len(seg) == 0:
            continue
        ax.plot(
            seg[:, 0], seg[:, 1], color=color_map[c["label"]], linewidth=3.0, zorder=2,
        )

    # Mark onset of every lateral chunk with a labeled marker.
    for c in lat_chunks:
        if c["label"] == "GoStraight":
            continue
        idx = min(c["start_ts"], len(xy) - 1)
        ax.scatter(xy[idx, 0], xy[idx, 1], marker="x", s=90, color="black", zorder=3)
        ax.annotate(
            f"{c['label']}\n[{c['start_ts']}-{c['end_ts']}]",
            (xy[idx, 0], xy[idx, 1]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )

    ax.scatter(xy[0, 0], xy[0, 1], marker="o", s=60, color="green", zorder=4, label="start")
    ax.scatter(xy[-1, 0], xy[-1, 1], marker="s", s=60, color="red", zorder=4, label="end")

    legend_handles = [
        Line2D([0], [0], color=color_map[label], lw=3, label=label) for label in lon_labels
    ]
    legend_handles.append(Line2D([0], [0], marker="o", color="green", lw=0, label="start"))
    legend_handles.append(Line2D([0], [0], marker="s", color="red", lw=0, label="end"))
    ax.legend(handles=legend_handles, loc="best", fontsize=8)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Ego BEV trajectory — clip {clip_id}")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Wrote {out_path}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--meta-action-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)

    meta_action_path = args.meta_action_dir / "final_outputs" / f"{args.clip_id}.txt"
    chunks = parse_meta_action_json(meta_action_path)
    print(f"Loaded {len(chunks)} meta-action chunks for clip {args.clip_id}", file=sys.stderr)
    for c in chunks:
        print(f"  {c['label']}({c['agent']} at {c['start_ts']}-{c['end_ts']})", file=sys.stderr)

    xy = get_ego_xy(args.clip_id, args.data_dir, args.cache_dir, args.num_workers)
    plot_bev(xy, chunks, args.clip_id, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
