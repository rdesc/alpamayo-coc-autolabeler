#!/usr/bin/env python3
"""Standalone reasoning-action (CoC vs. meta-action) consistency check.

Prototype for a reasoning-action-consistency reward (see Alpamayo-R1,
arXiv:2511.00088, Sec 5.3/6.3). This reuses the existing lateral
meta-action-vs-CoC comparison logic from
``coc_labeling.agents.vlm.coc_agent`` (built for the CoC repair pass) and
runs it as a standalone offline check across already-generated CoC
autolabeler outputs (``cot_*.yaml``) against ground-truth rule-based
meta-actions for the same clips, instead of triggering a repair call.

This is lateral-only, matching the scope of the existing repair logic.
Longitudinal (accel/decel/stop) consistency is not covered.

Usage:
    python scripts/coc_meta_action_consistency.py \\
        --coc-result-dir /path/to/coc_labeling_experiment_dir \\
        --meta-action-dir /path/to/meta_action/final_outputs \\
        --fps 10 \\
        --timestamp-units micros_relative

``--timestamp-units`` controls how ``event_start_timestamp`` (as stored in
the saved ``cot_*.yaml``) is converted into a meta-action frame index:

- ``micros_relative``: timestamp is microseconds relative to the clip's own
  start (matches the "rel_ts" style pipeline config); frame = round(ts *
  fps / 1e6).
- ``frame_index``: timestamp already IS a frame index (e.g. rel_ts configs
  that store a 30fps video frame number); frame is rescaled from
  ``--source-fps`` to ``--fps``.
- ``full_clip``: ignore the timestamp and run against the full per-frame
  meta-action timeline for the clip (matches MetaActionLoader's
  event_start_frame=None mode). Use this if you are unsure how timestamps
  align to frames -- it is exact but not centered on the labeled event.

If your pipeline uses absolute clip-start-relative microseconds derived
from trajdata (``get_clip_timing_info``), that requires instantiating a
full trajdata ``VectorLoader`` and is out of scope for this standalone
script; use ``full_clip`` mode or wire in exact timing separately.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from coc_labeling.data_loader.meta_action_loader import MetaActionLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "coc_validation_stage"))
from common import discover_coc_yaml_files, parse_coc_yaml  # noqa: E402

import re  # noqa: E402

# --- Inlined from coc_labeling.agents.vlm.coc_agent.VLMCoCAgent -------------
# Importing that module drags in the full VLM/openai client stack just to
# reach these pure, self-contained functions (no `self` state is touched
# other than calling each other), so they are duplicated here verbatim.
# Keep in sync with src/coc_labeling/agents/vlm/coc_agent.py if that logic
# changes.


def _normalize_lane_label(label: str) -> str:
    normalized = re.sub(r"[^a-z_ ]", "", label.strip().lower()).replace(" ", "_")
    mapping = {
        "left_lane_change": "left_lane_change",
        "right_lane_change": "right_lane_change",
        "slightly_shift_left": "slightly_shift_left",
        "slightly_shift_right": "slightly_shift_right",
    }
    return mapping.get(normalized, "")


def _parse_lateral_from_effect_text(effect_text: str) -> tuple[str, str]:
    """Return predicted lateral decision type and direction from output text."""
    text = effect_text.lower()
    has_left = " left" in f" {text}" or "left " in text
    has_right = " right" in f" {text}" or "right " in text
    direction = ""
    if has_left and not has_right:
        direction = "left"
    elif has_right and not has_left:
        direction = "right"

    lane_change_patterns = ("lane change", "change lane", "change lanes")
    nudge_patterns = ("nudge", "leftward", "rightward")
    if any(pattern in text for pattern in lane_change_patterns):
        return "lane_change", direction
    if any(pattern in text for pattern in nudge_patterns):
        return "nudge", direction
    if "keep lane" in text:
        return "keep_lane", direction
    if "turn" in text:
        return "turn", direction
    return "unknown", direction


def _extract_lateral_prior(data: dict[str, Any]) -> dict[str, Any]:
    """Build onset-based lane-change/nudge prior from meta-action timeline."""
    all_meta_actions = data.get("all_meta_actions")
    all_ts = data.get("all_ts")
    if not isinstance(all_meta_actions, list) or not isinstance(all_ts, list):
        return {
            "has_prior": False,
            "expected_type": "",
            "expected_direction": "",
            "summary": "No structured all_meta_actions/all_ts provided.",
        }
    if len(all_meta_actions) != len(all_ts) or not all_meta_actions:
        return {
            "has_prior": False,
            "expected_type": "",
            "expected_direction": "",
            "summary": "Meta-action timeline is empty or length-mismatched.",
        }

    def lane_token_at(idx: int) -> tuple[int, str] | None:
        """Return normalized lane token for one original sampled meta-action."""
        action = all_meta_actions[idx]
        if not isinstance(action, dict):
            return None
        lane_label = action.get("Lane")
        if not isinstance(lane_label, str):
            return None
        lane_token = _normalize_lane_label(lane_label)
        if not lane_token:
            return None
        ts = all_ts[idx]
        if not isinstance(ts, int):
            return None
        return ts, lane_token

    original_ts = sorted({ts for ts in all_ts if isinstance(ts, int)})
    min_step = 1
    if len(original_ts) >= 2:
        deltas = [b - a for a, b in zip(original_ts, original_ts[1:]) if b - a > 0]
        if deltas:
            min_step = min(deltas)

    timeline: list[tuple[int, str]] = []
    for idx in range(len(all_meta_actions)):
        token_info = lane_token_at(idx)
        if token_info is not None:
            timeline.append(token_info)

    if not timeline:
        return {
            "has_prior": False,
            "expected_type": "",
            "expected_direction": "",
            "summary": "No lane-change/nudge token found in meta actions.",
        }

    near_window = 4 * min_step

    lane_change_onset: dict[str, int | None] = {"left": None, "right": None}
    for direction, token in (
        ("left", "left_lane_change"),
        ("right", "right_lane_change"),
    ):
        for idx in range(len(all_meta_actions) - 1):
            token_info0 = lane_token_at(idx)
            token_info1 = lane_token_at(idx + 1)
            if token_info0 is None or token_info1 is None:
                continue
            ts0, tok0 = token_info0
            ts1, tok1 = token_info1
            if tok0 == token and tok1 == token and 0 < (ts1 - ts0) <= (2 * min_step):
                lane_change_onset[direction] = ts0
                break

    nudge_onset: dict[str, int | None] = {"left": None, "right": None}
    for ts, token in timeline:
        if token == "slightly_shift_left" and nudge_onset["left"] is None:
            nudge_onset["left"] = ts
        if token == "slightly_shift_right" and nudge_onset["right"] is None:
            nudge_onset["right"] = ts

    def pick_direction(
        onset_by_dir: dict[str, int | None],
    ) -> tuple[str, int | None]:
        candidates: list[tuple[str, int]] = [
            (direction, onset) for direction, onset in onset_by_dir.items() if onset is not None
        ]
        if not candidates:
            return "", None
        direction, onset = min(candidates, key=lambda item: item[1])
        return direction, onset

    lane_change_dir, lane_change_ts = pick_direction(lane_change_onset)
    nudge_dir, nudge_ts = pick_direction(nudge_onset)

    expected_type = ""
    expected_direction = ""
    expected_onset: int | None = None
    if lane_change_ts is not None and nudge_ts is None:
        expected_type = "lane_change"
        expected_direction = lane_change_dir
        expected_onset = lane_change_ts
    elif nudge_ts is not None and lane_change_ts is None:
        expected_type = "nudge"
        expected_direction = nudge_dir
        expected_onset = nudge_ts
    elif lane_change_ts is not None and nudge_ts is not None:
        lane_near = abs(lane_change_ts) <= near_window
        nudge_near = abs(nudge_ts) <= near_window
        if lane_near != nudge_near:
            if lane_near:
                expected_type = "lane_change"
                expected_direction = lane_change_dir
                expected_onset = lane_change_ts
            else:
                expected_type = "nudge"
                expected_direction = nudge_dir
                expected_onset = nudge_ts
        elif lane_change_ts <= nudge_ts:
            expected_type = "lane_change"
            expected_direction = lane_change_dir
            expected_onset = lane_change_ts
        else:
            expected_type = "nudge"
            expected_direction = nudge_dir
            expected_onset = nudge_ts

    lane_change_count = sum(
        1 for _, token in timeline if token in {"left_lane_change", "right_lane_change"}
    )
    nudge_count = sum(
        1 for _, token in timeline if token in {"slightly_shift_left", "slightly_shift_right"}
    )
    summary = (
        "Lane-prior summary: "
        f"lane_change_count={lane_change_count}, "
        f"lane_change_onset_left={lane_change_onset['left']}, "
        f"lane_change_onset_right={lane_change_onset['right']}, "
        f"nudge_count={nudge_count}, "
        f"nudge_onset_left={nudge_onset['left']}, "
        f"nudge_onset_right={nudge_onset['right']}, "
        f"near_window=abs(ts)<={near_window}. "
        f"Expected lateral decision={expected_type or 'none'} "
        f"direction={expected_direction or 'none'} "
        f"onset_ts={expected_onset if expected_onset is not None else 'none'}."
    )
    return {
        "has_prior": bool(expected_type),
        "expected_type": expected_type,
        "expected_direction": expected_direction,
        "expected_onset_ts": expected_onset,
        "summary": summary,
    }


def _should_trigger_meta_repair(effect_text: str, lateral_prior: dict[str, Any]) -> tuple[bool, str]:
    if not lateral_prior.get("has_prior"):
        return False, "No lane-change/nudge prior found."

    expected_type = str(lateral_prior.get("expected_type", ""))
    expected_direction = str(lateral_prior.get("expected_direction", ""))
    predicted_type, predicted_direction = _parse_lateral_from_effect_text(effect_text)

    if predicted_type == "keep_lane":
        return (
            True,
            "Output collapsed to Keep Lane despite detected lane-change/nudge prior.",
        )
    if predicted_type != expected_type:
        return (
            True,
            f"Output lateral type mismatch: predicted={predicted_type}, "
            f"expected={expected_type}.",
        )
    if expected_direction and predicted_direction != expected_direction:
        return (
            True,
            f"Output direction mismatch: predicted={predicted_direction or 'none'}, "
            f"expected={expected_direction}.",
        )
    return False, "Initial output is consistent with onset-based lateral prior."


# --- End inlined section ----------------------------------------------------


class _MetaActionConfig:
    """Minimal stand-in for the Hydra ``data_loader.meta_action`` config node."""

    def __init__(self, fps: float, num_total_frames: int) -> None:
        self.fps = fps
        self.hist_length_sec = 2.0
        self.fut_length_sec = 6.0
        self.time_interval = 0.5
        self.num_total_frames = num_total_frames
        self.convert2text = True
        self.add_ts_prefix = True
        self.debug = False


class _DataConfig:
    """Minimal stand-in for the Hydra ``data`` config node."""

    def __init__(self, meta_action_dir: str) -> None:
        self.meta_action_dir = meta_action_dir


def compute_event_start_frame(
    event_start_timestamp: int | None,
    *,
    timestamp_units: str,
    fps: float,
    source_fps: float,
) -> int | None:
    """Convert a saved event_start_timestamp into a meta-action frame index."""
    if timestamp_units == "full_clip":
        return None
    if event_start_timestamp is None:
        return None
    if timestamp_units == "micros_relative":
        return max(0, round(event_start_timestamp * fps / 1_000_000.0))
    if timestamp_units == "frame_index":
        return max(0, round(event_start_timestamp * fps / source_fps))
    raise ValueError(f"unknown timestamp_units: {timestamp_units}")


def load_coc_yaml_records(coc_result_dir: Path) -> list[dict[str, Any]]:
    """Load (clip_id, effect_text, event_start_timestamp) records from cot_*.yaml files."""
    records = []
    for yaml_path in discover_coc_yaml_files(coc_result_dir):
        record = parse_coc_yaml(yaml_path)
        if record is None:
            continue
        records.append(
            {
                "clip_id": record["clip_id"],
                "effect_text": record["effect_on_ego_behavior"],
                "event_start_timestamp": record.get("event_start_timestamp"),
                "event_start_frame": None,
                "source": str(yaml_path),
            }
        )
    return records


def load_reasoning_parquet_records(parquet_path: Path) -> list[dict[str, Any]]:
    """Load records from a PAI-AV reasoning parquet (e.g. ood_reasoning.parquet).

    Expected schema: index (or a ``clip_id`` column) is the clip id; an
    ``events`` column holds a JSON-encoded list of
    ``{event_start_frame, event_start_timestamp, coc}`` dicts per clip.
    """
    import json

    import pandas as pd

    df = pd.read_parquet(parquet_path)
    records = []
    for clip_id, row in df.iterrows():
        clip_id = row["clip_id"] if "clip_id" in df.columns else clip_id
        events = row["events"]
        if isinstance(events, str):
            events = json.loads(events)
        if not isinstance(events, list):
            continue
        for event in events:
            records.append(
                {
                    "clip_id": str(clip_id),
                    "effect_text": event.get("coc", ""),
                    "event_start_timestamp": event.get("event_start_timestamp"),
                    "event_start_frame": event.get("event_start_frame"),
                    "source": str(parquet_path),
                }
            )
    return records


def run(args: argparse.Namespace) -> int:
    if args.reasoning_parquet is not None:
        records = load_reasoning_parquet_records(args.reasoning_parquet)
        if not records:
            print(f"No events found in {args.reasoning_parquet}", file=sys.stderr)
            return 1
    else:
        records = load_coc_yaml_records(args.coc_result_dir)
        if not records:
            print(f"No cot_*.yaml files found under {args.coc_result_dir}", file=sys.stderr)
            return 1

    meta_action_config = _MetaActionConfig(fps=args.fps, num_total_frames=args.num_total_frames)
    data_config = _DataConfig(meta_action_dir=str(args.meta_action_dir))
    loader = MetaActionLoader(meta_action_config, data_config)

    trigger_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []

    for record in records:
        clip_id = record["clip_id"]
        effect_text = record["effect_text"]
        event_start_timestamp = record.get("event_start_timestamp")

        event_start_frame = record.get("event_start_frame")
        if event_start_frame is None:
            event_start_frame = compute_event_start_frame(
                event_start_timestamp,
                timestamp_units=args.timestamp_units,
                fps=args.fps,
                source_fps=args.source_fps,
            )

        meta_action_path = Path(args.meta_action_dir) / f"{clip_id}.txt"
        if not meta_action_path.exists():
            trigger_counts["missing_meta_action_file"] += 1
            continue

        try:
            meta_action_data = loader.load(clip_id, event_start_frame)
        except Exception as exc:  # noqa: BLE001 - report and continue over a batch
            trigger_counts["meta_action_load_error"] += 1
            print(f"[warn] failed to load meta actions for {clip_id}: {exc}", file=sys.stderr)
            continue

        lateral_prior = _extract_lateral_prior(
            {
                "all_meta_actions": meta_action_data["all_meta_actions"],
                "all_ts": meta_action_data["all_ts"],
            }
        )
        triggered, reason = _should_trigger_meta_repair(effect_text, lateral_prior)

        trigger_counts["mismatch" if triggered else "consistent"] += 1
        reason_counts[reason] += 1
        rows.append(
            {
                "clip_id": clip_id,
                "source": record["source"],
                "event_start_timestamp": event_start_timestamp,
                "event_start_frame": event_start_frame,
                "effect_on_ego_behavior": effect_text,
                "has_prior": lateral_prior.get("has_prior"),
                "expected_type": lateral_prior.get("expected_type"),
                "expected_direction": lateral_prior.get("expected_direction"),
                "mismatch": triggered,
                "reason": reason,
            }
        )

    total = trigger_counts["mismatch"] + trigger_counts["consistent"]
    print(f"\nScored {total} clips ({len(records)} events discovered).")
    for key in ("consistent", "mismatch", "missing_meta_action_file", "meta_action_load_error"):
        if trigger_counts[key]:
            print(f"  {key}: {trigger_counts[key]}")
    if total:
        mismatch_rate = trigger_counts["mismatch"] / total
        print(f"  mismatch rate: {mismatch_rate:.1%}")

    print("\nTrigger reasons:")
    for reason, count in reason_counts.most_common():
        print(f"  [{count:4d}] {reason}")

    if args.show_examples:
        mismatches = [r for r in rows if r["mismatch"]]
        print(f"\n--- {min(args.show_examples, len(mismatches))} example mismatches ---")
        for row in mismatches[: args.show_examples]:
            print(f"\nclip_id={row['clip_id']}  ts={row['event_start_timestamp']}")
            print(f"  CoC:      {row['effect_on_ego_behavior']}")
            print(f"  Expected: type={row['expected_type']} direction={row['expected_direction']}")
            print(f"  Reason:   {row['reason']}")

    if args.out_csv:
        import csv

        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {args.out_csv}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--coc-result-dir",
        type=Path,
        help="CoC autolabeler experiment dir containing <clip_id>/cot_<timestamp>.yaml files.",
    )
    source_group.add_argument(
        "--reasoning-parquet",
        type=Path,
        help="PAI-AV reasoning parquet (e.g. ood_reasoning.parquet) with clip_id index and an "
        "'events' column of JSON {event_start_frame, event_start_timestamp, coc} dicts.",
    )
    parser.add_argument(
        "--meta-action-dir",
        type=Path,
        required=True,
        help="Directory of rule-based meta-action <clip_id>.txt files "
        "(meta_action/post_processing.py final_outputs).",
    )
    parser.add_argument("--fps", type=float, default=10.0, help="Meta-action frame rate (default: 10).")
    parser.add_argument(
        "--num-total-frames",
        type=int,
        default=200,
        help="Total frames per clip in the meta-action timeline (default: 200, matches "
        "data_loader/default.yaml).",
    )
    parser.add_argument(
        "--timestamp-units",
        choices=("micros_relative", "frame_index", "full_clip"),
        default="full_clip",
        help="How to interpret event_start_timestamp in the saved yaml (default: full_clip, "
        "the only mode that needs no assumption about timestamp alignment).",
    )
    parser.add_argument(
        "--source-fps",
        type=float,
        default=30.0,
        help="Source fps of event_start_timestamp when --timestamp-units=frame_index (default: 30).",
    )
    parser.add_argument("--show-examples", type=int, default=5, help="Number of mismatch examples to print.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional path to write per-clip results as CSV.")
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
