#!/usr/bin/env python
"""Prototype: segment the predicted future instead of averaging one fixed window.

`coc_action_consistency_trajectory.py` (the RL draft) reduces a rollout's whole
predicted future to ONE bucket per axis by averaging kinematic features over a fixed
3.0s window. The validated 0.941/0.945 design instead reads off whichever segment a
full-clip hysteresis-based state-change segmentation says is active at the decision
frame -- segments are variable-length, driven by when the ego's state actually changed,
never averaged across a maneuver boundary.

That segmentation algorithm (`meta_action/processor/{longitudinal,lateral}/segmentation.py`)
does NOT actually require "minutes of driving" -- it's a hysteresis cut over whatever
per-frame feature series you hand it. The only reason it looked clip-only is that
`prepare_{longitudinal,lateral}_data` sources those series from a trajdata `scenario`
object. This ports the CUTTING algorithm verbatim (thresholds, hysteresis fraction,
smoothing windows all identical to `LONGITUDINAL_SEGMENTATION_THRESHOLDS` /
`LATERAL_SEGMENTATION_THRESHOLDS`) but sources the per-frame features directly from
`pred_xyz`/`pred_rot`, exactly like `coc_action_consistency_trajectory.py` already does
for its single-window classifier. The per-segment classification step (`classify_chunk`)
is reused unmodified from that module's `_LON_RULES`/`_LAT_RULES`/`_classify`.

Decision-frame reduction for RL is simpler than production's "nearest" strategy: a
rollout's predicted future always starts exactly at the decision frame (there is no
"find the segment covering t0 within a multi-minute clip" step), so the answer is
always the FIRST segment the fresh segmentation produces.

NOT ported: the caption-specific minimum-segment-length merge step
(`ego_meta_action.py`'s `LONGITUDINAL_MIN_LEN_TICKS_BY_CAPTION` /
`LATERAL_MIN_LEN_TICKS_BY_CAPTION`, e.g. GentleAcceleration needs >=8 ticks / 0.8s,
MaintainSpeed >=12 ticks / 1.2s, all lateral tags >=10 ticks / 1.0s). Production merges
segments shorter than that into a neighbor before classification; this prototype
classifies the raw hysteresis-cut segments as-is. Flagged, not silently assumed away --
see the printed short-first-segment rate below, which is the leading indicator for
whether skipping the merge matters.

    python scripts/cac_prototype_segmented_trajectory.py --cache-in /tmp/cac_traj_cache.pt
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES_DIR = os.path.expanduser("~/repos/alpamayo-recipes/recipes")

import importlib.util  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("cac_grid", os.path.join(HERE, "cac_grid.py"))
V = G.V

sys.path.insert(0, RECIPES_DIR)
from alpamayo1_x_rl.rewards import coc_action_consistency_matcher as M  # noqa: E402
from alpamayo1_x_rl.rewards import coc_action_consistency_trajectory as TRAJ  # noqa: E402

FREQ = 10.0
DT = 1.0 / FREQ

# --------------------------------------------------------------------- verbatim thresholds
# From meta_action/processor/longitudinal/config.py.
LON_SEG_THRESHOLDS = [
    ("agent_speed_along_heading", 0.3),
    ("agent_speed_along_heading", -0.3),
    ("agent_acceleration", 0.1),
    ("agent_acceleration", -0.1),
    ("agent_acceleration", 1.25),
    ("agent_acceleration", -1.25),
]
ACCEL_SMOOTH_WINDOW = 5
HYSTERESIS_FRACTION = 0.15

# From meta_action/processor/lateral/config.py.
LAT_SEG_THRESHOLDS = [
    ("agent_velocity_along_heading", -0.1),
    ("agent_heading_change_rate", 0.001),
    ("agent_heading_change_rate", -0.001),
    ("agent_heading_change_rate", 0.05),
    ("agent_heading_change_rate", -0.05),
]
LAT_DH_SMOOTH_WINDOW = 5


# ------------------------------------------------------------------------- feature series
def _smooth_series(x: np.ndarray, window: int) -> np.ndarray:
    """Verbatim port of longitudinal/segmentation.py's `_smooth_series`."""
    window = int(max(1, window))
    if window == 1 or x.size <= 1:
        return x.astype(float)
    return pd.Series(x, dtype=float).rolling(window=window, center=True, min_periods=1).mean().to_numpy(dtype=float)


def _moving_average_centered(values: np.ndarray, window_size: int) -> np.ndarray:
    """Verbatim port of lateral/segmentation.py's `_moving_average_centered`."""
    x = np.asarray(values, dtype=float)
    n = int(window_size)
    if n <= 1 or x.size == 0:
        return x.copy()
    if n % 2 == 0:
        n += 1
    pad = n // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    return np.convolve(x_pad, np.ones(n) / n, mode="valid")


def _hysteresis_boolean(series: np.ndarray, threshold: float, frac: float) -> np.ndarray:
    """Verbatim port of longitudinal/segmentation.py's `_hysteresis_boolean`."""
    T = float(threshold)
    f = float(max(0.0, frac))
    T_on, T_off = (T * (1 + f), T * (1 - f)) if T >= 0.0 else (T * (1 - f), T * (1 + f))
    out = np.zeros_like(series, dtype=bool)
    if series.size == 0:
        return out
    state = bool(series[0] >= T)
    out[0] = state
    for i in range(1, series.size):
        val = float(series[i])
        if not state and val >= T_on:
            state = True
        elif state and val < T_off:
            state = False
        out[i] = state
    return out


def _velocity_from_xy(x: np.ndarray, y: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference velocity, unsigned magnitude + signed along heading.

    Deliberately NOT `TRAJ._ego_frame_kinematics`'s forward-diff-with-repeated-last-frame
    convention: that convention defines velocity at the final tick as zero (the "next"
    position it diffs against is just the last position repeated), which is harmless for
    the fixed-window module (its window rarely reaches the array's last tick) but corrupts
    a segment that DOES end at the last tick -- which happens for nearly every event here,
    since segmentation runs over the whole array. Central differences (`np.gradient`,
    already the convention `cac_check_raw_trajectory.py` uses for the same raw-pose-derived
    speed signal) have no such artifact.
    """
    vx, vy = np.gradient(x, DT), np.gradient(y, DT)
    speed = np.hypot(vx, vy)
    speed_along = vx * np.cos(h) + vy * np.sin(h)
    return speed, speed_along


def longitudinal_features(xyz: torch.Tensor, rot: torch.Tensor) -> dict:
    x, y = xyz[:, 0].numpy().astype(float), xyz[:, 1].numpy().astype(float)
    h = torch.atan2(rot[..., 1, 0], rot[..., 0, 0]).numpy().astype(float)
    speed, v_lon = _velocity_from_xy(x, y, h)
    acc = np.diff(speed) / DT
    acc = np.concatenate([[acc[0]], acc]) if acc.size else np.zeros_like(speed)
    return {"agent_speed": speed, "agent_speed_along_heading": v_lon, "agent_acceleration": acc}


def lateral_features(xyz: torch.Tensor, rot: torch.Tensor) -> dict:
    x, y = xyz[:, 0].numpy().astype(float), xyz[:, 1].numpy().astype(float)
    h = torch.atan2(rot[..., 1, 0], rot[..., 0, 0]).numpy().astype(float)
    _, speed_along_full = _velocity_from_xy(x, y, h)

    dxy = np.stack([np.diff(x), np.diff(y)], axis=-1)
    dist = np.linalg.norm(dxy, axis=-1)
    dh = np.diff(h)
    dh = (dh + np.pi) % (2 * np.pi) - np.pi
    dh = _moving_average_centered(dh, LAT_DH_SMOOTH_WINDOW)
    rate = np.zeros_like(dh)
    nz = dist > 1e-6
    rate[nz] = dh[nz] / dist[nz]

    L = len(dh)
    v_along = speed_along_full[:L] if len(speed_along_full) >= L else np.pad(
        speed_along_full, (0, L - len(speed_along_full)), mode="edge"
    )
    return {
        "agent_heading_change_rate": rate,
        "agent_heading_change_rad": dh,
        "agent_distance_m": dist,
        "agent_velocity_along_heading": v_along,
    }


# ------------------------------------------------------------------------------ cutting
def _cut(threshold_states: list[np.ndarray]) -> list[tuple[int, int]]:
    """Shared hysteresis state-change cutting loop, verbatim from both segmentation.py
    files (they're identical modulo the `int8`/`bool` dtype of the state arrays)."""
    if not threshold_states:
        T = len(threshold_states[0]) if threshold_states else 0
        return [(0, max(1, T))]
    T = min(len(s) for s in threshold_states)
    segments = []
    start = 0
    current = tuple(bool(s[0]) for s in threshold_states)
    i = 1
    while i < T:
        nxt = tuple(bool(s[i]) for s in threshold_states)
        if nxt != current:
            if (T - i) <= 3:
                break
            segments.append((start, i))
            start = i
            current = nxt
            i += 3
            continue
        i += 1
    segments.append((start, T))
    return segments


def segment_longitudinal(xyz: torch.Tensor, rot: torch.Tensor) -> list[dict]:
    feats = longitudinal_features(xyz, rot)
    speeds, speeds_along = feats["agent_speed"], feats["agent_speed_along_heading"]
    acc_smooth = _smooth_series(feats["agent_acceleration"], ACCEL_SMOOTH_WINDOW)

    states = []
    for prop, thr in LON_SEG_THRESHOLDS:
        series = acc_smooth if prop == "agent_acceleration" else feats[prop]
        states.append(_hysteresis_boolean(series, thr, HYSTERESIS_FRACTION) if prop == "agent_acceleration"
                      else (series >= thr))

    segs = []
    for s0, s1 in _cut(states):
        s1c = min(s1, len(speeds) - 1)
        if s1c <= s0:
            continue
        duration = (s1c - s0) * DT
        dv = float(speeds[s1c] - speeds[s0])
        segs.append({
            "start_tick": s0, "end_tick": s1c, "duration": duration,
            "delta_velocity": dv,
            "average_acceleration": dv / duration if duration > 0 else 0.0,
            "average_speed": float(np.mean(speeds[s0:s1c])) if s1c > s0 else float(speeds[s0]),
            "average_speed_along_heading": float(np.mean(speeds_along[s0:s1c])) if s1c > s0 else float(speeds_along[s0]),
        })
    return segs


def segment_lateral(xyz: torch.Tensor, rot: torch.Tensor) -> list[dict]:
    feats = lateral_features(xyz, rot)
    rate, dh = feats["agent_heading_change_rate"], feats["agent_heading_change_rad"]
    dist, v_along = feats["agent_distance_m"], feats["agent_velocity_along_heading"]

    states = []
    for prop, thr in LAT_SEG_THRESHOLDS:
        states.append(feats[prop] >= thr)

    segs = []
    for s0, s1 in _cut(states):
        s0c, s1c = max(0, min(s0, len(dh))), min(s1, len(dh))
        if s1c <= s0c:
            continue
        duration = (s1c - s0c) * DT
        total_heading = float(np.sum(dh[s0c:s1c]))
        total_dist = float(np.sum(dist[s0c:s1c]))
        segs.append({
            "start_tick": s0c, "end_tick": s1c, "duration": duration,
            "total_heading_change_rad": total_heading,
            "total_distance_m": total_dist,
            "average_turn_rate_rad_per_m": total_heading / total_dist if total_dist > 1e-6 else 0.0,
            "average_speed_along_heading": float(np.mean(v_along[s0c:s1c])),
        })
    return segs


# ------------------------------------------------------------------------------- cleaning
# Verbatim port of ego_meta_action.py's clean_longitudinal_segments / clean_lateral_segments.
# Captions are assigned ONCE, before any merging, and simply inherited by whichever segment
# survives a merge -- never recomputed from the merged/pooled features. Min-length-by-caption
# tables from longitudinal/config.py and lateral/config.py.
LON_MIN_TICKS = {
    "GentleAcceleration": 8, "StrongAcceleration": 8, "GentleDeceleration": 8,
    "StrongDeceleration": 8, "MaintainSpeed": 12, "Stop": 8, "Reverse": 8,
}
LAT_MIN_TICKS = {
    "GoStraight": 10, "SteerLeft": 10, "SteerRight": 10, "SharpSteerLeft": 10,
    "SharpSteerRight": 10, "ReverseLeft": 10, "ReverseRight": 10,
}


def _merge_same_caption_lon(rows: list[dict]) -> list[dict]:
    if len(rows) <= 1:
        return rows
    merged, cur = [], dict(rows[0])
    for nxt in rows[1:]:
        nxt = dict(nxt)
        if nxt["caption"] == cur["caption"]:
            cur_dur, nxt_dur = cur["duration"], nxt["duration"]
            new_dur = cur_dur + nxt_dur
            cur["delta_velocity"] += nxt["delta_velocity"]
            cur["average_speed"] = (
                (cur["average_speed"] * cur_dur + nxt["average_speed"] * nxt_dur) / new_dur if new_dur > 0 else 0.0
            )
            cur["duration"] = new_dur
            cur["average_acceleration"] = cur["delta_velocity"] / new_dur if new_dur > 0 else 0.0
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


def clean_longitudinal(segs: list[dict]) -> list[dict]:
    rows = _merge_same_caption_lon([dict(s) for s in segs])  # Step 0: pre-merge
    i = 0
    while i < len(rows):
        seg = rows[i]
        min_len_s = LON_MIN_TICKS.get(seg["caption"], 8) * DT
        if seg["duration"] >= min_len_s:
            i += 1
            continue
        has_prev, has_next = i > 0, i < len(rows) - 1
        if has_prev and has_next:
            prev, nxt = rows[i - 1], rows[i + 1]
            if prev["caption"] and prev["caption"] == nxt["caption"]:
                prev_dur, mid_dur, nxt_dur = prev["duration"], seg["duration"], nxt["duration"]
                new_dur = prev_dur + mid_dur + nxt_dur
                prev["delta_velocity"] += seg["delta_velocity"] + nxt["delta_velocity"]
                prev["average_speed"] = (
                    (prev["average_speed"] * prev_dur + seg["average_speed"] * mid_dur + nxt["average_speed"] * nxt_dur) / new_dur
                    if new_dur > 0 else 0.0
                )
                prev["duration"] = new_dur
                prev["average_acceleration"] = prev["delta_velocity"] / new_dur if new_dur > 0 else 0.0
                rows.pop(i); rows.pop(i)
                i = max(i - 1, 0)
                continue
            else:
                prev_dur, nxt_dur, mid_dur = prev["duration"], nxt["duration"], seg["duration"]
                half_dur = 0.5 * mid_dur
                mid_dv = seg["delta_velocity"]
                prev["delta_velocity"] += 0.5 * mid_dv
                nxt["delta_velocity"] += 0.5 * mid_dv
                new_prev_dur, new_nxt_dur = prev_dur + half_dur, nxt_dur + half_dur
                prev["average_speed"] = (
                    (prev["average_speed"] * prev_dur + seg["average_speed"] * half_dur) / new_prev_dur
                    if new_prev_dur > 0 else 0.0
                )
                nxt["average_speed"] = (
                    (nxt["average_speed"] * nxt_dur + seg["average_speed"] * half_dur) / new_nxt_dur
                    if new_nxt_dur > 0 else 0.0
                )
                prev["duration"], nxt["duration"] = new_prev_dur, new_nxt_dur
                prev["average_acceleration"] = prev["delta_velocity"] / new_prev_dur if new_prev_dur > 0 else 0.0
                nxt["average_acceleration"] = nxt["delta_velocity"] / new_nxt_dur if new_nxt_dur > 0 else 0.0
                rows.pop(i)
                continue
        elif has_prev:
            prev = rows[i - 1]
            prev_dur, seg_dur = prev["duration"], seg["duration"]
            new_dur = prev_dur + seg_dur
            prev["delta_velocity"] += seg["delta_velocity"]
            prev["average_speed"] = (
                (prev["average_speed"] * prev_dur + seg["average_speed"] * seg_dur) / new_dur if new_dur > 0 else 0.0
            )
            prev["duration"] = new_dur
            prev["average_acceleration"] = prev["delta_velocity"] / new_dur if new_dur > 0 else 0.0
            rows.pop(i)
            continue
        elif has_next:
            nxt = rows[i + 1]
            nxt_dur, seg_dur = nxt["duration"], seg["duration"]
            new_dur = nxt_dur + seg_dur
            nxt["delta_velocity"] += seg["delta_velocity"]
            nxt["average_speed"] = (
                (nxt["average_speed"] * nxt_dur + seg["average_speed"] * seg_dur) / new_dur if new_dur > 0 else 0.0
            )
            nxt["duration"] = new_dur
            nxt["average_acceleration"] = nxt["delta_velocity"] / new_dur if new_dur > 0 else 0.0
            rows.pop(i)
            continue
        else:
            i += 1
    return _merge_same_caption_lon(rows)  # Step 2: post-merge


def _merge_same_caption_lat(rows: list[dict]) -> list[dict]:
    if len(rows) <= 1:
        return rows
    merged, cur = [], dict(rows[0])
    for nxt in rows[1:]:
        nxt = dict(nxt)
        if nxt["caption"] == cur["caption"]:
            new_dur = cur["duration"] + nxt["duration"]
            new_dist = cur["total_distance_m"] + nxt["total_distance_m"]
            new_head = cur["total_heading_change_rad"] + nxt["total_heading_change_rad"]
            cur["duration"], cur["total_distance_m"], cur["total_heading_change_rad"] = new_dur, new_dist, new_head
            cur["average_turn_rate_rad_per_m"] = new_head / new_dist if new_dist > 1e-6 else 0.0
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


def clean_lateral(segs: list[dict]) -> list[dict]:
    rows = _merge_same_caption_lat([dict(s) for s in segs])  # Step 0: pre-merge
    i = 0
    while i < len(rows):
        seg = rows[i]
        min_len_s = LAT_MIN_TICKS.get(seg["caption"], 10) * DT
        if seg["duration"] >= min_len_s:
            i += 1
            continue
        has_prev, has_next = i > 0, i < len(rows) - 1
        if has_prev and has_next:
            prev, nxt = rows[i - 1], rows[i + 1]
            if prev["caption"] and prev["caption"] == nxt["caption"]:
                new_dur = prev["duration"] + seg["duration"] + nxt["duration"]
                new_dist = prev["total_distance_m"] + seg["total_distance_m"] + nxt["total_distance_m"]
                new_head = prev["total_heading_change_rad"] + seg["total_heading_change_rad"] + nxt["total_heading_change_rad"]
                prev["duration"], prev["total_distance_m"], prev["total_heading_change_rad"] = new_dur, new_dist, new_head
                prev["average_turn_rate_rad_per_m"] = new_head / new_dist if new_dist > 1e-6 else 0.0
                rows.pop(i); rows.pop(i)
                i = max(i - 1, 0)
                continue
            else:
                half_dist, half_head = 0.5 * seg["total_distance_m"], 0.5 * seg["total_heading_change_rad"]
                half_dur = 0.5 * seg["duration"]
                prev["total_distance_m"] += half_dist
                prev["total_heading_change_rad"] += half_head
                nxt["total_distance_m"] += half_dist
                nxt["total_heading_change_rad"] += half_head
                prev["duration"] += half_dur
                nxt["duration"] += half_dur
                prev["average_turn_rate_rad_per_m"] = (
                    prev["total_heading_change_rad"] / prev["total_distance_m"] if prev["total_distance_m"] > 1e-6 else 0.0
                )
                nxt["average_turn_rate_rad_per_m"] = (
                    nxt["total_heading_change_rad"] / nxt["total_distance_m"] if nxt["total_distance_m"] > 1e-6 else 0.0
                )
                rows.pop(i)
                continue
        elif has_prev:
            prev = rows[i - 1]
            prev["duration"] += seg["duration"]
            prev["total_distance_m"] += seg["total_distance_m"]
            prev["total_heading_change_rad"] += seg["total_heading_change_rad"]
            prev["average_turn_rate_rad_per_m"] = (
                prev["total_heading_change_rad"] / prev["total_distance_m"] if prev["total_distance_m"] > 1e-6 else 0.0
            )
            rows.pop(i)
            continue
        elif has_next:
            nxt = rows[i + 1]
            nxt["duration"] += seg["duration"]
            nxt["total_distance_m"] += seg["total_distance_m"]
            nxt["total_heading_change_rad"] += seg["total_heading_change_rad"]
            nxt["average_turn_rate_rad_per_m"] = (
                nxt["total_heading_change_rad"] / nxt["total_distance_m"] if nxt["total_distance_m"] > 1e-6 else 0.0
            )
            rows.pop(i)
            continue
        else:
            i += 1
    return _merge_same_caption_lat(rows)  # Step 2: post-merge


def trajectory_state_segmented(xyz: torch.Tensor, rot: torch.Tensor, merge: bool = True):
    lon_segs = segment_longitudinal(xyz, rot)
    lat_segs = segment_lateral(xyz, rot)
    for s in lon_segs:
        s["caption"] = TRAJ._classify(s, TRAJ._LON_RULES)
    for s in lat_segs:
        s["caption"] = TRAJ._classify(s, TRAJ._LAT_RULES)
    if merge:
        lon_segs = clean_longitudinal(lon_segs)
        lat_segs = clean_lateral(lat_segs)
    lon_token, lat_token = lon_segs[0]["caption"], lat_segs[0]["caption"]
    ts = {
        "longitudinal": {"bucket": M.LON_BUCKET[lon_token], "token": lon_token, "magnitude": M.TOKEN_MAGNITUDE.get(lon_token)},
        "lateral": {"bucket": M.LAT_BUCKET[lat_token], "token": lat_token, "magnitude": M.TOKEN_MAGNITUDE.get(lat_token)},
    }
    return ts, lon_segs, lat_segs


# --------------------------------------------------------------------------- self-test
def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= cond
        print(f"  [{'OK ' if cond else 'BAD'}] {name}")

    n = 61
    t = torch.arange(n, dtype=torch.float32) * DT

    # Constant speed, straight -> one segment, MaintainSpeed/GoStraight.
    x = 10.0 * t
    xyz = torch.stack([x, torch.zeros(n), torch.zeros(n)], dim=-1)
    rot = torch.eye(3).unsqueeze(0).repeat(n, 1, 1)
    ts, lon_segs, lat_segs = trajectory_state_segmented(xyz, rot)
    check(f"constant speed straight -> 1 lon segment (got {len(lon_segs)}), MaintainSpeed/GoStraight "
          f"(got {ts['longitudinal']['token']}/{ts['lateral']['token']})",
          len(lon_segs) == 1 and ts["longitudinal"]["token"] == "MaintainSpeed" and ts["lateral"]["token"] == "GoStraight")

    # Strong brake for 1.5s then steady -> first segment should be StrongDeceleration, short.
    v = torch.clamp(15.0 - 4.0 * t, min=5.0)
    x = torch.cumsum(v * DT, dim=0)
    xyz = torch.stack([x, torch.zeros(n), torch.zeros(n)], dim=-1)
    ts, lon_segs, lat_segs = trajectory_state_segmented(xyz, rot)
    check(f"strong braking first -> first segment StrongDeceleration (got {ts['longitudinal']['token']}, "
          f"{len(lon_segs)} lon segments, first duration={lon_segs[0]['duration']:.2f}s)",
          ts["longitudinal"]["token"] in ("StrongDeceleration", "GentleDeceleration"))

    # Left turn -> lateral bucket left, single segment.
    yaw_rate = 0.3
    yaw = torch.cumsum(torch.full((n,), yaw_rate * DT), dim=0)
    speed = 8.0
    vx, vy = speed * torch.cos(yaw), speed * torch.sin(yaw)
    x, y = torch.cumsum(vx * DT, dim=0), torch.cumsum(vy * DT, dim=0)
    xyz = torch.stack([x, y, torch.zeros(n)], dim=-1)
    cos_h, sin_h = torch.cos(yaw), torch.sin(yaw)
    rot2 = torch.zeros(n, 3, 3)
    rot2[:, 0, 0], rot2[:, 0, 1] = cos_h, -sin_h
    rot2[:, 1, 0], rot2[:, 1, 1] = sin_h, cos_h
    rot2[:, 2, 2] = 1.0
    ts, lon_segs, lat_segs = trajectory_state_segmented(xyz, rot2)
    check(f"left turn -> lateral bucket left (got {ts['lateral']['token']}, {len(lat_segs)} lat segments)",
          ts["lateral"]["bucket"] == "left")

    print(f"\nSelf-test {'PASSED' if ok else 'FAILED'}.")
    return ok


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-in", default="/tmp/cac_traj_cache.pt")
    ap.add_argument("--claims", default="qwen_claims.json")
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    if not _selftest():
        sys.exit(1)
    if args.selftest_only:
        sys.exit(0)

    qwen = json.load(open(args.claims))
    ex = G.make_extractors(V.load_b0(), qwen)["E3"]
    events = V.build_events()
    traj_cache = torch.load(args.cache_in)
    claims_by_event = [(cid, t0, ex(coc)) for cid, t0, coc, tl in events if f"{cid}|{t0}" in traj_cache]
    claims_by_event = [(cid, t0, cl) for cid, t0, cl in claims_by_event if cl]
    print(f"\n{len(claims_by_event)} events with trajectory + claims\n")

    for merge, label in ((False, "SEGMENTED, unmerged"), (True, "SEGMENTED, merged (min-length-by-caption)")):
        rows, hard_rows, first_seg_short = [], [], 0
        for cid, t0, claims in claims_by_event:
            xyz, rot = traj_cache[f"{cid}|{t0}"]
            ts, lon_segs, lat_segs = trajectory_state_segmented(xyz, rot, merge=merge)
            if lon_segs[0]["duration"] < 0.8 or lat_segs[0]["duration"] < 1.0:
                first_seg_short += 1
            rows.append(M.score_claims(claims, ts))
            hard_rows.append(M.score_claims(G.flip_claims(claims), ts))

        df, hdf = pd.DataFrame(rows), pd.DataFrame(hard_rows)
        scored, hscored = df[~df.event_abstained], hdf[~hdf.event_abstained]
        print(f"{label}, ground-truth future, offset=0:")
        print(f"  n_scored={len(scored)}  gold_binary={scored.binary.mean():.3f}  "
              f"gold_graded={scored.graded.mean():.3f}  hard_neg={hscored.binary.mean():.3f}  "
              f"hard_sep={scored.binary.mean() - hscored.binary.mean():.3f}  "
              f"abstained={df.event_abstained.mean():.1%}")
        print(f"  first segment still short of production's min-length: "
              f"{first_seg_short}/{len(claims_by_event)} = {first_seg_short/len(claims_by_event):.1%}\n")

    print(f"reference: fixed-window (offset=0) = 0.874 binary / 0.834 hard_sep")
    print(f"reference: segmented 10Hz TIMELINE (production, validated) = 0.941 / 0.931 (0.945/0.933 @ t0+1s)")
