#!/usr/bin/env python
"""Validate the RL repo's draft trajectory-side classifier against real ego motion.

`alpamayo-recipes/recipes/alpamayo1_x_rl/rewards/coc_action_consistency_trajectory.py`
classifies a rollout's predicted future by averaging kinematic features over a single
fixed 3s window starting at frame 0 (the decision point) -- unlike the validated 0.941
scorer, which reads a *segmented* 10Hz meta-action timeline. That module's own docstring
flags this as unvalidated and structurally closer to the rejected B0 baseline
(0.79-0.83) than to the 0.941 design.

This script is the validation: it reconstructs each gold event's ACTUAL future ego
motion (not a rollout -- ground truth) as a `[T,3]`/`[T,3,3]` trajectory over a full 6s
window at 10Hz, feeds it through the REAL ported module (imported unmodified, not
reimplemented -- run this with a Python that has torch + the alpamayo1_x_rl package
installed, e.g. the a1x_rl training venv), and:

  1. scores gold agreement using exactly what ships today (single window, offset=0),
     comparable to the 0.941 (timeline) and 0.825/0.794 (B0) reference points.
  2. sweeps single-window offsets 0..3s (mirroring cac_offset_variant.py) to check
     whether the same "read a beat later" fix that helped the timeline-based scorer
     also helps this fixed-window one.
  3. dumps a rolling classification across the full 6s window per event -- the
     debug view: what token would this classifier emit if queried every 0.5s from t0
     to t0+6s, laid out like the artifact's timeline strips.

    python scripts/cac_validate_rl_trajectory_classifier.py --claims qwen_claims.json
    python scripts/cac_validate_rl_trajectory_classifier.py --debug 8d654dcc,d886054b
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import io
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES_DIR = os.path.expanduser("~/repos/alpamayo-recipes/recipes")
EGO_DIR = "/opt/dlami/nvme/rod/datasets/pai_av_ood/labels/egomotion"
REASONING_PARQUET = os.path.expanduser("~/datasets/pai_av_dataset/reasoning/ood_reasoning.parquet")

FREQ = 10.0  # Hz, matches PLANNING_FREQ in comfort_reward.py
FULL_WINDOW_S = 6.0
FULL_FRAMES = int(round(FULL_WINDOW_S * FREQ)) + 1  # 61 samples, t0..t0+6s inclusive


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("cac_grid", os.path.join(HERE, "cac_grid.py"))
R = _load("cac_check_raw_trajectory", os.path.join(HERE, "cac_check_raw_trajectory.py"))
V = G.V

sys.path.insert(0, RECIPES_DIR)
from alpamayo1_x_rl.rewards import coc_action_consistency_matcher as M  # noqa: E402
from alpamayo1_x_rl.rewards import coc_action_consistency_trajectory as TRAJ  # noqa: E402


# --------------------------------------------------------------------- raw pose -> tensor
def yaw_from_quat(df):
    qx, qy, qz, qw = (df[c].to_numpy(float) for c in ("qx", "qy", "qz", "qw"))
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))


def resample_future(df, t_us):
    """Reconstruct [t0, t0+6s] of the ego's ACTUAL future as a 10Hz [T,3]/[T,3,3] pair.

    World/local frame is fine (not rotated into an ego-frame-at-t0) -- the classifier only
    reads position deltas and headings derived from the rotation matrix, both of which are
    frame-invariant under a shared rigid transform.
    """
    t = df["timestamp"].to_numpy(float)
    i0 = int(np.searchsorted(t, t_us))
    i1 = int(np.searchsorted(t, t_us + FULL_WINDOW_S * 1e6))
    if i1 - i0 < 20:  # need a reasonable number of native samples to interpolate from
        return None
    x, y = df["x"].to_numpy(float)[i0:i1], df["y"].to_numpy(float)[i0:i1]
    yaw = np.unwrap(yaw_from_quat(df)[i0:i1])
    tt = (t[i0:i1] - t[i0]) / 1e6  # seconds since t0

    grid = np.arange(FULL_FRAMES) / FREQ
    if grid[-1] > tt[-1] + 1e-6:  # native data doesn't reach the full 6s; truncate
        n = int(np.searchsorted(grid, tt[-1])) + 1
        if n < 10:
            return None
        grid = grid[:n]
    gx = np.interp(grid, tt, x)
    gy = np.interp(grid, tt, y)
    gyaw = np.interp(grid, tt, yaw)

    T = len(grid)
    xyz = torch.zeros(T, 3, dtype=torch.float32)
    xyz[:, 0], xyz[:, 1] = torch.from_numpy(gx), torch.from_numpy(gy)
    cos_h, sin_h = np.cos(gyaw), np.sin(gyaw)
    rot = torch.zeros(T, 3, 3, dtype=torch.float32)
    rot[:, 0, 0], rot[:, 0, 1] = torch.from_numpy(cos_h), torch.from_numpy(-sin_h)
    rot[:, 1, 0], rot[:, 1, 1] = torch.from_numpy(sin_h), torch.from_numpy(cos_h)
    rot[:, 2, 2] = 1.0
    return xyz, rot


# ------------------------------------------------------------------------- event plumbing
def build_ts_lookup():
    rdf = pd.read_parquet(REASONING_PARQUET)
    ts_by = {}
    for clip, row in rdf.iterrows():
        ev = row["events"]
        if ev is None or not isinstance(ev, (str, list, np.ndarray)):
            continue
        for e in (json.loads(ev) if isinstance(ev, str) else list(ev)):
            e = json.loads(e) if isinstance(e, str) else e
            ts_by[(clip, int(e["event_start_frame"]))] = float(e["event_start_timestamp"])
    return ts_by


def build_traj_cache(events, ts_by, scratch):
    """{clip_id|t0: (xyz, rot)} for every event with usable raw pose, grouping by zip
    archive so each is opened/read once (same pattern as cac_raw_arbiter.build)."""
    idx = R.build_index(os.path.join(scratch, "ego_index.json"))
    by_zip = collections.defaultdict(list)
    for cid, t0, coc, tl in events:
        ent = idx.get(cid)
        if ent:
            by_zip[ent[0]].append((cid, t0, ent[1]))

    out = {}
    for zpath, items in by_zip.items():
        try:
            zf = zipfile.ZipFile(zpath)
        except Exception:
            continue
        cache = {}
        for cid, t0, member in items:
            if cid not in cache:
                try:
                    cache[cid] = pd.read_parquet(io.BytesIO(zf.read(member)))
                except Exception:
                    cache[cid] = None
            df = cache[cid]
            t_us = ts_by.get((cid, t0))
            if df is None or t_us is None:
                continue
            r = resample_future(df, t_us)
            if r is not None:
                out[f"{cid}|{t0}"] = r
    return out


# --------------------------------------------------------------------------- classification
def rolling_tokens(xyz, rot, offsets_s, window_s=TRAJ.DEFAULT_WINDOW_S):
    """Query the REAL ported classifier at each offset into the 6s window."""
    T = xyz.shape[0]
    out = {}
    for off in offsets_s:
        f0 = int(round(off * FREQ))
        if f0 >= T - 1:
            out[off] = None
            continue
        ts = TRAJ.trajectory_state_from_pred(xyz[f0:], rot[f0:], window_s=window_s)
        out[off] = ts
    return out


SWEEP_OFFSETS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
DEBUG_OFFSETS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="qwen_claims.json")
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH", "/tmp"))
    ap.add_argument("--cache-out", default=None, help="save the resampled-trajectory cache (.pt)")
    ap.add_argument("--cache-in", default=None, help="load a previously saved cache instead of rebuilding")
    ap.add_argument("--debug", default="", help="comma-separated clip-id prefixes to dump full rolling timelines for")
    ap.add_argument("--show", type=int, default=6)
    args = ap.parse_args()

    qwen = json.load(open(args.claims))
    ex = G.make_extractors(V.load_b0(), qwen)["E3"]
    events = V.build_events()
    print(f"{len(events)} gold events\n")

    if args.cache_in and os.path.exists(args.cache_in):
        traj_cache = torch.load(args.cache_in)
        print(f"loaded {len(traj_cache)} cached trajectories from {args.cache_in}")
    else:
        ts_by = build_ts_lookup()
        traj_cache = build_traj_cache(events, ts_by, args.scratch)
        print(f"reconstructed raw future trajectory for {len(traj_cache)}/{len(events)} events")
        if args.cache_out:
            torch.save(traj_cache, args.cache_out)
            print(f"saved cache -> {args.cache_out}")

    usable = [(cid, t0, coc, tl) for cid, t0, coc, tl in events if f"{cid}|{t0}" in traj_cache]
    claims_by_event = [(cid, t0, coc, ex(coc)) for cid, t0, coc, tl in usable]
    claims_by_event = [(cid, t0, coc, cl) for cid, t0, coc, cl in claims_by_event if cl]
    print(f"{len(claims_by_event)} events have both a usable trajectory and >=1 extracted claim\n")

    # ---- 1+2: single-window offset sweep, mirroring cac_offset_variant.py's table -------
    print(
        f"{'offset':>7s} {'n_scored_evts':>14s} {'gold_binary':>12s} {'gold_graded':>12s} "
        f"{'hard_neg':>9s} {'hard_sep':>9s} {'abstained':>10s}"
    )
    sweep_results = {}
    for off in SWEEP_OFFSETS:
        rows, hard_rows = [], []
        for cid, t0, coc, claims in claims_by_event:
            xyz, rot = traj_cache[f"{cid}|{t0}"]
            f0 = int(round(off * FREQ))
            if f0 >= xyz.shape[0] - 1:
                continue
            ts = TRAJ.trajectory_state_from_pred(xyz[f0:], rot[f0:])
            rows.append(M.score_claims(claims, ts))
            hard_rows.append(M.score_claims(G.flip_claims(claims), ts))
        df, hdf = pd.DataFrame(rows), pd.DataFrame(hard_rows)
        scored, hscored = df[~df.event_abstained], hdf[~hdf.event_abstained]
        sweep_results[off] = df
        print(
            f"{off:7.1f} {len(scored):14d} {scored.binary.mean():12.3f} "
            f"{scored.graded.mean():12.3f} {hscored.binary.mean():9.3f} "
            f"{scored.binary.mean() - hscored.binary.mean():9.3f} {df.event_abstained.mean():10.1%}"
        )

    print(
        "\nreference points: E3xM5-abstain on the segmented 10Hz timeline = 0.945 "
        "(t0+1s) / 0.941 (t0); B0's own fixed-window kinematic detector = 0.825 val / "
        "0.794 train.\n"
    )

    # ---- 3: rolling debug timelines for specific clips ----------------------------------
    wanted = [p.strip() for p in args.debug.split(",") if p.strip()]
    if not wanted:
        # default: first --show events that have a usable trajectory + claim, for a taste
        wanted = [cid[:8] for cid, t0, coc, cl in claims_by_event[: args.show]]

    print("=" * 100)
    print("Rolling classification across the full 6s window (ground-truth future, real ported classifier)")
    print("=" * 100)
    shown = 0
    for cid, t0, coc, claims in claims_by_event:
        if not any(cid.startswith(w) for w in wanted):
            continue
        xyz, rot = traj_cache[f"{cid}|{t0}"]
        toks = rolling_tokens(xyz, rot, DEBUG_OFFSETS)
        print(f"\nclip {cid[:8]} t0={t0}")
        print(f'  CoC:    "{coc}"')
        print(f"  claims: {claims}")
        print(f"  {'offset':>7s}  {'lon_token':>18s} {'lat_token':>16s}")
        for off in DEBUG_OFFSETS:
            ts = toks[off]
            if ts is None:
                print(f"  {off:7.1f}  {'(window exceeds 6s)':>18s}")
                continue
            print(f"  {off:7.1f}  {ts['longitudinal']['token']:>18s} {ts['lateral']['token']:>16s}")
        r0 = M.score_claims(claims, toks[0.0]) if toks[0.0] else None
        if r0:
            print(f"  -> offset=0 score: binary={r0['binary']} graded={r0['graded']:.2f} abstained={r0['event_abstained']}")
        shown += 1
    if shown == 0:
        print("(no matching clips found for --debug filter)")


if __name__ == "__main__":
    main()
