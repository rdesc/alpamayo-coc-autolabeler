#!/usr/bin/env python
"""Does the raw ego trajectory actually exhibit what the gold CoC claims?

Every agreement figure in `cac_scorer_design_results.md` rests on the assumption that the
gold CoC agrees with the ego trajectory, so that a perfect scorer would score ~1.0 and the
shortfall is all scorer error. That assumption is untested: the gold CoC was produced by a
VLM from dash-cam video, and nothing guarantees it matches the recorded motion.

This bypasses the meta-action classifier entirely and measures the raw egomotion parquet
(~100 Hz ego pose) over the decision window, for the events the scorer marks as failures.
It separates two very different explanations for a disagreement:

  - the maneuver IS in the trajectory and the meta-action classifier missed it
    (a detector problem, fixable upstream), versus
  - the maneuver is NOT in the trajectory at all
    (the gold CoC is wrong, and no scorer can or should agree with it)

Usage:
    python scripts/cac_check_raw_trajectory.py --mode D1
    python scripts/cac_check_raw_trajectory.py --mode C1
"""

import argparse
import glob
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

EGO_DIR = "/opt/dlami/nvme/rod/datasets/pai_av_ood/labels/egomotion"
WINDOW_S = 3.0          # decision window, matching the scorer's reduction horizon

# Thresholds for "the trajectory plainly shows this". Deliberately permissive: the question
# is whether the maneuver is present at all, not whether it crosses a classifier's cutoff.
LAT_CLEAR = 0.75        # m of peak lateral excursion in the initial-heading frame
YAW_CLEAR = 0.09        # rad (~5 deg) of net heading change
DV_CLEAR = 0.5          # m/s of speed change


def build_index(cache):
    if os.path.exists(cache):
        return json.load(open(cache))
    idx = {}
    for f in sorted(glob.glob(os.path.join(EGO_DIR, "*.zip"))):
        try:
            for n in zipfile.ZipFile(f).namelist():
                idx[n.split(".")[0]] = (f, n)
        except Exception:
            pass
    json.dump(idx, open(cache, "w"))
    return idx


def load_ego(idx, clip_id):
    ent = idx.get(clip_id)
    if not ent:
        return None
    f, n = ent
    return pd.read_parquet(io.BytesIO(zipfile.ZipFile(f).read(n)))


def yaw_from_quat(df):
    qx, qy, qz, qw = (df[c].to_numpy(float) for c in ("qx", "qy", "qz", "qw"))
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))


def window_features(df, t_us, window_s=WINDOW_S):
    """Kinematics over [t0, t0+window] straight from ego pose -- no classifier involved."""
    t = df["timestamp"].to_numpy(float)
    i0 = int(np.searchsorted(t, t_us))
    i1 = int(np.searchsorted(t, t_us + window_s * 1e6))
    if i1 - i0 < 10:
        return None
    x, y = df["x"].to_numpy(float)[i0:i1], df["y"].to_numpy(float)[i0:i1]
    yaw = yaw_from_quat(df)[i0:i1]
    ts = (t[i0:i1] - t[i0]) / 1e6

    # Lateral excursion in the frame of the initial heading; +ve is left.
    psi0 = float(yaw[0])
    dx, dy = x - x[0], y - y[0]
    lateral = -dx * np.sin(psi0) + dy * np.cos(psi0)
    peak_lat = float(lateral[np.argmax(np.abs(lateral))])

    dyaw = float(np.arctan2(np.sin(yaw[-1] - psi0), np.cos(yaw[-1] - psi0)))

    speed = np.hypot(np.gradient(x, ts), np.gradient(y, ts))
    n = max(3, len(speed) // 10)
    dv = float(speed[-n:].mean() - speed[:n].mean())
    return {"peak_lat": peak_lat, "dyaw": dyaw, "dv": dv,
            "v0": float(speed[:n].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="D1", choices=["D1", "C1", "C2", "D2"])
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH", "/tmp"))
    ap.add_argument("--show", type=int, default=12)
    args = ap.parse_args()

    fails = json.load(open(os.path.join(args.scratch, "fails2.json")))

    def cat(ax, cb, tb):
        if ax == "A":
            return "A"
        if ax == "longitudinal":
            return "C1" if {cb, tb} == {"steady", "slow_down"} else "C2"
        return "D1" if "straight" in (cb, tb) else "D2"

    sel = [f for f in fails if cat(f[3], f[4], f[6]) == args.mode]
    idx = build_index(os.path.join(args.scratch, "ego_index.json"))

    # event_start_timestamp lives in the reasoning parquet, keyed by clip.
    rdf = pd.read_parquet(os.path.expanduser(
        "~/datasets/pai_av_dataset/reasoning/ood_reasoning.parquet"))
    ts_by = {}
    for clip, row in rdf.iterrows():
        ev = row["events"]
        if ev is None or not isinstance(ev, (str, list, np.ndarray)):
            continue
        for e in (json.loads(ev) if isinstance(ev, str) else list(ev)):
            e = json.loads(e) if isinstance(e, str) else e
            ts_by[(clip, int(e["event_start_frame"]))] = float(e["event_start_timestamp"])

    rows = []
    for cid, t0, coc, ax, cb, tok, tb in sel:
        df = load_ego(idx, cid)
        t_us = ts_by.get((cid, t0))
        if df is None or t_us is None:
            continue
        f = window_features(df, t_us)
        if f is None:
            continue
        if args.mode in ("D1", "D2"):
            present = abs(f["peak_lat"]) >= LAT_CLEAR or abs(f["dyaw"]) >= YAW_CLEAR
            signed = "left" if (f["peak_lat"] if abs(f["peak_lat"]) >= LAT_CLEAR
                                else f["dyaw"]) > 0 else "right"
            agrees = present and signed == cb
        else:
            present = abs(f["dv"]) >= DV_CLEAR
            signed = "speed_up" if f["dv"] > 0 else "slow_down"
            agrees = present and signed == cb
        rows.append({"clip": cid[:8], "t0": t0, "claim": cb, "token": tok,
                     "peak_lat": f["peak_lat"], "dyaw": f["dyaw"], "dv": f["dv"],
                     "present": present, "raw_dir": signed, "agrees": agrees,
                     "coc": coc})

    d = pd.DataFrame(rows)
    n = len(d)
    print(f"mode {args.mode}: {n} failures with usable egomotion\n")
    print(f"  raw trajectory SHOWS the claimed maneuver   : {d.agrees.sum():3d}  "
          f"({d.agrees.mean():.1%})   -> meta-action detector missed it")
    print(f"  raw trajectory shows motion the OTHER way   : "
          f"{int((d.present & ~d.agrees).sum()):3d}  "
          f"({(d.present & ~d.agrees).mean():.1%})   -> gold CoC likely wrong")
    print(f"  raw trajectory shows NO such motion at all  : "
          f"{int((~d.present).sum()):3d}  ({(~d.present).mean():.1%})   "
          f"-> gold CoC unsupported\n")

    cols = (["clip", "t0", "claim", "token", "peak_lat", "dyaw", "agrees"]
            if args.mode in ("D1", "D2") else
            ["clip", "t0", "claim", "token", "dv", "agrees"])
    print(d.sort_values("agrees", ascending=False)[cols]
          .head(args.show).to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


if __name__ == "__main__":
    main()
