#!/usr/bin/env python
"""Render BEV trajectory + front-camera frame for gold-CoC label-error cases.

Sanity-check figures for `docs/cac_failure_modes.md` and the published label-error artifact:
for each case where the gold CoC contradicts the recorded motion, show what the ego actually
did (BEV, from raw egomotion) next to what it was looking at (front wide camera at t0).

Camera video is pulled with partial-zip HTTP range reads -- `HfFileSystem.open` + `ZipFile`
fetches only the central directory, then one range read per clip (~5-40 MB) instead of the
whole ~2 GB chunk archive. Each clip carries a `.timestamps.parquet` so the frame is picked
by actual timestamp rather than assuming a constant frame rate.

Outputs base64 data URIs (JPEG) to a JSON file for embedding in the artifact.

    ~/repos/alpamayo1.5/a1_5_venv/bin/python scripts/cac_render_label_errors.py
"""

import argparse
import base64
import collections
import importlib.util
import io
import json
import os
import subprocess
import tempfile
import zipfile

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = _load("cac_variants", os.path.join(HERE, "cac_variants.py"))

HF_CAM = ("datasets/nvidia/PhysicalAI-Autonomous-Vehicles/camera/"
          "camera_front_wide_120fov/camera_front_wide_120fov.chunk_{chunk:04d}.zip")

# Cases where raw ego pose AND the meta-action classifier agree with each other and both
# contradict the gold CoC (see cac_raw_arbiter.py). clip prefix -> (t0, claim, note)
# Lateral cases are restricted to near-straight road (|heading change| < 5 deg over the
# window). On a curving road the absolute lateral displacement measured here conflates
# road-following with a lane-relative maneuver, and there is no lane reference in this
# dataset to separate them -- so large-displacement cases on bends are NOT evidence of a
# label error, even though they look like the most dramatic ones.
CASES = [
    # NOT a label error -- kept because it is the case that exposed the confound. Rendered
    # for the caveat block in the artifact, not for the label-error list.
    ("8d654dcc", 60, "steer left", "raw: -3.68 m right, road bends -7.4 deg"),
    ("d886054b", 133, "shift left", "raw: -3.19 m right"),
    ("e0cb28da", 78, "shift right", "raw: +0.95 m left"),
    ("1e0e0a65", 100, "shift right", "raw: +0.94 m left"),
    ("b90b46af", 53, "steer right", "raw: +0.92 m left"),
    ("476fed83", 170, "shift left", "raw: -0.82 m right"),
    ("b5a3c04b", 104, "steer left", "raw: -0.82 m right"),
    ("47cc2c1a", 29, "steer left", "raw: -0.69 m right (unhedged, near-straight road)"),

    # "What the 56.8% looks like" -- three of the 111 current scorer failures, one per
    # independent-screen verdict (contradicted / unsupported / from_rest), tying the raw-pose
    # audit back to specific scorer disagreements rather than just an aggregate percentage.
    ("38ecb934", 82, "right", "56.8% example: contradicted"),
    ("21de9f79", 84, "slow_down", "56.8% example: unsupported"),
    ("60fd2b97", 29, "slow_down", "56.8% example: from_rest"),
    ("bb9bcc5a", 84, "gentle deceleration", "raw: +4.08 m/s"),
    ("4978d5d9", 92, "adapt speed", "raw: -3.24 m/s"),
    ("67bd3fb3", 34, "gentle acceleration", "raw: -2.50 m/s"),
    ("78da46b6", 150, "decelerate", "raw: +1.83 m/s"),
    ("2f3a0b15", 164, "gentle deceleration", "raw: +1.38 m/s"),
    ("dca2b0dd", 110, "decelerate", "raw: +1.02 m/s"),

    # M5-abstain examples ("what gets abstained, concretely" -- not label errors, both the
    # claim and the trajectory genuinely agree or disagree with each other; these illustrate
    # the abstain rule itself, not a mislabelled CoC).
    ("0debc092", 90, "left", "trajectory: GoStraight -- real ambiguity, was FAIL"),
    ("635e305d", 150, "left", "trajectory: GoStraight -- real ambiguity, was FAIL"),
    ("0671e7a3", 106, "right", "trajectory: SteerRight, exact match -- was PASS"),
    ("0bb8b5ba", 113, "left", "trajectory: SteerLeft, exact match -- was PASS"),

    # "Where the remaining 5.8% goes" failure-mode examples (F1-F5). Not label errors --
    # genuine scorer/trajectory disagreements post-abstain, per docs/cac_failure_modes.md.
    ("868a46b4", 150, "slow_down", "F1: steady/slow_down boundary, trajectory MaintainSpeed"),
    ("aa017a84", 39, "slow_down", "F1: steady/slow_down boundary, trajectory MaintainSpeed"),
    ("66b4fbe0", 82, "speed_up", "F2: longitudinal, other; trajectory MaintainSpeed"),
    ("6ecfa73f", 150, "reverse", "F2: longitudinal, other; trajectory Stop"),
    ("06a5a895", 113, "left", "F3: lateral vs GoStraight"),
    ("0cd05bb5", 132, "left", "F3: lateral vs GoStraight"),
    ("9ca9120b", 71, "right", "F4: lateral direction flip, trajectory SteerLeft"),
    ("892eb6e7", 34, "left", "F4: lateral direction flip, trajectory SteerRight"),
    ("b2320fdb", 105, "", "F5: nothing extracted"),
    ("e1d3b0a3", 44, "", "F5: nothing extracted"),

    # Replacements after moving the decision-read point to t0+1s (see cac_offset_variant.py):
    # 868a46b4/66b4fbe0/6ecfa73f no longer fail at t0+1s: dropped/replaced below.
    ("102b74ec", 55, "slow_down", "F1 (t0+1s): steady/slow_down boundary"),
    ("89c63d76", 30, "speed_up", "F2 (t0+1s): steady/speed_up boundary (mirrored dead band)"),
    ("3047e142", 66, "left", "F3 (t0+1s): lateral vs GoStraight"),
]

BACK_S, FWD_S = 2.0, 6.0     # BEV window around the decision frame


def bev_png(df, t_us, claim_dir):
    """Ego-frame BEV over [t0-2s, t0+6s]; heading at t0 points up, +x is left."""
    t = df["timestamp"].to_numpy(float)
    i0 = int(np.searchsorted(t, t_us - BACK_S * 1e6))
    ic = int(np.searchsorted(t, t_us))
    i1 = int(np.searchsorted(t, t_us + FWD_S * 1e6))
    x, y = df["x"].to_numpy(float)[i0:i1], df["y"].to_numpy(float)[i0:i1]
    qx, qy, qz, qw = (df[c].to_numpy(float)[ic] for c in ("qx", "qy", "qz", "qw"))
    psi = float(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2)))
    ox, oy = df["x"].to_numpy(float)[ic], df["y"].to_numpy(float)[ic]
    dx, dy = x - ox, y - oy
    fwd = dx * np.cos(psi) + dy * np.sin(psi)          # along initial heading
    lat = -dx * np.sin(psi) + dy * np.cos(psi)         # +ve left
    k = ic - i0

    fig, ax = plt.subplots(figsize=(3.1, 3.5), dpi=125)
    ax.plot(lat[:k + 1], fwd[:k + 1], color="#9AA5AC", lw=2.0, zorder=2, label="past 2 s")
    ax.plot(lat[k:], fwd[k:], color="#13707F", lw=2.6, zorder=3, label="next 6 s")
    ax.scatter([0], [0], s=46, color="#16202A", zorder=5)
    ax.axvline(0, color="#C9D1D6", lw=.8, ls=(0, (4, 4)), zorder=1)

    # the direction the label claims, as a short arrow at the decision point
    if "left" in claim_dir:
        ax.annotate("", xy=(2.2, 0), xytext=(0.4, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#A85824", lw=2.0))
    elif "right" in claim_dir:
        ax.annotate("", xy=(-2.2, 0), xytext=(-0.4, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#A85824", lw=2.0))

    # NOT equal aspect. At highway speed the window covers ~100 m forward against a few
    # metres of lateral deviation, so an equal-aspect plot renders the maneuver as a
    # vertical line. The lateral axis is deliberately exaggerated and labelled as such.
    span = max(2.5, float(np.abs(lat).max()) * 1.45)
    ax.set_xlim(span, -span)                            # +left on the LEFT of the figure
    ax.set_ylim(fwd.min() - 2, fwd.max() + 3)
    ax.set_xlabel("lateral (m)  ← right | left →\nscale exaggerated", fontsize=7.5,
                  color="#64727C")
    ax.set_ylabel("forward (m)", fontsize=7.5, color="#64727C")
    ax.tick_params(labelsize=7, colors="#64727C")
    for s in ax.spines.values():
        s.set_color("#D9DEE1")
    ax.grid(True, color="#EDF0F1", lw=.7)
    ax.legend(fontsize=6.5, loc="upper left", frameon=False, labelcolor="#64727C")
    fig.tight_layout(pad=0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


FPS = 10.0                       # meta-action timeline sample rate
TL_BACK_S, TL_FWD_S = 2.0, 6.0   # window for the segmentation strip: t0-2s .. t0+6s

# bucket -> fill color, shared across both rows so e.g. "steady" and "straight" (both
# neutral/no-maneuver) read the same, and slow_down/speed_up/left/right are each distinct.
BUCKET_COLOR = {
    "slow_down": "#A85824", "speed_up": "#3F7A75", "steady": "#9AA5AC", "reverse": "#7A6BA8",
    "left": "#5B7596", "right": "#B04E72", "straight": "#9AA5AC",
}


def timeline_png(timeline, t0, back_s=TL_BACK_S, fwd_s=TL_FWD_S):
    """Longitudinal + lateral meta-action segmentation strip over [t0-back_s, t0+fwd_s].

    timeline is {'lon': [(start,end,bucket,token)], 'lat': [...]} in 10 Hz frame units
    (cac_variants.parse_timeline); t0 is the decision frame, same units.
    """
    lo, hi = t0 - back_s * FPS, t0 + fwd_s * FPS
    fig, ax = plt.subplots(figsize=(5.6, 1.5), dpi=125)

    rows = [("lon", 1, timeline["lon"]), ("lat", 0, timeline["lat"])]
    for _, y, segs in rows:
        for s0, s1, bucket, token in segs:
            a, b = max(s0, lo), min(s1, hi)
            if b <= a:
                continue
            a_s, b_s = (a - t0) / FPS, (b - t0) / FPS
            ax.barh(y, b_s - a_s, left=a_s, height=0.86, color=BUCKET_COLOR.get(bucket, "#9AA5AC"),
                    edgecolor="white", linewidth=1.2, zorder=2)
            if (b_s - a_s) > 0.55:
                ax.text((a_s + b_s) / 2, y, token, ha="center", va="center",
                        fontsize=6.3, color="white", fontweight="medium", zorder=3,
                        clip_on=True)

    ax.axvline(0, color="#16202A", lw=1.1, ls=(0, (4, 3)), zorder=4)
    ax.axvline(1.0, color="#A85824", lw=1.1, ls=(0, (1, 1.4)), zorder=4)
    ax.text(1.0, 1.62, "extract (t0+1s)", ha="center", va="bottom", fontsize=6.2,
            color="#A85824", clip_on=False)
    ax.set_xlim(-back_s, fwd_s)
    ax.set_ylim(-0.65, 1.9)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["lon", "lat"], fontsize=7.5, color="#64727C")
    ax.set_xlabel("time relative to decision frame (s)", fontsize=7.5, color="#64727C")
    ax.set_xticks(range(int(-back_s), int(fwd_s) + 1, 2))
    ax.tick_params(labelsize=7, colors="#64727C", length=3)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#D9DEE1")
    fig.tight_layout(pad=0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def camera_jpeg(zf, clip_full, t_us, width=560):
    """Extract the frame nearest t_us, picked from the clip's own timestamp table."""
    mp4 = f"{clip_full}.camera_front_wide_120fov.mp4"
    tsf = f"{clip_full}.camera_front_wide_120fov.timestamps.parquet"
    names = set(zf.namelist())
    if mp4 not in names:
        return None
    seek = t_us / 1e6
    if tsf in names:
        try:
            tdf = pd.read_parquet(io.BytesIO(zf.read(tsf)))
            col = tdf.columns[0]
            ts = tdf[col].to_numpy(float)
            ts = ts - ts.min()
            j = int(np.argmin(np.abs(ts - t_us)))
            seek = float(ts[j]) / 1e6
        except Exception:
            pass
    with tempfile.TemporaryDirectory() as td:
        vp = os.path.join(td, "v.mp4")
        op = os.path.join(td, "f.jpg")
        with open(vp, "wb") as fh:
            fh.write(zf.read(mp4))
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(seek,0):.3f}", "-i", vp,
             "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", op],
            capture_output=True)
        if r.returncode or not os.path.exists(op):
            return None
        return open(op, "rb").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="label_error_figures.json")
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH", "/tmp"))
    ap.add_argument("--resume", action="store_true",
                     help="skip cases already present (with both bev and cam) in --out")
    args = ap.parse_args()

    from huggingface_hub import HfFileSystem

    out = {}
    if args.resume and os.path.exists(args.out):
        out = json.load(open(args.out))

    # -- full clip ids, needed for both the timeline pass and the bev/cam pass --
    ci = pd.read_parquet(os.path.expanduser("~/datasets/pai_av_dataset/clip_index.parquet"))
    ids = ci.index.astype(str)
    full_all = {p: next(i for i in ids if i.startswith(p)) for p, _, _, _ in CASES}

    # -- timeline strip: cheap, local-only, so just fill in whatever's missing every run --
    tl_cache = {}
    n_tl = 0
    for pre, t0, claim, note in CASES:
        key = f"{pre}|{t0}"
        rec = out.setdefault(key, {})
        if "timeline" in rec:
            continue
        cid = full_all[pre]
        if cid not in tl_cache:
            tl_cache[cid] = V.parse_timeline(os.path.join(V.FINAL_OUTPUTS, f"{cid}.txt"))
        rec["timeline"] = "data:image/png;base64," + base64.b64encode(
            timeline_png(tl_cache[cid], t0)).decode()
        n_tl += 1
    if n_tl:
        print(f"timeline: filled in {n_tl} strips")

    cases = CASES
    if args.resume:
        done = {k for k, v in out.items() if "bev" in v and "cam" in v}
        cases = [c for c in CASES if f"{c[0]}|{c[1]}" not in done]
        print(f"resume: {len(done)} already have bev+cam, {len(cases)} left")

    if not cases:
        json.dump(out, open(args.out, "w"))
        mb = os.path.getsize(args.out) / 1e6
        print(f"\nwrote {args.out}  ({mb:.2f} MB of data URIs)")
        return

    from huggingface_hub import HfFileSystem

    full = {p: full_all[p] for p, _, _, _ in cases}
    chunk = {p: int(ci.loc[full[p], "chunk"]) for p, _, _, _ in cases}

    # event_start_timestamp, keyed by (clip, frame)
    rdf = pd.read_parquet(os.path.expanduser(
        "~/datasets/pai_av_dataset/reasoning/ood_reasoning.parquet"))
    tsmap = {}
    for clip, row in rdf.iterrows():
        ev = row["events"]
        if ev is None or not isinstance(ev, (str, list, np.ndarray)):
            continue
        for e in (json.loads(ev) if isinstance(ev, str) else list(ev)):
            e = json.loads(e) if isinstance(e, str) else e
            tsmap[(clip, int(e["event_start_frame"]))] = float(e["event_start_timestamp"])

    ego_idx = json.load(open(os.path.join(args.scratch, "ego_index.json")))
    fs = HfFileSystem()

    by_chunk = collections.defaultdict(list)
    for pre, t0, claim, note in cases:
        by_chunk[chunk[pre]].append((pre, t0, claim, note))

    for ch, items in sorted(by_chunk.items()):
        try:
            zf = zipfile.ZipFile(fs.open(HF_CAM.format(chunk=ch), "rb"))
        except Exception as e:
            print(f"  chunk {ch}: cannot open ({e})")
            zf = None
        for pre, t0, claim, note in items:
            cid = full[pre]
            t_us = tsmap.get((cid, t0))
            rec = out.setdefault(f"{pre}|{t0}", {})
            zpath, member = ego_idx.get(cid, (None, None))
            if zpath and t_us is not None:
                edf = pd.read_parquet(io.BytesIO(zipfile.ZipFile(zpath).read(member)))
                rec["bev"] = "data:image/png;base64," + base64.b64encode(
                    bev_png(edf, t_us, claim)).decode()
            if zf is not None and t_us is not None:
                jp = camera_jpeg(zf, cid, t_us)
                if jp:
                    rec["cam"] = "data:image/jpeg;base64," + base64.b64encode(jp).decode()
            print(f"  {pre} t0={t0}: bev={'y' if 'bev' in rec else 'n'} "
                  f"cam={'y' if 'cam' in rec else 'n'}")

    json.dump(out, open(args.out, "w"))
    mb = os.path.getsize(args.out) / 1e6
    print(f"\nwrote {args.out}  ({mb:.2f} MB of data URIs)")


if __name__ == "__main__":
    main()
