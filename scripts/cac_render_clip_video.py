#!/usr/bin/env python
"""Render an 8 s front-wide camera clip (t0-2s .. t0+6s) with a time + speed overlay.

Companion to `cac_render_label_errors.py`, which renders a single frame per case. Here the
whole decision window is rendered as video so the maneuver can be watched rather than
inferred from a BEV plot. Frames come from the same HuggingFace partial-zip range reads;
speed comes from the raw egomotion parquet's native vx/vy columns.

    ~/repos/alpamayo1.5/a1_5_venv/bin/python scripts/cac_render_clip_video.py \
        --case bb9bcc5a:84 --case 67bd3fb3:34 --outdir $SCRATCH
"""

import argparse
import io
import json
import os
import subprocess
import tempfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HF_CAM = ("datasets/nvidia/PhysicalAI-Autonomous-Vehicles/camera/"
          "camera_front_wide_120fov/camera_front_wide_120fov.chunk_{chunk:04d}.zip")

BACK_S, FWD_S = 2.0, 6.0
FONT_DIR = "/usr/share/fonts/dejavu-sans-fonts"
OUT_W = 960

# time readout colour before / at-or-after the decision frame
COL_PRE, COL_POST = (235, 238, 240), (255, 176, 78)


def load_font(bold, size):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    except OSError:
        return ImageFont.load_default()


def box_text(draw, xy, text, font, fill, pad=8, alpha=165):
    x, y = xy
    l, t, r, b = draw.textbbox((x, y), text, font=font)
    draw.rectangle((l - pad, t - pad * 0.7, r + pad, b + pad * 0.7), fill=(0, 0, 0, alpha))
    draw.text((x, y), text, font=font, fill=fill)
    return b + pad * 0.7


def speed_at(edf, t_us):
    """Nearest-sample speed from the native velocity columns."""
    t = edf["timestamp"].to_numpy(float)
    j = int(np.argmin(np.abs(t - t_us)))
    return float(np.hypot(edf["vx"].to_numpy(float)[j], edf["vy"].to_numpy(float)[j]))


def render(zf, clip_full, edf, t0_us, prefix, t0, outpath):
    mp4 = f"{clip_full}.camera_front_wide_120fov.mp4"
    tsf = f"{clip_full}.camera_front_wide_120fov.timestamps.parquet"
    names = set(zf.namelist())
    if mp4 not in names or tsf not in names:
        raise RuntimeError(f"{prefix}: missing {mp4} or timestamps in archive")

    tdf = pd.read_parquet(io.BytesIO(zf.read(tsf)))
    ts = tdf[tdf.columns[0]].to_numpy(float)
    ts = ts - ts.min()                       # clip-relative us, same base as egomotion
    fps = 1e6 / float(np.median(np.diff(ts)))

    i0 = int(np.searchsorted(ts, t0_us - BACK_S * 1e6))
    i1 = int(np.searchsorted(ts, t0_us + FWD_S * 1e6))
    i0, i1 = max(0, i0), min(len(ts) - 1, i1)
    want = set(range(i0, i1 + 1))

    import av
    with tempfile.TemporaryDirectory() as td:
        vp = os.path.join(td, "v.mp4")
        with open(vp, "wb") as fh:
            fh.write(zf.read(mp4))

        container = av.open(vp)
        stream = container.streams.video[0]
        n_video = stream.frames
        proc, size, shown = None, None, []
        for k, frame in enumerate(container.decode(stream)):
            if k > i1:
                break
            if k not in want:
                continue
            img = frame.to_image()
            if img.width != OUT_W:
                img = img.resize((OUT_W, int(round(img.height * OUT_W / img.width / 2)) * 2),
                                 Image.LANCZOS)
            rel = (ts[k] - t0_us) / 1e6
            v = speed_at(edf, ts[k])
            shown.append((round(rel, 3), round(v, 3)))

            ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(ov)
            f_big = load_font(True, int(img.width * 0.048))
            f_mid = load_font(True, int(img.width * 0.034))
            f_sml = load_font(False, int(img.width * 0.020))
            col = COL_POST if rel >= 0 else COL_PRE
            y = box_text(d, (22, 18), f"t = {rel:+.2f} s", f_big, col)
            y = box_text(d, (22, y + 10), f"v = {v:.2f} m/s", f_mid, (235, 238, 240))
            box_text(d, (22, img.height - int(img.width * 0.020) - 30),
                     f"{prefix} · t0={t0}", f_sml, (200, 206, 210))
            if rel >= 0:
                w = max(4, img.width // 200)
                d.rectangle((w // 2, w // 2, img.width - w // 2, img.height - w // 2),
                            outline=COL_POST + (255,), width=w)
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")

            if proc is None:
                size = img.size
                proc = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                     "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
                     "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264",
                     "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p",
                     "-movflags", "+faststart", outpath],
                    stdin=subprocess.PIPE)
            proc.stdin.write(img.tobytes())
        container.close()
        if proc is None:
            raise RuntimeError(f"{prefix}: no frames decoded in window")
        proc.stdin.close()
        proc.wait()

    return {"prefix": prefix, "t0": t0, "fps": fps, "n_video_frames": n_video,
            "frame_range": [i0, i1], "n_frames": len(shown),
            "clip_last_ts_s": float(ts[-1] / 1e6),
            "t_rel_first": shown[0][0], "t_rel_last": shown[-1][0],
            "size": list(size), "samples": shown}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", required=True, help="prefix:t0")
    ap.add_argument("--outdir", default=os.environ.get("SCRATCH", "/tmp"))
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH", "/tmp"))
    args = ap.parse_args()

    cases = [(c.split(":")[0], int(c.split(":")[1])) for c in args.case]

    from huggingface_hub import HfFileSystem

    ci = pd.read_parquet(os.path.expanduser("~/datasets/pai_av_dataset/clip_index.parquet"))
    ids = ci.index.astype(str)
    full = {p: next(i for i in ids if i.startswith(p)) for p, _ in cases}
    chunk = {p: int(ci.loc[full[p], "chunk"]) for p, _ in cases}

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

    report = []
    for pre, t0 in cases:
        cid = full[pre]
        t0_us = tsmap[(cid, t0)]
        zpath, member = ego_idx[cid]
        edf = pd.read_parquet(io.BytesIO(zipfile.ZipFile(zpath).read(member)))
        zf = zipfile.ZipFile(fs.open(HF_CAM.format(chunk=chunk[pre]), "rb"))
        out = os.path.join(args.outdir, f"clip_{pre}_t{t0}.mp4")
        info = render(zf, cid, edf, t0_us, pre, t0, out)
        info["path"] = out
        info["bytes"] = os.path.getsize(out)
        report.append(info)
        print(f"{pre} t0={t0}: {info['n_frames']} frames @ {info['fps']:.3f} fps, "
              f"t {info['t_rel_first']:+.2f}..{info['t_rel_last']:+.2f} s, "
              f"{info['bytes']/1e6:.2f} MB -> {out}")

    with open(os.path.join(args.outdir, "clip_video_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
