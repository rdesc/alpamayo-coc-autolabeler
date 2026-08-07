#!/usr/bin/env python
"""Re-evaluate the scorer using raw ego motion as an independent arbiter.

Every figure in `cac_scorer_design_results.md` was produced by scoring against the gold CoC
and treating disagreement as scorer error. That rests on "the gold CoC agrees with the
trajectory by construction", which is FALSE: the gold CoC is VLM output from dash-cam video
and is wrong often enough to matter.

This computes, for all 2077 events, what the ego actually did over the decision window --
straight from the ~100 Hz egomotion parquet, with no meta-action classifier involved -- and
uses it as a third opinion. That allows three separate questions to be answered:

  1. How often is the gold CoC itself supported by the raw trajectory?
  2. On the subset where the gold CoC IS supported (a trustworthy eval set), how well does
     the scorer agree?
  3. Do the design rankings (matcher, extractor) survive on that subset?

Caching: features for all events are written to `raw_features.json` in the scratch dir, so
the sweep in (3) is cheap to re-run.

    python scripts/cac_raw_arbiter.py --build     # compute + cache raw features
    python scripts/cac_raw_arbiter.py             # report
"""

import argparse
import collections
import importlib.util
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _load("cac_grid", os.path.join(HERE, "cac_grid.py"))
R = _load("cac_raw", os.path.join(HERE, "cac_check_raw_trajectory.py"))
V = G.V

# What counts as the ego "actually" doing something, measured on raw pose. Validated against
# the classifier's own labels: SteerLeft has median peak_lat +0.87 m (96% positive),
# SteerRight -0.95 m (3% positive), GoStraight -0.00 m -- so the sign convention is sound and
# these cutoffs sit near the classifier's own operating point.
LAT_T = 0.40
DV_T = 0.30


def raw_buckets(f):
    """Reduce raw window features to the same coarse buckets the scorer matches on."""
    lat = ("left" if f["peak_lat"] >= LAT_T else
           "right" if f["peak_lat"] <= -LAT_T else "straight")
    lon = ("speed_up" if f["dv"] >= DV_T else
           "slow_down" if f["dv"] <= -DV_T else "steady")
    return {"lateral": lat, "longitudinal": lon}


def build(scratch):
    idx = R.build_index(os.path.join(scratch, "ego_index.json"))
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

    events = V.build_events()
    # Group by archive so each zip is opened once.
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
            t = tsmap.get((cid, t0))
            if df is None or t is None:
                continue
            f = R.window_features(df, t)
            if f:
                out[f"{cid}|{t0}"] = f
    path = os.path.join(scratch, "raw_features.json")
    json.dump(out, open(path, "w"))
    print(f"cached raw features for {len(out)}/{len(events)} events -> {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH", "/tmp"))
    ap.add_argument("--claims", default="qwen_claims.json")
    args = ap.parse_args()

    path = os.path.join(args.scratch, "raw_features.json")
    if args.build or not os.path.exists(path):
        feats = build(args.scratch)
    else:
        feats = json.load(open(path))

    q = json.load(open(args.claims))
    b0 = V.load_b0()
    exs = G.make_extractors(b0, q)
    events = [e for e in V.build_events() if f"{e[0]}|{e[1]}" in feats]
    print(f"\n{len(events)} events with raw egomotion\n")

    ex = exs["E3"]

    # ---- Q1: is the gold CoC supported by the raw trajectory? -----------------------
    tally = collections.Counter()
    verified = []
    for cid, t0, coc, tl in events:
        rb = raw_buckets(feats[f"{cid}|{t0}"])
        cl = ex(coc)
        if not cl:
            tally["no claim extracted"] += 1
            continue
        ok = all(any(c["bucket"] == rb[c["axis"]] for c in cl if c["axis"] == a)
                 for a in {c["axis"] for c in cl})
        tally["CoC supported by raw motion" if ok else "CoC contradicted by raw motion"] += 1
        if ok:
            verified.append((cid, t0, coc, tl))
    n = len(events)
    print("Q1  Gold CoC vs raw ego motion (no meta-action classifier involved)")
    for k, v in tally.most_common():
        print(f"      {k:34s} {v:5d}  {v/n:6.1%}")

    # ---- Q2 + Q3: scorer agreement, full corpus vs verified subset -------------------
    def agreement(subset, extractor, matcher):
        g = sum(G.score_event(extractor(c), tl, t0, matcher)["binary"]
                for _, t0, c, tl in subset)
        return g / max(len(subset), 1)

    print(f"\nQ2  Scorer agreement (E3 x M5)")
    print(f"      all events        n={n:5d}   {agreement(events,ex,'M5'):.3f}")
    print(f"      CoC-verified only n={len(verified):5d}   "
          f"{agreement(verified,ex,'M5'):.3f}   <- gold is trustworthy here")

    print(f"\nQ3  Do design rankings survive on the verified subset?")
    print(f"      {'design':16s} {'all':>8s} {'verified':>10s}")
    for name, exn, m in (("E3 x M2", "E3", "M2"), ("E3 x M5", "E3", "M5"),
                         ("E3 x M7", "E3", "M7"), ("E2x x M5", "E2x", "M5"),
                         ("E2x x M2", "E2x", "M2")):
        e = exs[exn]
        print(f"      {name:16s} {agreement(events,e,m):8.3f} {agreement(verified,e,m):10.3f}")


if __name__ == "__main__":
    main()
