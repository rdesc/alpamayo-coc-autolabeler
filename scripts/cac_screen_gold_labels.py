#!/usr/bin/env python
"""Screen gold CoC reasoning labels against raw ego motion, and emit a per-event verdict.

18.6% of PAI-AV OOD gold CoC labels are contradicted by the recorded trajectory (see
`docs/cac_failure_modes.md`). Those labels cannot be satisfied by a correct policy, so they
are harmful in any downstream use -- reward training, evaluation, or SFT. This produces a
verdict table so they can be filtered out.

The screen is deliberately CONSERVATIVE. A label is only marked `contradicted` when the ego
measurably moves the OPPOSITE way to what the label claims. That criterion is
threshold-free in the sense that matters: relaxing the magnitude cutoff changes how many
events are called `unsupported`, but an opposite-signed maneuver is opposite at any cutoff.
Labels whose claimed motion is merely absent are marked `unsupported` and kept separate,
because a genuinely subtle maneuver looks the same as no maneuver.

Verdicts:
    verified      raw ego motion agrees with every axis the label claims
    contradicted  raw motion is OPPOSITE the claim on some axis   <- drop these
    unsupported   claimed motion is below the detection threshold  <- inspect, don't trust
    from_rest     ego was stationary and moves off; a "Stop"/"Yield" label describes a
                  different instant rather than being wrong (timing, not error)
    no_claim      no claim could be extracted from the text

    python scripts/cac_screen_gold_labels.py --out gold_label_screen.parquet
"""

import argparse
import collections
import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = _load("cac_raw_arbiter", os.path.join(HERE, "cac_raw_arbiter.py"))
G, V = A.G, A.V

REST_SPEED = 1.5    # m/s; below this at window start, treat sign flips as timing not error


def verdict(claims, f, lat_t, dv_t):
    if not claims:
        return "no_claim", ""
    raw = {"lateral": ("left" if f["peak_lat"] >= lat_t else
                       "right" if f["peak_lat"] <= -lat_t else "straight"),
           "longitudinal": ("speed_up" if f["dv"] >= dv_t else
                            "slow_down" if f["dv"] <= -dv_t else "steady")}
    opposed = {"left": "right", "right": "left",
               "speed_up": "slow_down", "slow_down": "speed_up"}

    worst, why = "verified", ""
    for axis in {c["axis"] for c in claims}:
        buckets = {c["bucket"] for c in claims if c["axis"] == axis}
        if raw[axis] in buckets:
            continue                                  # this axis is corroborated
        if any(opposed.get(b) == raw[axis] for b in buckets):
            if axis == "longitudinal" and f["v0"] < REST_SPEED:
                if worst == "verified":
                    worst, why = "from_rest", f"{axis}: ego at {f['v0']:.1f} m/s"
                continue
            return "contradicted", f"{axis}: claim {'/'.join(sorted(buckets))} vs raw {raw[axis]}"
        if worst == "verified":
            worst, why = "unsupported", f"{axis}: claim {'/'.join(sorted(buckets))}, raw shows none"
    return worst, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gold_label_screen.parquet")
    ap.add_argument("--claims", default="qwen_claims.json")
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH", "/tmp"))
    ap.add_argument("--lat", type=float, default=A.LAT_T)
    ap.add_argument("--dv", type=float, default=A.DV_T)
    args = ap.parse_args()

    path = os.path.join(args.scratch, "raw_features.json")
    feats = json.load(open(path)) if os.path.exists(path) else A.build(args.scratch)

    ex = G.make_extractors(V.load_b0(), json.load(open(args.claims)))["E3"]

    rows = []
    for cid, t0, coc, tl in V.build_events():
        key = f"{cid}|{t0}"
        f = feats.get(key)
        if f is None:
            continue
        v, why = verdict(ex(coc), f, args.lat, args.dv)
        rows.append({
            "clip_id": cid, "event_start_frame": t0, "coc": coc,
            "verdict": v, "reason": why,
            "peak_lat_m": round(f["peak_lat"], 3),
            "heading_deg": round(float(np.degrees(f["dyaw"])), 2),
            "dv_mps": round(f["dv"], 3),
            "v0_mps": round(f["v0"], 3),
        })

    df = pd.DataFrame(rows)
    df.to_parquet(args.out, index=False)

    n = len(df)
    print(f"screened {n} events -> {args.out}\n")
    order = ["verified", "unsupported", "contradicted", "from_rest", "no_claim"]
    c = collections.Counter(df.verdict)
    for k in order:
        if c[k]:
            print(f"  {k:14s} {c[k]:5d}  {c[k]/n:6.1%}")

    keep = int((df.verdict == "verified").sum())
    drop = int((df.verdict == "contradicted").sum())
    print(f"\n  recommended: drop {drop} contradicted ({drop/n:.1%}); "
          f"{keep} ({keep/n:.1%}) are corroborated by raw motion")
    print(f"  the {int(c['unsupported'])} unsupported events are ambiguous -- a subtle "
          f"maneuver is indistinguishable from none at this threshold")

    print("\nmost-contradicted examples:")
    bad = df[df.verdict == "contradicted"].copy()
    bad["mag"] = bad[["peak_lat_m", "dv_mps"]].abs().max(axis=1)
    for _, r in bad.nlargest(6, "mag").iterrows():
        print(f"  {r.clip_id[:8]} t0={r.event_start_frame:<4d} {r.reason}")
        print(f"      \"{r.coc[:96]}\"")


if __name__ == "__main__":
    main()
