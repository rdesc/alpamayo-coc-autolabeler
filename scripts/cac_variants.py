#!/usr/bin/env python
"""Compare CoC-action consistency scorer designs against gold PAI-AV OOD labels.

The gold CoC is auto-labeled to agree with the ego trajectory, so a *perfect* scorer
would report ~1.0 agreement. Any shortfall is the scorer's error budget. The baseline
(`~/repos/alpamayo1.5/coc_action_consistency.py`, "B0") reports 0.825 on val / 0.794 on
train using its own kinematic classifier over a fixed 3 s window on `gt_xy`.

This harness holds the CoC side fixed (B0's regex parser, imported unmodified) and swaps
the *trajectory* side to alpamayo-coc-autolabeler's 10 Hz meta-action timelines
(`final_outputs/<clip_id>.txt`), so the delta isolates the trajectory-side detector.

Several timeline->decision strategies are evaluated, since "what the trajectory decided
at t0" is exactly the underdetermined part:

  active     : the segment covering event_start_frame
  window     : longest-overlap segment within [t0, t0+W)
  onset      : first segment *starting* at/after t0 (falling back to active)
  dominant   : longest-overlap segment, but non-neutral tokens beat neutral ones

A shuffled-CoC negative control is scored alongside: pairing each timeline with another
clip's CoC must score far lower, otherwise a variant is winning by drifting toward
always-match rather than by being right.

  python scripts/cac_variants.py
"""

import argparse
import importlib.util
import json
import os
import random
import re
from collections import defaultdict

import numpy as np
import pandas as pd

B0_PATH = os.path.expanduser("~/repos/alpamayo1.5/coc_action_consistency.py")
REASONING_PARQUET = os.path.expanduser(
    "~/datasets/pai_av_dataset/reasoning/ood_reasoning.parquet"
)
FINAL_OUTPUTS = "/opt/dlami/nvme/rod/datasets/pai_av_ood/meta_action_out/final_outputs"

WINDOW_FRAMES = 30  # 3.0 s at 10 Hz, matching B0's DECISION_WINDOW_S


def load_b0():
    """Import the alpamayo1.5 baseline module by path (it is not an installed package)."""
    spec = importlib.util.spec_from_file_location("cac_b0", B0_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------- timeline parsing
SEG_RE = re.compile(
    r"^\s*(?P<label>\w+)\s*-\s*Agent:(?P<agent>[^,]+),\s*Start:(?P<start>\d+),\s*End:(?P<end>\d+)"
)

# alpamayo-coc-autolabeler tokens -> B0's coarse behavioral buckets.
LON_BUCKET = {
    "GentleAcceleration": "speed_up",
    "StrongAcceleration": "speed_up",
    "GentleDeceleration": "slow_down",
    "StrongDeceleration": "slow_down",
    "Stop": "slow_down",
    "MaintainSpeed": "steady",
    "Reverse": "reverse",
}
LAT_BUCKET = {
    "GoStraight": "straight",
    "SteerLeft": "left",
    "SharpSteerLeft": "left",
    "SteerRight": "right",
    "SharpSteerRight": "right",
    "ReverseLeft": "left",
    "ReverseRight": "right",
}
NEUTRAL = {"steady", "straight"}


def parse_timeline(path):
    """Read final_outputs/<clip>.txt into {'lon': [(start,end,bucket,label)], 'lat': [...]}."""
    lon, lat = [], []
    with open(path) as fh:
        for line in fh:
            m = SEG_RE.match(line)
            if not m:
                continue
            label = m.group("label")
            start, end = int(m.group("start")), int(m.group("end"))
            if label in LON_BUCKET:
                lon.append((start, end, LON_BUCKET[label], label))
            elif label in LAT_BUCKET:
                lat.append((start, end, LAT_BUCKET[label], label))
    lon.sort()
    lat.sort()
    return {"lon": lon, "lat": lat}


# ------------------------------------------------------------------ decision strategies
def _overlap(seg, lo, hi):
    return max(0, min(seg[1], hi) - max(seg[0], lo))


def decide(segs, t0, strategy, window=WINDOW_FRAMES):
    """Reduce a segment list to the single coarse bucket describing the decision at t0."""
    if not segs:
        return None
    hi = t0 + window

    if strategy in ("active", "nearest"):
        covering = [s for s in segs if s[0] <= t0 < s[1]]
        if covering:
            # "active" tie-breaks by longest segment; "nearest" by the most recently
            # begun one. Segments can overlap by a frame at a transition, and when a
            # new maneuver starts exactly at t0 that transition IS the decision -- the
            # longest-wins rule keeps the outgoing segment instead.
            key = (lambda s: s[1] - s[0]) if strategy == "active" else (lambda s: s[0])
            return max(covering, key=key)[2]
        after = [s for s in segs if s[0] >= t0]
        return min(after, key=lambda s: s[0])[2] if after else None

    if strategy == "onset":
        starting = [s for s in segs if t0 <= s[0] < hi]
        if starting:
            return min(starting, key=lambda s: s[0])[2]
        return decide(segs, t0, "active", window)

    overlapping = [(s, _overlap(s, t0, hi)) for s in segs]
    overlapping = [(s, o) for s, o in overlapping if o > 0]
    if not overlapping:
        return decide(segs, t0, "active", window)

    if strategy == "window":
        return max(overlapping, key=lambda p: p[1])[0][2]

    if strategy == "dominant":
        # Prefer a non-neutral maneuver when one occupies a real share of the window;
        # a brief steer inside a mostly-straight window is still the stated decision.
        nonneutral = [(s, o) for s, o in overlapping if s[2] not in NEUTRAL]
        if nonneutral:
            best, o = max(nonneutral, key=lambda p: p[1])
            if o >= 0.25 * window:
                return best[2]
        return max(overlapping, key=lambda p: p[1])[0][2]

    raise ValueError(strategy)


STRATEGIES = ["active", "nearest", "window", "onset", "dominant"]


# ------------------------------------------------------------------- patched CoC parser
# Two leaks in B0's `parse_reasoning`, both found by hand-inspecting mismatches:
#
#  1. "adapt speed for <hazard>" maps to LON_STEADY via `adapt\w*`, but in this corpus it
#     always precedes a hazard (construction zone, cones, curve) and means slow down.
#  2. `proceed\w*` / `continue\w*` assert LON_STEADY even when the decision clause is
#     purely lateral ("Steer right to proceed along the route ..."). B0 deliberately
#     excludes lateral verbs from the longitudinal rules for exactly this reason; these
#     two verbs slip past because "to proceed" is not one of its causal connectors.
_ADAPT_HAZARD = re.compile(
    r"\badapt\w*\s+(?:its\s+|the\s+)?speed\b(?!\s*$)", re.IGNORECASE
)
_LEADING_LAT = re.compile(
    r"^\s*(?:gently\s+|slightly\s+)?(?:nudg|steer|turn|swerv|veer|merg|shift|bear)\w*\b",
    re.IGNORECASE,
)


# ------------------------------------------------------------------------- E1 (coc_agent)
# `VLMCoCAgent._parse_lateral_from_effect_text`, inlined verbatim: importing coc_agent
# pulls in openai/vlm client deps this harness does not need. Lateral-only, 4 classes,
# first-match-wins -- the repo's pre-existing extractor, included as the honest baseline.
def parse_reasoning_e1(text):
    t = (text or "").lower()
    has_left = " left" in f" {t}" or "left " in t
    has_right = " right" in f" {t}" or "right " in t
    direction = "left" if (has_left and not has_right) else ("right" if (has_right and not has_left) else "")
    if any(p in t for p in ("lane change", "change lane", "change lanes")):
        typ = "lane_change"
    elif any(p in t for p in ("nudge", "leftward", "rightward")):
        typ = "nudge"
    elif "keep lane" in t:
        typ = "keep_lane"
    elif "turn" in t:
        typ = "turn"
    else:
        typ = "unknown"
    # Map its 4 classes onto the coarse lateral buckets so it is comparable at all.
    if typ == "unknown":
        lat = None
    elif typ == "keep_lane":
        lat = "straight"
    else:
        lat = direction if direction in ("left", "right") else "straight"
    return {"lon": None, "lat": lat, "parsed": lat is not None}


# B0 truncates the CoC at the first causal connector so justification text cannot be read
# as a maneuver. Its connector list misses the temporal/participial ones this corpus
# actually uses -- "Gentle deceleration after passing the lead vehicle on the left" keeps
# "on the left" in the decision clause and yields a spurious lateral LEFT claim. These are
# the connectors the Qwen extractor was observed to handle and the regex was not.
_EXTRA_CAUSAL = re.compile(
    r"\b(?:after|before|following|near(?:ing)?|approach\w*|past|beyond|"
    r"once|until|during|through(?:out)?|ahead of|next to|alongside)\b",
    re.IGNORECASE,
)


def make_clause_splitter(b0, extended):
    """Return f(text) -> decision clause, optionally with the extra connectors above."""

    def split(s):
        s = (s or "").strip()
        cuts = [m.start() for m in (b0._CAUSAL.search(s),) if m]
        if extended:
            m2 = _EXTRA_CAUSAL.search(s)
            if m2:
                cuts.append(m2.start())
        return s[: min(cuts)] if cuts else s

    return split


def make_extended_parser(b0):
    """B0's parser with the widened causal truncation (E2x)."""
    split = make_clause_splitter(b0, extended=True)

    def parse(text):
        clause = split(text)
        out = dict(b0.parse_reasoning(clause)) if clause.strip() else \
            {"lon": None, "lat": None, "parsed": False}
        # A clause truncated to nothing still carries its leading decision verb, so fall
        # back to B0's own clause when the widened cut removed everything.
        if not out["parsed"]:
            out = dict(b0.parse_reasoning(text))
        out["parsed"] = (out["lon"] is not None) or (out["lat"] is not None)
        return out

    return parse


def make_patched_parser(b0):
    """Wrap B0's parser, correcting the two leaks above. CoC side only; detector untouched."""

    def parse(text):
        out = dict(b0.parse_reasoning(text))
        s = (text or "").strip()
        m = b0._CAUSAL.search(s)
        clause = s[: m.start()] if m else s

        if out["lon"] == b0.LON_STEADY:
            if _ADAPT_HAZARD.search(clause):
                out["lon"] = b0.LON_SLOW_DOWN
            elif _LEADING_LAT.match(clause) and not re.search(
                r"\b(maintain\w*|keep|cruis\w*|constant|set[- ]speed)\b", clause, re.I
            ):
                out["lon"] = None
        out["parsed"] = (out["lon"] is not None) or (out["lat"] is not None)
        return out

    return parse


# ------------------------------------------------------------------------------ scoring
def score_event(timeline, coc, parse_reasoning, strategy, window=WINDOW_FRAMES, t0=0):
    """Binary (paper-faithful) + graded per-axis scores for one event."""
    ra = parse_reasoning(coc)
    traj_lon = decide(timeline["lon"], t0, strategy, window)
    traj_lat = decide(timeline["lat"], t0, strategy, window)

    lon_match = np.nan if ra["lon"] is None or traj_lon is None else int(traj_lon == ra["lon"])
    lat_match = np.nan if ra["lat"] is None or traj_lat is None else int(traj_lat == ra["lat"])

    if not ra["parsed"]:
        binary = 0
    else:
        binary = int(
            (ra["lon"] is None or traj_lon is None or traj_lon == ra["lon"])
            and (ra["lat"] is None or traj_lat is None or traj_lat == ra["lat"])
        )
    stated = [m for m in (lon_match, lat_match) if not np.isnan(m)]
    graded = float(np.mean(stated)) if stated else (0.0 if not ra["parsed"] else np.nan)

    return {
        "binary": binary,
        "graded": graded,
        "parsed": int(ra["parsed"]),
        "lon_match": lon_match,
        "lat_match": lat_match,
        "traj_lon": traj_lon,
        "traj_lat": traj_lat,
        "reason_lon": ra["lon"],
        "reason_lat": ra["lat"],
    }


def build_events(split=None):
    """Yield (clip_id, event_start_frame, coc, timeline) for every gold OOD event."""
    df = pd.read_parquet(REASONING_PARQUET)
    if split:
        df = df[df["split"] == split]
    cache = {}
    out = []
    for clip_id, row in df.iterrows():
        ev = row["events"]
        if ev is None or not isinstance(ev, (str, list, np.ndarray)):
            continue
        events = json.loads(ev) if isinstance(ev, str) else list(ev)
        path = os.path.join(FINAL_OUTPUTS, f"{clip_id}.txt")
        if not os.path.exists(path):
            continue
        if clip_id not in cache:
            cache[clip_id] = parse_timeline(path)
        tl = cache[clip_id]
        for e in events:
            e = json.loads(e) if isinstance(e, str) else e
            coc = (e.get("coc") or "").strip()
            if not coc:
                continue
            out.append((clip_id, int(e["event_start_frame"]), coc, tl))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None, choices=[None, "train", "val"])
    ap.add_argument("--window", type=int, default=WINDOW_FRAMES)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    b0 = load_b0()
    parsers = {"b0": b0.parse_reasoning, "patched": make_patched_parser(b0)}
    events = build_events(args.split)
    print(f"gold events with meta-action timelines: {len(events)}"
          f" (split={args.split or 'all'}, window={args.window} frames)\n")

    # Negative control: pair each timeline with a different clip's CoC.
    rng = random.Random(args.seed)
    shuffled = [e[2] for e in events]
    rng.shuffle(shuffled)

    rows = []
    for pname, parser in parsers.items():
      for strategy in STRATEGIES:
        gold = [score_event(tl, coc, parser, strategy, args.window, t0)
                for _, t0, coc, tl in events]
        neg = [score_event(tl, sc, parser, strategy, args.window, t0)
               for (_, t0, _, tl), sc in zip(events, shuffled)]
        g = pd.DataFrame(gold)
        n = pd.DataFrame(neg)
        rows.append({
            "parser": pname,
            "strategy": strategy,
            "binary": g.binary.mean(),
            "graded": g.graded.mean(skipna=True),
            "neg_binary": n.binary.mean(),
            "separation": g.binary.mean() - n.binary.mean(),
            "lon": g.lon_match.mean(skipna=True),
            "lat": g.lat_match.mean(skipna=True),
            "parsed": g.parsed.mean(),
            "n_lon": int(g.lon_match.notna().sum()),
            "n_lat": int(g.lat_match.notna().sum()),
        })

    res = pd.DataFrame(rows)
    print("V1 -- autolabeler 10Hz timelines x B0 regex parser")
    print("(B0 reference, its own kinematic detector on gt_xy: 0.825 val / 0.794 train)\n")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    bi = res.binary.idxmax()
    best, best_parser = res.loc[bi, "strategy"], res.loc[bi, "parser"]
    print(f"\nbest: parser={best_parser} strategy={best} -> {res.loc[bi,'binary']:.3f}")

    # Where the best combination still disagrees, on each axis.
    gold = [score_event(tl, coc, parsers[best_parser], best, args.window, t0)
            for _, t0, coc, tl in events]
    g = pd.DataFrame(gold)
    for axis in ("lon", "lat"):
        sub = g[g[f"{axis}_match"] == 0]
        conf = defaultdict(int)
        for _, r in sub.iterrows():
            conf[(r[f"reason_{axis}"], r[f"traj_{axis}"])] += 1
        print(f"\ntop {axis} mismatches (CoC said -> trajectory said), n={len(sub)}:")
        for (said, got), c in sorted(conf.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  {str(said):10s} -> {str(got):10s}  {c}")


if __name__ == "__main__":
    main()
