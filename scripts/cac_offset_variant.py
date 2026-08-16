#!/usr/bin/env python
"""Does checking the trajectory at t0+2s (primary) / t0+4s (fallback) beat checking at t0?

Motivated by how the gold CoC was actually generated, not just as a hypothesis: the
annotation config (`src/coc_labeling/config/data_loader/default.yaml`) sets
`hist_length_sec=2`, `fut_length_sec=6`, and the generating prompt
(`src/coc_labeling/prompts/vlm/coc.py`) explicitly instructs the annotator to "deduce the
decision at the {hist_sec} to {DECISION_MAKING_TIME_SEC} seconds mark" -- 2 to 4 seconds on
the video's own clock, where video-time 2s IS `t0` (the boundary between history and
future). So in event-relative time the annotator's own nominal decision window is
[t0, t0+2s], with an explicit license (for lateral maneuvers specifically) to pull evidence
from anywhere up to t0+6s. The trajectory's state exactly at t0 -- what the shipped scorer
checks -- is not necessarily what the CoC was written to describe.

This replaces (not augments) the decision frame: for each claim, accept it if it matches
the trajectory's `nearest` decision at t0+2s OR at t0+4s (10Hz -> 20 / 40 frames), using the
same M5 boundary-tolerant matcher as the shipped scorer. Distinct from M6 (window
containment over a fixed 3s window, already tested in cac_grid.py and rejected on
separation) -- this checks two specific candidate instants, not "does it ever occur".

    python scripts/cac_offset_variant.py --claims qwen_claims.json
"""

import argparse
import importlib.util
import json
import os
import random

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("cac_grid", os.path.join(HERE, "cac_grid.py"))
V = G.V

FPS = 10
OFFSETS_S = (2.0, 4.0)         # primary, fallback -- seconds after t0, replacing t0 itself
OFFSETS_S_ADDITIVE = (0.0, 2.0, 4.0)  # t0 first, then +2s/+4s only as fallback candidates
OFFSETS_S_3ONLY = (3.0,)       # single-instant replace, midpoint of the +2/+4 pair
OFFSETS_S_1ONLY = (1.0,)
OFFSETS_S_2ONLY = (2.0,)


def score_event_offset(claims, timeline, t0, matcher, offsets_s=OFFSETS_S):
    """Like G.score_event, but the trajectory state is read at each offset from t0 and the
    best-matching offset wins per axis -- t0 itself is not consulted."""
    states = [G.traj_state(timeline, t0 + int(round(off * FPS))) for off in offsets_s]
    per_axis = {}
    for c in claims:
        best, scored_any = 0.0, False
        for ts in states:
            s, scored = G.match_axis(matcher, c, ts[c["axis"]])
            if scored:
                scored_any = True
                best = max(best, s)
        if scored_any:
            per_axis[c["axis"]] = max(per_axis.get(c["axis"], 0.0), best)
    if not claims:
        return {"binary": 0, "graded": 0.0, "parsed": 0, "n_scored": 0}
    if not per_axis:
        return {"binary": 0, "graded": np.nan, "parsed": 1, "n_scored": 0}
    graded = float(np.mean(list(per_axis.values())))
    return {"binary": int(all(v >= 1.0 for v in per_axis.values())),
            "graded": graded, "parsed": 1, "n_scored": len(per_axis)}


LON_ALTS = ["speed_up", "slow_down", "steady", "reverse"]
LAT_ALTS = ["left", "right", "straight"]


def vacuous_axis_rate(events, matcher, offsets_s):
    """Fraction of (event, axis) slots where EVERY possible claim value would pass.

    Same check as coc_action_consistency_v2.py's selftest / the M7 analysis: separation
    can't see this, because a corrupted claim that was never scored either way leaves the
    gold-vs-flipped gap unchanged. This enumerates every alternative on each axis directly.
    """
    n_vacuous, n_total = 0, 0
    for _, t0, _, tl in events:
        states = [G.traj_state(tl, t0 + int(round(off * FPS))) for off in offsets_s]
        for axis, alts in (("longitudinal", LON_ALTS), ("lateral", LAT_ALTS)):
            n_total += 1
            all_pass = True
            for alt in alts:
                claim = {"axis": axis, "bucket": alt, "magnitude": None}
                best = 0.0
                for ts in states:
                    s, scored = G.match_axis(matcher, claim, ts[axis])
                    if scored:
                        best = max(best, s)
                if best < 1.0:
                    all_pass = False
                    break
            if all_pass:
                n_vacuous += 1
    return n_vacuous / n_total, n_vacuous, n_total


FINE_OFFSETS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def sweep(events, ex, matcher, seed=42, label=""):
    """Fine-grained single-instant offset sweep, printed as one table."""
    rng = random.Random(seed)
    shuf = [e[2] for e in events]
    rng.shuffle(shuf)
    base = pd.DataFrame([G.score_event(ex(coc), tl, t0, matcher) for _, t0, coc, tl in events])
    print(f"\n=== {label} (n={len(events)}) ===")
    print(f"{'offset':>7s} {'gold':>7s} {'hard_neg':>9s} {'hard_sep':>9s} "
          f"{'vacuous':>8s} {'up':>4s} {'down':>5s} {'net':>5s}")
    for off in FINE_OFFSETS:
        g = pd.DataFrame([score_event_offset(ex(coc), tl, t0, matcher, (off,))
                           for _, t0, coc, tl in events])
        h = pd.DataFrame([score_event_offset(ex(G.hard_negative(coc)), tl, t0, matcher, (off,))
                           for _, t0, coc, tl in events])
        rate, _, _ = vacuous_axis_rate(events, matcher, (off,))
        up = sum(1 for i in range(len(events)) if base.binary[i] == 0 and g.binary[i] == 1)
        down = sum(1 for i in range(len(events)) if base.binary[i] == 1 and g.binary[i] == 0)
        print(f"{off:7.1f} {g.binary.mean():7.3f} {h.binary.mean():9.3f} "
              f"{g.binary.mean()-h.binary.mean():9.3f} {rate:7.1%} {up:4d} {down:5d} {up-down:+5d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="qwen_claims.json")
    ap.add_argument("--matcher", default="M5")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args()

    b0 = V.load_b0()
    qwen = json.load(open(args.claims)) if os.path.exists(args.claims) else None
    if qwen is None:
        raise SystemExit(f"{args.claims} not found -- needed for the E3 extractor")
    extractors = G.make_extractors(b0, qwen)
    ex, ename = extractors["E3"], "E3"

    events = V.build_events()
    rng = random.Random(args.seed)
    shuf = [e[2] for e in events]
    rng.shuffle(shuf)
    print(f"{len(events)} gold events, extractor={ename}, matcher={args.matcher}, "
          f"offsets={OFFSETS_S}s\n")

    base = pd.DataFrame([G.score_event(ex(coc), tl, t0, args.matcher) for _, t0, coc, tl in events])
    base_neg = pd.DataFrame([G.score_event(ex(sc), tl, t0, args.matcher)
                              for (_, t0, _, tl), sc in zip(events, shuf)])
    base_hard = pd.DataFrame([G.score_event(ex(G.hard_negative(coc)), tl, t0, args.matcher)
                               for _, t0, coc, tl in events])

    def score_all(offs):
        g = pd.DataFrame([score_event_offset(ex(coc), tl, t0, args.matcher, offs)
                           for _, t0, coc, tl in events])
        n = pd.DataFrame([score_event_offset(ex(sc), tl, t0, args.matcher, offs)
                           for (_, t0, _, tl), sc in zip(events, shuf)])
        h = pd.DataFrame([score_event_offset(ex(G.hard_negative(coc)), tl, t0, args.matcher, offs)
                           for _, t0, coc, tl in events])
        return g, n, h

    def summarize(name, g, n, h):
        print(f"{name:26s} gold={g.binary.mean():.3f}  shuf_neg={n.binary.mean():.3f}  "
              f"hard_neg={h.binary.mean():.3f}  sep={g.binary.mean()-n.binary.mean():.3f}  "
              f"hard_sep={g.binary.mean()-h.binary.mean():.3f}")

    variants = [
        ("t0 only (nearest)", (0.0,)),
        ("t0+1s only", OFFSETS_S_1ONLY),
        ("t0+2s only", OFFSETS_S_2ONLY),
        ("t0+3s only", OFFSETS_S_3ONLY),
        (f"t0+{OFFSETS_S} OR (replace)", OFFSETS_S),
        (f"t0 or +{OFFSETS_S_ADDITIVE[1:]} (fallback)", OFFSETS_S_ADDITIVE),
    ]
    scored = {}
    for name, offs in variants:
        g, n, h = score_all(offs)
        scored[name] = g
        summarize(name, g, n, h)

    print()
    for name, offs in variants:
        rate, nv, nt = vacuous_axis_rate(events, args.matcher, offs)
        print(f"  vacuous axes [{name:26s}]: {nv:4d}/{nt} = {rate:.1%}")

    base = scored["t0 only (nearest)"]
    print()
    for name in ("t0+1s only", "t0+2s only", "t0+3s only"):
        g = scored[name]
        up = sum(1 for i in range(len(events)) if base.binary[i] == 0 and g.binary[i] == 1)
        down = sum(1 for i in range(len(events)) if base.binary[i] == 1 and g.binary[i] == 0)
        print(f"{name} vs t0-only: {up} FAIL->PASS, {down} PASS->FAIL")

    add = scored[f"t0 or +{OFFSETS_S_ADDITIVE[1:]} (fallback)"]
    flips_up = [i for i in range(len(events)) if base.binary[i] == 0 and add.binary[i] == 1]
    flips_down = [i for i in range(len(events)) if base.binary[i] == 1 and add.binary[i] == 0]
    print(f"\nfallback variant vs t0-only:")
    print(f"  {len(flips_up)} events flip FAIL(t0) -> PASS(t0 or +2/+4s)")
    print(f"  {len(flips_down)} events flip PASS(t0) -> FAIL(t0 or +2/+4s)  "
          f"(should be 0 -- t0 is always still checked first)")

    if flips_up:
        print(f"\nfirst {min(args.show, len(flips_up))} FAIL->PASS examples (fallback variant):")
        for i in flips_up[:args.show]:
            cid, t0, coc, tl = events[i]
            print(f"  clip {cid[:8]} t0={t0}  \"{coc[:90]}\"")
    if flips_down:
        print(f"\nfirst {min(args.show, len(flips_down))} PASS->FAIL examples (fallback variant, unexpected):")
        for i in flips_down[:args.show]:
            cid, t0, coc, tl = events[i]
            print(f"  clip {cid[:8]} t0={t0}  \"{coc[:90]}\"")

    print("\n" + "=" * 70)
    print("Fine-grained single-offset sweep, all events and by split")
    print("=" * 70)
    sweep(events, ex, args.matcher, args.seed, "all")
    sweep(V.build_events("train"), ex, args.matcher, args.seed, "train")
    sweep(V.build_events("val"), ex, args.matcher, args.seed, "val")


if __name__ == "__main__":
    main()
