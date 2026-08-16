#!/usr/bin/env python
"""Does abstaining on hedge-qualified claims ("steer slightly left") beat scoring them?

Motivated by a direct empirical finding: hedge-qualified claims (magnitude == "gentle",
stated in the CoC text itself -- "slightly", "gently", ...) score very differently from
unhedged claims of the same bucket, but ONLY on the lateral axis:

    axis            hedged   unhedged
    lateral          0.512      0.952   (n=43 vs 836)
    longitudinal      0.940      0.942   (n=216 vs 1006)

Longitudinal hedge claims ("gentle deceleration", "gently accelerate") are indistinguishable
in accuracy from plain ones -- they are almost always exactly right, because the trajectory
side genuinely was in a Gentle* segment. There is no ambiguity to abstain from there, and an
earlier version of this script abstained on both axes, which turned out to mostly throw away
216 correctly-scored longitudinal claims for a one-point accuracy move that lateral alone
already produces. Abstention is restricted to the LATERAL axis only.

Digging into the lateral failures: most trace to the trajectory reading `GoStraight` -- the
nudge is real but too small to cross the segmenter's own threshold into a distinct lateral
segment, which is the same dead-band already documented as failure mode D1.

This matcher (M5-abstain) is M5 with one change: a LATERAL claim whose own extracted
magnitude is "gentle" is not scored at all -- scored=False, same treatment M1 already gives
an unstated magnitude. Longitudinal claims and "strong"-qualified claims are untouched.

    python scripts/cac_abstain_variant.py --claims qwen_claims.json
"""

import argparse
import importlib.util
import json
import os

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

LON_ALTS = ["speed_up", "slow_down", "steady", "reverse"]
LAT_ALTS = ["left", "right", "straight"]


def match_axis_abstain(claim, ts):
    """M5, but abstain (scored=False) on a LATERAL claim whose own text states 'gentle'.

    Longitudinal hedge claims are left alone -- they score at parity with unhedged ones
    (see module docstring), so abstaining on them would only cost coverage for no gain.
    """
    if claim["axis"] == "lateral" and claim["magnitude"] == "gentle":
        return 0.0, False
    return G.match_axis("M5", claim, ts)


def score_event_abstain(claims, timeline, t0):
    """Like G.score_event, but a claim can be withdrawn (abstained) rather than judged.

    Critical distinction from the shipped scorer's fallback: "no claim was ever extracted"
    (unparseable CoC, Sec 5.3.2's rule) is a real failure and stays binary=0. "Claims were
    extracted but every one of them got abstained" is NOT a failure -- it means the event
    should leave the scored population entirely, or abstaining is just relabeling noise as
    automatic wrongness, which defeats the purpose. `event_abstained=True` marks that case
    so the caller can exclude it from accuracy/hard_neg denominators.
    """
    ts = G.traj_state(timeline, t0)
    per_axis = {}
    for c in claims:
        s, scored = match_axis_abstain(c, ts[c["axis"]])
        if not scored:
            continue
        per_axis[c["axis"]] = max(per_axis.get(c["axis"], 0.0), s)
    if not claims:
        return {"binary": 0, "graded": 0.0, "parsed": 0, "n_scored": 0, "event_abstained": False}
    if not per_axis:
        return {"binary": 0, "graded": np.nan, "parsed": 1, "n_scored": 0, "event_abstained": True}
    graded = float(np.mean(list(per_axis.values())))
    return {"binary": int(all(v >= 1.0 for v in per_axis.values())),
             "graded": graded, "parsed": 1, "n_scored": len(per_axis), "event_abstained": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="qwen_claims.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    b0 = V.load_b0()
    qwen = json.load(open(args.claims)) if os.path.exists(args.claims) else None
    if qwen is None:
        raise SystemExit(f"{args.claims} not found -- needed for the E3 extractor")
    extractors = G.make_extractors(b0, qwen)
    ex = extractors["E3"]

    events = V.build_events()
    print(f"{len(events)} gold events, extractor=E3, matcher=M5 vs M5-abstain\n")

    # ---- headline: binary accuracy + hard_neg (text-level corruption, same as shipped) ----
    base = pd.DataFrame([G.score_event(ex(coc), tl, t0, "M5") for _, t0, coc, tl in events])
    abst = pd.DataFrame([score_event_abstain(ex(coc), tl, t0) for _, t0, coc, tl in events])

    base_hardneg = pd.DataFrame([G.score_event(ex(G.hard_negative(coc)), tl, t0, "M5")
                                  for _, t0, coc, tl in events])
    abst_hardneg = pd.DataFrame([score_event_abstain(ex(G.hard_negative(coc)), tl, t0)
                                  for _, t0, coc, tl in events])

    kept = ~abst.event_abstained
    print(f"{sum(abst.event_abstained)} of {len(events)} events fully abstained "
          f"(every claim was hedge-worded) -- excluded from the population below, not scored 0.\n")

    def summarize(name, g, h, mask=None):
        if mask is not None:
            g, h = g[mask], h[mask]
        print(f"{name:14s} n={len(g):4d}  accuracy={g.binary.mean():.3f}  "
              f"hard_neg={h.binary.mean():.3f}  hard_sep={g.binary.mean()-h.binary.mean():.3f}")

    summarize("M5 (shipped)", base, base_hardneg)
    summarize("M5-abstain", abst, abst_hardneg, mask=kept)

    flips_down = [i for i in range(len(events))
                  if kept[i] and base.binary[i] == 1 and abst.binary[i] == 0]
    flips_up = [i for i in range(len(events))
                if kept[i] and base.binary[i] == 0 and abst.binary[i] == 1]
    removed_from_fail = [i for i in range(len(events))
                          if not kept[i] and base.binary[i] == 0]
    removed_from_pass = [i for i in range(len(events))
                          if not kept[i] and base.binary[i] == 1]
    print(f"\nOf events kept in the population:")
    print(f"  {len(flips_up)} flip FAIL -> PASS")
    print(f"  {len(flips_down)} flip PASS -> FAIL (should be 0 -- abstaining a claim can only "
          f"drop a constraint, never create a new failure)")
    print(f"Of the {sum(abst.event_abstained)} events removed from the population entirely:")
    print(f"  {len(removed_from_fail)} were previously scored FAIL under M5 (shipped)")
    print(f"  {len(removed_from_pass)} were previously scored PASS under M5 (shipped)")

    if flips_up:
        print(f"\nFAIL->PASS examples (kept in population, hedge claim on a losing axis dropped):")
        for i in flips_up[:8]:
            cid, t0, coc, tl = events[i]
            print(f"  clip {cid[:8]} t0={t0}  \"{coc[:100]}\"")

    # ---- per-bucket table, recomputed under M5-abstain ----
    print("\n" + "=" * 70)
    print("Per-claim (per-bucket) breakdown, M5-abstain")
    print("=" * 70)
    rows = {}
    for cid, t0, coc, tl in events:
        claims = ex(coc)
        ts = G.traj_state(tl, t0)
        for c in claims:
            axis, bucket = c["axis"], c["bucket"]
            s, scored = match_axis_abstain(c, ts[axis])
            key = (axis, bucket)
            r = rows.setdefault(key, {"n": 0, "n_abstained": 0, "acc": 0, "hardneg": 0})
            if not scored:
                r["n_abstained"] += 1
                continue
            r["n"] += 1
            r["acc"] += int(s >= 1.0)
            fc = dict(c, bucket=G._FLIP_BUCKET[bucket])
            fs, fscored = match_axis_abstain(fc, ts[axis])
            r["hardneg"] += int(fscored and fs >= 1.0)

    order = [("longitudinal", b) for b in LON_ALTS] + [("lateral", b) for b in LAT_ALTS]
    print(f"{'bucket':10s} {'n_scored':9s} {'n_abstained':11s} {'accuracy':9s} {'hard_neg':9s}")
    for key in order:
        r = rows.get(key, {"n": 0, "n_abstained": 0, "acc": 0, "hardneg": 0})
        n = r["n"]
        acc = r["acc"] / n if n else float("nan")
        hn = r["hardneg"] / n if n else float("nan")
        print(f"{key[1]:10s} {n:9d} {r['n_abstained']:11d} {acc:9.3f} {hn:9.3f}")


if __name__ == "__main__":
    main()
