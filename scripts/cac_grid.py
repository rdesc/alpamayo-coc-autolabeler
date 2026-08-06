#!/usr/bin/env python
"""Full extractor x matcher grid for CoC-action consistency scorer designs.

Scores every PAI-AV OOD gold (CoC, meta-action timeline) pair. The gold CoC is
auto-labeled to agree with the trajectory, so a perfect scorer reports ~1.0; the shortfall
is the scorer's error budget. Reference point: `~/repos/alpamayo1.5/coc_action_consistency.py`
("B0", its own kinematic detector on gt_xy over a fixed 3 s window) reports 0.825 val /
0.794 train.

Extractors (CoC text -> claims)
  E1  coc_agent._parse_lateral_from_effect_text -- lateral-only, 4-class, first-match
  E2  alpamayo1.5 parse_reasoning -- both axes, coarse buckets, explicit-axis, single-claim
  E2p E2 + two regex leak fixes (see cac_variants.make_patched_parser)
  E3  Qwen3-VL-8B -- both axes, coarse buckets, multi-claim, magnitude
  E4  E3's claims including the causal class

Matchers (claims + timeline -> score)
  M1  strict equality including magnitude (scored only where the CoC states magnitude)
  M2  coarse-bucket equality
  M3  causal equivalence-class containment (E4 claims only)
  M4  hybrid: coarse-bucket core + magnitude as a soft bonus

All cells share one timeline->decision reduction ("nearest": the most recently begun
segment covering the decision frame), which won the strategy sweep in cac_variants.py.

    python scripts/cac_grid.py --claims qwen_claims.json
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


V = _load("cac_variants", os.path.join(HERE, "cac_variants.py"))

# Fine autolabeler tokens -> magnitude, for M1/M4.
MAGNITUDE = {
    "GentleAcceleration": "gentle", "StrongAcceleration": "strong",
    "GentleDeceleration": "gentle", "StrongDeceleration": "strong",
    "SteerLeft": "gentle", "SteerRight": "gentle",
    "SharpSteerLeft": "strong", "SharpSteerRight": "strong",
}

# Causal classes -> kinematic equivalence class (M3). Classes that share a signature are
# deliberately collapsed: ego kinematics cannot separate them.
CAUSE_EQUIV = {
    "stop_static": "decel_to_rest", "yield": "decel_to_rest", "gap_search": "decel_to_rest",
    "lead_following": "steady_ish", "set_speed": "steady_ish",
    "accel_pass": "accelerating",
    "speed_adaptation": None,        # unfalsifiable from kinematics -- never scored
}
BUCKET_EQUIV = {
    "slow_down": "decel_to_rest", "steady": "steady_ish",
    "speed_up": "accelerating", "reverse": "reversing",
}

STRATEGY = "nearest"
WINDOW = 30


# ------------------------------------------------------------------------- claim sources
def claims_from_axis_dict(d):
    """Adapt a regex parser's {lon, lat} dict into the claim-list interface."""
    out = []
    if d.get("lon"):
        out.append({"axis": "longitudinal", "bucket": d["lon"], "magnitude": None, "cause": None})
    if d.get("lat"):
        out.append({"axis": "lateral", "bucket": d["lat"], "magnitude": None, "cause": None})
    return out


def make_extractors(b0, qwen_claims):
    e2 = b0.parse_reasoning
    e2p = V.make_patched_parser(b0)
    ex = {
        "E1": lambda t: claims_from_axis_dict(V.parse_reasoning_e1(t)),
        "E2": lambda t: claims_from_axis_dict(e2(t)),
        "E2p": lambda t: claims_from_axis_dict(e2p(t)),
        "E2x": lambda t: claims_from_axis_dict(V.make_extended_parser(b0)(t)),
    }
    if qwen_claims is not None:
        ex["E3"] = lambda t: [dict(c, cause=None) for c in qwen_claims.get(t, [])]
        ex["E4"] = lambda t: list(qwen_claims.get(t, []))
    return ex


# -------------------------------------------------------------------------- trajectory side
def traj_state(timeline, t0):
    """Coarse bucket + fine token + magnitude per axis at the decision frame."""
    st = {}
    for axis, key in (("longitudinal", "lon"), ("lateral", "lat")):
        segs = timeline[key]
        bucket = V.decide(segs, t0, STRATEGY, WINDOW)
        covering = [s for s in segs if s[0] <= t0 < s[1]]
        after = [s for s in segs if s[0] >= t0]
        if covering:
            seg = max(covering, key=lambda s: s[0])
        elif after:
            seg = min(after, key=lambda s: s[0])
        else:
            # t0 past the last segment (event frame beyond the labeled span): fall back
            # to the final segment rather than dropping the event.
            seg = max(segs, key=lambda s: s[0]) if segs else None
        st[axis] = {
            "bucket": bucket,
            "token": seg[3] if seg else None,
            "magnitude": MAGNITUDE.get(seg[3]) if seg else None,
            # Every bucket the ego actually exhibits during the decision window. A CoC
            # describes the upcoming maneuver, which may begin a beat after the decision
            # frame -- reading only the state at t0 misses it.
            "window": {s[2] for s in segs if s[0] < t0 + WINDOW and s[1] > t0},
        }
    return st


# --------------------------------------------------------------------------------- matchers
def match_axis(matcher, claim, ts):
    """Return (score, scored?) for one claim against the trajectory state on its axis.

    scored=False means this claim is deliberately not judged (no ground truth to judge it
    against), and is excluded from the mean rather than counted as a failure.
    """
    if ts["bucket"] is None:
        return 0.0, False

    if matcher == "M1":
        if claim["magnitude"] is None or ts["magnitude"] is None:
            return 0.0, False        # magnitude unstated -> nothing to check strictly
        return float(claim["bucket"] == ts["bucket"]
                     and claim["magnitude"] == ts["magnitude"]), True

    if matcher == "M2":
        return float(claim["bucket"] == ts["bucket"]), True

    if matcher == "M3":
        if claim["axis"] == "lateral":
            return float(claim["bucket"] == ts["bucket"]), True
        cause = claim.get("cause")
        if cause is None:
            return float(claim["bucket"] == ts["bucket"]), True
        want = CAUSE_EQUIV.get(cause, "__unknown__")
        if want is None:
            return 0.0, False        # speed_adaptation: unfalsifiable, never scored
        return float(want == BUCKET_EQUIV.get(ts["bucket"])), True

    if matcher == "M5":
        # Boundary-tolerant. 63% of M2's failures are disputes about where one bucket ends
        # and the next begins (steady vs gentle-decel; straight vs gentle-steer), not about
        # what the ego did. Accept the adjacent bucket ONLY when the trajectory's own token
        # is the gentle one -- a strong decel or sharp steer is never "steady"/"straight".
        if claim["bucket"] == ts["bucket"]:
            return 1.0, True
        gentle = ts["magnitude"] == "gentle"
        if claim["axis"] == "longitudinal":
            adjacent = {claim["bucket"], ts["bucket"]} in ({"steady", "slow_down"},
                                                           {"steady", "speed_up"})
        else:
            adjacent = "straight" in (claim["bucket"], ts["bucket"])
        # Full acceptance, not partial credit: this matcher's claim is that these pairs ARE
        # consistent. Whether that is true or merely lenient is settled by the separation
        # column -- leniency lifts the shuffled control just as much as the gold.
        return (1.0 if (gentle and adjacent) else 0.0), True

    if matcher == "M7":
        # M5, made symmetric. M5 only tolerates the boundary when the trajectory token is
        # the gentle one, but MaintainSpeed/GoStraight carry no magnitude, so the tolerance
        # never fires from the neutral side of the same boundary. M7 admits both directions.
        # Risk: this makes direction unfalsifiable whenever the trajectory reads neutral --
        # the flipped-CoC control is the test of whether that risk is real.
        if claim["bucket"] == ts["bucket"]:
            return 1.0, True
        neutral_traj = ts["token"] in ("MaintainSpeed", "GoStraight")
        gentle = ts["magnitude"] == "gentle" or neutral_traj
        if claim["axis"] == "longitudinal":
            adjacent = {claim["bucket"], ts["bucket"]} in ({"steady", "slow_down"},
                                                           {"steady", "speed_up"})
        else:
            adjacent = "straight" in (claim["bucket"], ts["bucket"])
        return (1.0 if (gentle and adjacent) else 0.0), True

    if matcher == "M8":
        # M5 core + causal claim as a veto that cannot override the kinematic match.
        # M3's failure mode was replacing the extracted bucket with the cause's equivalence
        # class, discarding what the model actually said the ego did. Here the bucket stays
        # primary and the cause can only *contradict* it -- e.g. "lead_following" asserted
        # while the trajectory is braking hard.
        base, _ = match_axis("M5", claim, ts)
        cause = claim.get("cause")
        if base < 1.0 or claim["axis"] != "longitudinal" or not cause:
            return base, True
        want = CAUSE_EQUIV.get(cause, "__unknown__")
        if want is None or want == "__unknown__":
            return base, True        # unfalsifiable or unknown cause: no veto
        return (base if want == BUCKET_EQUIV.get(ts["bucket"]) else 0.0), True

    if matcher == "M6":
        # Window containment: the claim matches if the ego exhibits that bucket ANYWHERE in
        # the decision window, not only at the decision frame. Unlike M5 this does not relax
        # what counts as a match -- direction and bucket must still be exactly right -- it
        # only widens when the maneuver is allowed to happen.
        return float(claim["bucket"] in ts["window"]), True

    if matcher == "M4":
        core = float(claim["bucket"] == ts["bucket"])
        if core and claim["magnitude"] and ts["magnitude"]:
            core = 1.0 if claim["magnitude"] == ts["magnitude"] else 0.75
        return core, True

    raise ValueError(matcher)


def score_event(claims, timeline, t0, matcher):
    """Binary + graded score for one event. Multi-claim: best match per axis."""
    ts = traj_state(timeline, t0)
    per_axis = {}
    for c in claims:
        s, scored = match_axis(matcher, c, ts[c["axis"]])
        if not scored:
            continue
        # Best-match-wins within an axis, so a compound sentence is not penalized for the
        # clause the trajectory happens not to be showing at t0.
        per_axis[c["axis"]] = max(per_axis.get(c["axis"], 0.0), s)
    if not claims:
        return {"binary": 0, "graded": 0.0, "parsed": 0, "n_scored": 0}
    if not per_axis:
        return {"binary": 0, "graded": np.nan, "parsed": 1, "n_scored": 0}
    graded = float(np.mean(list(per_axis.values())))
    return {"binary": int(all(v >= 1.0 for v in per_axis.values())),
            "graded": graded, "parsed": 1, "n_scored": len(per_axis)}


_SWAPS = [
    (r"\bleft\b", "right"), (r"\bright\b", "left"),
    (r"\bleftward\b", "rightward"), (r"\brightward\b", "leftward"),
    (r"\baccelerat", "decelerat"), (r"\bdecelerat", "accelerat"),
    (r"\bacceleration\b", "deceleration"), (r"\bdeceleration\b", "acceleration"),
    (r"\bspeed up\b", "slow down"), (r"\bslow down\b", "speed up"),
    (r"\bslow\b", "speed up"), (r"\bstop\b", "accelerate"),
    # Without these, 28% of this corpus has no flippable token and the "corrupted" CoC is
    # byte-identical to the gold -- which silently inflates the control's score.
    (r"\bgo straight\b", "turn left"), (r"\bstraight ahead\b", "turn left"),
    (r"\bcontinue straight\b", "turn left"),
    (r"\bkeep lane\b", "change lanes left"), (r"\bkeep in lane\b", "change lanes left"),
    (r"\bmaintain lane\b", "change lanes left"), (r"\bstay in lane\b", "change lanes left"),
    (r"\bmaintain speed\b", "decelerate"), (r"\bmaintain\b", "decelerate"),
    (r"\bkeep distance\b", "accelerate"), (r"\bkeep a safe distance\b", "accelerate"),
    (r"\bresume speed\b", "decelerate"), (r"\byield\b", "accelerate"),
    (r"\badapt speed\b", "accelerate"), (r"\bcruis", "decelerat"),
    (r"\bproceed\b", "decelerate"), (r"\bwait\b", "accelerate"),
    (r"\bhold\b", "accelerate"), (r"\bcreep\b", "accelerate"),
]


def hard_negative(text):
    """Minimally corrupt a CoC: flip its stated direction / longitudinal sense, keep the rest.

    The shuffled control pairs a timeline with an unrelated CoC, which is far easier to
    reject than the failure an RL reward must actually catch -- reasoning that is about the
    right scene but states the wrong decision. A matcher that scores this nearly as high as
    the gold is not a usable reward however well it does against shuffled text.
    """
    import re as _re
    # Simultaneous substitution, so left->right->left does not round-trip.
    pat = _re.compile("|".join(f"({p})" for p, _ in _SWAPS), _re.IGNORECASE)
    repl = [r for _, r in _SWAPS]

    def sub(m):
        return repl[m.lastindex - 1]

    return pat.sub(sub, text)


_FLIP_BUCKET = {
    "left": "right", "right": "left", "straight": "left",
    "speed_up": "slow_down", "slow_down": "speed_up", "steady": "slow_down",
    "reverse": "speed_up",
}


def flip_claims(claims):
    """Corrupt claims directly, bypassing the text.

    The text-level control can only corrupt what its vocabulary covers, and any CoC it
    misses is scored as a negative while being byte-identical to the gold -- which inflates
    the control. Flipping the extracted claims guarantees every event is genuinely wrong,
    at the cost of testing the matcher rather than the extractor+matcher end to end.
    """
    return [dict(c, bucket=_FLIP_BUCKET.get(c["bucket"], c["bucket"])) for c in claims]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default=None, help="qwen_claims.json from cac_qwen_extract.py")
    ap.add_argument("--split", default=None, choices=["train", "val"])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    b0 = V.load_b0()
    qwen = json.load(open(args.claims)) if args.claims and os.path.exists(args.claims) else None
    if args.claims and qwen is None:
        print(f"warning: {args.claims} not found -- E3/E4 skipped")
    extractors = make_extractors(b0, qwen)

    events = V.build_events(args.split)
    rng = random.Random(args.seed)
    shuf = [e[2] for e in events]
    rng.shuffle(shuf)
    print(f"{len(events)} gold events (split={args.split or 'all'})\n")

    rows = []
    for ename, ex in extractors.items():
        for m in ("M1", "M2", "M3", "M4", "M5", "M6", "M7"):
            if m == "M3" and ename != "E4":
                continue          # M3 needs causal claims
            if m in ("M1",) and ename in ("E1", "E2", "E2p"):
                continue          # regex extractors emit no magnitude
            g = pd.DataFrame([score_event(ex(coc), tl, t0, m) for _, t0, coc, tl in events])
            n = pd.DataFrame([score_event(ex(sc), tl, t0, m)
                              for (_, t0, _, tl), sc in zip(events, shuf)])
            h = pd.DataFrame([score_event(ex(hard_negative(coc)), tl, t0, m)
                              for _, t0, coc, tl in events])
            rows.append({
                "extractor": ename, "matcher": m,
                "binary": g.binary.mean(),
                "graded": g.graded.mean(skipna=True),
                "neg": n.binary.mean(),
                "sep": g.binary.mean() - n.binary.mean(),
                # Raw separation penalizes any matcher with a higher chance floor. The
                # normalized form asks what fraction of the headroom above that floor the
                # scorer actually captures, which is the fairer comparison across matchers
                # of differing strictness.
                "sep_n": (g.binary.mean() - n.binary.mean()) / max(1e-9, 1 - n.binary.mean()),
                "hard": h.binary.mean(),
                "hard_sep": g.binary.mean() - h.binary.mean(),
                "parsed": g.parsed.mean(),
                "n_scored": int(g.n_scored.sum()),
            })

    res = pd.DataFrame(rows).sort_values("binary", ascending=False)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    top = res.iloc[0]
    print(f"\nbest: {top.extractor} x {top.matcher} -> binary {top.binary:.3f} "
          f"(separation {top.sep:.3f})")
    print("reference: B0 = 0.825 val / 0.794 train")


if __name__ == "__main__":
    main()
