#!/usr/bin/env python
"""CoC-action consistency scorer (v2), built on this repo's meta-action timelines.

Reproduces the Alpamayo-R1 §5.3.2 reasoning<->action consistency signal: convert the ego
trajectory to meta-actions, parse the reasoning trace into an intended decision, and match
across both axes. Returns a binary score (paper-faithful) plus a graded score usable as an
RL reward term.

Selected empirically against the PAI-AV OOD gold labels; see
`docs/cac_scorer_design_results.md` for the full comparison. Three choices distinguish it
from `~/repos/alpamayo1.5/coc_action_consistency.py`:

  1. Trajectory side reads this repo's 10 Hz meta-action segments rather than re-deriving
     kinematics over a fixed 3 s window, which nets out compound maneuvers.
  2. The decision at t0 is the most recently *begun* segment covering it ("nearest"), not
     the longest one -- at a transition the longest-wins rule returns the outgoing maneuver.
  3. Matching is boundary-tolerant from the gentle side only: a "steady" claim is accepted
     against GentleDeceleration, but never against StrongDeceleration. This absorbs the
     genuine steady/slow and straight/steer boundary noise (63% of residual disagreements)
     without making any claim unfalsifiable.

Two extractors are supported, both scored with the same matcher (see
`docs/cac_scorer_design_results.md` for the full comparison):

  PRIMARY   Qwen3-VL-8B claims, produced offline by `scripts/cac_qwen_extract.py` with the
            schema-only prompt (`--variant P3`), passed in via `consistency(..., claims=...)`.
            P3 is preferred over the more elaborate baseline prompt: all prompt variants sit
            inside a 0.014 band, and the baseline's tiny edge comes partly from a rule since
            shown to be wrong, i.e. overfitting to this eval set.
  FALLBACK  the regex extractor built into this module, used when `claims` is omitted --
            for when no GPU is available or in-loop inference cost is unacceptable.

Gold-label agreement on the 2077 PAI-AV OOD events (a perfect scorer would report ~1.0,
since the gold CoC is auto-labeled to agree with the trajectory). "flipped" is a minimally
corrupted CoC -- left<->right, accelerate<->decelerate -- which a usable reward must reject:

    extractor              gold    flipped   separation   vacuous
    Qwen P3 (primary)      0.933   0.010     0.922        0%
    regex    (fallback)    0.932   0.031     0.901        0%
    alpamayo1.5 (B0)   0.825 val / 0.794 train

The two are within noise on gold agreement; the LLM is preferred for discrimination
(it rejects corrupted reasoning on 99.0% of events vs the regex's 96.9%).

    python scripts/coc_action_consistency_v2.py --selftest
"""

import argparse
import re

# ------------------------------------------------------------------------------ taxonomy
LON_SPEED_UP, LON_SLOW_DOWN, LON_STEADY, LON_REVERSE = (
    "speed_up", "slow_down", "steady", "reverse")
LAT_LEFT, LAT_RIGHT, LAT_STRAIGHT = "left", "right", "straight"

LON_BUCKET = {
    "GentleAcceleration": LON_SPEED_UP, "StrongAcceleration": LON_SPEED_UP,
    "GentleDeceleration": LON_SLOW_DOWN, "StrongDeceleration": LON_SLOW_DOWN,
    "Stop": LON_SLOW_DOWN, "MaintainSpeed": LON_STEADY, "Reverse": LON_REVERSE,
}
LAT_BUCKET = {
    "GoStraight": LAT_STRAIGHT,
    "SteerLeft": LAT_LEFT, "SharpSteerLeft": LAT_LEFT, "ReverseLeft": LAT_LEFT,
    "SteerRight": LAT_RIGHT, "SharpSteerRight": LAT_RIGHT, "ReverseRight": LAT_RIGHT,
}
GENTLE_TOKENS = {"GentleAcceleration", "GentleDeceleration", "SteerLeft", "SteerRight"}

SEG_RE = re.compile(
    r"^\s*(?P<label>\w+)\s*-\s*Agent:(?P<agent>[^,]+),\s*Start:(?P<start>\d+),\s*End:(?P<end>\d+)")


def parse_timeline(path):
    """Read a `final_outputs/<clip_id>.txt` into per-axis (start, end, bucket, token) lists."""
    lon, lat = [], []
    with open(path) as fh:
        for line in fh:
            m = SEG_RE.match(line)
            if not m:
                continue
            label, start, end = m.group("label"), int(m.group("start")), int(m.group("end"))
            if label in LON_BUCKET:
                lon.append((start, end, LON_BUCKET[label], label))
            elif label in LAT_BUCKET:
                lat.append((start, end, LAT_BUCKET[label], label))
    return {"lon": sorted(lon), "lat": sorted(lat)}


def decision_at(segs, t0):
    """The (bucket, token) the ego is executing at frame t0 -- most recently begun segment."""
    if not segs:
        return None, None
    covering = [s for s in segs if s[0] <= t0 < s[1]]
    if covering:
        s = max(covering, key=lambda s: s[0])
    else:
        after = [s for s in segs if s[0] >= t0]
        s = min(after, key=lambda s: s[0]) if after else max(segs, key=lambda s: s[0])
    return s[2], s[3]


# ------------------------------------------------------------------------------- CoC side
# The decision clause ends at the first causal OR temporal connector; everything after is
# justification, where an obstacle's side ("...the van on the right") must not be read as
# the ego's maneuver.
_CUT = re.compile(
    r"\b(?:due to|because|since|as the|as a|as it|as we|to avoid|to clear|to follow|"
    r"to overtake|to pass|to fit|to make|to create|to maintain|to keep|to support|to give|"
    r"to ensure|to prepare|to allow|to let|to respect|to comply|for the|for a|for an|"
    r"while|given|when the|so as|so that|"
    r"after|before|following|near|nearing|approaching|past|beyond|once|until|during|"
    r"through|throughout|ahead of|next to|alongside)\b",
    re.IGNORECASE)

_LON_RULES = [
    (LON_REVERSE, re.compile(r"\b(revers\w*|back up|backs up|backward)", re.I)),
    (LON_SLOW_DOWN, re.compile(
        r"\b(stop\w*|slow\w*|decelerat\w*|brake\w*|braking|yield\w*|reduc\w*|halt\w*|"
        r"wait\w*|hold\w*|queue\w*|creep\w*|ease off)", re.I)),
    (LON_SPEED_UP, re.compile(
        r"\b(accelerat\w*|speed up|speeds up|speeding up|increase speed|faster|"
        r"resume speed|pick up speed|overtak\w*)", re.I)),
    (LON_STEADY, re.compile(
        r"\b(maintain\w*|keep distance|keep (?:its |a |the )?speed|set speed|set-speed|"
        r"constant speed|cruis\w*|continue\w*|proceed\w*|keep pace|keep moving|"
        r"follow\w*\s+(?:the\s+|a\s+|that\s+)?(?:lead|vehicle|car|truck|bus|van|"
        r"motorcycle|cyclist|rider))", re.I)),
]
_LAT_VERB = re.compile(
    r"\b(nudg\w*|steer\w*|turn\w*|swerv\w*|veer\w*|merg\w*|split\w*|shift\w*|"
    r"change lanes?|lane change|move over|move to|bear|pull (?:over|to|in|into))\b", re.I)
_STRAIGHT = re.compile(
    r"\b(keep lane|keep in lane|stay in (?:the )?lane|lane keep\w*|lane-keep\w*|"
    r"keep at the cent\w*|cent\w* (?:of|in) (?:the )?lane|go straight|straight ahead|"
    r"continue straight|maintain lane)\b", re.I)
_LEFT, _RIGHT = re.compile(r"\bleft\b", re.I), re.compile(r"\bright\b", re.I)
_LEADING_LAT = re.compile(
    r"^\s*(?:gently\s+|slightly\s+)?(?:nudg|steer|turn|swerv|veer|merg|shift|bear)\w*\b", re.I)
_MAG_GENTLE = re.compile(r"\bgentl\w*|\bslight\w*|\bslowly\b|\bsmooth\w*", re.I)
_MAG_STRONG = re.compile(r"\bstrong\w*|\bsharp\w*|\bhard\w*|\babrupt\w*|\bsudden\w*", re.I)


def extract_claims(text):
    """Parse a CoC sentence into a list of {axis, bucket, magnitude} claims.

    An axis the text does not state a decision for produces no claim, and is therefore not
    scored -- a purely lateral sentence asserts nothing longitudinal.
    """
    s = (text or "").strip()
    if not s:
        return []
    m = _CUT.search(s)
    clause = s[: m.start()] if m else s
    if not clause.strip():
        clause = s

    magnitude = ("gentle" if _MAG_GENTLE.search(clause)
                 else "strong" if _MAG_STRONG.search(clause) else None)

    lon, best = None, None
    for bucket, rx in _LON_RULES:
        mm = rx.search(clause)
        if mm and (best is None or mm.start() < best):
            best, lon = mm.start(), bucket
    # "Proceed"/"continue" after a leading lateral verb describes the route, not a speed
    # decision ("Steer right to proceed along the route").
    if lon == LON_STEADY and _LEADING_LAT.match(clause) and not re.search(
            r"\b(maintain\w*|keep|cruis\w*|constant|set[- ]speed)\b", clause, re.I):
        lon = None

    lat = None
    if _STRAIGHT.search(clause):
        lat = LAT_STRAIGHT
    elif _LAT_VERB.search(clause) or _LEFT.search(clause) or _RIGHT.search(clause):
        ml, mr = _LEFT.search(clause), _RIGHT.search(clause)
        if ml and (not mr or ml.start() < mr.start()):
            lat = LAT_LEFT
        elif mr:
            lat = LAT_RIGHT
        elif _LAT_VERB.search(clause):
            lat = LAT_STRAIGHT

    claims = []
    if lon:
        claims.append({"axis": "longitudinal", "bucket": lon, "magnitude": magnitude})
    if lat:
        claims.append({"axis": "lateral", "bucket": lat, "magnitude": magnitude})
    return claims


# -------------------------------------------------------------------------------- matching
_ADJACENT = ({LON_STEADY, LON_SLOW_DOWN}, {LON_STEADY, LON_SPEED_UP})


def match_claim(claim, bucket, token):
    """Score one claim against the trajectory's decision on the same axis.

    Boundary-tolerant, gentle side only: an adjacent bucket is accepted when the ego's own
    token is the gentle one, since the disagreement is then about where the threshold sits
    rather than about what the ego did. Every claim stays falsifiable -- a strong decel is
    never "steady", and a sharp steer is never "straight".
    """
    if bucket is None:
        return None
    if claim["bucket"] == bucket:
        return 1.0
    if token not in GENTLE_TOKENS:
        return 0.0
    if claim["axis"] == "longitudinal":
        adjacent = {claim["bucket"], bucket} in _ADJACENT
    else:
        adjacent = LAT_STRAIGHT in (claim["bucket"], bucket)
    return 1.0 if adjacent else 0.0


def consistency(timeline, t0, coc, claims=None):
    """Score one (timeline, decision frame, reasoning) triple.

    `claims` overrides the built-in regex extractor -- pass an LLM extractor's output to use
    it instead. Unparseable reasoning scores 0, per Sec. 5.3.2.
    """
    claims = extract_claims(coc) if claims is None else claims
    state = {"longitudinal": decision_at(timeline["lon"], t0),
             "lateral": decision_at(timeline["lat"], t0)}
    per_axis = {}
    for c in claims:
        s = match_claim(c, *state[c["axis"]])
        if s is not None:
            per_axis[c["axis"]] = max(per_axis.get(c["axis"], 0.0), s)
    if not per_axis:
        return {"score": 0, "graded": 0.0, "parsed": bool(claims), "axes": {}}
    return {
        "score": int(all(v >= 1.0 for v in per_axis.values())),
        "graded": sum(per_axis.values()) / len(per_axis),
        "parsed": True,
        "axes": per_axis,
    }


# -------------------------------------------------------------------------------- selftest
def _selftest():
    tl = {
        "lon": [(0, 40, LON_STEADY, "MaintainSpeed"), (40, 90, LON_SLOW_DOWN, "GentleDeceleration"),
                (90, 140, LON_SLOW_DOWN, "StrongDeceleration"), (140, 200, LON_SPEED_UP, "GentleAcceleration")],
        "lat": [(0, 60, LAT_STRAIGHT, "GoStraight"), (60, 120, LAT_LEFT, "SteerLeft"),
                (120, 200, LAT_RIGHT, "SharpSteerRight")],
    }
    cases = [
        # (t0, coc, expected score, why)
        (50, "Gentle deceleration to maintain a safe distance from the lead vehicle.", 1,
         "decel claim vs GentleDeceleration"),
        (50, "Maintain speed while following the lead vehicle.", 1,
         "steady vs GentleDeceleration -- boundary-tolerant, gentle side"),
        (100, "Maintain speed while following the lead vehicle.", 0,
         "steady vs StrongDeceleration -- never tolerated"),
        (50, "Accelerate to overtake the truck ahead.", 0, "wrong longitudinal direction"),
        (10, "Gentle deceleration after passing the lead vehicle on the left.", 0,
         "justification 'on the left' must not become a lateral claim; lon is wrong at t0"),
        (70, "Steer left to follow the temporary lane.", 1, "lateral left vs SteerLeft"),
        (70, "Steer right to follow the temporary lane.", 0, "flipped direction must fail"),
        (130, "Go straight through the construction zone.", 0,
         "straight vs SharpSteerRight -- sharp is never straight"),
        (70, "Steer right to proceed along the route.", 0,
         "'proceed' must not assert a longitudinal decision, and right != SteerLeft"),
        (150, "Resume speed after the light turns green.", 1, "speed_up vs GentleAcceleration"),
        (10, "", 0, "empty reasoning scores 0"),
    ]
    ok = True
    for t0, coc, want, why in cases:
        got = consistency(tl, t0, coc)
        good = got["score"] == want
        ok &= good
        print(f"  [{'OK ' if good else 'BAD'}] t0={t0:3d} score={got['score']} "
              f"want={want}  {why}")
        if not good:
            print(f"        claims={extract_claims(coc)} axes={got['axes']}")

    # A claim must never pass regardless of what it claims.
    for t0 in (10, 50, 70, 100, 130, 150):
        for axis, alts in (("lateral", [LAT_LEFT, LAT_RIGHT, LAT_STRAIGHT]),
                           ("longitudinal", [LON_SPEED_UP, LON_SLOW_DOWN, LON_STEADY])):
            key = "lat" if axis == "lateral" else "lon"
            b, tok = decision_at(tl[key], t0)
            scores = [match_claim({"axis": axis, "bucket": a, "magnitude": None}, b, tok)
                      for a in alts]
            if all(s >= 1.0 for s in scores):
                print(f"  [BAD] every {axis} claim passes at t0={t0} (vacuous)")
                ok = False
    print(f"\nSelf-test {'PASSED' if ok else 'FAILED'}.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    ap.error("nothing to do; use --selftest or import consistency()")
