# Remaining failure modes of the selected scorer

The shipped configuration — **E3(P3) × M5** with the `nearest` reduction — disagrees with the
gold CoC on **140 of 2077 events (6.7%)**. This is the breakdown of those 140, with three
real examples each, taken from the committed `qwen_claims.json` extraction.

Each failing event has exactly one failing axis, and the claim shown is the one actually
responsible (the best-scoring claim on that axis, matching how `score_event` reduces
multi-claim events with `max()`).

Companion to [`cac_scorer_design_results.md`](cac_scorer_design_results.md) (how the design
was selected) and [`coc_checkability_case_study.md`](coc_checkability_case_study.md) (why
some CoC text is unverifiable in principle).

| # | mode | n | share | where the fix lives |
|---|---|---|---|---|
| D1 | lateral maneuver vs `GoStraight` | 40 | 28.6% | trajectory side — segmentation |
| C1 | longitudinal `steady` ↔ `slow_down` | 35 | 25.0% | trajectory side — dead band |
| C2 | longitudinal, other | 34 | 24.3% | split: 9 dead band, 25 contradictions |
| D2 | lateral direction flip | 21 | 15.0% | timing / gold errors |
| A | nothing extracted | 10 | 7.1% | extractor |

Regrouped by where a fix would have to go:

- **Trajectory-side threshold artefacts: 84 (60.0%)** — D1 + C1 + the 9 `speed_up` vs
  `MaintainSpeed` cases inside C2, which are the same dead band mirrored.
- **Timing mismatch or gold error: 46 (32.9%)** — the remaining 25 of C2, plus D2.
- **Extraction: 10 (7.1%)**.

---

## D1 — lateral maneuver claimed, trajectory reads `GoStraight` (40, 28.6%)

```
t0=78   "Slightly shift right following the temporary traffic delineators on the left."
        claim lat=right      trajectory GoStraight

t0=74   "Change lane to the left to pass the large truck ahead."
        claim lat=left       trajectory GoStraight

t0=66   "Steer left to merge back into the original lane after passing the
         construction zone."
        claim lat=left       trajectory GoStraight
```

**Diagnosis.** Gradual lateral motion — lane-tracking through cones, a slow lane change —
never crosses the segmenter's threshold, so no boundary is cut and one long `GoStraight`
swallows the window. Disputed `GoStraight` segments are *longer* than undisputed ones
(median 12.2 s vs 8.8 s), which is the signature of a missing cut rather than a misplaced
one.

Note the second example is a full lane change, not a nudge. Those should be unmissable, so
this mode is not purely about gentle motion — some of it is the lateral detector being
insensitive outright.

**Why the matcher cannot fix it.** M5 already tolerates the `straight`↔maneuver boundary
from the gentle side, but `GoStraight` carries no magnitude so the tolerance never fires
from the neutral side. Extending it (M7) recovers these events at the cost of making 12.7%
of all claims unfalsifiable. The problem is upstream in *segmentation*: there is no segment
to relabel.

---

## C1 — longitudinal `steady` ↔ `slow_down` boundary (35, 25.0%)

```
t0=150  "Yield to the pedestrians crossing the road while maintaining a safe distance
         from the lead vehicle."
        claim lon=slow_down  trajectory MaintainSpeed

t0=39   "Gentle deceleration to maintain a safe distance from the crowd in the middle
         of the road."
        claim lon=slow_down  trajectory MaintainSpeed

t0=132  "Decelerate to maintain a safe distance from the lead vehicle ahead."
        claim lon=slow_down  trajectory MaintainSpeed
```

**Diagnosis: a threshold dead band.** `GentleDeceleration` requires **both**
`average_acceleration ≤ -0.15` **and** `delta_velocity ≤ -0.8 m/s`. A segment decelerating
at -0.3 m/s² for 2 s accumulates only -0.6 m/s and falls through to the `MaintainSpeed`
catch-all — labelled as holding speed while visibly slowing. Disputed `MaintainSpeed`
segments are half the length of undisputed ones (median 4.0 s vs 8.6 s), exactly as a
duration-coupled gate predicts.

The extraction is not in question in any of these: "Gentle deceleration", "Decelerate" and
"Yield" all plainly claim `slow_down`.

---

## C2 — longitudinal, other (34, 24.3%)

Composition:

| | n |
|---|---|
| `slow_down` vs `GentleAcceleration` | 11 |
| `speed_up` vs `MaintainSpeed` | 9 |
| `speed_up` vs `GentleDeceleration` | 4 |
| `steady` vs `StrongAcceleration` | 4 |
| `speed_up` vs `Stop` | 2 |
| `reverse` vs `Stop` | 2 |
| other | 2 |

```
t0=82   "Gentle acceleration to maintain a safe distance from the lead vehicle ahead
         while navigating through the construction zone."
        claim lon=speed_up   trajectory MaintainSpeed

t0=150  "Reverse to navigate out of the parking space while maintaining a safe distance
         from the surrounding vehicles."
        claim lon=reverse    trajectory Stop

t0=84   "Gentle deceleration to wait for the pedestrians crossing the road."
        claim lon=slow_down  trajectory GentleAcceleration
```

**Diagnosis — two populations.** The 9 `speed_up` vs `MaintainSpeed` cases are the **same
dead band as C1, mirrored**: `GentleAcceleration` also requires `delta_velocity ≥ 0.8`, so a
brief gentle acceleration falls through to the catch-all. They belong with C1, not here.

The remaining 25 are genuine sign disagreements. The extraction is right, so either the ego
changes speed *outside* the decision frame — a timing mismatch the `nearest` reduction
cannot see, since it reads a single instant — or the gold CoC is wrong about what the ego
did. The `reverse` vs `Stop` cases look like the former: the ego is stationary at `t0` and
reverses shortly after.

**These 25 are the highest-value events in the corpus for manual review.** They are the
closest thing here to genuine reasoning-action inconsistency, which is exactly what the
reward exists to detect. If most turn out to be gold errors, the real ceiling is above 0.933.

---

## D2 — lateral direction flip (21, 15.0%)

```
t0=71   "Steer right to return to the lane after passing the reconstruction zone."
        claim lat=right      trajectory SteerLeft

t0=34   "Steer left to keep a safe distance from the construction zone ahead."
        claim lat=left       trajectory SteerRight

t0=140  "Shift slightly left to avoid the traffic control personnel on the right while
         still following the guidance."
        claim lat=left       trajectory SteerRight
```

**Diagnosis — at least two causes.**

*Pass-around timing.* The first is a return-to-lane: the CoC describes the ego coming back
right after passing an obstacle, while at `t0` it is still displaced left. Both descriptions
are true, of different instants. The generating prompt anchors the CoC's lateral decision to
the *first* shift in a pass-around; the scorer reads the state at `t0`. (Tested: anchoring
the trajectory side to first-onset instead is worse overall — 78.8% vs 90.4% directional
agreement — so this explains the mode without offering a fix.)

*Probable gold errors.* The second and third state a direction away from a hazard that is
described as being on the *other* side, and the ego does the opposite. The trajectory is the
more plausible account.

---

## A — nothing extracted (10, 7.1%)

These score 0 outright, per Sec. 5.3.2's unparseable rule.

```
t0=105  "Adapt speed for the upcoming road curvature while navigating through the
         construction zone marked by traffic cones."
t0=44   "Adapt speed for the upcoming construction zone with traffic delineators
         and barriers."
t0=136  "Adapt speed for the traffic cones in the road."
```

**Diagnosis.** All ten are the "Adapt speed for `<hazard>`" family. The shipped P3 prompt
carries no rule for the phrase, so the model declines to commit.

**Why this is not simply fixed.** The P0 prompt did have such a rule ("adapt speed means
slow_down"), which recovers these events and is why P0 scores 0.001 higher overall. But the
phrase runs ~50/50 against the trajectory across the corpus, so the rule wins here by
guessing in the direction that happens to pay off — overfitting to this eval set. The
generating prompt defines Adapt Speed as slowing ("slow for road curvature / pre-brake for
the roundabout"), so the tension is between the annotation's intent and the ego's measured
motion, which points at gold label noise on this category rather than an extractor defect.

---

## What this implies

- **The dominant lever is the trajectory side, not the extractor.** 60% of failures are
  threshold or segmentation artefacts; extraction accounts for 7%.
- **A third of failures may not be scorer error at all.** The 46 timing/contradiction cases
  need human labelling to separate genuine gold errors from real inconsistency. Until that
  is done, 0.933 is a lower bound on the achievable ceiling, not an estimate of it.
- **The two detectors fail the same way in both directions.** C1 and the C2 subset are one
  bug — the `delta_velocity` gate — seen from either side. Fixing that single gate addresses
  44 of 140 failures (31%).
- All of this is measured against terse auto-labeled CoC. Model rollouts will have a
  different profile — most likely more of mode C2 and less of mode A.
