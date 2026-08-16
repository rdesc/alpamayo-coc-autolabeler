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

---

# CORRECTION: most of these are gold label errors, not scorer errors

Everything above was written on the assumption stated throughout
`cac_scorer_design_results.md` — that the gold CoC agrees with the ego trajectory by
construction, so disagreement is scorer error. **That assumption is false.** The gold CoC is
VLM output from dash-cam video, and nothing guarantees it matches the recorded motion.

`scripts/cac_raw_arbiter.py` measures what the ego actually did over the decision window
straight from the ~100 Hz egomotion parquet, with no meta-action classifier involved, for all
2077 events. The sign convention was validated against the classifier's own labels:
`SteerLeft` segments have median lateral +0.87 m (96% positive), `SteerRight` −0.95 m (3%).

## Gold CoC vs raw ego motion

| | n | share |
|---|---|---|
| gold CoC supported by raw motion | 1681 | 80.9% |
| **gold CoC contradicted by raw motion** | **386** | **18.6%** |
| no claim extracted | 10 | 0.5% |

## Scorer verdict × label reliability

| | n | share |
|---|---|---|
| PASS, label verified | 1630 | 78.5% |
| PASS, label contradicted | 307 | 14.8% |
| **FAIL, label verified** — real scorer error | **51** | **2.5%** |
| **FAIL, label contradicted** — gold error | **79** | **3.8%** |
| FAIL, no claim | 10 | 0.5% |

**56.4% of the 140 documented failures are events where the gold label contradicts the
recorded motion.** Per mode: D1 62%, C1 49%, C2 50%, **D2 95%** — the lateral direction
flips are almost entirely mislabelled reasoning.

## Corrected agreement, and the design conclusions

| | all events | label-verified subset (n=1681) |
|---|---|---|
| E3 × M2 | 0.905 | 0.967 |
| **E3 × M5** | **0.933** | **0.970** |
| E3 × M7 | 0.973 | 0.994 |
| E2x × M5 | 0.932 | 0.964 |
| E2x × M2 | 0.896 | 0.955 |

**Every design ranking survives.** M5 still beats M2, the LLM extractor still beats the
regex, M7 is still highest on raw agreement and still rejected on vacuity. Nothing selected
under the bad assumption needs revisiting — the assumption inflated the error rate uniformly
rather than favouring any particular design.

The corrected headline is **0.970**, not 0.933.

## Caveats on the arbiter

- The raw arbiter is itself thresholded (0.40 m lateral, 0.30 m/s). Sensitivity: the
  "contradicted" share moves 30%→52% of failures as the threshold relaxes from
  0.75 m/0.5 m/s to sign-only. **The direction-opposite cases are threshold-free**, however:
  ~48% of failures have the ego moving the *opposite* way to the claim under any cutoff.
- 307 events (14.8%) are PASS-but-contradicted: the scorer and the classifier agree with a
  label that raw pose disputes. That is the arbiter disagreeing with the classifier, and it
  bounds how much weight the arbiter alone should carry.
- Some apparent longitudinal contradictions are timing artefacts, not label errors — "Stop
  for the red light" with the ego accelerating **from 0.0 m/s** means it was already stopped
  and is moving off. These are excluded from the strict set.
- The strictest set is the 25 events where the raw pose **and** the classifier agree with
  each other and both contradict the CoC. A detector miss cannot explain those.

## What to do about it

Screening CoC labels against raw ego motion is cheap, needs no model, and removes ~19% of
labels that a correct policy could not satisfy. That is worth doing before this corpus is
used to train or evaluate anything — reward training included.

---

# UPDATE: M5-abstain changes the failure count and the shipped matcher

`scripts/cac_abstain_variant.py` adds a matcher-level fix, motivated by the D1/D2 modes
above: a **lateral** claim whose own text hedges the direction ("steer *slightly* left") is
withdrawn from scoring (`scored=False`) rather than judged, because hedged lateral claims
score 0.512 vs 0.952 for unhedged ones — a gap longitudinal hedge claims do not show (0.940
vs 0.942), so only the lateral axis gets the treatment. This is now the recommended matcher,
superseding plain M5 (see `cac_scorer_design_results.md`).

Effect: 43 of 2077 events (2.1%) are fully abstained — every claim on them was a hedged
lateral one — and leave the scored population entirely rather than being judged; the split is
close to even (21 previously FAIL, 22 previously PASS). Because abstaining a claim can only
drop a constraint, never manufacture a pass, no event flips FAIL→PASS; the 140 failures above
shrink to **119** on the 2034 remaining scored events (0.941 gold agreement, up from 0.933).

D1 and C2 are the modes actually affected (both have a lateral component); C1 and the rest of
C2 are purely longitudinal and unchanged in count:

| mode (old code) | n (M5) | n (M5-abstain) | change |
|---|---|---|---|
| D1 — lateral vs `GoStraight` | 40 | 24 | −16, mostly excused into the 43 abstained |
| C1 — steady/slow_down boundary | 35 | 35 | unchanged (longitudinal) |
| C2 — longitudinal, other | 34 | 34 | unchanged (longitudinal) |
| D2 — lateral direction flip | 21 | 16 | −5 excused, incl. 1 genuine flip mislabelled |
| A — nothing extracted | 10 | 10 | unchanged (unrelated to hedging) |

Full writeup — the axis-specific accuracy evidence, the exact-match-vs-tolerance breakdown of
what gets abstained, the coverage-cost caveat (abstaining also drops 22 genuinely-correct
claims, not only ambiguous ones), and worked examples with BEV/camera/segmentation figures —
is the **"Auditing CoC-Action Consistency"** artifact, not duplicated here.

The letter/number codes above (D1, C1, C2, D2, A) are informal and undocumented — there was
never a legend, and `B` was never assigned to anything. The artifact renames them `F1`-`F5`,
ranked by size under M5-abstain (`F1`=C1, `F2`=C2, `F3`=D1, `F4`=D2, `F5`=A); this doc keeps
the original codes since they're what the per-mode sections above are titled with.

---

# UPDATE: trajectory read at t0+1s, and a correction to the 1.5% headline

`scripts/cac_offset_variant.py` motivated a second change on top of M5-abstain: the shipped
scorer originally read the trajectory's meta-action state at exactly `t0`. The gold CoC's
generating prompt actually describes the decision over `[t0, t0+2s]` (see that script's
docstring), so `t0` itself is not necessarily what the CoC was written to describe. Reading
one second later fixes 21 of the M5-abstain failures and breaks 13 that used to pass, a net
+8: **119 → 111** failures on the same 2034-event scored population, **0.941 → 0.945** gold
agreement (`hard_neg` 0.012, `hard_sep` 0.933). A fine sweep of offsets (0.0–3.0s in 0.1s
steps, checked separately on train/val splits) found the true peak at **t0+0.7s** (0.9484
accuracy), not t0+1s (0.9454) — t0+1s was chosen anyway as a round number close to the peak,
not because it's optimal. This is now the shipped configuration: **E3(P3) × M5-abstain,
trajectory read at t0+1s**.

Final F1-F5 counts on the 111 (renamed per the note above, ranked by size):

| code | description | n | % |
|---|---|---|---|
| F1 | longitudinal, steady/slow_down boundary (dead band) | 37 | 33.3% |
| F2 | longitudinal, other (split: dead band / real sign disagreement) | 25 | 22.5% |
| F3 | lateral maneuver vs `GoStraight` (segmentation dead band) | 21 | 18.9% |
| F4 | lateral direction flip (timing / gold-label error) | 18 | 16.2% |
| F5 | nothing extracted (extraction) | 10 | 9.0% |

Some events changed category under the offset move (e.g. a `MaintainSpeed` read at `t0`
becoming `GentleAcceleration` at `t0+1s` turns a dead-band F1 into a genuine-disagreement F2)
— the table above is the final t0+1s state, not the sum of the two independent changes.

**Correction to the 1.5% headline.** The raw-pose screen's road-curvature filter (heading
change < 5° over the 3s scoring window) missed two hedged (“slightly shift”) lateral claims
that are curves, not maneuvers — one (`d886054b`) by a 0.03° margin, one (`e0cb28da`) because
the bend only opens up past the 3s window. Both are visible once the trajectory view extends
to t0+6s. Withdrawing them moves the "demonstrably wrong" count from 32/2077 (1.5%) to
**30/2077 (1.4%)**. See the artifact's caveat section for the worked examples and the
reasoning (large/still-growing lateral offset relative to what a "slight" hedge should
produce, confirmed against the camera frame).
