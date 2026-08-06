# What gold CoC makes checkable: the "maintain a safe distance" case study

A worked example of why the CoC–action consistency scorer cannot reach 1.0 even in
principle, and why that is a property of the reasoning text rather than a bug in the scorer.
Companion to [`cac_scorer_design_results.md`](cac_scorer_design_results.md); the numbers here
come from the same 2077 PAI-AV OOD gold events.

## The example

```
"Steer right to proceed along the route while maintaining a safe distance
 from the pedestrians on the right."
```

This sentence contains vocabulary from both axes — `steer right` (lateral) and
`maintaining` (longitudinal) — yet all three extractors we tested (Qwen3-VL-8B, our regex,
and alpamayo1.5's independently-written regex) emit **only** a lateral claim. That looks
like under-extraction. It is not.

## Why "maintain a safe distance" carries no kinematic content

The phrase names a **goal**, not a state. An ego maintains a safe distance by slowing when
the lead closes, by accelerating when it pulls away, or by holding steady when the gap is
already right. The meta-action taxonomy describes what the ego *is doing*; the phrase
describes what it is *trying to achieve*. One does not determine the other.

That is measurable. Across the 648 events whose CoC contains "maintain/keep a safe
distance" in a justification clause, the trajectory's actual longitudinal bucket at the
decision frame is:

| trajectory bucket | n | share |
|---|---|---|
| slow_down | 363 | 56.0% |
| speed_up | 149 | 23.0% |
| steady | 134 | 20.7% |
| reverse | 2 | 0.3% |

Spread across every bucket. A parser that mapped the phrase to `steady` — the intuitive
reading — would be wrong **79% of the time**. Emitting no claim is the correct behaviour,
not conservatism.

This is the same result as the causal-axis failure (M3/M8 in the main doc), reached from the
text side instead of the classifier side: **intent language is not recoverable from ego
kinematics.**

## Two things that do matter, and are easy to conflate

**1. Clause position.** alpamayo1.5's parser truncates the CoC at the first causal connector
so that justification text cannot be read as a decision, and its self-test asserts that
main-clause *"Keep distance from the lead vehicle ahead in our lane"* → `steady`. That
distinction is real, but it is essentially untested on this corpus: only **2 of 650** events
have the phrase leading the sentence. So clause position is not why the phrase is unusable
here — it is unusable wherever it sits.

**2. What the distance is from.** This filter matters more:

- *"…from the lead vehicle ahead"* — a genuine longitudinal (car-following) relationship.
- *"…from the pedestrians on the right"* — lateral clearance, not longitudinal at all.

alpamayo1.5's regex already encodes this: its steady rule requires a lead *entity*
(`lead|vehicle|car|truck|bus|van|motorcycle|cyclist|rider`) and deliberately excludes
"following the delineators/cones/lane", which is navigational. So the parser is doing
something more principled than "ignore the justification" — it is checking whether the
phrase denotes a longitudinal relationship at all.

## Is this a weakness of the gold CoC?

Breaking the 650 events down by whether the CoC states a longitudinal decision *anywhere*:

| | n | share |
|---|---|---|
| CoC does state a longitudinal decision elsewhere in the sentence | 448 | 69% |
| CoC states none, but the ego is neutral anyway (nothing to miss) | 80 | 12% |
| **CoC states none while the ego is visibly accelerating or decelerating** | **122** | **19%** |

So in the large majority the CoC is perfectly explicit — *"Gentle deceleration … while
maintaining a safe distance"* — and the phrase is supplementary to a clear claim. The
limitation is confined to the last row:

```
"Lane change to the left while maintaining a safe distance from the lead vehicle ahead."
"Steer slightly to the right to maintain a safe distance from the car occupying part of the lane."
"Steer slightly to the left to maintain a safe distance from cyclists ahead."
```

Here the ego is measurably changing speed, the CoC foregrounds the lateral maneuver, and the
longitudinal axis is mentioned only as a constraint — so it cannot be checked.

**Our reading: this is appropriate annotation that is inconvenient for us, not a defect.**

- It is how competent explanation works. A driver asked why they moved left says "to get
  around the parked car", not "I moved left while decelerating 0.4 m/s²". Foregrounding the
  salient decision is a feature of good reasoning.
- Nothing specifies that CoC should be exhaustive. Re-annotating it to always narrate both
  axes would yield more verifiable text and arguably worse reasoning — padded with
  unremarkable detail.

The narrower case where it *is* a genuine weakness: when the unstated axis is the
safety-relevant one. *"Steer slightly to the left to maintain a safe distance from cyclists
ahead"* — if the ego is also braking hard for those cyclists, that is arguably the more
important decision and it goes unstated.

## Consequences for the reward

1. **The scorer's ceiling is below 1.0 for reasons no scorer design can fix.** Gold CoC is
   silent on a non-neutral axis 33.7% (longitudinal) / 45.7% (lateral) of the time. Some
   fraction of the residual 6.6% at E3 × M5 is axes the text never made checkable. Do not
   read the whole gap as scorer error.
2. **Do not penalise abstention.** The reference distribution itself abstains at that rate,
   so a penalty is miscalibrated against ground truth. Monitor it instead — see the
   abstention section of the main doc.
3. **Do not "fix" this with prompt rules.** Instructing the extractor to infer a
   longitudinal claim from "maintain a safe distance" would produce a claim that is wrong
   79% of the time. Prompt variant P5 tried adding edge-case rules of this kind and scored
   worst of six.
4. **Ambiguity is not the same as absence.** The scorer should emit no claim (unscored axis)
   rather than a low-confidence guess. Under the current design that is also the honest
   choice, because a guess that lands wrong is indistinguishable from genuinely inconsistent
   reasoning.

## Caveats

- All of this is measured on auto-labeled gold CoC, which is terse and single-sentence.
  Model-generated CoC is longer and more discursive; it may state both axes far more often,
  in which case the checkable fraction rises and these ratios do not transfer. Re-measure on
  real rollouts.
- The 56/23/21 spread is measured at the decision frame using the `nearest` reduction. A
  different reduction would shift the exact proportions, though not the conclusion that the
  phrase is underdetermined.
- The "safety-relevant axis unstated" concern above is an observation from reading examples,
  not a quantified claim. How often the *omitted* axis is the more important one has not been
  measured, and would need human judgement to label.
