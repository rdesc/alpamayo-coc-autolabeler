# CoC–Action Consistency: scorer design comparison

Empirical comparison of designs for the reasoning–action consistency score, run against
the **PAI-AV OOD gold reasoning labels** (2077 events over 1731 clips; 1728 train / 349 val).

The gold CoC is auto-labeled to agree with the ego trajectory, so a perfect scorer would
report ~1.0 agreement. **Every point below 1.0 is the scorer's own error budget** — which
makes this corpus a direct ranking signal for competing designs.

Harness: `scripts/cac_variants.py` (trajectory-side strategies) and `scripts/cac_grid.py`
(extractor × matcher grid). LLM extraction: `scripts/cac_qwen_extract.py`. Prompt ablation:
`scripts/cac_prompt_ablation.py`. Packaged scorer: `scripts/coc_action_consistency_v2.py`.

See also [`coc_checkability_case_study.md`](coc_checkability_case_study.md) — a worked
example ("maintain a safe distance") showing why part of the residual error is text the gold
CoC never made checkable, and why that is not fixable by scorer or prompt design.

> **Update — M5-abstain.** A follow-on matcher, **M5-abstain**, now supersedes plain M5 as
> the recommended configuration: it declines to score (`scored=False`) a **lateral** claim
> whose own CoC text hedges the direction ("steer *slightly* left"), because hedged lateral
> claims score 0.512 vs 0.952 for unhedged ones, while hedged longitudinal claims show no such
> gap and are left untouched. Result: 0.933 → 0.941 gold agreement, 0.922 → 0.931 separation,
> on a population trimmed 2.1% (43 of 2077 events fully abstained, roughly evenly split
> between previously-passing and previously-failing). Implementation:
> `scripts/cac_abstain_variant.py`. Full writeup, per-bucket breakdown, and worked examples
> (with BEV/camera/segmentation figures): the **"Auditing CoC-Action Consistency"** artifact.
>
> This is a *different* mechanism from the "Abstention handling" open item below — that
> section is about an axis having **no claim extracted at all** (silence); M5-abstain is
> about a matcher declining to score a claim that **was** extracted, because its own hedge
> language predicts it's unreliable. The axis-silence question remains open and unresolved.

> **Update — trajectory read at t0+1s.** On top of M5-abstain, the trajectory-side reduction
> now reads the meta-action state at `t0+1s` instead of exactly `t0` — motivated by the gold
> CoC's generating prompt, which describes the decision over `[t0, t0+2s]`, not the instant at
> `t0` (`scripts/cac_offset_variant.py`). Net effect on top of M5-abstain: **0.941 → 0.945**
> gold agreement, **0.931 → 0.933** separation, 119 → 111 failures on the same 2034-event
> population. A fine sweep (0.1s steps, 0–3s, train/val-checked) found the true peak at
> t0+0.7s (0.948); t0+1s was chosen as a round number close to the peak, not because it's
> optimal — see the artifact for the sweep table. **This is the current shipped
> configuration: E3(P3) × M5-abstain, trajectory read at t0+1s** (0.945 / 0.933 / 0.012 on
> 2034 of 2077 events; 0.977 on the 1662 of those independently corroborated by raw ego
> motion — see `cac_failure_modes.md`'s second UPDATE and the artifact for the raw-pose
> screen that produces that 1662 figure).

## Reference point

`~/repos/alpamayo1.5/coc_action_consistency.py` ("B0") is a prior from-scratch
reconstruction of the Alpamayo-R1 §5.3.2 metric. It classifies `gt_xy` with its own
kinematic detector over a fixed 3 s window and regex-parses the CoC:

| | val | train |
|---|---|---|
| B0, GT trajectory vs gold CoC | 0.825 | 0.794 |

B0's docstring attributes the ~0.18 shortfall to structural limits (no lane/map, gentle
laterals indistinguishable from drift). **That turned out not to hold** — see below.

## Result 1: the trajectory side was the bottleneck, not the parser

Holding B0's CoC parser fixed and swapping only the trajectory side to this repo's 10 Hz
meta-action timelines (`final_outputs/<clip_id>.txt`):

| Split | B0 | 10 Hz timelines | Δ |
|---|---|---|---|
| val | 0.825 | 0.900 | +7.5 |
| train | 0.794 | 0.878 | +8.4 |

Roughly half the gap to 1.0 closes with no change to the reasoning side. B0's fixed 3 s
window nets out compound maneuvers (decelerate-then-accelerate) that per-segment tokens
keep distinct.

### Timeline → decision reduction matters

A segment timeline must be reduced to "the decision at `t0`". Sweeping strategies
(all events, B0 parser):

| strategy | binary | note |
|---|---|---|
| **nearest** | **0.890** | most recently *begun* segment covering `t0` |
| active | 0.882 | longest segment covering `t0` |
| dominant | 0.878 | longest overlap in window, non-neutral preferred |
| window | 0.866 | longest overlap in `[t0, t0+3s)` |
| onset | 0.858 | first segment starting at/after `t0` |

`nearest` beats `active` because at a transition (e.g. `GentleAcceleration(61,109)` and
`GentleDeceleration(108,120)` with `t0=108`) the longest-wins rule returns the *outgoing*
segment; the maneuver starting exactly at the decision frame is the decision.

## Result 2: the repo's existing extractor is unusable on this corpus

`coc_agent._parse_lateral_from_effect_text` (E1) keys on "lane change" / "nudge" /
"keep lane" / "turn", which PAI-AV's CoC vocabulary almost never uses:

| extractor | binary | parsed |
|---|---|---|
| E1 (coc_agent) | 0.052 | **6.5%** |
| E2 (alpamayo1.5 regex) | 0.890 | 99.9% |
| E2p (E2 + leak fixes) | 0.892 | 99.9% |

E2p fixes two leaks found by hand-inspection: `proceed`/`continue` asserting a
longitudinal decision on purely-lateral sentences, and `adapt speed for <hazard>` mapping
to `steady`. Worth only +0.002 — see "what did not work".

## Result 3: measure discrimination with a *hard* negative, and check falsifiability

Ranking by gold agreement alone rewards leniency. Three controls were run per cell:

- **shuffled** — pair each timeline with another clip's CoC. Too easy: a random CoC is
  wrong about everything, so this ranks designs inconsistently (its raw and normalized
  forms disagree with each other).
- **flipped (text)** — minimally corrupt the gold CoC: left↔right, accelerate↔decelerate,
  go-straight→turn-left, maintain-speed→decelerate. This is the failure an RL reward must
  actually catch: reasoning about the right scene that states the wrong decision.
- **flipped (claims)** — corrupt the *extracted claims* directly. Guarantees every event is
  genuinely wrong regardless of the corruption vocabulary; tests the matcher rather than
  extractor+matcher end to end.

**A caution learned the hard way.** The first version of the text control had no vocabulary
for "go straight", "maintain speed", "resume speed", "yield" or "adapt speed" — 28% of this
corpus. Those CoCs were byte-identical to their own "corrupted" version and were scored as
negatives while being the gold text, understating every separation figure by ~0.25 and
inverting the M5-vs-M7 ranking. Always measure what fraction of a perturbation control is
actually perturbed; the claim-level control exists as the check that cannot have this bug.

Even a correct hard negative is not sufficient, because it cannot see a claim that was
never being tested. The direct check: for each scored claim, would it still pass if it
claimed something *else*? Enumerate the alternatives on that axis; if all pass, the claim
is **vacuous**.

| E3 × matcher | gold | flipped | separation | vacuous |
|---|---|---|---|---|
| M2 coarse equality | 0.913 | 0.009 | 0.905 | 0.0% |
| **M5 boundary-tolerant** | 0.934 | 0.009 | 0.925 | **0.0%** |
| M6 window containment | 0.939 | 0.036 | 0.904 | 0.4% |
| M7 symmetric tolerance | **0.975** | 0.015 | **0.961** | **12.7%** |

M7 wins gold agreement and separation. It is still rejected: 12.7% of its claims are
unfalsifiable — mostly lateral claims where the trajectory reads `GoStraight`, common
enough that "left", "right" and "straight" all pass. Separation cannot see this, because
flipping a claim that was never tested changes nothing on either side of the difference.

**M5 is recommended**, on the argument that a reward with 12.7% unfalsifiable claims is
exploitable by a policy that learns to phrase maneuvers into the vacuous zone. Note this is
a judgment about optimization pressure under RL, not a measured result — M7 is a defensible
alternative and is 4 points better on gold agreement.

## Result 4: where the remaining error lives

Failure decomposition for E2p × M2 (224 failures / 2077 events = 10.8%):

| category | n | share |
|---|---|---|
| lateral maneuver↔straight boundary | 74 | 33% |
| longitudinal steady↔slow_down boundary | 68 | 30% |
| longitudinal, other | 51 | 23% |
| lateral left/right flip | 25 | 11% |
| unparsed | 3 | 1% |

**63% of failures are threshold-boundary disputes**, not extraction errors: the CoC author
and the meta-action classifier disagree about where "maintaining speed" becomes "gently
decelerating", or where lane-keeping becomes a steer. The steady↔slow_down disputes split
almost exactly evenly (35 `GentleDeceleration` vs 32 `MaintainSpeed`), i.e. symmetric
boundary noise rather than a directional bias in either component.

M5 exists to absorb exactly this: it accepts an adjacent bucket *only* when the
trajectory's own token is the gentle one, so a `StrongDeceleration` or `SharpSteer` is
never accepted as "steady"/"straight".

## What did not work

- **Regex leak fixes (E2p)**: +0.002. The "adapt speed" cluster that motivated it turned
  out to be 42 events of which the patch fixed 1 and broke 1. The apparent cluster was an
  artifact of counting regex hits over CoC *text* rather than over what the parser did
  with it — a triage method worth avoiding.
- **M6 window containment**: higher gold agreement, but fails the flipped-CoC control.
- **Magnitude matching (M1)**: only 349/2077 (17%) of gold CoCs state magnitude at all
  ("Gentle deceleration", "Slightly shift left"), so strict magnitude equality has nothing
  to check on 83% of events. M4 (magnitude as a soft bonus) scores identically to M2 with
  regex extractors, which emit no magnitude.

## Result 5: the causal axis actively hurts — drop it

`reward_matching_design.md` proposes scoring longitudinal claims by **causal
equivalence-class containment**: extract a causal class (yield / gap_search / stop_static /
lead_following / set_speed / accel_pass / speed_adaptation), collapse the kinematically
indistinguishable ones, and match on the collapsed class. Two implementations of that idea
were tested against the same Qwen claims (all 2077 events, corrected controls):

| design | gold | flipped | separation | vacuous |
|---|---|---|---|---|
| E3 × M5 — kinematic bucket only, no cause | **0.934** | 0.009 | **0.925** | 0% |
| E4 × M8 — bucket primary, cause may only veto | 0.740 | 0.008 | 0.731 | 0% |
| E4 × M3 — cause replaces the bucket (as designed) | 0.700 | 0.008 | 0.692 | 29.1% |

Both causal designs are far worse, and for different reasons:

- **M3** discards what the model actually said the ego *did* and keeps only why, so it
  loses the one signal the trajectory can confirm. It also leaves 29.1% of claims
  unfalsifiable, because the collapsed classes are coarser than the buckets they replace.
- **M8** keeps the kinematic match primary and lets the cause only contradict it — the
  conservative version — and still loses 0.19 of gold agreement and 0.19 of separation. The vetoes fire on
  *correct* matches: the extractor labels a cause ("lead_following") that does not map to
  the observed kinematics (accelerating), so a well-reasoned rollout gets zeroed.

This is stronger than the prior expectation that causal claims are merely unverifiable
from ego kinematics. They are worse than unverifiable: including them injects false
negatives. **Recommendation: score the kinematic axes only.** Verifying causal attribution
needs other-agent context (PAI-AV's unused `SceneBatch.agent_hist`/`agent_fut`), not a
better matcher over ego motion.

## Result 6: what the LLM extractor actually buys

Qwen3-VL-8B-Instruct, text-only, few-shot, schema-constrained (`cac_qwen_extract.py`),
compared against the regex extractors on the same events, all with M5:

| extractor × M5 | gold | flipped | separation |
|---|---|---|---|
| E2x — regex, widened causal truncation | 0.932 | 0.031 | 0.901 |
| **E3 — Qwen3-VL-8B** | **0.934** | **0.009** | **0.925** |

Inspecting the ~26 events where the two disagree, the LLM's dominant win is **refusing to
assert a lateral claim from justification text**:

```
"Gentle deceleration after passing the lead vehicle on the left."
  regex -> lon:slow_down, lat:LEFT   (wrong)
  qwen  -> lon:slow_down             (right)
```

B0 truncates the CoC at a causal connector, but its list omits the temporal/participial
connectors this corpus uses (`after passing`, `following`, `nearing`). E2x widens that list
and recovers the **gold-agreement** gap (0.932 vs the LLM's 0.934) — but not the
**discrimination** gap: separation stays at 0.901 vs the LLM's 0.925. Approximating
"ignore the justification" with a connector list is not the same as understanding clause
structure, and it is the flipped-CoC control that reveals the difference.

Two design features turned out not to matter on this corpus:

- **Multi-claim extraction**: only 30/1357 CoC strings yield more than one claim.
- **Magnitude extraction**: only 17% of gold CoCs state magnitude at all.

Caveat on the LLM arm: the prompt instructs that "adapt speed for `<hazard>`" means
slow_down, which is the hypothesis this same investigation later disproved (it is ~50/50 in
the data). Most of the LLM's losses against the regex are exactly those cases, so E3's
numbers are a slight *under*estimate of what a corrected prompt would give.

## Final grid — all 2077 gold events

Qwen extraction covers all 1395 unique CoC strings, 0 unparsed.

| design | gold | flipped | separation | vacuous |
|---|---|---|---|---|
| E2x × M2 | 0.896 | 0.031 | 0.865 | 0% |
| E2x × M5 | 0.932 | 0.031 | 0.901 | 0% |
| E3 × M2 | 0.913 | 0.009 | 0.905 | 0% |
| **E3 × M5** | **0.934** | **0.009** | **0.925** | **0%** |
| E3 × M6 | 0.939 | 0.036 | 0.904 | 0.4% |
| E3 × M7 | 0.975 | 0.015 | 0.961 | 12.7% ✗ |
| E4 × M3 | 0.700 | 0.008 | 0.692 | 29.1% ✗ |
| E1 × any | 0.052 | — | — | — |

**Correction.** Earlier revisions of this document reported flipped-CoC scores around
0.25-0.35 and separations around 0.62. Those were wrong: the corruption function had no
vocabulary for "go straight", "maintain speed", "resume speed", "yield" or "adapt speed",
so **28% of gold CoCs were byte-identical to their own "corrupted" version** and were
scored as negatives while being the gold text. With that fixed (1.2% unchanged), the
scorer rejects genuinely corrupted reasoning on ~99% of events, and every separation figure
rises by ~0.25. A claim-level control (`flip_claims`, corrupting the extracted claims
directly so corruption is guaranteed regardless of vocabulary) agrees: 0.030 for E3 × M5.

**Consequence for the recommendation.** Under the broken control, M5 beat M7 on separation
*and* on vacuity. Under the corrected control M7 wins on both gold agreement (0.975 vs
0.934) and separation (0.961 vs 0.925), so the case for M5 now rests **entirely** on the
vacuity metric (0% vs 12.7%). M5 remains recommended on the argument that a reward with
12.7% unfalsifiable claims is exploitable by a policy that learns to phrase maneuvers into
the vacuous zone -- but this is a judgment about optimization pressure, not a measured
result, and M7 is a defensible alternative.

E3 and E4 are numerically identical: once the kinematic bucket is present, the causal field
changes nothing (and actively hurts when allowed to drive the match — M3/M8).

## Recommendation (decided)

**Primary: E3 × M5 — Qwen3-VL-8B extraction + boundary-tolerant matching.**
**Fallback: E2x × M5 — the built-in regex extractor**, for when no GPU is available or the
in-loop inference cost is unacceptable.

Per split, both with `nearest` timeline reduction:

**Shipped configuration: E3 uses the P3 (schema-only) prompt** — see the prompt-sensitivity
section for why the more elaborate P0 baseline is not preferred despite scoring 0.001 higher.
`qwen_claims.json` is generated with P3.

| design | split | n | gold | flipped (text) | flipped (claims) | separation | vacuous |
|---|---|---|---|---|---|---|---|
| **E3(P3) × M5** | val | 349 | **0.934** | 0.011 | 0.029 | 0.923 | 0% |
| **E3(P3) × M5** | train | 1728 | **0.932** | 0.010 | 0.034 | 0.922 | 0% |
| **E3(P3) × M5** | all | 2077 | **0.933** | 0.010 | 0.033 | 0.922 | 0% |
| E2x × M5 | val | 349 | 0.928 | 0.032 | 0.029 | 0.897 | 0% |
| E2x × M5 | train | 1728 | 0.932 | 0.031 | 0.043 | 0.902 | 0% |
| E2x × M5 | all | 2077 | 0.932 | 0.031 | 0.041 | 0.901 | 0% |

Reference: B0 = 0.825 val / 0.794 train.

Note: the extractor × matcher comparison grids earlier in this document were run with the
P0 prompt (E3 all = 0.934 / sep 0.925). Switching to P3 moves the headline by -0.001 gold
and -0.003 separation — within the prompt-variant noise band — and none of the design
rankings change.

The two are within noise on gold agreement (0.933 vs 0.932). The LLM is chosen for
**discrimination**: it rejects corrupted reasoning on 99.1% of events versus the regex's
96.9%, because it ignores justification clauses structurally rather than by approximating
that with a connector list. For an RL reward, discrimination is the property that matters.
The regex fallback is a genuine fallback, not a large compromise — it costs ~0.024 of
separation and no gold agreement.

Both are stable across the train/val split, so neither is overfit to the tuning set.

**Matcher: M5** — boundary-tolerant from the gentle side only. Not M3 or M8 (the causal
designs, which destroy the signal). M7 is *not* ruled out by measurement — it scores higher
on both gold and separation — and is rejected only on the vacuity argument above; if that
argument is rejected, M7 becomes the better choice.

**Extractor field to drop: the causal class.** E3 and E4 are numerically identical, so the
causal taxonomy from `reward_matching_design.md` should not be scored.

**Validation protocol: flipped-CoC separation AND a vacuity check, with the fraction of
actually-perturbed controls reported.** Gold agreement alone selects M7. Shuffled-CoC
separation selects inconsistently depending on normalization. A hard negative alone cannot
see unfalsifiable claims.

`scripts/coc_action_consistency_v2.py` packages the design: the regex extractor is built in,
and `consistency(..., claims=...)` accepts an LLM extractor's output, so the fallback runs
today and the primary drops in without changing the matcher or any downstream code.
`scripts/cac_qwen_extract.py` produces those claims (`qwen_claims.json`, all 1395 unique
CoC strings, 0 unparsed).

## Prompt sensitivity of the LLM extractor

Extraction uses greedy decoding (`do_sample=False`), so the extractor is **deterministic**:
same prompt and same CoC always yield the same claims. There is no sampling or seed variance
to reproduce across training runs; any instability would be sensitivity to prompt *wording*.

`scripts/cac_prompt_ablation.py` scores prompt variants with the same matcher (M5) and
reduction (`nearest`), on train and val separately. `abstain` is the fraction of
(event, axis) pairs with no claim, so the axis is not scored at all.

Abstention is reported as two columns because they behave oppositely (see below):
`abst_part` = (event, axis) pairs with no claim; `abst_full` = events with no claim on
*either* axis, which score 0 outright.

| variant | train gold | val gold | sep | vacuous | abst_part | abst_full |
|---|---|---|---|---|---|---|
| P0 full system prompt + 5 few-shot | 0.933 | 0.937 | 0.925 | 0% | 0.492 | **0.000** |
| P1 P0 minus the (wrong) "adapt speed" rule | 0.924 | 0.931 | 0.914 | 0% | 0.501 | 0.014 |
| P2 zero-shot (no examples) | 0.931 | 0.928 | 0.921 | 0% | 0.480 | **0.000** |
| P3 **schema only** — all rules removed | 0.932 | 0.934 | 0.922 | 0% | 0.495 | 0.005 |
| P4 P1 with a single few-shot example | 0.920 | 0.931 | 0.910 | 0% | 0.474 | 0.008 |
| P5 P1 + extended edge-case rules | 0.920 | 0.931 | 0.910 | 0% | 0.503 | 0.018 |
| P6 the repo's own generating taxonomy | 0.924 | 0.928 | 0.916 | 0% | 0.481 | **0.000** |

**Sensitivity is low: gold spread is 0.014 on train, 0.009 on val across all six variants.** Separation
(0.910-0.926), vacuity (0% throughout) and abstention (0.474-0.503) are flat as well, so no
property of the design depends on prompt wording.

The informative row is **P3**: removing the entire CRITICAL RULES block and keeping only the
JSON schema costs essentially nothing (0.932/0.934 vs 0.933/0.937). Zero-shot (P2) is
likewise within noise. Nearly all the performance comes from the schema plus the model's own
competence; the hand-written rules contribute within split-to-split noise.

Claim-level agreement with P0 is 92.6-97.9%, so variants are not reaching similar scores by
different routes -- the extractions themselves are stable.

### Two kinds of abstention, only one of which matters

`abst_part` sits near 0.49 for every variant and is **not** a defect: ~98% of gold CoCs
state a decision on exactly one axis, so one of the two axis slots is legitimately empty.
Three independent extractors agree on this (E3 Qwen 98.6% single-axis, E2x regex 97.3%,
B0's own regex 95.8%), so it is a property of the corpus, not of any one extractor. A
permissive keyword screen does find both lateral and longitudinal vocabulary in 22.7% of
sentences — but that material is justification or constraint ("Steer right ... **while
maintaining** a safe distance"), not a second decision, and all three extractors correctly
decline to score it. The annotation style is one salient decision per sentence.

`abst_full` is the column that moves the score: those events yield no claim at all and score
0 under Sec. 5.3.2's unparseable rule. It correlates with gold agreement at **r = -0.83**
across variants, and P5's 1.6% accounts for essentially its whole 1.3-point deficit.
Collapsed into a single "abstain" number, that 1.6% was invisible inside 0.503.

**Consequence for prompt design:** instructing the model to abstain on ambiguous phrasing is
counterproductive under the current scoring. Full abstention is already maximally penalised
(score 0) while partial abstention is free, so the incentive gradient runs opposite to what
P5 assumed.

**P5 tested the "write a more extensive prompt" hypothesis directly** — abstain on ambiguous
"adapt speed", explicit handling for "maintain slow speed" / "yield" / "keep a safe
distance", temporal connectors as justification markers, and an instruction never to invent
a claim on the unstated axis. It ties P4 for the *lowest* train score (0.920) and has the
highest abstention (0.503). The extra rules traded a little agreement for a little more
declining to answer — the exact pattern flagged in the abstention section.

**Consequence:** elaborate prompt engineering is not a productive lever here. Removing all
rules costs nothing and adding more makes it slightly worse.

### P6: aligning with the taxonomy that generated the corpus does not help

`src/coc_labeling/prompts/vlm/coc.py` is the CoC autolabeling prompt that produced this
corpus, and it defines the closed set the text was written to express:

- **Longitudinal (7):** Stop, Yield, Pass/Overtake, Gap-search, Keep Distance, Adapt Speed,
  Resume Speed
- **Lateral (6):** Lane Change, Nudge, Turn, Merge, Split, Keep Lane

P6 extracts into those category names *and* the kinematic bucket, on the reasoning that
every other variant rewords a taxonomy we invented while this is the vocabulary the text is
actually in. It **loses**: 0.924/0.928 vs P3's 0.932/0.934.

The mechanism is precise. Against P3, P6 wins 13 events and loses 30, and **all 30 losses
are events where P6 emitted a claim P3 did not.** The decision label on those added claims:

| decision | n |
|---|---|
| Keep Distance | 8 |
| Adapt Speed | 6 |
| Yield | 4 |
| Resume Speed | 4 |
| Nudge | 4 |
| Keep Lane | 1 |

18 of 30 are the categories whose definitions **span more than one kinematic bucket**
(`Keep Distance` = steady *or* slow_down; `Resume Speed` = accelerate *or* decelerate;
`Adapt Speed` measured ~50/50). Handing the model a rich intent vocabulary makes it willing
to classify text that states a *constraint or context* rather than a decision — "maintain a
safe distance" now has an obvious home, so it gets one, and must then commit to a bucket
that is a coin flip.

**The general principle:** under this scoring, an unstated axis is free while a wrong claim
costs the whole event, so anything that raises claim recall without raising claim accuracy
is pure downside. This is the same principle behind M3/M8 failing and behind the
"maintain a safe distance" spread — intent categories are not kinematic categories.

P6 is not without merit: it has the lowest `abst_full` (0.000 on both splits) and the best
train flipped score (0.008). If a future scoring regime penalises abstention (see the
abstention section), P6 is the variant to revisit.

### Prefer the schema-only prompt (P3)

All six variants sit inside a 0.014 band, which is smaller than several of the gaps between
them — the differences are not meaningfully distinguishable. On that basis P3 is the better
engineering choice than the P0 baseline: statistically indistinguishable (0.932/0.934 vs
0.933/0.937), but with no hand-tuned corpus-specific rules to drift, overfit, or maintain.

There is a concrete reason to distrust P0's small edge. **P0 contains the "adapt speed means
slow_down" rule, which this investigation separately established is wrong** (the phrase is
~50/50 in this corpus). Removing it (P1) *drops* train agreement to 0.924. So a semantically
incorrect rule is improving the score, because forcing a `slow_down` guess beats abstaining
on this particular corpus. That is overfitting to the eval set, and it is precisely the kind
of rule that will not transfer to model-generated CoC.

`qwen_claims.json` was generated with P0. Regenerating with P3 is a ~10 minute run and is
recommended before the scorer is used against real rollouts.

### Caveats

- This is a narrow extraction task over templated, single-sentence, auto-labeled CoC.
  Model-generated CoC in a real rollout is longer and more discursive, where prompt wording
  plausibly matters more. Sensitivity has **not** been tested where it would matter most.
- For that reason the operational call stands regardless: **pin and version the extractor
  prompt as part of the reward definition**, and keep the regex fallback (E2x) as a
  cross-check — a large divergence between the two extractors on the same rollout indicates
  prompt drift.
- An earlier note in this document claimed removing one rule line took the no-claim rate
  from 0% to ~9%. That was extrapolated from the first 216 of 1395 CoCs; over the full set
  it is 20 (1.4%). The "Adapt Speed..." strings cluster alphabetically early, front-loading
  the rate.

## Abstention handling (open design decision)

The scorer only judges axes the reasoning actually states. A CoC that says nothing
longitudinal has that axis excluded from the mean rather than counted as a failure -- the
"explicit-axis" policy inherited from B0, which exists so that a purely lateral statement
("Nudge left due to a parked van") is not penalised for whatever the ego happens to be
doing longitudinally. Reasoning that parses to *no* claim at all still scores 0, per
Sec. 5.3.2.

**The problem:** excluding an axis means that if the model *would have been wrong* on it,
staying silent strictly increases reward. That is a gaming gradient, and it is the same
defect as M7's vacuity reached by a different route.

**Why a blanket abstention penalty is the wrong fix.** How often does the gold CoC -- which
is correct by construction -- stay silent about an axis where the ego is doing something
non-neutral?

| axis | trajectory | CoC silent |
|---|---|---|
| longitudinal | **non-neutral** | **33.7%** |
| longitudinal | neutral | 67.7% |
| lateral | **non-neutral** | **45.7%** |
| lateral | neutral | 70.2% |

Gold reasoning omits a real maneuver a third to nearly half the time. Penalising abstention
would therefore penalise rollouts for behaving like the ground truth, and the reward's
ceiling would be set by how terse this corpus's annotation style is rather than by
correctness. The signal is nevertheless real -- silence is ~2x less likely when the
trajectory is non-neutral -- just not clean enough to treat omission as a defect.

### Three options

1. **Monitor, do not penalise (recommended).** Track abstention rate as a separate
   diagnostic during RL. It should be flat over training; a rising trend is direct evidence
   of gaming and a trigger to intervene. Costs nothing, penalises no correct behaviour, and
   is the only option that does not require assuming how often reasoning *ought* to state
   both axes.
2. **Fixed denominator.** Always divide by 2 axes, scoring an abstained axis as 0. Removes
   the incentive outright. Cost: gold drops from 0.934 to roughly 0.6-0.7, so the number
   stops meaning "agreement" and becomes a joint agreement-and-completeness score.
   Defensible only if you separately decide CoC *should* always state both axes -- that is
   a spec decision about what reasoning should look like, not a fix to the metric.
3. **Impute rather than drop.** Score an abstained axis at the running average, making
   abstention reward-neutral rather than beneficial. Removes the gradient without penalising
   gold, but is stateful and therefore harder to reproduce -- a real cost for a reward term.

### Caveats

- These rates are measured on gold CoC, which is auto-labeled and terse. Model-generated
  CoC is longer and more discursive, so its abstention rate will differ; do not assume the
  33.7%/45.7% figures transfer to rollouts. Re-measure on real rollouts before choosing.
- Prompt wording changes abstention substantially (removing a single rule line took the
  no-claim rate from 0% to ~9%), so whichever option is chosen, the extractor prompt must be
  pinned as part of the reward definition. See the prompt-sensitivity section.

## Open items

- The residual ~7% is dominated by trajectory-side threshold placement. Re-tuning the
  `THRESHOLDS` in `src/meta_action/processor/longitudinal/classification.py` against gold
  agreement is the next lever; it requires regenerating timelines, so it was not attempted.
- The Qwen prompt encodes "adapt speed for `<hazard>` means slow_down", which this
  investigation later disproved. Correcting it should lift E3 slightly.
- Verifying causal attribution at all needs other-agent context — PAI-AV's unused
  `SceneBatch.agent_hist`/`agent_fut`. Nothing in the ego-only pipeline can do it.
- All numbers are against auto-labeled gold CoC, which is itself imperfect; agreement with
  it is a proxy for correctness, not correctness. Part of the residual is axes the gold text
  never made checkable — see [`coc_checkability_case_study.md`](coc_checkability_case_study.md).
- Abstention handling is undecided (see that section); the recommendation is to monitor
  rather than penalise, but it should be re-measured on real rollouts.
- Prompt sensitivity measured as low (spread <=0.014), but only on templated gold CoC;
  re-measure on model-generated rollouts, and pin the prompt regardless.
