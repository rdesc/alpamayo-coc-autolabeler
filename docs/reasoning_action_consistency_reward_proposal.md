# Reasoning–Action Consistency Reward: Matching Design Proposal

Status: design proposal, not implemented. Written up during exploration of how
to reproduce the reasoning-action consistency reward described in
[Alpamayo-R1](https://arxiv.org/abs/2511.00088) (Sec 5.3/6.3), for which no
implementation exists in any Alpamayo repo currently accessible (see
`alpamayo-recipes/docs/coc_action_consistency_rl.md`).

**Assumption (input to this design, not solved here):** for a rollout, we
reliably have two structured extractions:

- **Trajectory-side**: a high-frequency ground-truth (or predicted-action)
  meta-action timeline, per-frame `{Longitudinal, Lateral, Lane}` tokens at
  10Hz (as already produced by `alpamayo-coc-autolabeler`'s
  `src/meta_action/` pipeline).
- **CoC-side**: a parsed structured claim from the generated reasoning text,
  both axes -- lateral `(type, direction)` and longitudinal `(type, cause)`
  -- for possibly multiple claims per sentence. See "CoC parsing" below for
  how this should be produced.

## 1. Two different comparison primitives, not one

Lateral and longitudinal need structurally different comparators:

- **Lateral -> equality-with-tolerance.** Both sides describe the same
  physical fact (car went left/right/stayed), so `predicted == expected` on
  `(type, direction)` is the right primitive -- this is what
  `alpamayo-coc-autolabeler`'s existing CoC-repair pass already does (see
  `_extract_lateral_prior`/`_should_trigger_meta_repair` in
  `src/coc_labeling/agents/vlm/coc_agent.py`), just scoped to a narrow
  4-class vocabulary (`lane_change`, `nudge`, `keep_lane`, `turn`) rather
  than the paper's full 8-class lateral taxonomy (Lane keeping & centering,
  Merge/Split, Out-of-lane nudge, In-lane nudge, Lane change, Pull-over/curb
  approach, Turn, Lateral maneuver abort).

- **Longitudinal -> containment ("consistent-with"), not equality.** A
  causal claim (Yield, Gap-search, Stop-for-static, Lead-following,
  Set-speed-tracking) maps to a *set* of acceptable kinematic patterns, not
  a single token, because several of the paper's 7 longitudinal classes
  (Set speed tracking, Lead obstacle following, Speed adaptation for road
  events, Gap-searching, Acceleration for passing/overtaking, Yield, Stop
  for static constraints) are causally distinct but kinematically
  indistinguishable from ego motion alone:

  | Claimed cause | Acceptable kinematic pattern near onset |
  |---|---|
  | Stop for static constraints / Yield / Gap-searching | decel -> stop or decel -> hold (all three share this pattern -- cannot be told apart from kinematics; treat as one equivalence class for matching purposes) |
  | Lead obstacle following / Set speed tracking | steady or modulated speed, no strong accel/decel event -- same equivalence class |
  | Acceleration for passing/overtaking | strong/gentle acceleration, ideally concurrent with a lateral lane-change signal (cross-axis check, see 4) |
  | Speed adaptation (road events) | any decel/accel event -- genuinely unfalsifiable from kinematics alone; either exclude from scoring or treat as always-consistent (never penalize, never reward) |

  Collapsing causally-indistinguishable classes into shared equivalence
  classes up front (rather than pretending kinematics can tell them apart)
  is the honest way to keep this checkable without new agent/map context.
  Note: `alpamayo-coc-autolabeler`'s meta-action pipeline has no map/lane
  data for either PAI-AV or TruckDrive (confirmed: trajdata's PAI backend
  implements `cache_map`/`cache_maps` as no-ops; TruckDrive exposes only ego
  pose), so "Speed adaptation (road events)" and any lane-graph-dependent
  signal are out of reach regardless of matching design.

## 2. Onset extraction, generalized

"Onset" = the timestep at which a maneuver starts — the first frame where the meta-action timeline actually begins showing the behavior, as opposed to the whole span it lasts over.
Reuse `_extract_lateral_prior`'s mechanism as a general-purpose primitive,
parameterized by token set:

```
extract_onset_prior(timeline, token_groups, near_window)
  -> {has_prior, expected_type, expected_direction?, onset_ts}
```

- `token_groups` = the equivalence classes above for longitudinal, or the
  lateral tokens for lateral.
- Sustained tokens (lane-change, stop, strong-decel) -> onset = first frame
  of a >=2-consecutive-frame run.
- Instantaneous tokens (nudge) -> onset = first single-frame occurrence.
- Same near-t0 tie-break logic as today when multiple candidate onsets
  compete (`near_window = 4 * min_step`, prefer whichever onset is closer to
  the decision point).

## 3. Per-axis score, not just a boolean trigger

The existing repair-pass only needs a boolean (trigger repair or don't). An
RL reward needs a graded score:

- `direction_score in {0, 1}` -- exact match only (direction is
  unambiguous, no partial credit).
- `type_score` -- 1.0 if in the same equivalence class, 0.0 otherwise,
  *except* a larger fixed penalty for "collapsed to keep-lane/no-claim
  despite a real prior" specifically -- that failure mode (the model
  dodging the maneuver entirely) is worse than picking the wrong type
  within a real maneuver, so it should be penalized more than a
  same-class-family mismatch.
- `onset_score` (optional) -- soft term `exp(-|predicted_onset -
  actual_onset| / tau)` if the CoC text carries timing info; likely only
  usable if the reward operates on a token-timestamped basis rather than
  one CoC sentence per event.

Weights across axes are not tuned; lateral mismatches are probably worth
weighting more heavily than longitudinal, since longitudinal ground truth
is inherently fuzzier (see equivalence-class collapsing above).

## 4. Cross-axis consistency as a bonus check

Some claims are only checkable *across* axes: "Acceleration for
passing/overtaking" is far more confidently verified if it co-occurs with a
lateral lane-change signal in the same window than from the longitudinal
timeline alone. Add a small cross-axis bonus term: reward agreement when a
longitudinal claim's expected co-occurring lateral signal is actually
present, but don't penalize its absence (overtaking without a full lane
change is normal within a wide lane) -- asymmetric, bonus-only.

## 5. Multi-claim sentences

Don't silently keep only the first-matched claim like today's
`_parse_lateral_from_effect_text`'s `if/elif` priority chain
(`lane_change > nudge > keep_lane > turn`). Instead: parse *all* claims
present in the sentence, and score the trajectory against the best-matching
claim, not a fixed-priority one. This avoids penalizing a model for
correctly describing a compound maneuver ("nudge left, then return to
lane") just because the parser's priority order picked the wrong clause to
score against.

## 6. Aggregation to a single scalar

Per clip/rollout:

```
reward = w_lat * lateral_score + w_lon * longitudinal_score + w_cross * cross_axis_bonus
```

Each axis score itself an average (or min, to penalize any single bad claim
harder) over however many discrete events the CoC text and the meta-action
timeline both surface in the window.

## 7. CoC parsing: LLM extraction, deterministic matching

Rather than hand-writing a keyword vocabulary for all 15 classes across two
axes (fragile, and doesn't solve multi-claim/hedged text), split the
pipeline into two stages:

1. **LLM extraction stage.** Schema-constrained JSON extraction from the
   CoC sentence into `{axis, type, direction?}` claims per the full
   closed-set taxonomy, e.g.:
   ```json
   [{"axis": "lateral", "type": "lane_change", "direction": "left"},
    {"axis": "longitudinal", "type": "gap_search", "direction": null}]
   ```
   Settled choice: a local **Qwen3.5-35B** model (already a supported
   backend in `coc_labeling`'s model clients --
   `SUPPORTED_MODEL_NAMES`/`QWEN_HF_MODEL_MAP` in
   `scripts/coc_validation_stage/common.py`), on the reasoning that
   Lingo-Judge (used as a reward component in
   `alpamayo-recipes/recipes/alpamayo1_x_rl/rewards/aggregated_reward_with_reasoning.py`)
   is a comparably small model and already runs in-loop during GRPO
   rollouts successfully. Skip building a distillation pipeline up front;
   only revisit if profiling at real rollout batch size shows this is
   actually a bottleneck.
2. **Deterministic matching stage** (sections 1-6 above) -- stays
   non-LLM, for reproducibility, speed, and auditability of the actual
   reward computation. Do **not** collapse both stages into one LLM call
   that judges "is this consistent" directly -- that removes the
   deterministic, ground-truth-anchored side of the reward and is much
   easier to reward-hack and much harder to debug.

## 8. Validation plan before trusting this as an RL reward

Run offline against existing production `coc_labeling` outputs (expect low
mismatch rate) plus a perturbed/shuffled-CoC negative control (expect high
mismatch rate) -- same validation pattern as
`scripts/coc_meta_action_consistency.py`'s existing offline check, extended
to both axes and to scored (not boolean) output.

## Explicitly not yet solved

- The LLM extraction stage (structured, multi-claim-aware CoC parser) does
  not exist yet -- this document designs the matching stage assuming that
  extractor's output shape, not a working implementation of either stage.
- Weights for the scalar aggregation (section 6) are unset/untuned.
- No map/lane data exists for either PAI-AV or TruckDrive, so any
  lane-graph-dependent lateral class (Merge/Split, Pull-over/curb approach)
  and "Speed adaptation (road events)" cannot be verified against ground
  truth regardless of parsing quality.
