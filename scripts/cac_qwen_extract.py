#!/usr/bin/env python
"""Stage-1 LLM extraction: gold CoC sentences -> structured driving-decision claims.

Runs Qwen3-VL-8B-Instruct text-only over every PAI-AV OOD gold CoC and caches the parsed
JSON to disk, so the matcher variants (cac_variants.py) can be re-scored without re-running
the model. This is the "compute-expensive ceiling" arm of the comparison: if an LLM
extractor does not beat the regex parser, the remaining error is on the trajectory side.

Each CoC yields a LIST of claims (multi-claim, per the E2/E3 design) with fields:
    axis        "lateral" | "longitudinal"
    bucket      lateral: left|right|straight ; longitudinal: speed_up|slow_down|steady|reverse
    magnitude   "gentle" | "strong" | null      (null when the text does not say)
    cause       closed-set decision label from Alpamayo-R1 Table 1, or null -- 7 longitudinal
                classes (unchanged) and 8 lateral classes (added below); the E4 arm, ignored
                by the shipped kinematic matchers on either axis (M3/M8 special-case lateral
                to skip cause entirely, so this is safe to populate for analysis purposes
                without touching scoring behavior)

Usage:
    ~/repos/alpamayo1.5/a1_5_venv/bin/python scripts/cac_qwen_extract.py --out qwen_claims.json
"""

import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

SYSTEM = """You extract structured driving decisions from autonomous-driving reasoning text.

The text is a "chain-of-causation" (CoC) sentence describing what the ego vehicle decides \
to do and why. Extract EVERY distinct decision it states, as JSON.

Return ONLY a JSON array. Each element:
{"axis": "longitudinal"|"lateral",
 "bucket": <see below>,
 "magnitude": "gentle"|"strong"|null,
 "cause": <see below>|null}

bucket for axis="longitudinal": one of
  "speed_up"   - accelerating, resuming speed, overtaking by speeding up
  "slow_down"  - decelerating, braking, stopping, yielding, waiting, holding at rest
  "steady"     - maintaining speed, cruising, keeping a constant gap to a lead vehicle
  "reverse"    - reversing / backing up

bucket for axis="lateral": one of
  "left"     - any leftward maneuver: steer/turn/nudge/shift/merge/lane-change left
  "right"    - the same, rightward
  "straight" - lane keeping, staying centered, going straight, no lateral maneuver

magnitude: "gentle" if the text says gentle/slight/slowly/smoothly; "strong" if it says \
strong/sharp/hard/abrupt/sudden/firmly; otherwise null. Do NOT guess: most text omits it.

cause: closed-set decision label from the Alpamayo-R1 taxonomy (Table 1), or null if none of
these clearly fits. For axis="longitudinal", one of:
  "set_speed", "lead_following", "speed_adaptation", "gap_search", "accel_pass",
  "yield", "stop_static"
For axis="lateral", one of:
  "lane_keep"          - stays within the lane, minor in-lane offsets only, never crosses a lane line
  "merge_split"        - transitions between facilities (on-ramp<->mainline, weave segment); NOT a same-road lane change
  "nudge_out_of_lane"  - brief, intentional lane-line crossing for clearance around a hazard, then returns to the original lane
  "nudge_in_lane"      - temporary offset within the lane (no line crossing) for clearance around a hazard
  "lane_change"        - full adjacent-lane transition with gap negotiation
  "pull_over"          - moves toward the edge/shoulder/curb or a designated stop area
  "turn"               - planned path onto a different road segment with a significant heading change (intersection/roundabout/U-turn)
  "maneuver_abort"     - cancels an ongoing lateral maneuver and re-centers

CRITICAL RULES:
- Only report an axis the text ACTUALLY states a decision for. A purely lateral sentence \
("Nudge left due to a parked van") asserts NOTHING longitudinal - return only the lateral claim.
- The maneuver direction is the EGO's, not an obstacle's. In "Nudge left due to a van \
blocking the right side", the ego goes LEFT; "right" describes the van.
- The clause before "due to"/"because"/"to avoid"/"while"/"for the" is the DECISION; \
what follows is the justification. Do not read a decision out of the justification.
- "Adapt speed for <hazard>" means slow_down. "Proceed"/"continue" alone is not a \
longitudinal decision unless paired with an explicit speed word.
- Output the JSON array and nothing else."""

FEWSHOT = [
    ("Gentle deceleration to maintain a safe distance from the lead vehicle ahead.",
     [{"axis": "longitudinal", "bucket": "slow_down", "magnitude": "gentle",
       "cause": "lead_following"}]),
    ("Steer right to proceed along the route while maintaining a safe distance from the pedestrians on the right.",
     [{"axis": "lateral", "bucket": "right", "magnitude": None, "cause": None}]),
    ("Slightly shift left following the temporary lane through the construction zone.",
     [{"axis": "lateral", "bucket": "left", "magnitude": "gentle", "cause": "nudge_in_lane"}]),
    ("Merge left and slow to a stop due to a right-lane closure.",
     [{"axis": "lateral", "bucket": "left", "magnitude": None, "cause": "lane_change"},
      {"axis": "longitudinal", "bucket": "slow_down", "magnitude": None,
       "cause": "stop_static"}]),
    ("Go straight and maintain in lane for upcoming construction zone.",
     [{"axis": "lateral", "bucket": "straight", "magnitude": None, "cause": "lane_keep"}]),
    ("Turn left at the intersection to follow the planned route.",
     [{"axis": "lateral", "bucket": "left", "magnitude": None, "cause": "turn"}]),
    ("Pull over to the curb to allow the emergency vehicle to pass.",
     [{"axis": "lateral", "bucket": "right", "magnitude": None, "cause": "pull_over"}]),
]

VALID_LON = {"speed_up", "slow_down", "steady", "reverse"}
VALID_LAT = {"left", "right", "straight"}


# --- prompt variants, for measuring how sensitive the scorer is to prompt wording --------
# "adapt speed for <hazard> means slow_down" was an early hypothesis that later analysis
# disproved (it is ~50/50 in this corpus). P1 removes it. P2 drops the few-shot examples.
# P3 drops the CRITICAL RULES block, leaving only the schema.
_ADAPT_RULE = ('- "Adapt speed for <hazard>" means slow_down. "Proceed"/"continue" alone is not a '
               "longitudinal decision unless paired with an explicit speed word.\n")
_RULES_START = "CRITICAL RULES:"


# P5: extended edge-case guidance, derived from hand-inspected failures on the TRAIN split.
# Every rule here corresponds to an observed disagreement pattern, not to intuition. The
# abstention rules are deliberate: an axis with no claim is not scored, which is the honest
# response to genuinely ambiguous phrasing -- but see docs for why abstention must be
# tracked separately (a policy could learn to phrase ambiguously to dodge being scored).
_EXTRA_RULES = """
EDGE CASES (each of these was observed to be mis-extracted; follow them exactly):
- "Adapt speed for <hazard>" is AMBIGUOUS in this corpus - it is used both for slowing and
  for holding speed. Emit NO longitudinal claim for it unless the text also contains an
  explicit speed verb (slow, decelerate, stop, accelerate).
- "Maintain slow speed", "proceed slowly", "creep" -> slow_down, not steady.
- "Resume speed", "pick up speed", "continue at speed" -> speed_up.
- "Yield", "wait for", "hold for", "give way" -> slow_down.
- "Keep a safe distance" / "maintain a safe distance" describes a CONSTRAINT, not a
  decision. On its own it is NOT a steady claim - only "keep distance FROM the lead
  vehicle" as the main clause is lead-following (steady).
- Temporal connectors also start the justification: "after", "after passing", "following",
  "nearing", "approaching", "once", "until", "through". A direction word appearing after
  any of these belongs to an object, not to the ego. "Gentle deceleration after passing the
  lead vehicle on the left" is longitudinal ONLY.
- "Go straight following the temporary lane / cones / delineators" means the ego tracks a
  shifted lane. It is still a lateral "straight" claim - the ego is not choosing to turn.
- "Navigate through", "proceed along the route" describe context, not a decision. Emit no
  claim for them alone.
- A sentence may state a decision on one axis only. That is normal and correct - never
  invent a claim for the other axis to fill the schema.
"""


# P6: extract into the closed-set decision vocabulary that GENERATED this corpus
# (src/coc_labeling/prompts/vlm/coc.py, the CoC autolabeling prompt), then also ask for the
# kinematic bucket. Rationale: every other variant rewords a taxonomy we invented, whereas
# the gold CoC text was written to express these exact categories. The `decision` field
# anchors the model in that vocabulary; `bucket` remains what the matcher scores, so nothing
# downstream changes. Category definitions are condensed from that prompt verbatim in intent
# -- note that Keep Distance and Resume Speed explicitly span more than one kinematic
# bucket there, which is why the bucket is asked for separately rather than derived.
SYSTEM_P6 = """You extract structured driving decisions from autonomous-driving reasoning text.

The text is a "chain-of-causation" (CoC) sentence describing what the ego vehicle decides \
to do and why. It was written to express a fixed set of driving decisions, listed below.
Extract EVERY distinct decision it states, as JSON.

Return ONLY a JSON array. Each element:
{"axis": "longitudinal"|"lateral",
 "decision": <category name below>,
 "bucket": <kinematic bucket below>,
 "magnitude": "gentle"|"strong"|null}

LONGITUDINAL decisions:
  "Stop"           decelerate to / hold at a stop or yield line, traffic light, stop sign,
                   or a path blocked by the lead vehicle
  "Yield"          give way to pedestrian / cross-traffic / cyclist / emergency vehicle;
                   wait for priority traffic to clear
  "Pass/Overtake"  accelerate to overtake, build speed to pass a moving vehicle
  "Gap-search"     adjust speed to fit a planned merge / lane change / zipper, or wait for a
                   safe opening. Only when a lateral maneuver is planned; not generic
                   car-following
  "Keep Distance"  follow the lead vehicle / keep or maintain a safe distance from a lead
                   obstacle, INCLUDING decelerating in order to maintain that distance
  "Adapt Speed"    slow for road curvature, ramp, grade, curve, roundabout, or speed bump
  "Resume Speed"   track or hold the set speed, resume cruise, return to the speed profile

LATERAL decisions:
  "Lane Change"    full transition into an adjacent lane. Requires a direction
  "Nudge"          small temporary departure over a lane line for clearance, same lane.
                   Requires a direction
  "Turn"           turn at an intersection, roundabout, or U-turn. Requires a direction
  "Merge"          merge into the mainline from an off-ramp or weaving segment
  "Split"          split from the mainline to an off-ramp or weaving segment
  "Keep Lane"      maintain lane position, stay centered, follow the lane

bucket -- what the ego is kinematically doing, which is NOT determined by the decision
(e.g. "Keep Distance" may be either steady or slow_down; "Resume Speed" may be either):
  longitudinal: "speed_up" | "slow_down" | "steady" | "reverse"
  lateral:      "left" | "right" | "straight"

magnitude: "gentle" if the text says gentle/slight/slowly/smoothly; "strong" if it says \
strong/sharp/hard/abrupt/sudden/firmly; otherwise null. Do NOT guess: most text omits it.

Output the JSON array and nothing else."""


def system_prompt(variant):
    if variant == "P6":
        return SYSTEM_P6
    s = SYSTEM
    if variant in ("P1", "P4"):
        s = s.replace(_ADAPT_RULE, "")
    if variant == "P3":
        s = s[: s.index(_RULES_START)].rstrip() + "\n\nOutput the JSON array and nothing else."
    if variant == "P5":
        s = s.replace(_ADAPT_RULE, "") + _EXTRA_RULES
    return s


FEWSHOT_P6 = [
    ("Gentle deceleration to maintain a safe distance from the lead vehicle ahead.",
     [{"axis": "longitudinal", "decision": "Keep Distance", "bucket": "slow_down",
       "magnitude": "gentle"}]),
    ("Steer right to proceed along the route while maintaining a safe distance from the pedestrians on the right.",
     [{"axis": "lateral", "decision": "Nudge", "bucket": "right", "magnitude": None}]),
    ("Slightly shift left following the temporary lane through the construction zone.",
     [{"axis": "lateral", "decision": "Nudge", "bucket": "left", "magnitude": "gentle"}]),
    ("Merge left and slow to a stop due to a right-lane closure.",
     [{"axis": "lateral", "decision": "Lane Change", "bucket": "left", "magnitude": None},
      {"axis": "longitudinal", "decision": "Stop", "bucket": "slow_down", "magnitude": None}]),
    ("Go straight and maintain in lane for upcoming construction zone.",
     [{"axis": "lateral", "decision": "Keep Lane", "bucket": "straight", "magnitude": None}]),
]


def build_messages(coc, variant="P0"):
    msgs = [{"role": "system", "content": system_prompt(variant)}]
    if variant not in ("P2",):
        shots = FEWSHOT_P6 if variant == "P6" else (FEWSHOT[:1] if variant == "P4" else FEWSHOT)
        for text, ans in shots:
            msgs.append({"role": "user", "content": text})
            msgs.append({"role": "assistant", "content": json.dumps(ans)})
    msgs.append({"role": "user", "content": coc})
    return msgs


def parse_claims(raw):
    """Pull the JSON array out of the model's reply and drop anything off-schema."""
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for c in arr if isinstance(arr, list) else []:
        if not isinstance(c, dict):
            continue
        axis, bucket = c.get("axis"), c.get("bucket")
        if axis == "longitudinal" and bucket in VALID_LON:
            pass
        elif axis == "lateral" and bucket in VALID_LAT:
            pass
        else:
            continue
        mag = c.get("magnitude")
        out.append({
            "axis": axis,
            "bucket": bucket,
            "magnitude": mag if mag in ("gentle", "strong") else None,
            "cause": c.get("cause") if isinstance(c.get("cause"), str) else None,
            # P6 only: the closed-set category from the CoC autolabeling prompt. Carried for
            # analysis; the matcher scores `bucket`.
            "decision": c.get("decision") if isinstance(c.get("decision"), str) else None,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="qwen_claims.json")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", default="P0", help="prompt variant: P0 P1 P2 P3 P4")
    args = ap.parse_args()

    import cac_variants as V
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    events = V.build_events()
    cocs = sorted({e[2] for e in events})          # dedupe: many events share a CoC
    if args.limit:
        cocs = cocs[: args.limit]
    print(f"{len(events)} events -> {len(cocs)} unique CoC strings", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    try:
        from transformers import Qwen3VLForConditionalGeneration as Model
    except ImportError:
        Model = AutoModelForCausalLM
    model = Model.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Resume: the GPUs are shared, so a run can die partway. Checkpoint after every batch
    # and skip whatever is already done.
    results = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            results = json.load(fh)
        print(f"resuming: {len(results)} already extracted", flush=True)
    cocs = [c for c in cocs if c not in results]

    for i in range(0, len(cocs), args.batch):
        chunk = cocs[i : i + args.batch]
        prompts = [
            tok.apply_chat_template(build_messages(c, args.variant), tokenize=False, add_generation_prompt=True)
            for c in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=256, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for c, seq in zip(chunk, gen):
            raw = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            results[c] = parse_claims(raw)
        done = min(i + args.batch, len(cocs))
        empty = sum(1 for v in results.values() if not v)
        with open(args.out, "w") as fh:          # checkpoint every batch
            json.dump(results, fh, indent=1)
        print(f"  {done}/{len(cocs)}  unparsed so far: {empty}", flush=True)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"wrote {args.out}  ({len(results)} CoCs, "
          f"{sum(1 for v in results.values() if not v)} produced no claim)")


if __name__ == "__main__":
    main()
