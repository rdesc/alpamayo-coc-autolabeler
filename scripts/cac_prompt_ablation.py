#!/usr/bin/env python
"""How sensitive is the LLM-extractor scorer to the Qwen prompt?

An LLM in a reward loop is only usable if its output does not swing with prompt wording.
This scores each prompt variant's cached claims with the same matcher (M5) and reduction
("nearest"), on train and val separately.

Variants (see cac_qwen_extract.system_prompt):
  P0  baseline -- full system prompt + 5 few-shot examples
  P1  P0 minus the "adapt speed means slow_down" rule (a rule later shown to be wrong)
  P2  P0 minus the few-shot examples (zero-shot)
  P3  schema only -- the CRITICAL RULES block removed
  P4  P1 with a single few-shot example instead of five
  P5  P1 plus extended edge-case guidance derived from TRAIN-split failures

Abstention is reported as two separate columns, because they behave oppositely:

  abst_part  fraction of (event, axis) pairs with no claim. Dominated by the corpus stating
             one decision per sentence (~98.6% of events yield exactly one axis), so it sits
             near 0.50 for every variant and is NOT a defect -- it is the explicit-axis
             policy working. It is free under the current scoring: an unscored axis cannot
             penalise wrong reasoning, which is the RL gaming surface to monitor.
  abst_full  fraction of events yielding NO claim on either axis. These score 0 outright
             (Sec. 5.3.2's unparseable rule), so this is the column that moves `gold`.

Collapsing the two hides the one that matters: P5's `abst_full` of 1.6% was invisible inside
an `abstain` of 0.503, yet accounts for essentially all of its 1.3-point gold deficit.

    python scripts/cac_prompt_ablation.py --dir <scratchpad>
"""

import argparse
import glob
import importlib.util
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("cac_grid", os.path.join(HERE, "cac_grid.py"))
V = G.V

ALT = {"lateral": ["left", "right", "straight"],
       "longitudinal": ["speed_up", "slow_down", "steady", "reverse"]}


def evaluate(claims_map, events, matcher="M5"):
    def ex(t):
        return [dict(c, cause=None) for c in claims_map.get(t, [])]

    gold = flip = vac = scored = axes_with_claim = no_claim = 0
    for _, t0, coc, tl in events:
        gold += G.score_event(ex(coc), tl, t0, matcher)["binary"]
        flip += G.score_event(ex(G.hard_negative(coc)), tl, t0, matcher)["binary"]
        ts = G.traj_state(tl, t0)
        seen = set()
        for c in ex(coc):
            seen.add(c["axis"])
            s, sc = G.match_axis(matcher, c, ts[c["axis"]])
            if not sc:
                continue
            scored += 1
            if all(G.match_axis(matcher, dict(c, bucket=b), ts[c["axis"]])[0] >= 1.0
                   for b in ALT[c["axis"]]):
                vac += 1
        axes_with_claim += len(seen)
        if not seen:
            no_claim += 1
    n = len(events)
    return {
        "gold": gold / n,
        "flipped": flip / n,
        "sep": (gold - flip) / n,
        "vac": vac / max(scored, 1),
        "abst_part": 1 - axes_with_claim / (2 * n),
        "abst_full": no_claim / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory holding qwen_*.json")
    ap.add_argument("--baseline", default="qwen_claims.json",
                    help="path to the P0 claims file")
    args = ap.parse_args()

    files = {"P0": args.baseline}
    for p in sorted(glob.glob(os.path.join(args.dir, "qwen_P*.json"))):
        files[os.path.basename(p)[5:-5]] = p

    train, val = V.build_events("train"), V.build_events("val")
    rows = []
    claim_sets = {}
    for name, path in files.items():
        if not os.path.exists(path):
            print(f"  (skipping {name}: {path} not found)")
            continue
        cm = json.load(open(path))
        claim_sets[name] = cm
        for split, ev in (("train", train), ("val", val)):
            r = evaluate(cm, ev)
            r.update(variant=name, split=split, n=len(ev))
            rows.append(r)

    df = pd.DataFrame(rows)[
        ["variant", "split", "n", "gold", "flipped", "sep", "vac", "abst_part", "abst_full"]]
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Claim-level stability: two prompts can reach the same score via different claims.
    if "P0" in claim_sets:
        base = claim_sets["P0"]
        print("\nclaim-level agreement with P0 (identical {axis,bucket} sets):")
        for name, cm in claim_sets.items():
            if name == "P0":
                continue
            keys = set(base) & set(cm)
            same = sum(1 for k in keys
                       if {(c["axis"], c["bucket"]) for c in base[k]}
                       == {(c["axis"], c["bucket"]) for c in cm[k]})
            print(f"  {name}: {same}/{len(keys)} ({same / max(len(keys), 1):.1%})")

    print("\nSensitivity = spread of `gold` across variants on the SAME split.")
    for split in ("train", "val"):
        s = df[df.split == split]["gold"]
        print(f"  {split}: min {s.min():.3f}  max {s.max():.3f}  spread {s.max()-s.min():.3f}")


if __name__ == "__main__":
    main()
