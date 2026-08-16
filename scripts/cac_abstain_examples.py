#!/usr/bin/env python
"""Detail dump for the M5-abstain writeup: what gets abstained, and what fails once it's in.

Builds on cac_abstain_variant.py's finding (accuracy 0.933->0.941 on a population shrunk
12.4% by dropping hedge-worded claims). This script answers the two follow-up questions:

  1. What do abstained claims actually look like -- concretely, both the ones pulled out of
     a previously-passing event (mostly boundary-tolerance freebies) and the ones pulled out
     of a previously-failing event (mostly the D1 dead-band)?
  2. Of the 107 failures that remain in the kept population (140 original - 33 abstained
     away), how do they redistribute across the D1/C1/C2/D2/A taxonomy in
     docs/cac_failure_modes.md, now that the responsible claim (if any) has to be an
     unabstained one?

    python scripts/cac_abstain_examples.py --claims qwen_claims.json
"""
import argparse
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load("cac_grid", os.path.join(HERE, "cac_grid.py"))
A = _load("cac_abstain_variant", os.path.join(HERE, "cac_abstain_variant.py"))
V = G.V


def classify_mode(claim, traj_token):
    """Same taxonomy as docs/cac_failure_modes.md, derived from (claim, trajectory token)."""
    if claim["axis"] == "lateral":
        return "D1" if traj_token == "GoStraight" else "D2"
    # longitudinal
    if claim["bucket"] == "slow_down" and traj_token == "MaintainSpeed":
        return "C1"
    if claim["bucket"] == "speed_up" and traj_token == "MaintainSpeed":
        return "C2 (dead band)"
    return "C2 (real)"


def responsible_claim(claims, ts, scorer_fn):
    """The best-scoring-but-still-failing claim on the one axis that fails, or None if the
    failure is 'nothing extracted'. Mirrors how score_event's max() picks a winner per axis."""
    per_axis_best = {}
    for c in claims:
        s, scored = scorer_fn(c, ts[c["axis"]])
        if not scored:
            continue
        cur = per_axis_best.get(c["axis"])
        if cur is None or s > cur[0]:
            per_axis_best[c["axis"]] = (s, c)
    for axis, (s, c) in per_axis_best.items():
        if s < 1.0:
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="qwen_claims.json")
    args = ap.parse_args()

    b0 = V.load_b0()
    qwen = json.load(open(args.claims))
    extractors = G.make_extractors(b0, qwen)
    ex = extractors["E3"]
    events = V.build_events()

    base_scorer = lambda c, ts: G.match_axis("M5", c, ts)

    removed_from_pass, removed_from_fail = [], []
    remaining_fail_modes = {}
    remaining_fail_examples = {}

    for cid, t0, coc, tl in events:
        claims = ex(coc)
        ts = G.traj_state(tl, t0)
        base = G.score_event(claims, tl, t0, "M5")
        abst = A.score_event_abstain(claims, tl, t0)

        if abst["event_abstained"]:
            # which claim(s) got dropped, and what was the base verdict?
            dropped = [c for c in claims if c["magnitude"] == "gentle"]
            entry = (cid, t0, coc, dropped, ts)
            (removed_from_pass if base["binary"] == 1 else removed_from_fail).append(entry)
            continue

        if abst["binary"] == 0:
            # still a failure in the kept population -- find the responsible (unabstained) claim
            rc = responsible_claim(claims, ts, A.match_axis_abstain)
            if rc is None:
                mode = "A"
            else:
                mode = classify_mode(rc, ts[rc["axis"]]["token"])
            remaining_fail_modes[mode] = remaining_fail_modes.get(mode, 0) + 1
            remaining_fail_examples.setdefault(mode, []).append((cid, t0, coc, rc, ts))

    print(f"Fully abstained: {len(removed_from_pass) + len(removed_from_fail)} "
          f"({len(removed_from_pass)} were PASS, {len(removed_from_fail)} were FAIL)\n")

    print("=" * 70)
    print("Abstained claims pulled from a PREVIOUSLY-PASSING event (boundary-tolerance freebies)")
    print("=" * 70)
    for cid, t0, coc, dropped, ts in removed_from_pass[:6]:
        d = dropped[0]
        print(f"  clip {cid[:8]} t0={t0}")
        print(f"    \"{coc[:140]}\"")
        print(f"    claim {d['axis']}={d['bucket']} (magnitude=gentle)  "
              f"trajectory[{d['axis']}]={ts[d['axis']]['token']} (bucket={ts[d['axis']]['bucket']})")
    print()

    print("=" * 70)
    print("Abstained claims pulled from a PREVIOUSLY-FAILING event (real ambiguity removed)")
    print("=" * 70)
    for cid, t0, coc, dropped, ts in removed_from_fail[:6]:
        d = dropped[0]
        print(f"  clip {cid[:8]} t0={t0}")
        print(f"    \"{coc[:140]}\"")
        print(f"    claim {d['axis']}={d['bucket']} (magnitude=gentle)  "
              f"trajectory[{d['axis']}]={ts[d['axis']]['token']} (bucket={ts[d['axis']]['bucket']})")
    print()

    print("=" * 70)
    print(f"Remaining failures in kept population: {sum(remaining_fail_modes.values())}")
    print("=" * 70)
    for mode, n in sorted(remaining_fail_modes.items(), key=lambda kv: -kv[1]):
        print(f"  {mode:15s} {n:4d}")
    print()

    for mode in sorted(remaining_fail_examples):
        print(f"--- {mode} examples ---")
        for cid, t0, coc, rc, ts in remaining_fail_examples[mode][:2]:
            if rc is None:
                print(f"  clip {cid[:8]} t0={t0}  \"{coc[:140]}\"  -- no claim extracted")
                continue
            print(f"  clip {cid[:8]} t0={t0}")
            print(f"    \"{coc[:140]}\"")
            print(f"    claim {rc['axis']}={rc['bucket']}  "
                  f"trajectory[{rc['axis']}]={ts[rc['axis']]['token']} (bucket={ts[rc['axis']]['bucket']})")
        print()


if __name__ == "__main__":
    main()
