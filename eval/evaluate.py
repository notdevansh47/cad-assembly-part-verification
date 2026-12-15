"""Compare the inspection results in an output folder with eval/ground_truth.json.

    python eval/evaluate.py outputs
"""

import json
import os
import sys

FLAGGED = {"ABSENT", "MISPLACED"}


def main(out_root: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "ground_truth.json"), encoding="utf-8") as fh:
        gt = {k: v for k, v in json.load(fh).items() if not k.startswith("_")}

    tot = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "review": 0}
    print(f"{'image':28s} {'expected missing':18s} {'flagged':18s} {'verdict'}")
    for key, item in gt.items():
        path = os.path.join(out_root, key, "results.json")
        if not os.path.exists(path):
            print(f"{key:28s} -- no results ({path})")
            continue
        with open(path, encoding="utf-8") as fh:
            res = json.load(fh)
        judged = {p["stencil"]: p["status"] for p in res["parts"] if p["status"] != "NOT_VERIFIABLE"}
        expected = set(item["absent"])
        flagged = {s for s, st in judged.items() if st in FLAGGED}
        review = {s for s, st in judged.items() if st == "UNCERTAIN"}
        tp, fp, fn = len(flagged & expected), len(flagged - expected), len(expected - flagged - review)
        tn = len(set(judged) - flagged - expected - review)
        for k, v in zip(("tp", "fp", "fn", "tn", "review"), (tp, fp, fn, tn, len(review))):
            tot[k] += v
        ok = "OK" if fp == 0 and fn == 0 and not review else "CHECK"
        print(f"{key:28s} {str(sorted(expected)):18s} {str(sorted(flagged)):18s} {ok}"
              f"  (tp {tp} fp {fp} fn {fn} tn {tn} review {len(review)})")

    n = tot["tp"] + tot["fp"] + tot["fn"] + tot["tn"]
    print(f"\nverifiable part decisions: {n + tot['review']}  |  correct {tot['tp'] + tot['tn']}  |  "
          f"false alarms {tot['fp']}  |  missed {tot['fn']}  |  sent to review {tot['review']}")
    return 0 if tot["fp"] == 0 and tot["fn"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "outputs"))
