# -*- coding: utf-8 -*-
"""Inclusion sensitivity recomputed from the per-pair table.

Four sets on the same stored predictions:
    189  the reviewed records
    200  all records
    173  reviewed records without a low-support case (fewer than ten reference points)
    16   the low-support records themselves

The 173 and 16 are nested inside the 189, not disjoint from it. Every value is the
macro mean of nearest-neighbour transfer success at 5 px, full output density.

Output
    results/routeA_v3/inclusion_check.csv
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL  # noqa: E402

GT = os.path.join(MANUAL, "gt_annotation", "gt_correspondences_dronevehicle.json")
PER_PAIR = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")


def main():
    gt = json.load(open(GT, encoding="utf-8"))
    low = {i for i, g in enumerate(gt) if len(g.get("corr", [])) < 10}
    reviewed = {i for i, g in enumerate(gt) if g.get("annotated_by") == "human_reviewed"}
    rows = [r for r in csv.DictReader(open(PER_PAIR, encoding="utf-8")) if r["K"] == "full"]

    methods = sorted({r["method"] for r in rows},
                     key=lambda m: -np.mean([float(r["pck5"]) for r in rows if r["method"] == m]))
    out = []
    for m in methods:
        sel = [r for r in rows if r["method"] == m]
        idx = {int(r["pair_index"]): float(r["pck5"]) for r in sel}
        s189 = np.mean([v for k, v in idx.items() if k in reviewed])
        s173 = np.mean([v for k, v in idx.items() if k in reviewed and k not in low])
        s16 = np.mean([v for k, v in idx.items() if k in low])
        out.append([m, round(s189, 4), round(s173, 4), round(s16, 4)])

    path = os.path.join(RESULTS, "routeA_v3", "inclusion_check.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "s189", "s173_no_low_support", "s16_low_support"])
        w.writerows(out)

    print("%-24s %7s %7s %7s" % ("method", "189", "173", "16"))
    for r in out:
        print("%-24s %7.3f %7.3f %7.3f" % (r[0][:24], r[1], r[2], r[3]))
    print("\n173 > 189 for every method:",
          all(r[3] > r[1] for r in out))
    print("173 - 189 range: %.4f to %.4f" % (min(r[2] - r[1] for r in out),
                                             max(r[2] - r[1] for r in out)))
    print("written", path)


if __name__ == "__main__":
    main()
