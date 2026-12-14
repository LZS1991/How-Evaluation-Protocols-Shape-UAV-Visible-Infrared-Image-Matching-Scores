# -*- coding: utf-8 -*-
"""Selection agreement on a fixed grid for the proposal-free B1 audit.

Each of the 120 B1 pairs is divided into an 8 x 8 grid of 40 px cells on the
320 px annotation frame, giving 7,680 cells. A cell is selected by an annotator
when at least one placed source point falls inside it. Agreement between the two
annotators is reported as Cohen's kappa and as Gwet's AC1, because the two
differ under the low prevalence that sparse placement produces.

The grid statistic is a property of where points were placed, not of their
values, so it asks a different question from endpoint agreement.

Inputs
    manual_tasks/annotation_suite/b1/out/A1/results.json
    manual_tasks/annotation_suite/b1/out/A2/results.json

Outputs
    results/routeA_v3/b1_selection_agreement.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL, DRAFT  # noqa: E402

A1 = os.path.join(MANUAL, "annotation_suite", "b1", "out", "A1", "results.json")
A2 = os.path.join(MANUAL, "annotation_suite", "b1", "out", "A2", "results.json")
OUT = os.path.join(RESULTS, "routeA_v3", "b1_selection_agreement.json")
ARCHIVE = os.path.join(DRAFT, "supporting_data", "results", "routeA_v3")

GRID = 8
FRAME = 320.0


def occupancy(rec):
    cells = set()
    for x0, y0, _x1, _y1 in rec["corr"]:
        ci = min(GRID - 1, int(y0 / (FRAME / GRID)))
        cj = min(GRID - 1, int(x0 / (FRAME / GRID)))
        cells.add((ci, cj))
    return cells


def main():
    a1 = {x["item"]: x for x in json.load(open(A1, encoding="utf-8"))}
    a2 = {x["item"]: x for x in json.load(open(A2, encoding="utf-8"))}
    items = [k for k in a1 if k in a2]

    va, vb = [], []
    for k in items:
        sa, sb = occupancy(a1[k]), occupancy(a2[k])
        for i in range(GRID):
            for j in range(GRID):
                va.append(1 if (i, j) in sa else 0)
                vb.append(1 if (i, j) in sb else 0)

    n = len(va)
    po = sum(1 for x, y in zip(va, vb) if x == y) / n
    p1 = sum(va) / n
    p2 = sum(vb) / n
    pbar = (p1 + p2) / 2

    pe_cohen = p1 * p2 + (1 - p1) * (1 - p2)
    kappa = (po - pe_cohen) / (1 - pe_cohen)

    pe_gwet = 2 * pbar * (1 - pbar)
    ac1 = (po - pe_gwet) / (1 - pe_gwet)

    out = {
        "items": len(items),
        "grid": GRID,
        "frame_px": FRAME,
        "cell_px": FRAME / GRID,
        "grid_cells": n,
        "rule": "a cell is selected when at least one placed source point falls inside it",
        "observed_agreement": round(po, 6),
        "prevalence_a1": round(p1, 6),
        "prevalence_a2": round(p2, 6),
        "prevalence_pooled": round(pbar, 6),
        "kappa": round(kappa, 4),
        "ac1": round(ac1, 4),
        "note": "kappa and AC1 use different chance-agreement baselines; the sparse prevalence "
                "is why the two diverge",
    }

    for base in (os.path.dirname(OUT), ARCHIVE):
        os.makedirs(base, exist_ok=True)
        with open(os.path.join(base, os.path.basename(OUT)), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)

    for k, v in out.items():
        print("  %-22s %s" % (k, v))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
