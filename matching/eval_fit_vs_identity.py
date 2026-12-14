# -*- coding: utf-8 -*-
"""How far does the fitted homography move the image, relative to identity?

The identity control in Section IV-E reports that re-estimating the transform
buys 0.28 px and 2.6 percentage points on the reviewed pairs. This script
quantifies the same question as a displacement: for every reviewed pair and each
retained count, it measures the distance between H applied to the image centre
and the centre itself, together with the 5 px registration success of the fit.

A fitted homography that sits within a pixel of identity cannot produce a
visually distinguishable overlay, which is the check this file exists to record.

Outputs
    results/routeA_v3/fit_vs_identity.json
"""
import csv
import json
import os
import statistics
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL  # noqa: E402

SIZE, SCALE = 320, 2.0
DUMP = os.path.join(RESULTS, "dump_dronevehicle_agg_only_640.json")
PER_PAIR = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")
GT = os.path.join(MANUAL, "gt_annotation",
                  "gt_correspondences_dronevehicle.json")
OUT = os.path.join(RESULTS, "routeA_v3", "fit_vs_identity.json")


def main():
    dump = json.load(open(DUMP, encoding="utf-8"))
    rows = list(csv.DictReader(open(PER_PAIR, encoding="utf-8")))
    gt = json.load(open(GT, encoding="utf-8"))
    pid2idx = {str(x.get("rgb", "")).split("/")[-1]: i for i, x in enumerate(gt)}

    out = {}
    for K in ("200", "full"):
        shifts, succ = [], []
        for r in rows:
            if r["method"] != "AggLoFTR (ours)" or r["K"] != K:
                continue
            if r["status"] != "ok":
                continue
            i = pid2idx.get(r["pair_id"])
            if i is None:
                continue
            rec = dump[i]
            m0 = np.asarray(rec["m0_fwd"], dtype=np.float64).reshape(-1, 2) / SCALE
            m1 = np.asarray(rec["m1_fwd"], dtype=np.float64).reshape(-1, 2) / SCALE
            conf = np.asarray(rec["conf_fwd"], dtype=np.float64).reshape(-1)
            order = np.argsort(-conf, kind="stable")
            if K != "full":
                order = order[:int(K)]
            H, _ = cv2.findHomography(m0[order].astype(np.float32),
                                      m1[order].astype(np.float32), cv2.RANSAC, 5.0)
            if H is None:
                continue
            c = np.array([SIZE / 2.0, SIZE / 2.0, 1.0])
            q = H @ c
            shifts.append(float(np.linalg.norm(q[:2] / q[2] - c[:2])))
            corr = np.asarray(gt[i]["corr"], dtype=np.float64).reshape(-1, 4)
            p0 = np.concatenate([corr[:, :2], np.ones((len(corr), 1))], 1)
            qq = (H @ p0.T).T
            qq = qq[:, :2] / qq[:, 2:3]
            d = np.linalg.norm(qq - corr[:, 2:], axis=1)
            succ.append(float(np.mean(np.sqrt(np.mean(d ** 2)) <= 5.0)))
        out[K] = {
            "pairs": len(shifts),
            "centre_shift_px": {
                "median": round(statistics.median(shifts), 3),
                "p90": round(sorted(shifts)[int(0.9 * len(shifts))], 3),
                "max": round(max(shifts), 3),
            },
            "share_below_1px": round(sum(1 for s in shifts if s < 1.0) / len(shifts), 3),
            "share_below_2px": round(sum(1 for s in shifts if s < 2.0) / len(shifts), 3),
            "registration_success_rms5": round(statistics.mean(succ), 3),
        }
        print(K, out[K])

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({
            "note": "distance between H applied to the image centre and the centre "
                    "itself, on the 320 px scoring frame; a value below 1 px means the "
                    "fitted transform is visually indistinguishable from identity",
            "methods": {"AggLoFTR (ours)": out},
        }, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
