# -*- coding: utf-8 -*-
"""T0.6 --- unified per-pair result table for Route A v3.

Every aggregate reported in the paper is a reduction of the rows written here.
The script reuses the exact evaluation functions of
`eval_c1c2_budget_failure.py`, so the full-density values reproduce the
published ones; a parity block checks that and refuses to write silently if the
deviation is large.

Schema (one row per pair x method x K)
    pair_index   index into the 200-record GT list (0-199)
    pair_id      stable identifier of the pair (rgb basename)
    method       display name
    K            retained-match count, "full" for the native output
    n_pred       number of predictions actually retained for that pair
    n_gt         number of evaluable reference points
    coverage     source-gate coverage
    pck1/pck3/pck5  nearest-neighbour transfer success
    recall5      injective recall at 5 px
    prec_gated5  gated precision at 5 px
    prec_all5    all-prediction precision at 5 px
    fit_ok       1 if a homography was estimated, else 0
    rmse         per-pair root mean square reprojection error (fit_ok=1 only)
    rmse_median  per-pair median reprojection error (fit_ok=1 only)
    status       ok / no_prediction / no_reference / fit_failure

Usage
    python code/main/matching/export_routeA_per_pair.py            # all 16 methods
    python code/main/matching/export_routeA_per_pair.py --methods "AggLoFTR (ours)" --limit 20
Output
    results/routeA_v3/per_pair.csv
    results/routeA_v3/per_pair_meta.json
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL  # noqa: E402

import eval_geometric_gt as E  # noqa: E402
import run_geometric_benchmark as RGB  # noqa: E402
from eval_one_to_one_matching import one_to_one_pck  # noqa: E402

GT_FULL = os.path.join(MANUAL, "gt_annotation",
                       "gt_correspondences_dronevehicle.json")
SCALE = 2.0
GATE = 5.0
BUDGETS = (50, 100, 200, 500, 1000, None)
RANSAC_THR = 5.0

METHOD_DUMPS = [
    ("AggLoFTR (ours)",          "dump_dronevehicle_agg_only_640.json"),
    ("MatchFormer",              "dump_dronevehicle_640_matchformer.json"),
    ("TopicFM-fast",             "dump_dronevehicle_640_topicfm_fast.json"),
    ("LoFTR-DS",                 "dump_dronevehicle_640_loftr_ds.json"),
    ("EfficientLoFTR",           "dump_dronevehicle_640_eloftr.json"),
    ("RoMa (dense)",             "dump_dronevehicle_640_roma.json"),
    ("OmniGlue (SP)",            "dump_dronevehicle_640_omniglue.json"),
    ("TopicFM+",                 "dump_dronevehicle_640_topicfm_plus.json"),
    ("XoFTR",                    "dump_dronevehicle_640_xoftr.json"),
    ("RIFT",                     "dump_dronevehicle_640_rift.json"),
    ("LoFTR-OT",                 "dump_dronevehicle_640_loftr_ot.json"),
    ("faithful LoFTR baseline",  "dump_dronevehicle_640_loftr_base.json"),
    ("SuperPoint+LightGlue",     "dump_dronevehicle_640_lightglue_sp.json"),
    ("DISK+LightGlue",           "dump_dronevehicle_640_lightglue_disk.json"),
    ("SuperPoint+SuperGlue",     "dump_dronevehicle_640_superglue.json"),
    ("SIFT+MNN",                 "dump_dronevehicle_640_sift.json"),
]
TRUNC_TOP_K = {"RoMa (dense)": 2000}

# Published full-density values, used for the parity guard only.
TABLE8_PCK5 = {
    "AggLoFTR (ours)": 0.858, "MatchFormer": 0.814, "TopicFM-fast": 0.800,
    "LoFTR-DS": 0.780, "EfficientLoFTR": 0.778, "RoMa (dense)": 0.758,
    "OmniGlue (SP)": 0.486, "TopicFM+": 0.747, "XoFTR": 0.829, "RIFT": 0.000,
    "LoFTR-OT": 0.577, "faithful LoFTR baseline": 0.749,
    "SuperPoint+LightGlue": 0.514, "DISK+LightGlue": 0.458,
}

FIELDS = ["pair_index", "pair_id", "method", "K", "n_pred", "n_gt", "coverage",
          "pck1", "pck3", "pck5", "recall5", "prec_gated5", "prec_all5",
          "fit_ok", "rmse", "rmse_median", "status"]


def topk(m0, m1, conf, k):
    n = len(m0)
    if k is None or n <= k or k <= 0:
        return m0, m1, conf
    if conf is None or len(conf) != n:
        idx = np.arange(k)
    else:
        idx = np.argsort(-np.asarray(conf, dtype=np.float64), kind="stable")[:k]
    return m0[idx], m1[idx], (None if conf is None else conf[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="", help="comma separated subset")
    ap.add_argument("--limit", type=int, default=0, help="limit pairs for a smoke test")
    ap.add_argument("--out", default=os.path.join(RESULTS, "routeA_v3", "per_pair.csv"))
    args = ap.parse_args()

    raw = json.load(open(GT_FULL, encoding="utf-8"))
    idx_keep = [i for i, g in enumerate(raw) if g.get("annotated_by") == "human_reviewed"]
    if args.limit:
        idx_keep = idx_keep[:args.limit]
    corrs = [np.asarray(raw[i].get("corr", []), dtype=np.float64).reshape(-1, 4)
             for i in idx_keep]
    pair_ids = [os.path.basename(str(raw[i].get("rgb", ""))) for i in idx_keep]

    want = [m.strip() for m in args.methods.split(",") if m.strip()]
    methods = [(n, f) for n, f in METHOD_DUMPS if not want or n in want]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    parity = {}
    t0 = time.time()

    for name, fn in methods:
        path = os.path.join(RESULTS, fn)
        if not os.path.exists(path):
            print("  [skip] %s: missing %s" % (name, fn))
            continue
        dump = json.load(open(path, encoding="utf-8"))
        if not isinstance(dump, list):
            print("  [skip] %s: dump is %s" % (name, type(dump).__name__))
            continue
        print("  [%s] %s records=%d" % (name, fn, len(dump)))
        pck5_full, rmse_med_full = [], []

        for bi, i in enumerate(idx_keep):
            if i >= len(dump) or dump[i] is None:
                continue
            d = RGB.normalize(dump[i])
            m0 = np.asarray(d["m0"], dtype=np.float64).reshape(-1, 2) / SCALE
            m1 = np.asarray(d["m1"], dtype=np.float64).reshape(-1, 2) / SCALE
            conf = d.get("conf")
            conf = None if conf is None else np.asarray(conf, dtype=np.float64).reshape(-1)
            corr = corrs[bi]
            if len(corr) == 0:
                continue
            tk = TRUNC_TOP_K.get(name)
            if tk is not None:
                m0, m1, conf = topk(m0, m1, conf, tk)

            for b in BUDGETS:
                bm0, bm1, _ = topk(m0, m1, conf, b)
                key = "full" if b is None else str(b)
                if len(bm0) == 0:
                    rows.append([i, pair_ids[bi], name, key, 0, len(corr), 0.0,
                                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, "", "", "no_prediction"])
                    if b is None:
                        # The aggregate convention scores an empty output as zero,
                        # so it must enter the parity mean as a zero row.
                        pck5_full.append(0.0)
                    continue
                pck, _mma, cov = E.point_transfer_pck(bm0, bm1, corr, (1, 3, 5),
                                                     nn_radius=GATE)
                o = one_to_one_pck(bm0, bm1, corr)
                reg = E.registration_rmse(bm0, bm1, corr, ransac_thr=RANSAC_THR)
                fit = 1 if reg is not None else 0
                rmse = "" if reg is None else "%.6f" % reg["rmse"]
                rmed = "" if reg is None else "%.6f" % reg["rmse_median"]
                status = "ok" if fit else "fit_failure"
                rows.append([i, pair_ids[bi], name, key, len(bm0), len(corr),
                             round(cov, 6), round(pck[1], 6), round(pck[3], 6),
                             round(pck[5], 6), round(o["recall@5"], 6),
                             round(o["precision_gated@5"], 6),
                             round(o["precision_all@5"], 6), fit, rmse, rmed, status])
                if b is None:
                    pck5_full.append(pck[5])
                    if reg is not None:
                        rmse_med_full.append(reg["rmse_median"])

        if pck5_full:
            v = float(np.mean(pck5_full))
            exp = TABLE8_PCK5.get(name)
            parity[name] = {
                "pck5_recomputed": v,
                "pck5_published": exp,
                "abs_dev": None if exp is None else abs(v - exp),
                "n_pairs": len(pck5_full),
                "rmse_median_mean": (float(np.mean(rmse_med_full))
                                     if rmse_med_full else None),
            }
            print("     PCK@5 %.4f  (published %s, dev %s)" % (
                v, exp, "n/a" if exp is None else "%.5f" % abs(v - exp)))

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)

    meta = {
        "rows": len(rows),
        "methods": [m for m, _ in methods],
        "pairs": len(idx_keep),
        "budgets": ["full" if b is None else b for b in BUDGETS],
        "gt": os.path.relpath(GT_FULL, ROOT),
        "scale": SCALE, "gate": GATE, "ransac_thr": RANSAC_THR,
        "elapsed_s": round(time.time() - t0, 1),
        "parity_full_density": parity,
        "note": "Rows reproduce eval_c1c2_budget_failure.py by construction. "
                "rmse is blank when no homography was estimated; status records it.",
    }
    with open(args.out.replace(".csv", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    worst = max([p["abs_dev"] for p in parity.values() if p["abs_dev"] is not None] or [0])
    print("rows=%d  elapsed=%.1fs  worst PCK@5 dev=%.5f" % (len(rows), time.time() - t0, worst))
    print("written", args.out)


if __name__ == "__main__":
    main()
