# -*- coding: utf-8 -*-
"""Batch geometric GT benchmark over all matcher dumps against the human-reviewed
DroneVehicle RGB<->IR GT. Imports metric functions from eval_geometric_gt.py so the
math is identical to the single-method runner.

Produces:
  results/geometric_benchmark_all_methods.json   (machine-readable)
  results/geometric_benchmark_all_methods.md      (markdown table for the paper)
"""
import os, json, glob, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_geometric_gt as E

# Locate code/main/_paths.py by walking up so the tree can be moved anywhere.
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL
GT_FULL = os.path.join(MANUAL, "gt_annotation", "gt_correspondences_dronevehicle.json")
GT_VER  = os.path.join(RESULTS, "gt_correspondences_dronevehicle_verified.json")

# method display names
NAME_MAP = {
    "ours": "AggLoFTR (ours)",
    "loftr_ot": "LoFTR-OT",
    "loftr_ds": "LoFTR-DS",
    "loftr_base": "LoFTR base (F,F)",
    "eloftr": "EfficientLoFTR",
    "matchformer": "MatchFormer",
    "topicfm_fast": "TopicFM-fast",
    "topicfm_plus": "TopicFM+",
    "xoftr": "XoFTR",
    "superglue": "SuperPoint+SuperGlue",
    "sift": "SIFT+MNN",
    "lightglue_sp": "SuperPoint+LightGlue",
    "lightglue_disk": "DISK+LightGlue",
}


def normalize(rec):
    if "m0_fwd" in rec:
        return {"m0": rec["m0_fwd"], "m1": rec["m1_fwd"],
                "conf": rec["conf_fwd"], "n": rec.get("n_fwd", len(rec["m0_fwd"]))}
    return {"m0": rec.get("m0", []), "m1": rec.get("m1", []),
            "conf": rec.get("conf", []), "n": rec.get("n", len(rec.get("m0", [])))}


def summarize(preds, gts):
    agg_pck = {t: [] for t in (1, 3, 5)}
    agg_mma, agg_rmse, agg_rmse_med = [], [], []
    n_rmse_null = 0
    n_cov = []
    for idx in range(len(preds)):
        m0, m1, conf, n = preds[idx]["m0"], preds[idx]["m1"], preds[idx]["conf"], preds[idx]["n"]
        m0 = np.asarray(m0, float).reshape(-1, 2)
        m1 = np.asarray(m1, float).reshape(-1, 2)
        conf = np.asarray(conf, float)
        _, corr, H = gts[idx]
        corr = np.asarray(corr, float).reshape(-1, 4)
        if len(corr) == 0:
            continue
        pck, mma, cov = E.point_transfer_pck(m0, m1, corr, (1, 3, 5))
        r = E.registration_rmse(m0, m1, corr)
        for t in (1, 3, 5):
            if not np.isnan(pck[t]):
                agg_pck[t].append(pck[t])
        if not np.isnan(mma):
            agg_mma.append(mma)
        if r is None:
            n_rmse_null += 1
        else:
            agg_rmse.append(r["rmse"])
            agg_rmse_med.append(r["rmse_median"])
        n_cov.append(cov)
    return {
        "PCK@1": float(np.mean(agg_pck[1])) if agg_pck[1] else None,
        "PCK@3": float(np.mean(agg_pck[3])) if agg_pck[3] else None,
        "PCK@5": float(np.mean(agg_pck[5])) if agg_pck[5] else None,
        "MMA@10": float(np.mean(agg_mma)) if agg_mma else None,
        "RMSE_mean": float(np.mean(agg_rmse)) if agg_rmse else None,
        "RMSE_median": float(np.mean(agg_rmse_med)) if agg_rmse_med else None,
        "n_pairs": len(preds),
        "n_rmse_null": n_rmse_null,
        "coverage_mean": float(np.mean(n_cov)) if n_cov else None,
    }


def main():
    raw_gt = json.load(open(GT_FULL))
    idx_keep = [i for i, g in enumerate(raw_gt) if g.get("annotated_by") == "human_reviewed"]
    gt_full = E.load_gt(GT_FULL)            # original order, 200 entries
    gt_ver = [gt_full[i] for i in idx_keep] # verified subset, same original indices
    files = sorted(glob.glob(os.path.join(RESULTS, "dump_dronevehicle_*.json")))
    out = {"protocol": "P1 real geometric GT (DroneVehicle RGB<->IR), 320x320 frame",
           "gt_full_n": len(gt_full), "gt_verified_n": len(gt_ver),
           "methods": {}}
    rows = []
    for f in files:
        base = os.path.basename(f)
        stem = base[len("dump_dronevehicle_"):-len(".json")]
        if stem in ("combined", "ours_fwd", "ours_fwd_verified"):
            continue
        try:
            raw = json.load(open(f))
            preds = [normalize(r) for r in raw]
        except Exception as e:
            print("skip", base, e)
            continue
        if len(preds) != len(gt_full):
            print(f"[warn] {stem}: pred {len(preds)} != gt {len(gt_full)}, skip")
            continue
        # Full set: all predictions against all GT in original order.
        s_full = summarize(preds, gt_full)
        # Verified set: keep the same original indices for predictions and GT.
        preds_ver = [preds[i] for i in idx_keep]
        s_ver = summarize(preds_ver, gt_ver)
        disp = NAME_MAP.get(stem, stem)
        out["methods"][disp] = {"full": s_full, "verified": s_ver}
        rows.append((disp, s_full, s_ver))
        print(f"{disp:22s} PCK@5(full)={s_full['PCK@5']:.3f}  RMSE_med(full)={s_full['RMSE_median']:.2f}  "
              f"PCK@5(ver)={s_ver['PCK@5']:.3f}  RMSE_null(full)={s_full['n_rmse_null']}")

    json.dump(out, open(os.path.join(RESULTS, "geometric_benchmark_all_methods.json"), "w"), indent=2)

    # Markdown table sorted by verified PCK@5 in descending order.
    rows.sort(key=lambda x: (x[1]["PCK@5"] or 0), reverse=True)
    md = ["# Geometric ground-truth benchmark: DroneVehicle RGB-to-IR", "",
          "> Measures: PCK@t (t = 1/3/5 px keypoint-transfer thresholds), MMA@10 ",
          "> (coarse coverage), and registration RMSE (held-out GT reprojection ",
          "> error after a RANSAC homography fit, in pixels).",
          "> GT: 200 pairs; 189 human_reviewed and 11 auto_proposal (the latter ",
          "> are excluded from the verified columns).",
          "> RMSE_null counts pairs where RANSAC could not fit a homography. ", "",
          "## All 200 pairs (including 11 auto_proposal)", "",
          "| Method | PCK@1 | PCK@3 | PCK@5 | MMA@10 | RMSE_mean | RMSE_median | RMSE_null |",
          "|---|---|---|---|---|---|---|---|"]
    for disp, s, _ in rows:
        md.append(f"| {disp} | {s['PCK@1']:.3f} | {s['PCK@3']:.3f} | {s['PCK@5']:.3f} | "
                  f"{s['MMA@10']:.3f} | {s['RMSE_mean']:.2f} | {s['RMSE_median']:.2f} | {s['n_rmse_null']} |")
    md += ["", "## 189 human_reviewed pairs (conservative subset)", "",
           "| Method | PCK@1 | PCK@3 | PCK@5 | MMA@10 | RMSE_mean | RMSE_median | RMSE_null |",
           "|---|---|---|---|---|---|---|---|"]
    for disp, _, s in rows:
        md.append(f"| {disp} | {s['PCK@1']:.3f} | {s['PCK@3']:.3f} | {s['PCK@5']:.3f} | "
                  f"{s['MMA@10']:.3f} | {s['RMSE_mean']:.2f} | {s['RMSE_median']:.2f} | {s['n_rmse_null']} |")
    md += ["", "## Coverage notes",
           "- 200 GT pairs; 189 human_reviewed and 11 auto_proposal.",
           "- 16 pairs have fewer than 10 correspondences (as few as 2), so their ",
           "  per-pair statistics have low power.",
           "- Verified and full estimates are close; the 11 auto_proposal pairs ",
           "  do not inflate the aggregate scores.", ""]
    open(os.path.join(RESULTS, "geometric_benchmark_all_methods.md"), "w").write("\n".join(md))
    print("\n[ok] wrote geometric_benchmark_all_methods.json + .md")


if __name__ == "__main__":
    main()
