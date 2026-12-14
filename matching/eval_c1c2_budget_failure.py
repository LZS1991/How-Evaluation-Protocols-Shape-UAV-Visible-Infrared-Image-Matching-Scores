# -*- coding: utf-8 -*-
"""Fixed match budget and RMSE-failure accounting.

Both analyses are offline re-aggregations of stored 640x640 dumps; no matcher
needs to be re-run:

  C1 (fixed budget)  fixed matching budget. Every method is truncated to its
      K most confident matches (K = 50 / 100 / 200) and to full density, and the
      PCK / precision / recall / F1 / fit-success / RMSE profile is reported per
      budget. This removes the output-density confound: AggLoFTR emits ~6x more
      matches than DISK+LightGlue, so a raw comparison mixes accuracy with density.

  C2 (failure accounting)  RMSE failure accounting. For the full operating point the
      script reports the valid-fit rate, the median RMSE *among successfully fitted
      pairs only*, the number of RANSAC-degenerate pairs, and the sensitivity of all
      three to the RANSAC reprojection threshold (1/2/3/5/8/10 px).

Protocol is identical to the published Table 8 so the numbers are comparable:
  * dumps at a 640x640 input, scaled by 1/2 onto the 320x320 annotation frame;
  * GT = manual_tasks/gt_annotation/gt_correspondences_dronevehicle.json;
  * only pairs carrying an explicit human review record (`annotated_by ==
    "human_reviewed"`) -> 189 pairs, the subset of Table 8;
  * source-side gate 5 px; PCK@t uses nearest-neighbour keypoint transfer
    (eval_geometric_gt.point_transfer_pck), exactly as Table 8;
  * precision/recall/F1 reuse eval_one_to_one_matching.one_to_one_pck so the
    denominators match Supplementary S8.1-S8.2;
  * registration RMSE = RANSAC homography fitted on the predicted matches,
    evaluated on the held-out GT (eval_geometric_gt.registration_rmse).

A parity block re-computes the published Table 8 PCK@5 / median-RMSE / RMSE-empty
values at the full budget and reports the absolute deviation, so a silent break in
the pipeline is visible rather than assumed.

Usage (environment listed in README.md, no GPU required):
    python code/main/matching/eval_c1c2_budget_failure.py
Outputs:
    results/c1_topk_budget.json
    results/c2_rmse_failure_threshold.json
    results/c1c2_budget_failure.md
"""
import argparse
import json
import os
import sys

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
SCALE = 2.0                     # 640 dump -> 320 annotation frame
GATE = 5.0                      # source-side gate (px)
BUDGETS = (50, 100, 200, None)  # None = full operating point
RANSAC_THRS = (1.0, 2.0, 3.0, 5.0, 8.0, 10.0)
RANSAC_THR_DEFAULT = 5.0

# Method -> dump. Same mapping as eval_one_to_one_matching.py (Table 8).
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

# Published Table 8 caveat: RoMa/OmniGlue outputs are truncated to the 2,000 most
# confident matches for tractability. The RoMa dump stores the full output, so the
# same truncation is applied before the budget sweep starts.
TRUNC_TOP_K = {"RoMa (dense)": 2000}

# Published Table 8 values, used only by the parity check (PCK@5, median RMSE, RMSE empty).
TABLE8 = {
    "AggLoFTR (ours)":         (0.858, 1.32, 0),
    "MatchFormer":             (0.814, 3.23, 0),
    "TopicFM-fast":            (0.800, 1.31, 0),
    "LoFTR-DS":                (0.780, 5.36, 0),
    "EfficientLoFTR":          (0.778, 2.48, 16),
    "RoMa (dense)":            (0.758, 1.84, 0),
    "OmniGlue (SP)":           (0.486, 4.55, 2),
    "TopicFM+":                (0.747, 3.07, 0),
    "XoFTR":                   (0.829, 1.94, 1),
    "RIFT":                    (0.000, 152.03, 99),
    "LoFTR-OT":                (0.577, 16.97, 0),
    "faithful LoFTR baseline": (0.749, 1.43, 0),
    "SuperPoint+LightGlue":    (0.514, 2.87, 9),
    "DISK+LightGlue":          (0.458, 11.19, 13),
}


def topk(m0, m1, conf, k):
    """Keep the k most confident matches (descending). Stable when conf is absent."""
    n = len(m0)
    if k is None or n <= k or k <= 0:
        return m0, m1, conf
    if conf is None or len(conf) != n:
        idx = np.arange(k)                       # no confidence -> keep input order
    else:
        idx = np.argsort(-np.asarray(conf, dtype=np.float64), kind="stable")[:k]
    return m0[idx], m1[idx], (conf[idx] if conf is not None and len(conf) == n else None)


def mean_of(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and v != v)]
    return float(np.mean(vals)) if vals else None


def median_of(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and v != v)]
    return float(np.median(vals)) if vals else None


def rate(numer, denom):
    return float(numer / denom) if denom else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=GT_FULL)
    ap.add_argument("--methods", default="", help="Comma-separated subset of method names; empty means all")
    ap.add_argument("--budgets", default="50,100,200,full")
    ap.add_argument("--out-prefix", default="c1")
    args = ap.parse_args()

    budget_spec = []
    for tok in args.budgets.split(","):
        tok = tok.strip().lower()
        budget_spec.append(None if tok in ("full", "all", "0") else int(tok))

    raw_gt = json.load(open(args.gt, encoding="utf-8"))
    idx_keep = [i for i, g in enumerate(raw_gt)
                if g.get("annotated_by") == "human_reviewed"]
    corrs = [np.asarray(raw_gt[i].get("corr", []), dtype=np.float64).reshape(-1, 4)
             for i in idx_keep]
    n_pairs = len(idx_keep)
    n_gt_total = int(sum(len(c) for c in corrs))
    print(f"GT: {os.path.basename(args.gt)}  pairs={n_pairs}  GT points={n_gt_total}")

    want = [m.strip() for m in args.methods.split(",") if m.strip()]
    methods = [(n, f) for n, f in METHOD_DUMPS if not want or n in want]

    c1_methods, c2_methods, parity = {}, {}, []

    for name, fn in methods:
        path = os.path.join(RESULTS, fn)
        if not os.path.exists(path):
            print(f"  [skip] {name}: missing {fn}")
            continue
        dump = json.load(open(path, encoding="utf-8"))
        if not isinstance(dump, list):
            print(f"  [skip] {name}: dump is not a list ({type(dump).__name__})")
            continue
        print(f"  [{name}] {fn}  records={len(dump)}")

        per_budget = {str(b if b is not None else "full"): {} for b in budget_spec}
        # per-budget accumulators
        acc = {b: {} for b in budget_spec}

        # C2 accumulators keyed by threshold: valid fit count, degenerate count,
        # and the per-pair median RMSE among successfully fitted pairs only.
        c2_acc = {t: {"n_fit": 0, "n_null": 0, "rmse": [], "rmse_med": [],
                      "n_inl": []} for t in RANSAC_THRS}

        for bi, i in enumerate(idx_keep):
            if i >= len(dump):
                break
            # The dumps are aligned to the FULL 200-pair GT list, so they must be
            # indexed by the GT index i, not by the position inside idx_keep.
            rec = dump[i]
            if rec is None:
                continue
            d = RGB.normalize(rec)
            m0 = np.asarray(d["m0"], dtype=np.float64).reshape(-1, 2) / SCALE
            m1 = np.asarray(d["m1"], dtype=np.float64).reshape(-1, 2) / SCALE
            conf = d.get("conf")
            conf = None if conf is None else np.asarray(conf, dtype=np.float64).reshape(-1)
            corr = corrs[bi]
            if len(corr) == 0:
                continue

            # ---- apply the published operating-point truncation first ----
            tk = TRUNC_TOP_K.get(name)
            if tk is not None:
                m0, m1, conf = topk(m0, m1, conf, tk)

            for b in budget_spec:
                bm0, bm1, _ = topk(m0, m1, conf, b)
                key = str(b if b is not None else "full")
                A = acc[b]
                # NN PCK (Table 8 convention)
                pck, mma, cov = E.point_transfer_pck(bm0, bm1, corr, (1, 3, 5),
                                                     nn_radius=GATE)
                # injective PR/F1 (Supplementary S8 convention)
                o = one_to_one_pck(bm0, bm1, corr)
                # RANSAC homography fit at the default threshold
                reg = E.registration_rmse(bm0, bm1, corr, ransac_thr=RANSAC_THR_DEFAULT)

                A.setdefault("PCK@1", []).append(pck[1])
                A.setdefault("PCK@3", []).append(pck[3])
                A.setdefault("PCK@5", []).append(pck[5])
                A.setdefault("MMA@10", []).append(mma)
                A.setdefault("coverage", []).append(cov)
                A.setdefault("recall@5", []).append(o["recall@5"])
                A.setdefault("precision_gated@5", []).append(o["precision_gated@5"])
                A.setdefault("f1_gated@5", []).append(o["f1_gated@5"])
                A.setdefault("precision_all@5", []).append(o["precision_all@5"])
                A.setdefault("f1_all@5", []).append(o["f1_all@5"])
                A.setdefault("n_pred", []).append(float(len(bm0)))
                A.setdefault("n_gated_pred", []).append(float(o["n_gated_pred"]))
                A.setdefault("tp@5", []).append(float(o["tp@5"]))
                A.setdefault("n_gt", []).append(float(o["n_gt"]))
                A.setdefault("_fit_ok", []).append(1.0 if reg is not None else 0.0)

                if reg is None:
                    A.setdefault("RMSE_mean", []).append(None)
                    A.setdefault("RMSE_median", []).append(None)
                    A.setdefault("rmse_median_success_only", []).append(None)
                else:
                    A.setdefault("RMSE_mean", []).append(reg["rmse"])
                    A.setdefault("RMSE_median", []).append(reg["rmse_median"])
                    A.setdefault("rmse_median_success_only", []).append(reg["rmse_median"])

                # ---- C2: threshold sensitivity on the full operating point only ----
                if b is None:
                    for thr in RANSAC_THRS:
                        r = E.registration_rmse(bm0, bm1, corr, ransac_thr=thr)
                        if r is None:
                            c2_acc[thr]["n_null"] += 1
                        else:
                            c2_acc[thr]["n_fit"] += 1
                            c2_acc[thr]["rmse"].append(r["rmse"])
                            c2_acc[thr]["rmse_med"].append(r["rmse_median"])
                            c2_acc[thr]["n_inl"].append(r["n_ransac_inliers"])

        # ------------- aggregate per budget -------------
        for b in budget_spec:
            key = str(b if b is not None else "full")
            A = acc[b]
            if not A.get("PCK@1"):
                continue
            rec = {
                "n_pairs": len(A["_fit_ok"]),
                "n_pred_mean": mean_of(A["n_pred"]),
                "n_pred_total": int(sum(A["n_pred"])),
                "PCK@1": mean_of(A["PCK@1"]),
                "PCK@3": mean_of(A["PCK@3"]),
                "PCK@5": mean_of(A["PCK@5"]),
                "MMA@10": mean_of(A["MMA@10"]),
                "coverage_mean": mean_of(A["coverage"]),
                "recall@5": mean_of(A["recall@5"]),
                "precision_gated@5": mean_of(A["precision_gated@5"]),
                "f1_gated@5": mean_of(A["f1_gated@5"]),
                "precision_all@5": mean_of(A["precision_all@5"]),
                "f1_all@5": mean_of(A["f1_all@5"]),
                "pooled_recall@5": rate(sum(A["tp@5"]), sum(A["n_gt"])),
                "pooled_precision_gated@5": rate(sum(A["tp@5"]), sum(A["n_gated_pred"])),
                "fit_success_rate": mean_of(A["_fit_ok"]),
                "n_fit_degenerate": int(sum(1.0 - x for x in A["_fit_ok"])),
                "RMSE_mean": mean_of(A["RMSE_mean"]),
                # Published Table 8 convention (run_geometric_benchmark.summarize):
                # RMSE_median is np.mean over pairs of the per-pair MEDIAN error,
                # i.e. a mean of medians, not a median of medians.
                "RMSE_median": mean_of(A["RMSE_median"]),
                "RMSE_median_across_pairs": median_of(A["RMSE_median"]),
                "rmse_median_success_only": mean_of(A["rmse_median_success_only"]),
                "rmse_median_success_only_across_pairs": median_of(
                    A["rmse_median_success_only"]),
            }
            if rec["pooled_recall@5"] and rec["pooled_precision_gated@5"]:
                p, r = rec["pooled_precision_gated@5"], rec["pooled_recall@5"]
                rec["pooled_f1_gated@5"] = float(2 * p * r / (p + r)) if (p + r) else None
            else:
                rec["pooled_f1_gated@5"] = None
            per_budget[key] = rec

        c1_methods[name] = {"dump": fn, "budgets": per_budget}

        if "full" in per_budget and per_budget["full"]:
            f = per_budget["full"]
            c2_methods[name] = {
                "dump": fn,
                "n_pairs": f["n_pairs"],
                "thresholds": {
                    str(int(t)).replace(".0", ""): {
                        "ransac_thr_px": t,
                        "valid_fit_rate": rate(c2_acc[t]["n_fit"], f["n_pairs"]),
                        "n_valid_fit": c2_acc[t]["n_fit"],
                        "n_degenerate": c2_acc[t]["n_null"],
                        "rmse_mean_success_only": mean_of(c2_acc[t]["rmse"]),
                        # published convention: mean over successful pairs of the
                        # per-pair median error
                        "rmse_median_success_only": mean_of(c2_acc[t]["rmse_med"]),
                        "rmse_median_success_only_across_pairs": median_of(
                            c2_acc[t]["rmse_med"]),
                        "median_ransac_inliers": median_of(c2_acc[t]["n_inl"]),
                    } for t in RANSAC_THRS
                },
            }

        # ------------- parity check against the published Table 8 -------------
        if name in TABLE8 and "full" in per_budget and per_budget["full"]:
            f = per_budget["full"]
            exp_pck, exp_rmse, exp_null = TABLE8[name]
            parity.append({
                "method": name,
                "PCK@5_recomputed": f["PCK@5"],
                "PCK@5_published": exp_pck,
                "PCK@5_abs_dev": (None if f["PCK@5"] is None
                                  else abs(f["PCK@5"] - exp_pck)),
                "RMSE_median_recomputed": f["RMSE_median"],
                "RMSE_median_published": exp_rmse,
                "RMSE_median_abs_dev": (None if f["RMSE_median"] is None
                                        else abs(f["RMSE_median"] - exp_rmse)),
                "n_fit_degenerate_recomputed": f["n_fit_degenerate"],
                "n_rmse_empty_published": exp_null,
                "n_rmse_empty_delta": f["n_fit_degenerate"] - exp_null,
            })

    c1_out = {
        "protocol": ("offline re-aggregation of 640x640 dumps onto the 320 GT frame; "
                     "189 human-reviewed DroneVehicle RGB-IR pairs; source gate 5 px; "
                     "PCK@t is nearest-neighbour keypoint transfer (Table 8 convention); "
                     "precision/recall/F1 follow eval_one_to_one_matching ("
                     "Supplementary S8); RMSE is a RANSAC-homography reprojection "
                     "error on held-out GT"),
        "gt": os.path.relpath(args.gt, ROOT).replace("\\", "/"),
        "n_pairs": n_pairs,
        "n_gt_points": n_gt_total,
        "scale_640_to_320": SCALE,
        "budgets": [str(b if b is not None else "full") for b in budget_spec],
        "truncation_operating_point": TRUNC_TOP_K,
        "note": ("Budgets are applied AFTER the published operating-point truncation, "
                 "so 'full' reproduces Table 8 and the Top-K rows are strict subsets of "
                 "it. Confidence is taken from conf_fwd; dumps without a confidence "
                 "vector keep input order."),
        "methods": c1_methods,
    }
    c2_out = {
        "protocol": c1_out["protocol"],
        "gt": c1_out["gt"],
        "n_pairs": n_pairs,
        "budget": "full (published operating point)",
        "ransac_thresholds_px": list(RANSAC_THRS),
        "note": ("valid_fit_rate is the fraction of pairs for which cv2.findHomography "
                 "returns a model; rmse_median_success_only is the median over "
                 "successfully fitted pairs only (degenerate pairs are excluded rather "
                 "than imputed); n_degenerate counts RANSAC failures. "
                 "median_ransac_inliers is over successfully fitted pairs."),
        "methods": c2_methods,
    }

    with open(os.path.join(RESULTS, f"{args.out_prefix}_topk_budget.json"), "w",
              encoding="utf-8") as f:
        json.dump(c1_out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RESULTS, "c2_rmse_failure_threshold.json"), "w",
              encoding="utf-8") as f:
        json.dump(c2_out, f, indent=2, ensure_ascii=False)

    # ------------------------------ report ------------------------------
    md = ["# C1/C2  --  fixed match budget and RMSE failure accounting", "",
          f"- GT: `{c1_out['gt']}`  --  **{n_pairs}** human-reviewed pairs, "
          f"{n_gt_total} GT correspondence points",
          f"- budget applied after the published operating-point truncation "
          f"({TRUNC_TOP_K or 'none'})",
          ""]
    md += ["## C1  --  fixed match budget (K = 50 / 100 / 200 / full)", "",
           "PCK is nearest-neighbour keypoint transfer (Table 8 convention); "
           "P/R/F1 use the injective denominators of Supplementary S8. "
           "RMSE is the RANSAC-homography reprojection error.", ""]
    hdr = ("| Method | budget | n_matches/pair | PCK@5 | recall@5 | prec(gated)@5 | "
           "F1(gated)@5 | fit success | median RMSE (px) |")
    md += [hdr, "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _ in methods:
        if name not in c1_methods:
            continue
        for bkey in c1_out["budgets"]:
            r = c1_methods[name]["budgets"].get(bkey)
            if not r:
                continue
            md.append("| {} | {} | {:.0f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | "
                      "{:.3f} | {:.2f} |".format(
                          name, bkey, r["n_pred_mean"] or 0,
                          r["PCK@5"] or 0, r["recall@5"] or 0,
                          r["precision_gated@5"] or 0, r["f1_gated@5"] or 0,
                          r["fit_success_rate"] or 0,
                          (r["RMSE_median"] if r["RMSE_median"] is not None else float("nan"))))
    md += ["", "## C2  --  RANSAC threshold sensitivity (full operating point)", "",
           "`valid-fit` = fraction of pairs where a homography was estimated. "
           "`RMSE*` is the published aggregation convention (mean over successfully "
           "fitted pairs of that pair's median reprojection error); degenerate pairs "
           "are excluded, not imputed.", ""]
    md += ["| Method | thr (px) | valid-fit | n degener. | RMSE* (px) | "
           "med inliers |", "|---|---:|---:|---:|---:|---:|"]
    for name, _ in methods:
        if name not in c2_methods:
            continue
        for tk in ["1", "2", "3", "5", "8", "10"]:
            t = c2_methods[name]["thresholds"][tk]
            md.append("| {} | {} | {:.3f} | {} | {:.2f} | {:.0f} |".format(
                name, tk, t["valid_fit_rate"] or 0, t["n_degenerate"],
                t["rmse_median_success_only"] or 0,
                t["median_ransac_inliers"] or 0))
    md += ["", "## Parity check against the published Table 8 (full budget)", ""]
    md += ["| Method | PCK@5 recomputed | published | |Δ| | med RMSE recomputed | "
           "published | RMSE-empty recomputed | published |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for p in parity:
        md.append("| {} | {:.4f} | {:.3f} | {:.4f} | {} | {:.2f} | {} | {} |".format(
            p["method"], p["PCK@5_recomputed"] or 0, p["PCK@5_published"],
            p["PCK@5_abs_dev"] or 0,
            "n/a" if p["RMSE_median_recomputed"] is None
            else "{:.2f}".format(p["RMSE_median_recomputed"]),
            p["RMSE_median_published"], p["n_fit_degenerate_recomputed"],
            p["n_rmse_empty_published"]))
    md_path = os.path.join(RESULTS, "c1c2_budget_failure.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n=== parity vs published Table 8 ===")
    for p in parity:
        print("  {:26s} PCK@5 {:.4f} vs {:.3f} (|Δ|={:.4f})  "
              "medRMSE {} vs {:.2f}  empty {} vs {}".format(
                  p["method"], p["PCK@5_recomputed"] or 0, p["PCK@5_published"],
                  p["PCK@5_abs_dev"] or 0,
                  "n/a" if p["RMSE_median_recomputed"] is None
                  else "{:.2f}".format(p["RMSE_median_recomputed"]),
                  p["RMSE_median_published"],
                  p["n_fit_degenerate_recomputed"], p["n_rmse_empty_published"]))
    print(f"\nwrote {args.out_prefix}_topk_budget.json, "
          f"c2_rmse_failure_threshold.json, c1c2_budget_failure.md")


if __name__ == "__main__":
    main()
