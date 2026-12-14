# -*- coding: utf-8 -*-
"""One-to-one (injective) correspondence metrics.

Motivation:
  The published PCK finds, for each GT source point, the *nearest* predicted source
  point without constraining distinct GT points to use distinct predictions. A single
  dense prediction can therefore serve several GT points, which inflates PCK for
  dense matchers. Three side-by-side metrics are reported:
    (1) the existing nearest-neighbour PCK (kept for compatibility);
    (2) a one-to-one (Hungarian) assignment PCK;
    (3) precision / recall / F1 at the 5 px threshold.

Protocol:
  * source-side gating radius 5 px;
  * build a source-target cost matrix (cost = ||m1_j - p1_k|| on gated edges, +inf otherwise);
  * Hungarian one-to-one assignment;
  * unmatched GT -> false negative; unmatched prediction -> false positive;
  * report PCK, precision, recall, F1.

Everything is computed on the 320x320 manual-GT frame; 640x640 dumps are divided by 2,
reusing the exact pipeline of run_geometric_benchmark / eval_geometric_gt (Table 8).

Usage:  python code/main/matching/eval_one_to_one_matching.py
Out:    results/one_to_one_matching_metric.json
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL

import run_geometric_benchmark as RGB
import eval_geometric_gt as E

try:
    from scipy.optimize import linear_sum_assignment
except Exception as exc:  # pragma: no cover
    sys.exit("scipy is required: %s" % exc)

GT_FULL = os.path.join(MANUAL, "gt_annotation",
                       "gt_correspondences_dronevehicle.json")
SCALE = 2.0          # 640 input -> 320 GT frame
GATE = 5.0           # source-side gating radius (px), same as the PCK nn_radius
THRESHOLDS = (1, 3, 5)
BIG = 1e6


def one_to_one_pck(m0, m1, corr, thresholds=THRESHOLDS, gate=GATE):
    """Injective (Hungarian) keypoint-transfer accuracy + precision/recall/F1.

    Returns dict with one-to-one PCK@t, PR/F1 at t=5, and the support sizes.
    """
    n_gt = len(corr)
    n_pred = len(m0)
    if n_gt == 0:
        out = {f"PCK1to1@{t}": float("nan") for t in thresholds}
        out.update({f"PCKgated@{t}": float("nan") for t in thresholds})
        out.update({f"PCK1to1_nn@{t}": float("nan") for t in thresholds})
        out.update({"precision@5": float("nan"), "precision_gated@5": float("nan"),
                    "precision_all@5": float("nan"), "recall@5": float("nan"),
                    "injective_PCK@5": float("nan"),
                    "f1@5": float("nan"), "f1_gated@5": float("nan"),
                    "f1_all@5": float("nan"),
                    "tp@5": 0, "fn@5": 0, "fp_all@5": 0, "fp_gated@5": 0,
                    "n_gt": 0, "n_pred": n_pred,
                    "n_gated_gt": 0, "n_gated_pred": 0,
                    "n_candidate_pred": 0, "n_assigned": 0,
                    "nn_reuse_rate": float("nan"), "nn_resolved_rate": float("nan")})
        return out
    if n_pred == 0:                       # no predictions at all -> a legitimate zero
        out = {f"PCK1to1@{t}": 0.0 for t in thresholds}
        out.update({f"PCKgated@{t}": 0.0 for t in thresholds})
        out.update({f"PCK1to1_nn@{t}": 0.0 for t in thresholds})
        out.update({"precision@5": 0.0, "precision_gated@5": 0.0, "precision_all@5": 0.0,
                    "recall@5": 0.0, "injective_PCK@5": 0.0,
                    "f1@5": 0.0, "f1_gated@5": 0.0, "f1_all@5": 0.0,
                    "tp@5": 0, "fn@5": n_gt, "fp_all@5": 0, "fp_gated@5": 0,
                    "n_gt": n_gt, "n_pred": 0, "n_gated_gt": 0, "n_gated_pred": 0,
                    "n_candidate_pred": 0, "n_assigned": 0,
                    "nn_reuse_rate": 0.0, "nn_resolved_rate": 0.0})
        return out

    p0, p1 = corr[:, :2], corr[:, 2:]
    # source-side gate: distance from every prediction source to every GT source
    d_src = np.linalg.norm(m0[None, :, :] - p0[:, None, :], axis=2)   # (n_gt, n_pred)
    d_tgt = np.linalg.norm(m1[None, :, :] - p1[:, None, :], axis=2)   # (n_gt, n_pred)
    gated = d_src <= gate
    cost = np.where(gated, d_tgt, BIG)

    rows, cols = linear_sum_assignment(cost)          # min-cost injective assignment
    assigned = cost[rows, cols] < BIG                 # keep only gated edges
    assigned_cost = cost[rows[assigned], cols[assigned]]

    # --- direct diagnostic of the reviewer's concern: prediction reuse under NN ---
    nn_j = np.argmin(d_src, axis=1)                   # nearest predicted source per GT
    nn_ok = d_src[np.arange(n_gt), nn_j] <= gate
    nn_used = nn_j[nn_ok]
    uniq, cnt = np.unique(nn_used, return_counts=True)
    reuse_gt = int(np.sum(cnt[cnt > 1]))              # GT points sharing their NN with another
    reuse_rate = float(reuse_gt / n_gt) if n_gt else float("nan")
    distinct_used_ratio = float(len(uniq) / max(len(nn_used), 1)) if len(nn_used) else float("nan")

    n_gated_gt = int(np.sum(gated.any(axis=1)))    # GT points with >=1 gated candidate
    n_gated_pred = int(np.sum(gated.any(axis=0)))  # predictions inside some GT's gate
    tps = {t: int(np.sum(assigned_cost <= t)) for t in thresholds}

    res = {}
    for t in thresholds:
        # injective PCK@t = T_t / N_G over ALL GT -> numerically identical to recall@t.
        # (The 2026-09-13 version divided by the *assigned* edge count, which is the
        #  source-gated accuracy; expert review 2026-09-15 item 1 flagged the mismatch.)
        res[f"PCK1to1@{t}"] = float(tps[t] / n_gt) if n_gt else float("nan")
        # source-gated injective accuracy = T_t / N_{source-gated GT}
        res[f"PCKgated@{t}"] = float(tps[t] / n_gated_gt) if n_gated_gt else float("nan")
    res["nn_reuse_rate"] = reuse_rate
    res["nn_distinct_pred_ratio"] = distinct_used_ratio

    # --- conflict-resolved nearest-source one-to-one: keep the "nearest source" rule but
    # forbid reuse. Edge-sorted greedy on gated edges reproduces the NN PCK exactly when no
    # two GT share a prediction, so the gap to NN PCK isolates the reuse inflation. ---
    ks, js = np.nonzero(gated)
    if len(ks):
        order = np.argsort(d_src[ks, js], kind="stable")
        ks, js = ks[order], js[order]
        used_pred, taken_gt, gt_err = set(), np.zeros(n_gt, dtype=bool), np.full(n_gt, np.inf)
        for k, j in zip(ks, js):
            if taken_gt[k] or j in used_pred:
                continue
            taken_gt[k] = True
            used_pred.add(int(j))
            gt_err[k] = d_tgt[k, j]
        for t in thresholds:
            res[f"PCK1to1_nn@{t}"] = float(np.mean(gt_err <= t))
        res["nn_resolved_rate"] = float(np.mean(taken_gt))
    else:
        for t in thresholds:
            res[f"PCK1to1_nn@{t}"] = 0.0
        res["nn_resolved_rate"] = 0.0

    tp5 = tps[5.0]
    n_assigned_pos = int(np.sum(assigned))
    # ---- unified denominators (expert review 2026-09-15, item 1) ----------------------
    #   G   = all GT correspondences                N_G      = n_gt
    #   M   = all predicted matches                 N_M      = n_pred
    #   A   = source-gated GT-prediction edges      N_gatedP = n_gated_pred
    #   T   = injectively assigned pairs whose target transfer error is <= 5 px
    # recall@5      = T / N_G        (identical, by construction, to the injective PCK@5)
    # prec_gated@5  = T / N_gatedP   (source-gated only; NOT a full-prediction precision)
    # prec_all@5    = T / N_M        (every prediction is in the denominator)
    # F1@5          = 2 P R / (P + R), computed separately for each precision convention.
    recall = float(tp5 / n_gt) if n_gt > 0 else float("nan")
    prec_all = float(tp5 / n_pred) if n_pred > 0 else float("nan")
    prec_gated = float(tp5 / n_gated_pred) if n_gated_pred > 0 else float("nan")

    def _f1(p, r):
        if p != p or r != r or (p + r) <= 0:
            return float("nan")
        return float(2 * p * r / (p + r))

    res.update({"recall@5": recall, "injective_PCK@5": recall,
                "precision_all@5": prec_all, "precision_gated@5": prec_gated,
                "f1_all@5": _f1(prec_all, recall), "f1_gated@5": _f1(prec_gated, recall),
                # backward-compatible aliases for the released table (gated convention)
                "precision@5": prec_gated, "f1@5": _f1(prec_gated, recall),
                "tp@5": tp5, "fn@5": n_gt - tp5,
                "fp_all@5": n_pred - tp5, "fp_gated@5": max(n_gated_pred - tp5, 0),
                "n_gt": n_gt, "n_pred": n_pred,
                "n_gated_gt": n_gated_gt, "n_gated_pred": n_gated_pred,
                "n_candidate_pred": n_gated_pred, "n_assigned": n_assigned_pos})
    assert abs(res["PCK1to1@5"] - res["recall@5"]) < 1e-12, \
        "injective PCK@5 must equal recall@5 (same numerator, same denominator N_G)"
    if (prec_gated + recall) > 0:
        assert abs(res["f1_gated@5"] - 2 * prec_gated * recall / (prec_gated + recall)) < 1e-12, \
            "F1 must satisfy 2PR/(P+R) on the gated convention"
    return res


def micro_over_pairs(per_pair, thr=5.0):
    """Pooled (micro) counts over pairs and the metric conventions computed from them.

    Pooling before taking ratios guarantees F1 == 2PR/(P+R) exactly, which the
    per-pair averaging of ratios does not.
    """
    keys = ("tp@5", "n_gt", "n_pred", "n_gated_pred", "n_gated_gt")
    s = {k: int(sum(p[k] for p in per_pair)) for k in keys}
    tp, ng, npd, ngp, ngg = (s["tp@5"], s["n_gt"], s["n_pred"],
                             s["n_gated_pred"], s["n_gated_gt"])
    rec = tp / ng if ng > 0 else float("nan")
    pl = tp / npd if npd > 0 else float("nan")
    pg = tp / ngp if ngp > 0 else float("nan")
    out = {"TP": tp, "FN": ng - tp, "FP_all": npd - tp, "FP_gated": ngp - tp,
           "N_G": ng, "N_M": npd, "N_gated_pred": ngp, "N_gated_GT": ngg,
           "recall@5": rec, "injective_PCK@5": rec,
           "PCK_gated@5": tp / ngg if ngg > 0 else float("nan"),
           "precision_all@5": pl, "precision_gated@5": pg,
           "F1_all@5": 2 * pl * rec / (pl + rec) if (pl + rec) > 0 else float("nan"),
           "F1_gated@5": 2 * pg * rec / (pg + rec) if (pg + rec) > 0 else float("nan")}
    assert abs(out["injective_PCK@5"] - out["recall@5"]) < 1e-12
    if (pl + rec) > 0:
        assert abs(out["F1_all@5"] - 2 * pl * rec / (pl + rec)) < 1e-12
    if (pg + rec) > 0:
        assert abs(out["F1_gated@5"] - 2 * pg * rec / (pg + rec)) < 1e-12
    return out


def mean_over_pairs(per_pair, key):
    vals = [p[key] for p in per_pair if p.get(key) is not None and p[key] == p[key]]
    return float(np.mean(vals)) if vals else None


def fmt(v, nd=3):
    return "n/a" if v is None or v != v else f"{v:.{nd}f}"


# Explicit method -> dump mapping. The deployed AggLoFTR 640 configuration is the
# sine+aggregation dump (`agg_only_640`), NOT `640_ours` (which is the 2D-RoPE variant
# reported as the 0.662 ablation point in c1_640_ablation.json). Fine-tuning artifacts
# (ours_diagft/ours_joint/ours_kl/ours_ft_kl_v2) are excluded: the paper reports a
# frozen/training-free method only.
METHOD_DUMPS = [
    ("AggLoFTR (ours, sine+agg)",  "dump_dronevehicle_agg_only_640.json"),
    ("MatchFormer",                "dump_dronevehicle_640_matchformer.json"),
    ("TopicFM-fast",               "dump_dronevehicle_640_topicfm_fast.json"),
    ("LoFTR-DS",                   "dump_dronevehicle_640_loftr_ds.json"),
    ("EfficientLoFTR",             "dump_dronevehicle_640_eloftr.json"),
    ("RoMa (dense)",               "dump_dronevehicle_640_roma.json"),
    ("OmniGlue (SP)",              "dump_dronevehicle_640_omniglue.json"),
    ("TopicFM+",                   "dump_dronevehicle_640_topicfm_plus.json"),
    ("XoFTR",                      "dump_dronevehicle_640_xoftr.json"),
    ("RIFT (trad. RS)",            "dump_dronevehicle_640_rift.json"),
    ("LoFTR-OT",                   "dump_dronevehicle_640_loftr_ot.json"),
    ("LoFTR base (F,F)",           "dump_dronevehicle_640_loftr_base.json"),
    ("SuperPoint+LightGlue",       "dump_dronevehicle_640_lightglue_sp.json"),
    ("DISK+LightGlue",             "dump_dronevehicle_640_lightglue_disk.json"),
    ("SuperPoint+SuperGlue",       "dump_dronevehicle_640_superglue.json"),
    ("SIFT+MNN",                   "dump_dronevehicle_640_sift.json"),
]

# Match the published Table 8 caveat: RoMa/OmniGlue outputs are truncated to the 2,000
# most-confident matches for tractability. The RoMa dump stores the full 10k output, so
# we apply the same truncation here to stay on the published operating point.
TRUNC_TOP_K = {"RoMa (dense)": 2000}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=GT_FULL,
                    help="GT JSON path (default: main GT; the same schema applies to subsets)")
    ap.add_argument("--strict", action="store_true",
                    help="Keep only the human_reviewed pairs and exclude accepted_as_is")
    ap.add_argument("--out", default=os.path.join(RESULTS, "one_to_one_matching_metric.json"),
                    help="Output JSON path")
    args = ap.parse_args()
    gt_path = args.gt
    raw_gt = json.load(open(gt_path, encoding="utf-8"))
    gt_full = E.load_gt(gt_path)
    strict = args.strict
    idx_keep = [i for i, g in enumerate(raw_gt)
                if g.get("annotated_by") == "human_reviewed"
                or (not strict and "corr" in g)]
    gt_ver = [gt_full[i] for i in idx_keep]

    out = {"protocol": "one-to-one (Hungarian) correspondence metrics, "
                       "DroneVehicle RGB<->IR manual GT, 640 input scored on the 320 GT frame",
           "n_verified": len(idx_keep), "gate_px": GATE, "thresholds": list(THRESHOLDS),
           "metric_note": "Unified denominators (expert review 2026-09-15, item 1). "
                          "PCK1to1@t = T_t / N_G enforces injective (one-to-one) "
                          "GT<->prediction assignment via Hungarian matching on the 5 px "
                          "source-gated cost matrix, so a dense prediction cannot serve "
                          "several GT points; by construction PCK1to1@t == recall@t. "
                          "PCKgated@t = T_t / N_source-gated-GT is the source-gated "
                          "injective accuracy (this is the quantity the 2026-09-13 "
                          "artifact mislabelled 'injective PCK@5'). recall@5 = T/N_G, "
                          "precision_gated@5 = T/N_source-gated-predictions, "
                          "precision_all@5 = T/N_M (every prediction in the denominator), "
                          "F1@5 = 2PR/(P+R) per precision convention. nn_reuse_rate = "
                          "fraction of GT points whose nearest predicted source is shared "
                          "with another GT point.",
           "metric_definitions": {
               "N_G": "all GT correspondences over the evaluated pairs",
               "N_M": "all predicted matches over the evaluated pairs",
               "N_gated_pred": "predictions lying inside the 5 px source gate of some GT",
               "N_gated_GT": "GT points with at least one prediction inside their 5 px gate",
               "T": "injectively assigned GT with target transfer error <= 5 px",
               "recall@5": "T / N_G  (== injective PCK@5 == PCK1to1@5)",
               "PCK_gated@5": "T / N_gated_GT  (source-gated injective accuracy)",
               "precision_gated@5": "T / N_gated_pred  (NOT a full-prediction precision)",
               "precision_all@5": "T / N_M",
               "F1@5": "2 P R / (P + R), computed separately for each precision convention",
               "aggregation": "per-pair means are reported alongside a pooled (micro) block "
                              "in which counts are summed before the ratios are formed; "
                              "the micro block is the one that satisfies F1 == 2PR/(P+R) exactly"},
           "methods": {}}

    series = {}                        # method -> per-pair injective PCK@5 (=recall) vector
    series_gated = {}                  # method -> per-pair source-gated injective acc. vector
    for name, fn in METHOD_DUMPS:
        p = os.path.join(RESULTS, fn)
        if not os.path.exists(p):
            print("*** missing:", fn)
            continue
        recs = json.load(open(p, encoding="utf-8"))
        for r in recs:                     # map 640 coords onto the 320 GT frame
            for k in ("m0_fwd", "m1_fwd", "m0_bwd", "m1_bwd"):
                if k in r:
                    r[k] = (np.asarray(r[k], float) / SCALE).tolist()
        preds = [RGB.normalize(r) for r in recs]
        if name in TRUNC_TOP_K:            # match the published top-K operating point
            k = TRUNC_TOP_K[name]
            for j, pr in enumerate(preds):
                conf = np.asarray(pr["conf"], float)
                if conf.size > k:
                    keep = np.argsort(-conf, kind="stable")[:k]
                    m0 = np.asarray(pr["m0"], float).reshape(-1, 2)[keep]
                    m1 = np.asarray(pr["m1"], float).reshape(-1, 2)[keep]
                    preds[j] = {"m0": m0.tolist(), "m1": m1.tolist(),
                                "conf": conf[keep].tolist(), "n": int(k)}
        if len(preds) != len(gt_full):
            print("skip (length mismatch)", fn, len(preds), len(gt_full))
            continue

        s_nn = RGB.summarize([preds[i] for i in idx_keep], gt_ver)   # published pipeline (parity)
        per_pair = []
        for i in idx_keep:
            m0 = np.asarray(preds[i]["m0"], float).reshape(-1, 2)
            m1 = np.asarray(preds[i]["m1"], float).reshape(-1, 2)
            _, corr, _ = gt_full[i]
            corr = np.asarray(corr, float).reshape(-1, 4)
            pp = one_to_one_pck(m0, m1, corr)
            pp["pair_index"] = int(i)
            per_pair.append(pp)

        row = {"dump": fn, "n_pairs": len(per_pair),
               "PCK@1_nn": s_nn["PCK@1"], "PCK@3_nn": s_nn["PCK@3"], "PCK@5_nn": s_nn["PCK@5"]}
        for k in ("PCK1to1@1", "PCK1to1@3", "PCK1to1@5",
                  "PCKgated@1", "PCKgated@3", "PCKgated@5",
                  "PCK1to1_nn@1", "PCK1to1_nn@3", "PCK1to1_nn@5",
                  "precision@5", "precision_gated@5", "precision_all@5",
                  "recall@5", "injective_PCK@5",
                  "f1@5", "f1_gated@5", "f1_all@5",
                  "nn_reuse_rate", "nn_resolved_rate",
                  "n_candidate_pred", "n_assigned", "n_gated_gt", "n_gated_pred"):
            row[k] = mean_over_pairs(per_pair, k)
        row["micro"] = micro_over_pairs(per_pair)
        row["mean_n_pred"] = float(np.mean([p["n_pred"] for p in per_pair]))
        row["per_pair"] = per_pair
        out["methods"][name] = row
        series[name] = np.nan_to_num(
            np.asarray([p["PCK1to1@5"] for p in per_pair], float), nan=0.0)
        series_gated[name] = np.nan_to_num(
            np.asarray([p["PCKgated@5"] for p in per_pair], float), nan=0.0)
        mi = row["micro"]
        print(f"{name:26s} NN={fmt(row['PCK@5_nn'])} "
              f"injPCK5(recall)={fmt(mi['injective_PCK@5'])} "
              f"gatedPCK5={fmt(mi['PCK_gated@5'])} "
              f"P_all={fmt(mi['precision_all@5'])} P_gated={fmt(mi['precision_gated@5'])} "
              f"F1_gated={fmt(mi['F1_gated@5'])} "
              f"T/N_G={mi['TP']}/{mi['N_G']} reuse={fmt(row['nn_reuse_rate'])}")

    op = args.out
    json.dump(out, open(op, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("->", op)

    # ---- paired bootstrap of one-to-one PCK@5 against AggLoFTR (10,000 resamples, seed 0),
    # matching the convention of bootstrap_holm_640.py (Holm-Bonferroni across the tests). ----
    def _bootstrap(series_map, key, label):
        ref = series_map.get("AggLoFTR (ours, sine+agg)")
        if ref is None:
            return
        B, SEED_B, ALPHA = 10000, 0, 0.05
        rng = np.random.default_rng(SEED_B)
        tests = []
        for name, v in series_map.items():
            if name.startswith("AggLoFTR") or len(v) != len(ref):
                continue
            delta = float(np.mean(v - ref))
            n = len(ref)
            bd = np.empty(B)
            for b in range(B):
                ix = rng.integers(0, n, n)
                bd[b] = np.mean(v[ix] - ref[ix])
            lo, hi = np.percentile(bd, [2.5, 97.5])
            centered = bd - bd.mean()
            p = float(np.mean(np.abs(centered) >= abs(delta)))
            p = max(p, 1.0 / B)
            tests.append({"method": name, "delta": delta,
                          "ci95": [float(lo), float(hi)], "p_raw": p})
        tests.sort(key=lambda t: t["p_raw"])
        K = len(tests)
        for rank, t in enumerate(tests):
            t["p_holm"] = min(1.0, t["p_raw"] * (K - rank))
            t["holm_significant"] = bool(t["p_holm"] < ALPHA)
        out[key] = {"metric": label, "resamples": B, "seed": SEED_B, "alpha": ALPHA,
                    "note": "delta = mean(metric_method - metric_ours) over the 189 verified "
                            "pairs; two-sided bootstrap p-value; Holm-Bonferroni across K tests.",
                    "tests": tests}
        print(f"-- paired bootstrap vs AggLoFTR on {label} --")
        for t in tests:
            print(f"  {t['method']:26s} d={t['delta']:+.4f} "
                  f"CI[{t['ci95'][0]:+.4f},{t['ci95'][1]:+.4f}] p={t['p_raw']:.4g} "
                  f"holm={t['p_holm']:.4g} sig={t['holm_significant']}")

    _bootstrap(series, "paired_bootstrap_vs_ours_injective_pck5",
               "injective PCK@5 (= recall, all-GT denominator)")
    _bootstrap(series_gated, "paired_bootstrap_vs_ours_pck_gated5",
               "source-gated injective accuracy (PCKgated@5)")
    # backward-compatible alias for the previously released key name
    if "paired_bootstrap_vs_ours_injective_pck5" in out:
        out["paired_bootstrap_vs_ours_pck1to1_5"] = \
            out["paired_bootstrap_vs_ours_injective_pck5"]
    json.dump(out, open(op, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
