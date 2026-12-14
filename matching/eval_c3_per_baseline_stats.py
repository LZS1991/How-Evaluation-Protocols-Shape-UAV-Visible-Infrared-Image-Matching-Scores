# -*- coding: utf-8 -*-
"""Per-baseline effect sizes with bootstrap intervals and multiplicity control.

One row per baseline gives the effect size delta, a 95%
bootstrap confidence interval, a Holm-corrected p-value and the number of samples the
test is based on. A stored bootstrap result exists (results/p03_640_bootstrap_holm.json,
13 baselines, delta + CI + Holm); this script re-derives it from the dumps and adds the
paired non-parametric test and the paired effect size that the paper reports elsewhere:

  * delta            = mean over pairs of (PCK@5_ours - PCK@5_baseline)
  * 95% CI           = percentile bootstrap over pairs, 10,000 resamples, seed 0
  * p_bootstrap      = two-sided, P(|delta*| >= |delta_obs|) on the centred resamples
  * p_holm_bootstrap = Holm-Bonferroni across the K baselines
  * p_wilcoxon       = two-sided Wilcoxon signed-rank on the paired per-pair values
  * p_holm_wilcoxon  = Holm-Bonferroni across the K baselines
  * cohen_d_paired   = mean(diff) / sd(diff)  (paired effect size)
  * n_pairs          = pairs contributing a value for both method and ours
  * n_non_tied       = pairs with a non-zero difference (the effective support of the
                       sign test; Wilcoxon cannot use tied pairs)

Protocol is the published Table 8 one, so n_pairs = 189.

Usage (environment listed in README.md, no GPU required):
    python code/main/matching/eval_c3_per_baseline_stats.py
Outputs:
    results/c3_per_baseline_delta.json
    results/c3_per_baseline_delta.md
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

GT_FULL = os.path.join(MANUAL, "gt_annotation",
                       "gt_correspondences_dronevehicle.json")
OURS = ("AggLoFTR (ours)", "dump_dronevehicle_agg_only_640.json")
BASELINES = [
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
SCALE = 2.0
B = 10000
SEED = 0
ALPHA = 0.05


def topk(m0, m1, conf, k):
    n = len(m0)
    if k is None or n <= k or k <= 0:
        return m0, m1
    if conf is None or len(conf) != n:
        idx = np.arange(k)
    else:
        idx = np.argsort(-np.asarray(conf, np.float64), kind="stable")[:k]
    return m0[idx], m1[idx]


def per_pair_pck5(dumpfile, idx_keep, corrs, trunc):
    path = os.path.join(RESULTS, dumpfile)
    dump = json.load(open(path, encoding="utf-8"))
    out = {}
    for i in idx_keep:
        r = dump[i] if i < len(dump) else None
        if r is None:
            continue
        d = RGB.normalize(r)
        m0 = np.asarray(d["m0"], np.float64).reshape(-1, 2) / SCALE
        m1 = np.asarray(d["m1"], np.float64).reshape(-1, 2) / SCALE
        conf = d.get("conf")
        conf = None if conf is None else np.asarray(conf, np.float64).reshape(-1)
        m0, m1 = topk(m0, m1, conf, trunc)
        pck, _, _ = E.point_transfer_pck(m0, m1, corrs[i], (1, 3, 5))
        out[i] = pck[5]
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=GT_FULL)
    ap.add_argument("--n-boot", type=int, default=B)
    ap.add_argument("--out", default=os.path.join(RESULTS, "c3_per_baseline_delta.json"))
    args = ap.parse_args()

    raw_gt = json.load(open(args.gt, encoding="utf-8"))
    idx_keep = [i for i, g in enumerate(raw_gt)
                if g.get("annotated_by") == "human_reviewed"]
    gt_full = E.load_gt(args.gt)
    corrs = {i: gt_full[i][1] for i in idx_keep}

    print(f"pairs: {len(idx_keep)}")
    ours = per_pair_pck5(OURS[1], idx_keep, corrs, TRUNC_TOP_K.get(OURS[0]))
    print(f"  ours mean PCK@5 = {np.mean(list(ours.values())):.4f}")

    rng = np.random.default_rng(SEED)
    rows = []
    for name, fn in BASELINES:
        if not os.path.exists(os.path.join(RESULTS, fn)):
            print(f"  [skip] {name}")
            continue
        base = per_pair_pck5(fn, idx_keep, corrs, TRUNC_TOP_K.get(name))
        common = sorted(set(ours) & set(base))
        a = np.array([ours[i] for i in common], dtype=np.float64)
        b = np.array([base[i] for i in common], dtype=np.float64)
        diff = a - b
        n = len(common)
        delta = float(diff.mean())

        # ---- percentile bootstrap over pairs ----
        boot = np.empty(args.n_boot, dtype=np.float64)
        for t in range(args.n_boot):
            sel = rng.integers(0, n, n)
            boot[t] = diff[sel].mean()
        ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        centred = boot - boot.mean()
        p_boot = float((np.abs(centred) >= abs(delta)).mean()) if delta != 0 else 1.0
        p_boot = min(max(p_boot, 1.0 / args.n_boot), 1.0)

        # ---- Wilcoxon signed-rank on the same pairs ----
        n_non_tied = int(np.sum(diff != 0))
        p_w = None
        if n_non_tied >= 10:
            try:
                from scipy.stats import wilcoxon
                p_w = float(wilcoxon(a, b, zero_method="wilcox",
                                     alternative="two-sided").pvalue)
            except Exception as exc:                      # pragma: no cover
                print(f"  [warn] wilcoxon failed for {name}: {exc}")
        sd = float(diff.std(ddof=1)) if n > 1 else float("nan")
        d_paired = float(diff.mean() / sd) if sd and np.isfinite(sd) and sd > 0 else None

        rows.append({
            "method": name,
            "dump": fn,
            "mean_ours": float(a.mean()),
            "mean_baseline": float(b.mean()),
            "delta_pck5": delta,
            "ci95_bootstrap": ci,
            "p_bootstrap": p_boot,
            "p_wilcoxon": p_w,
            "cohen_d_paired": d_paired,
            "n_pairs": n,
            "n_non_tied": n_non_tied,
            "ours_better_pairs": int(np.sum(diff > 0)),
            "baseline_better_pairs": int(np.sum(diff < 0)),
            "boot_std": float(boot.std(ddof=1)),
        })
        print(f"  {name:26s} delta={delta:+.4f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}] "
              f"p_boot={p_boot:.4g} p_w={p_w} n={n}")

    # ---- multiplicity control across baselines ----
    adj_b = holm([r["p_bootstrap"] for r in rows])
    for r, q in zip(rows, adj_b):
        r["p_holm_bootstrap"] = float(q)
        r["sig_holm_bootstrap_alpha05"] = bool(q < ALPHA)
    have_w = [i for i, r in enumerate(rows) if r["p_wilcoxon"] is not None]
    if have_w:
        adj_w = holm([rows[i]["p_wilcoxon"] for i in have_w])
        for i, q in zip(have_w, adj_w):
            rows[i]["p_holm_wilcoxon"] = float(q)
            rows[i]["sig_holm_wilcoxon_alpha05"] = bool(q < ALPHA)

    rows.sort(key=lambda r: r["delta_pck5"])
    out = {
        "protocol": ("per-baseline paired comparison on the published Table 8 protocol: "
                     "189 human-reviewed DroneVehicle RGB-IR pairs, 640 dumps scaled by "
                     "1/2 onto the 320 annotation frame, source gate 5 px, "
                     "nearest-neighbour keypoint transfer PCK@5"),
        "gt": os.path.relpath(args.gt, ROOT).replace("\\", "/"),
        "ours": OURS[0],
        "n_pairs": len(idx_keep),
        "n_boot": args.n_boot,
        "seed": SEED,
        "alpha": ALPHA,
        "k_baselines": len(rows),
        "multiplicity": "Holm-Bonferroni separately for the bootstrap and the Wilcoxon test",
        "notes": ("n_non_tied is the number of pairs with a non-zero difference and is "
                  "the effective support of the Wilcoxon signed-rank test; paired Cohen's "
                  "d uses the standard deviation of the per-pair differences."),
        "results": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    md = ["# C3  --  per-baseline effect size, CI, Holm-corrected p and sample size", "",
          f"Paired comparison of **{OURS[0]}** against each baseline on the published "
          f"Table 8 protocol ({len(idx_keep)} pairs). Delta = mean(PCK@5_ours - "
          f"PCK@5_baseline). Holm-Bonferroni applied across "
          f"K = {len(rows)} baselines, separately for each test.", "",
          "| Baseline | ours | baseline | Δ | 95% CI | p (boot) | p Holm (boot) | "
          "p (Wilcoxon) | p Holm (W) | paired d | n | n non-tied | ours better | "
          "baseline better |",
          "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append("| {} | {:.3f} | {:.3f} | {:+.3f} | [{:+.3f}, {:+.3f}] | {:.4g} | "
                  "{:.4g} | {} | {} | {} | {} | {} | {} | {} |".format(
                      r["method"], r["mean_ours"], r["mean_baseline"], r["delta_pck5"],
                      r["ci95_bootstrap"][0], r["ci95_bootstrap"][1],
                      r["p_bootstrap"], r["p_holm_bootstrap"],
                      "n/a" if r["p_wilcoxon"] is None else "{:.4g}".format(r["p_wilcoxon"]),
                      "n/a" if r.get("p_holm_wilcoxon") is None
                      else "{:.4g}".format(r["p_holm_wilcoxon"]),
                      "n/a" if r["cohen_d_paired"] is None
                      else "{:.2f}".format(r["cohen_d_paired"]),
                      r["n_pairs"], r["n_non_tied"], r["ours_better_pairs"],
                      r["baseline_better_pairs"]))
    md += ["", "Negative Δ means the baseline is better on that pair set; positive Δ "
           "means AggLoFTR is better.", ""]
    with open(os.path.join(RESULTS, "c3_per_baseline_delta.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nwrote {os.path.basename(args.out)} and c3_per_baseline_delta.md")


if __name__ == "__main__":
    main()
