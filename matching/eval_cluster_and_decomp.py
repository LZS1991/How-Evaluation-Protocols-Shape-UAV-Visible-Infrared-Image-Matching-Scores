# -*- coding: utf-8 -*-
"""Clustered interval and coverage decomposition from the per-pair table.

Two things the paper previously left unclustered and undecomposed:

1. The interval of a pair-level mean. DroneVehicle publishes no scene identifier,
   so blocks are formed by sorting the frame stems and cutting the order into ten
   contiguous blocks. Both the unclustered and the block bootstrap are reported,
   so the design effect is visible.
2. The decomposition success = coverage x conditional success. Coverage is the
   share of reference points with a prediction inside the 5 px source gate;
   conditional success is the share of those points whose target also falls within
   5 px. The aggregate ratio is the ratio of the two means.

Outputs
    results/routeA_v3/cluster_and_decomp.csv
    results/routeA_v3/cluster_and_decomp.json
"""
import collections
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL  # noqa: E402

PER_PAIR = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")
GT = os.path.join(MANUAL, "gt_annotation", "gt_correspondences_dronevehicle.json")
N_BLOCKS = 10
SEED = 0
N_BOOT = 10000


def blocks_from_stems():
    gt = json.load(open(GT, encoding="utf-8"))
    idx = [i for i, g in enumerate(gt) if g.get("annotated_by") == "human_reviewed"]
    stems = [int(re.search(r"(\d+)\.", gt[i]["rgb"]).group(1)) for i in idx]
    order = [int(idx[j]) for j in np.argsort(stems)]
    return [list(map(int, b)) for b in np.array_split(np.array(order), N_BLOCKS)]


def boot_mean(vals, rng, n=N_BOOT):
    vals = np.asarray(vals, float)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    return np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])


def boot_block(by_block, rng, n=N_BOOT):
    keys = list(by_block)
    means = []
    for _ in range(n):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        vals = np.concatenate([by_block[keys[i]] for i in pick])
        means.append(vals.mean())
    return np.percentile(means, [2.5, 97.5])


def main():
    rows = list(csv.DictReader(open(PER_PAIR, encoding="utf-8")))
    blocks = blocks_from_stems()
    block_of = {}
    for b, pairs in enumerate(blocks):
        for p in pairs:
            block_of[p] = b

    pck = collections.defaultdict(dict)
    cov = collections.defaultdict(dict)
    for r in rows:
        pck[(r["method"], r["K"])][int(r["pair_index"])] = float(r["pck5"])
        cov[(r["method"], r["K"])][int(r["pair_index"])] = float(r["coverage"])

    methods = sorted({r["method"] for r in rows})
    out, summary = [], {"n_blocks": N_BLOCKS, "seed": SEED, "bootstrap": N_BOOT,
                        "ci": {}, "decomposition": {}}
    rng = np.random.default_rng(SEED)

    for m in methods:
        d = pck[(m, "full")]
        vals = np.array([v for _, v in sorted(d.items())])
        idx_sorted = [k for k, _ in sorted(d.items())]
        by_block = collections.defaultdict(list)
        for k, v in zip(idx_sorted, vals):
            by_block[block_of[k]].append(v)
        ci_u = boot_mean(vals, rng)
        ci_b = boot_block(by_block, np.random.default_rng(SEED))
        summary["ci"][m] = {"mean": float(vals.mean()),
                            "unclustered": [float(ci_u[0]), float(ci_u[1])],
                            "block": [float(ci_b[0]), float(ci_b[1])],
                            "design_effect_width": float((ci_b[1] - ci_b[0]) / (ci_u[1] - ci_u[0]))}
        for K in ("200", "full"):
            c = np.array([cov[(m, K)][k] for k in idx_sorted if k in cov[(m, K)]])
            p = np.array([pck[(m, K)][k] for k in idx_sorted if k in pck[(m, K)]])
            n = min(len(c), len(p))
            c, p = c[:n], p[:n]
            summary["decomposition"]["%s|%s" % (m, K)] = {
                "coverage": float(c.mean()), "success": float(p.mean()),
                "conditional": float(p.mean() / c.mean()) if c.mean() > 0 else None,
            }
            out.append([m, K, round(float(c.mean()), 4), round(float(p.mean()), 4),
                        round(float(p.mean() / c.mean()), 4) if c.mean() > 0 else ""])

    path = os.path.join(RESULTS, "routeA_v3", "cluster_and_decomp.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "K", "coverage", "success", "conditional_success"])
        w.writerows(out)
    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    print("%-24s %7s %-22s %-22s %6s" % ("method", "mean", "unclustered", "block", "ratio"))
    for m in methods[:6]:
        c = summary["ci"][m]
        print("%-24s %7.4f [%6.3f,%6.3f]        [%6.3f,%6.3f]      %6.2f" % (
            m[:24], c["mean"], c["unclustered"][0], c["unclustered"][1],
            c["block"][0], c["block"][1], c["design_effect_width"]))
    print("\ncoverage decomposition (K=200, full):")
    for r in out:
        if r[0] in ("AggLoFTR (ours)", "TopicFM-fast", "SuperPoint+SuperGlue", "RoMa (dense)"):
            print("  %-22s K=%-4s cov %.3f  succ %.3f  cond %.3f" % (r[0][:22], r[1], r[2], r[3], r[4]))
    print("written", path)


if __name__ == "__main__":
    main()
