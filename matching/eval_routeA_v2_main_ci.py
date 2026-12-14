"""Bootstrap interval for the main nearest-neighbour statistic alone.

The paired comparison script reports an interval on the difference between a
baseline and the diagnostic adaptation. It does not report an interval on the
adaptation itself, and the interval quoted for the adaptation in the main text
had no stored artifact behind it. This script supplies one.

Protocol matches the published table: 189 human_reviewed DroneVehicle RGB-IR
pairs, stored 640 px dumps scaled by 1/2 onto the 320 px annotation frame,
source gate 5 px, nearest-neighbour keypoint transfer.

    python code/main/matching/eval_routeA_v2_main_ci.py

Output: results/routeA_v2_review/main_ci.json
"""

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
from _paths import ROOT, RESULTS  # noqa: E402

import eval_c3_per_baseline_stats as c3  # noqa: E402  shares the per-pair evaluator

OUT = os.path.join(RESULTS, "routeA_v2_review", "main_ci.json")
THRESHOLDS = (1, 3, 5)


def per_pair_values(dumpfile, idx_keep, corrs):
    """Per-pair PCK at each threshold for one dump, without truncation."""
    path = os.path.join(c3.RESULTS, dumpfile)
    dump = json.load(open(path, encoding="utf-8"))
    rows = {t: {} for t in THRESHOLDS}
    for i in idx_keep:
        record = dump[i] if i < len(dump) else None
        if record is None:
            continue
        d = c3.RGB.normalize(record)
        m0 = np.asarray(d["m0"], np.float64).reshape(-1, 2) / c3.SCALE
        m1 = np.asarray(d["m1"], np.float64).reshape(-1, 2) / c3.SCALE
        pck, _, _ = c3.E.point_transfer_pck(m0, m1, corrs[i], THRESHOLDS)
        for t in THRESHOLDS:
            rows[t][i] = pck[t]
    return rows


def bootstrap(values, n_boot, seed):
    """Percentile bootstrap over pairs, resampling pair indices with replacement."""
    vals = np.asarray(values, dtype=np.float64)
    n = vals.size
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    for t in range(n_boot):
        boot[t] = vals[rng.integers(0, n, n)].mean()
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def main():
    raw = json.load(open(c3.GT_FULL, encoding="utf-8"))
    idx_keep = [i for i, g in enumerate(raw) if g.get("annotated_by") == "human_reviewed"]
    gt_full = c3.E.load_gt(c3.GT_FULL)
    corrs = {i: gt_full[i][1] for i in idx_keep}

    rows = per_pair_values(c3.OURS[1], idx_keep, corrs)

    blocks = {}
    for t in THRESHOLDS:
        vals = np.array([rows[t][i] for i in sorted(rows[t])], dtype=np.float64)
        blocks["PCK@%d" % t] = {
            "n_pairs": int(vals.size),
            "mean_over_pairs": float(vals.mean()),
            "median_over_pairs": float(np.median(vals)),
            "ci95_bootstrap": bootstrap(vals, c3.B, c3.SEED),
            "n_boot": c3.B,
            "seed": c3.SEED,
        }

    payload = {
        "protocol": (
            "AggLoFTR only. 189 human_reviewed DroneVehicle RGB-IR pairs, stored 640 px "
            "dump scaled by 1/2 onto the 320 px annotation frame, source gate 5 px, "
            "nearest-neighbour keypoint transfer. The interval is a percentile bootstrap "
            "over pairs, and the point estimate is the mean of the per-pair values."
        ),
        "gt": os.path.relpath(c3.GT_FULL, ROOT).replace("\\", "/"),
        "dump": c3.OURS[1],
        "method": c3.OURS[0],
        "resampling_unit": "pair",
        "rng": "numpy.random.default_rng (PCG64), seed %d" % c3.SEED,
        "results": blocks,
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    for name, block in blocks.items():
        lo, hi = block["ci95_bootstrap"]
        print("%-7s mean %.4f  ci [%.4f, %.4f]  n %d"
              % (name, block["mean_over_pairs"], lo, hi, block["n_pairs"]))
    print("->", OUT)


if __name__ == "__main__":
    main()
