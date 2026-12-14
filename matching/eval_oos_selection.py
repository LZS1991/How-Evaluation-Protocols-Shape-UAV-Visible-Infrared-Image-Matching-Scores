# -*- coding: utf-8 -*-
"""Out-of-sample selection experiment (P3).

Two selection rules are compared on the same held-out blocks. One picks the
method with the highest transfer success at native output, which is what a reader
of a full-density table would do. The other picks the highest transfer success at
200 matches, which is the count used for deployment. Both are then evaluated on
the held-out block at 200 matches, on three endpoints: transfer success at 5 px,
registration success at 5 px, and registration success at 3 px.

Grouping. DroneVehicle publishes no scene identifier. Blocks are formed by
sorting the frame stems and cutting the order into ten contiguous blocks, so that
nearby frames stay together. This is a proxy grouping and the report says so. A
random ten-fold split is run as a sensitivity.

Outputs
    results/routeA_v3/oos_selection_folds.csv
    results/routeA_v3/oos_selection.json
"""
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
SEED = 20261117
TAU = 5.0


def load():
    rows = list(csv.DictReader(open(PER_PAIR, encoding="utf-8")))
    by = {}
    for r in rows:
        by[(r["method"], r["K"], int(r["pair_index"]))] = r
    methods = sorted({r["method"] for r in rows})
    return by, methods


def pair_groups():
    gt = json.load(open(GT, encoding="utf-8"))
    idx = [i for i, g in enumerate(gt) if g.get("annotated_by") == "human_reviewed"]
    stems = [int(re.search(r"(\d+)\.", gt[i]["rgb"]).group(1)) for i in idx]
    order = np.argsort(stems)
    return [int(idx[j]) for j in order]


def metric(by, method, K, pairs, kind):
    vals = []
    for p in pairs:
        r = by.get((method, K, p))
        if r is None:
            continue
        if kind == "transfer":
            vals.append(float(r["pck5"]))
        elif kind == "reg5":
            ok = r["fit_ok"] == "1" and r["rmse"] != "" and float(r["rmse"]) <= TAU
            vals.append(1.0 if ok else 0.0)
        elif kind == "reg3":
            ok = r["fit_ok"] == "1" and r["rmse"] != "" and float(r["rmse"]) <= 3.0
            vals.append(1.0 if ok else 0.0)
    return float(np.mean(vals)) if vals else float("nan")


def main():
    by, methods = load()
    ordered = pair_groups()
    if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "random":
        rng = np.random.default_rng(SEED)
        ordered = list(rng.permutation(np.array(ordered)))
        print("[split] random ten-fold")
    blocks = np.array_split(np.array(ordered), N_BLOCKS)

    folds = []
    for bi in range(N_BLOCKS):
        test = [int(x) for x in blocks[bi]]
        train = [int(x) for j, b in enumerate(blocks) if j != bi for x in b]
        row = {"block": bi, "n_test": len(test)}
        for tag, K in (("native", "full"), ("k200", "200")):
            scores = {m: metric(by, m, K, train, "transfer") for m in methods}
            best = max(scores, key=scores.get)
            row["sel_" + tag] = best
            row["test_transfer_" + tag] = metric(by, best, "200", test, "transfer")
            row["test_reg5_" + tag] = metric(by, best, "200", test, "reg5")
            row["test_reg3_" + tag] = metric(by, best, "200", test, "reg3")
        row["oracle_transfer"] = max(metric(by, m, "200", test, "transfer") for m in methods)
        row["oracle_reg5"] = max(metric(by, m, "200", test, "reg5") for m in methods)
        folds.append(row)

    def boot(vals, n=10000):
        vals = np.asarray(vals, dtype=float)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(vals), size=(n, len(vals)))
        m = vals[idx].mean(axis=1)
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    summary = {"n_blocks": N_BLOCKS, "grouping": "contiguous stem-order blocks (proxy)",
               "deployment_K": 200, "tau_registration": TAU, "folds": folds}
    for kind in ("transfer", "reg5", "reg3"):
        loss = [f["test_%s_k200" % kind] - f["test_%s_native" % kind] for f in folds]
        summary["loss_" + kind] = {
            "mean": float(np.mean(loss)), "ci": boot(loss),
            "per_block": [round(x, 4) for x in loss],
        }
    summary["oracle_gap_transfer"] = float(np.mean(
        [f["oracle_transfer"] - max(f["test_transfer_native"], f["test_transfer_k200"]) for f in folds]))

    tag = "random" if "--split" in sys.argv and sys.argv[sys.argv.index("--split") + 1] == "random" else "block"
    path = os.path.join(RESULTS, "routeA_v3", "oos_selection_%s_folds.csv" % tag)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(folds[0].keys()))
        w.writeheader()
        w.writerows(folds)
    with open(path.replace("_folds.csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("%-6s %-22s %-22s %8s %8s %8s" % ("block", "sel_native", "sel_k200", "dTrans", "dReg5", "dReg3"))
    for f in folds:
        print("%-6d %-22s %-22s %+8.3f %+8.3f %+8.3f" % (
            f["block"], f["sel_native"][:22], f["sel_k200"][:22],
            f["test_transfer_k200"] - f["test_transfer_native"],
            f["test_reg5_k200"] - f["test_reg5_native"],
            f["test_reg3_k200"] - f["test_reg3_native"]))
    for kind in ("transfer", "reg5", "reg3"):
        d = summary["loss_" + kind]
        print("mean loss %-8s %+.4f  [%+.4f, %+.4f]" % (kind, d["mean"], d["ci"][0], d["ci"][1]))
    print("written", path)


if __name__ == "__main__":
    main()
