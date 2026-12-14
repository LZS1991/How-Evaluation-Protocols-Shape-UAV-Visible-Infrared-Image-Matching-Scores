# -*- coding: utf-8 -*-
"""Bootstrap intervals for the two rank correlations on the same 35 pairs.

Construction: proposal-assisted (eight points, five seeded draws) against annotator A.
Annotator: A against B. Both on the same 35 images, the same stored predictions and
the same ceiling, so the two are comparable.

Resampling is over pairs; DroneVehicle publishes no scene identifier, so a cluster
bootstrap is not available and the interval is a pair-level one.

Output
    results/routeA_v3/rho_ci_35.json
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
from _paths import ROOT, RESULTS, MANUAL  # noqa: E402

from eval_b1_reference_policy import METHODS, TRUNC_TOP_K, score  # noqa: E402

PACK = os.path.join(MANUAL, "annotation_suite", "b1", "out", "proposal_40")
MAN = os.path.join(RESULTS, "pairs_b1_120_manifest.json")
A1 = os.path.join(MANUAL, "annotation_suite", "b1", "out", "A1", "results.json")
A2 = os.path.join(MANUAL, "annotation_suite", "b1", "out", "A2", "results.json")
N_DRAW, N_BOOT, SEED, TARGET = 5, 10000, 20261118, 8
KS = (50, 200, None)


def load(path):
    return {r["item"]: np.asarray(r.get("corr", []), float).reshape(-1, 4)
            for r in json.load(open(path, encoding="utf-8"))}


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def run_k(K, items, src, a, b, draws, dumps):
    per = {}
    for name, dump in dumps.items():
        for tag in ("prop", "A", "B"):
            v = []
            for k, it in enumerate(items):
                if tag == "prop":
                    acc = []
                    for d in draws[it]:
                        s = score(dump[src[k]], d, K, TRUNC_TOP_K.get(name))
                        if s is not None:
                            acc.append(s[2])
                    v.append(float(np.mean(acc)) if acc else np.nan)
                else:
                    ref = a.get(it) if tag == "A" else b.get(it)
                    if ref is None or len(ref) == 0:
                        v.append(np.nan); continue
                    s = score(dump[src[k]], ref, K, TRUNC_TOP_K.get(name))
                    v.append(np.nan if s is None else s[2])
            per[(name, tag)] = np.asarray(v, float)

    ok = [m for m in dumps if all(np.isfinite(per[(m, t)]).all() for t in ("prop", "A", "B"))]
    # the proposing configuration scores 1.0 by construction and is excluded, as in the main text
    ok = [m for m in ok if "AggLoFTR" not in m]

    def stats(idx):
        x = {t: np.array([np.mean(per[(m, t)][idx]) for m in ok]) for t in ("prop", "A", "B")}
        return spearman(x["prop"], x["A"]), spearman(x["A"], x["B"])

    base = stats(np.arange(len(items)))
    rng = np.random.default_rng(SEED)
    boot = np.array([stats(rng.integers(0, len(items), len(items))) for _ in range(N_BOOT)])
    return {"n_methods": len(ok),
            "construction": {"rho": base[0],
                             "ci": [float(np.percentile(boot[:, 0], 2.5)),
                                    float(np.percentile(boot[:, 0], 97.5))]},
            "annotator": {"rho": base[1],
                          "ci": [float(np.percentile(boot[:, 1], 2.5)),
                                 float(np.percentile(boot[:, 1], 97.5))]},
            "difference": {"mean": base[1] - base[0],
                           "ci": [float(np.percentile(boot[:, 1] - boot[:, 0], 2.5)),
                                  float(np.percentile(boot[:, 1] - boot[:, 0], 97.5))]}}


def main():
    pack = json.load(open(os.path.join(PACK, "proposal_pack.json"), encoding="utf-8"))
    items = [r["item"] for r in pack if r.get("annotated_by") == "human_reviewed"]
    man = json.load(open(MAN, encoding="utf-8"))
    src = [man["items"].index(it) for it in items]
    a, b = load(A1), load(A2)
    prop = {r["item"]: np.asarray(r["corr"], float).reshape(-1, 4) for r in pack}

    rng = np.random.default_rng(SEED)
    draws = {}
    for it in items:
        ref = prop[it]
        draws[it] = ([ref] if len(ref) <= TARGET else
                     [ref[np.sort(rng.choice(len(ref), TARGET, replace=False))]
                      for _ in range(N_DRAW)])

    dumps = {}
    for name, fn in METHODS:
        path = os.path.join(RESULTS, fn)
        if os.path.exists(path):
            dumps[name] = json.load(open(path, encoding="utf-8"))

    out = {"n_pairs": len(items), "resamples": N_BOOT, "by_K": {}}
    for K in KS:
        r = run_k(K, items, src, a, b, draws, dumps)
        out["by_K"]["full" if K is None else str(K)] = r
        print("K=%-5s construction %.3f [%.3f, %.3f]   annotator %.3f [%.3f, %.3f]   diff %.3f [%.3f, %.3f]" % (
            "full" if K is None else K,
            r["construction"]["rho"], *r["construction"]["ci"],
            r["annotator"]["rho"], *r["annotator"]["ci"],
            r["difference"]["mean"], *r["difference"]["ci"]))

    json.dump(out, open(os.path.join(RESULTS, "routeA_v3", "rho_ci_35.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
