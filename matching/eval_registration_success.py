# -*- coding: utf-8 -*-
"""Registration success at a fixed tolerance, from the unified per-pair table.

A pair counts as a registration success when a homography was estimated and the
held-out per-pair root mean square reprojection error is at most tau. Pairs with
no usable reference enter no denominator, and a pair without a fit counts as a
failure rather than being dropped.

The per-pair median is reported as a sensitivity, because the main text reports
the mean of per-pair medians as its continuous column. The two success rules are
not interchangeable and are named separately.

Outputs
    results/routeA_v3/registration_success.csv
    results/routeA_v3/registration_success.json
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import RESULTS  # noqa: E402

PER_PAIR = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")
TAUS = (3.0, 5.0, 10.0)
KS = ("50", "100", "200", "500", "1000", "full")


def main():
    rows = list(csv.DictReader(open(PER_PAIR, encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault((r["method"], r["K"]), []).append(r)

    out, summary = [], {}
    for (method, K), recs in by.items():
        n = len(recs)
        fit = [r for r in recs if r["fit_ok"] == "1"]
        rms = np.array([float(r["rmse"]) for r in fit], dtype=float)
        med = np.array([float(r["rmse_median"]) for r in fit], dtype=float)
        for tau in TAUS:
            succ = int((rms <= tau).sum())
            succ_med = int((med <= tau).sum())
            cond = rms[rms <= tau]
            out.append([method, K, tau, n, len(fit), succ,
                        round(succ / n, 4) if n else "",
                        round(succ_med / n, 4) if n else "",
                        round(float(np.median(cond)), 3) if len(cond) else "",
                        round(float(np.percentile(cond, 25)), 3) if len(cond) else "",
                        round(float(np.percentile(cond, 75)), 3) if len(cond) else "",
                        round(float(np.percentile(cond, 90)), 3) if len(cond) else ""])
        summary["%s|%s" % (method, K)] = {
            "n_pairs": n, "n_fit": len(fit),
            "fit_rate": round(len(fit) / n, 4) if n else None,
            "success5_rms": round(float((rms <= 5.0).sum()) / n, 4) if n else None,
            "success5_median": round(float((med <= 5.0).sum()) / n, 4) if n else None,
        }

    path = os.path.join(RESULTS, "routeA_v3", "registration_success.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "K", "tau_px", "n_pairs", "n_fit", "n_success",
                    "success_rms", "success_median", "cond_med", "cond_q1",
                    "cond_q3", "cond_p90"])
        w.writerows(out)
    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump({"tau_primary": 5.0, "denominator": "all pairs with a usable reference",
                   "failure_rule": "no fit counts as failure", "methods": summary},
                  f, ensure_ascii=False, indent=2)

    print("%-24s %6s %6s %8s %8s" % ("method", "K", "fit", "succ5", "succ5med"))
    for K in ("50", "200", "full"):
        print("-- K=%s" % K)
        items = [(m, v) for k, v in summary.items() if k.endswith("|" + K)
                 for m in [k.split("|")[0]]]
        for m, v in sorted(items, key=lambda x: -(x[1]["success5_rms"] or 0)):
            print("%-24s %6s %6.3f %8.3f %8.3f" % (
                m, K, v["fit_rate"], v["success5_rms"], v["success5_median"]))
    print("written", path)


if __name__ == "__main__":
    main()
