# -*- coding: utf-8 -*-
"""P5 --- strict-threshold and equivalence check for the consistency proxy.

Six mixing coefficients are re-dumped with both directions at 320 px. For each
one the script computes, on the same 200 pairs:

    proxy        reciprocal-inlier ratio (the published proxy)
    coverage     source-gate coverage
    success@1/3/5
    transfer     median over reference points of the target distance, gated
    reg@5        registration success with a held-out 5 px root mean square

Everything is paired at the level of the image pair. Differences against the
deployed coefficient are bootstrapped over pairs, and an equivalence margin is
declared in advance for the absolute endpoints.

Outputs
    results/routeA_v3/proxy_strict.csv
    results/routeA_v3/proxy_strict.json
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, MANUAL  # noqa: E402

import eval_geometric_gt as E  # noqa: E402
import run_geometric_benchmark as RGB  # noqa: E402
from reciprocal_inlier import reciprocal_inlier  # noqa: E402

GT = os.path.join(MANUAL, "gt_annotation", "gt_correspondences_dronevehicle.json")
BETAS = ["0.1", "0.3", "0.5", "0.574", "0.7", "0.9"]
DEPLOYED = "0.574"
GATE = 5.0
EQUIV_MARGIN = 0.01          # declared before the analysis: one success point
SEED = 20261117


def pair_metrics(path, corrs):
    dump = json.load(open(path, encoding="utf-8"))
    out = {k: [] for k in ("proxy", "cov", "p1", "p3", "p5", "trans", "reg5")}
    for i, corr in enumerate(corrs):
        if i >= len(dump) or dump[i] is None or len(corr) == 0:
            for k in out:
                out[k].append(np.nan)
            continue
        rec = dump[i]
        d = RGB.normalize(rec)
        m0 = np.asarray(d["m0"], dtype=float).reshape(-1, 2)
        m1 = np.asarray(d["m1"], dtype=float).reshape(-1, 2)
        # the backward arrays live on the raw record, not on the normalized dict
        b0 = np.asarray(rec.get("m0_bwd") or [], dtype=float).reshape(-1, 2)
        b1 = np.asarray(rec.get("m1_bwd") or [], dtype=float).reshape(-1, 2)
        pck, _mma, cov = E.point_transfer_pck(m0, m1, corr, (1, 3, 5), nn_radius=GATE)
        # gated target distance, per reference point
        dists = []
        for c in corr:
            s = c[:2]
            t = c[2:]
            if len(m0) == 0:
                continue
            j = int(np.argmin(((m0 - s) ** 2).sum(1)))
            if np.hypot(*(m0[j] - s)) <= GATE:
                dists.append(float(np.hypot(*(m1[j] - t))))
        trans = float(np.median(dists)) if dists else np.nan
        reg = E.registration_rmse(m0, m1, corr, ransac_thr=5.0)
        reg5 = 1.0 if (reg is not None and reg["rmse"] <= 5.0) else 0.0
        try:
            proxy = float(reciprocal_inlier(
                torch.as_tensor(m0, dtype=torch.float32),
                torch.as_tensor(m1, dtype=torch.float32),
                torch.as_tensor(b0, dtype=torch.float32),
                torch.as_tensor(b1, dtype=torch.float32), 3.0))
        except Exception as exc:
            if i == 0:
                print("[proxy fail]", type(exc).__name__, exc)
            proxy = np.nan
        out["proxy"].append(proxy)
        out["cov"].append(cov)
        out["p1"].append(pck[1])
        out["p3"].append(pck[3])
        out["p5"].append(pck[5])
        out["trans"].append(trans)
        out["reg5"].append(reg5)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def boot_ci(vals, n=10000):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) < 3:
        return None
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(vals), size=(n, len(vals)))
    m = vals[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    gt = json.load(open(GT, encoding="utf-8"))
    corrs = [np.asarray(g.get("corr", []), dtype=float).reshape(-1, 4) for g in gt]

    per = {}
    for b in BETAS:
        path = os.path.join(RESULTS, "beta_pp_%s.json" % b)
        if not os.path.exists(path):
            print("[skip] beta", b)
            continue
        per[b] = pair_metrics(path, corrs)
        print("beta", b, "done")

    rows, summary = [], {"deployed": DEPLOYED, "equivalence_margin": EQUIV_MARGIN,
                         "n_pairs": len(corrs), "by_beta": {}}
    for b, m in per.items():
        rec = {}
        for k in ("proxy", "cov", "p1", "p3", "p5", "trans", "reg5"):
            vals = m[k][~np.isnan(m[k])]
            rec[k] = float(np.mean(vals)) if len(vals) else None
        rows.append([b, rec["proxy"], rec["cov"], rec["p1"], rec["p3"], rec["p5"],
                     rec["trans"], rec["reg5"], int(np.sum(~np.isnan(m["p1"])))])
        summary["by_beta"][b] = rec

    base = per[DEPLOYED]
    summary["delta_vs_deployed"] = {}
    for b, m in per.items():
        if b == DEPLOYED:
            continue
        d = {}
        for k in ("proxy", "cov", "p1", "p3", "p5", "trans", "reg5"):
            mask = ~np.isnan(m[k]) & ~np.isnan(base[k])
            diff = m[k][mask] - base[k][mask]
            ci = boot_ci(diff)
            d[k] = {"mean": float(np.mean(diff)), "ci": ci, "n": int(mask.sum())}
        summary["delta_vs_deployed"][b] = d

    def fmt(v, nd=4):
        return "" if v is None else ("%.*f" % (nd, v))

    path = os.path.join(RESULTS, "routeA_v3", "proxy_strict.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write("beta,proxy,coverage,p1,p3,p5,transfer_med_px,reg5,n_pairs\n")
        for r in rows:
            f.write("%s,%s,%s,%s,%s,%s,%s,%s,%d\n" % (
                r[0], fmt(r[1]), fmt(r[2]), fmt(r[3]), fmt(r[4]), fmt(r[5]),
                fmt(r[6], 3), fmt(r[7]), r[8]))

    # per-pair rank correlation between the proxy and the geometric endpoints
    def spearman(x, y):
        m = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[m], y[m]
        if len(x) < 10:
            return None
        rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
        return float(np.corrcoef(rx, ry)[0, 1])

    summary["within_beta_rho"] = {}
    for b, mm in per.items():
        summary["within_beta_rho"][b] = {
            "rho_proxy_trans": spearman(mm["proxy"], mm["trans"]),
            "rho_proxy_p1": spearman(mm["proxy"], mm["p1"]),
            "n": int(np.sum(~np.isnan(mm["proxy"]))),
        }

    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("%6s %7s %7s %7s %7s %7s %8s %7s" % ("beta", "proxy", "cov", "p1", "p3", "p5", "trans", "reg5"))
    for r in rows:
        print("%6s %7s %7s %7s %7s %7s %8s %7s" % (
            r[0], fmt(r[1], 3), fmt(r[2], 3), fmt(r[3], 3), fmt(r[4], 3),
            fmt(r[5], 3), fmt(r[6], 2), fmt(r[7], 3)))
    print("written", path)


if __name__ == "__main__":
    main()
