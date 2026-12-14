# -*- coding: utf-8 -*-
"""T1.2 --- reference-policy sensitivity on the 120 B1 pairs (same images).

Four references are built from the two independent annotator sets:
    A          annotator A's full set, A's endpoints
    B          annotator B's full set, B's endpoints
    shared_A   sources both annotators placed, A's endpoint  (isolates the point set)
    shared_mean sources both placed, mean of the two endpoints (consensus)

The default-policy archive equals A's retained set, so it is not reported as a
fifth independent reference; Section~S3 of the supplement states this.

Scoring uses the same estimand as the main text: nearest-neighbour transfer
success at 5 px on the 320 px frame, source gate 5 px, macro over pairs.
Predictions come from results/dump_b1_640_<method>.json, aligned to
results/pairs_b1_120.json (pack order).

Outputs
    results/routeA_v3/b1_reference_policy.csv     one row per policy x method x K
    results/routeA_v3/b1_reference_policy.json    summary, paired deltas and CIs
"""
import csv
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

import agreement_lib as A  # noqa: E402

B1 = os.path.join(MANUAL, "annotation_suite", "b1")
MAN = os.path.join(RESULTS, "pairs_b1_120_manifest.json")
SCALE = 2.0
GATE = 5.0
BUDGETS = (50, 100, 200, None)
TAU = 3.0

METHODS = [
    ("AggLoFTR (ours)", "dump_b1_640_agg_only.json"),
    ("MatchFormer", "dump_b1_640_matchformer.json"),
    ("TopicFM-fast", "dump_b1_640_topicfm_fast.json"),
    ("TopicFM+", "dump_b1_640_topicfm_plus.json"),
    ("LoFTR-DS", "dump_b1_640_loftr_ds.json"),
    ("EfficientLoFTR", "dump_b1_640_eloftr.json"),
    ("RoMa", "dump_b1_640_roma.json"),
    ("OmniGlue", "dump_b1_640_omniglue.json"),
    ("XoFTR", "dump_b1_640_xoftr.json"),
    ("LoFTR-OT", "dump_b1_640_loftr_ot.json"),
    ("LoFTR baseline", "dump_b1_640_loftr_base.json"),
    ("SuperPoint+LightGlue", "dump_b1_640_lightglue_sp.json"),
    ("DISK+LightGlue", "dump_b1_640_lightglue_disk.json"),
    ("SuperPoint+SuperGlue", "dump_b1_640_superglue.json"),
    ("SIFT+MNN", "dump_b1_640_sift.json"),
    ("RIFT", "dump_b1_640_rift.json"),
]


def load_annot(path):
    recs = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in recs:
        out[r["item"]] = np.asarray(r.get("corr", []), dtype=np.float64).reshape(-1, 4)
    return out


def build_policies(items, a1, a2):
    """Return policy -> list of (Nx4) references in item order, plus point counts."""
    pol = {k: [] for k in ("A", "B", "shared_A", "shared_mean")}
    stats = {k: [] for k in pol}
    for it in items:
        ca = a1.get(it, np.zeros((0, 4)))
        cb = a2.get(it, np.zeros((0, 4)))
        pol["A"].append(ca)
        pol["B"].append(cb)
        sa = np.zeros((0, 4))
        sm = np.zeros((0, 4))
        if len(ca) and len(cb):
            ra = {"corr": ca.tolist()}
            rb = {"corr": cb.tolist()}
            res = A.pair_agreement_points(ra, rb, TAU, TAU)
            ia = [d["a"] for d in res["items"]]
            jb = [d["b"] for d in res["items"]]
            if ia:
                sa = np.column_stack([ca[ia, 0], ca[ia, 1], ca[ia, 2], ca[ia, 3]])
                tgt = 0.5 * (ca[ia, 2:4] + cb[jb, 2:4])
                sm = np.column_stack([ca[ia, 0], ca[ia, 1], tgt[:, 0], tgt[:, 1]])
        pol["shared_A"].append(sa)
        pol["shared_mean"].append(sm)
        for k in pol:
            stats[k].append(int(len(pol[k][-1])))
    return pol, stats


TRUNC_TOP_K = {"RoMa": 2000}


def score(rec, ref, K, trunc=None):
    d = RGB.normalize(rec)
    m0 = np.asarray(d["m0"], dtype=np.float64).reshape(-1, 2) / SCALE
    m1 = np.asarray(d["m1"], dtype=np.float64).reshape(-1, 2) / SCALE
    conf = d.get("conf")
    conf = None if conf is None else np.asarray(conf, dtype=np.float64).reshape(-1)
    if trunc is not None and len(m0) > trunc:
        idx = (np.argsort(-conf, kind="stable")[:trunc] if conf is not None
               else np.arange(trunc))
        m0, m1, conf = m0[idx], m1[idx], (None if conf is None else conf[idx])
    if K is not None and len(m0) > K:
        idx = (np.argsort(-conf, kind="stable")[:K] if conf is not None
               else np.arange(K))
        m0, m1 = m0[idx], m1[idx]
    if len(ref) == 0:
        return None
    pck, _mma, cov = E.point_transfer_pck(m0, m1, ref, (1, 3, 5), nn_radius=GATE)
    return pck[1], pck[3], pck[5], cov


def boot_ci(vals, n=10000, seed=0):
    if len(vals) < 3:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    man = json.load(open(MAN, encoding="utf-8"))
    items = man["items"]
    a1 = load_annot(os.path.join(B1, "out", "A1", "results.json"))
    a2 = load_annot(os.path.join(B1, "out", "A2", "results.json"))
    pol, pcount = build_policies(items, a1, a2)

    rows, per_pair = [], {}
    for name, fn in METHODS:
        path = os.path.join(RESULTS, fn)
        if not os.path.exists(path):
            print("[skip] %s" % name)
            continue
        try:
            dump = json.load(open(path, encoding="utf-8"))
        except Exception as exc:
            print("[skip] %s: unreadable (%s)" % (name, type(exc).__name__))
            continue
        if len(dump) != len(items):
            print("[warn] %s has %d records, expected %d" % (name, len(dump), len(items)))
        for pname in pol:
            for K in BUDGETS:
                vals, kept = [], 0
                for i, it in enumerate(items):
                    if i >= len(dump) or dump[i] is None:
                        continue
                    s = score(dump[i], pol[pname][i], K,
                              TRUNC_TOP_K.get(name))
                    if s is None:
                        continue
                    vals.append(s[2])
                    kept += 1
                if not vals:
                    continue
                key = "%s|%s|%s" % (pname, name, "full" if K is None else K)
                per_pair[key] = vals
                ci = boot_ci(vals)
                rows.append([pname, name, "full" if K is None else K, kept,
                             round(float(np.mean(vals)), 4),
                             "" if ci is None else round(ci[0], 4),
                             "" if ci is None else round(ci[1], 4),
                             round(float(np.mean(pcount[pname])), 2)])

    out_dir = os.path.join(RESULTS, "routeA_v3")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "b1_reference_policy.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "method", "K", "n_pairs", "success5", "ci_lo", "ci_hi",
                    "mean_ref_points"])
        w.writerows(rows)

    summary = {
        "protocol": "B1 pairs, 320 frame, NN transfer success at 5 px, source gate 5 px",
        "policies": {k: {"mean_points_per_pair": float(np.mean(v)),
                         "pairs_with_points": int(sum(1 for x in v if x > 0))}
                     for k, v in pcount.items()},
        "note": "Default-policy archive equals annotator A and is not an independent policy.",
        "rows": len(rows),
    }
    with open(csv_path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary["policies"], ensure_ascii=False, indent=1))
    print("rows", len(rows), "->", csv_path)


if __name__ == "__main__":
    main()
