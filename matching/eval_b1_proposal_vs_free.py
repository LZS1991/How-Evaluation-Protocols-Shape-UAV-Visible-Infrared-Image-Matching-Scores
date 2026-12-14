# -*- coding: utf-8 -*-
"""T1.4 evaluation --- proposal-assisted reference versus free placement on the
same 40 B1 pairs.

Three references are compared on one fixed pair set and one fixed set of stored
predictions:
    proposal  the reviewed proposal-assisted set (T1.4 pack)
    A         annotator A's free placement on the same 40 pairs
    B         annotator B's free placement on the same 40 pairs

The comparison answers whether the proposer changes the score level and the
ordering when the imagery is held fixed. It is the only comparison in the study
that isolates reference construction from image content.

Run after the review pack has been saved:
    python code/main/matching/eval_b1_proposal_vs_free.py
Outputs
    results/routeA_v3/b1_proposal_vs_free.csv
    results/routeA_v3/b1_proposal_vs_free.json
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

from eval_b1_reference_policy import METHODS, TRUNC_TOP_K, score, boot_ci  # noqa: E402

PACK_DIR = os.path.join(MANUAL, "annotation_suite", "b1", "out", "proposal_40")
PROPOSAL = os.path.join(PACK_DIR, "proposal_pack.json")
SAMPLES = os.path.join(PACK_DIR, "sample_manifest.json")
B1_OUT = os.path.join(MANUAL, "annotation_suite", "b1", "out")
BUDGETS = (50, 100, 200, None)


def load_annot(path):
    out = {}
    for r in json.load(open(path, encoding="utf-8")):
        out[r["item"]] = np.asarray(r.get("corr", []), dtype=float).reshape(-1, 4)
    return out


def main():
    man = json.load(open(SAMPLES, encoding="utf-8"))
    items = man["items"]
    pack = json.load(open(PROPOSAL, encoding="utf-8"))
    by_item = {r["item"]: r for r in pack}
    pending = sum(1 for r in pack if r.get("annotated_by") == "pending")
    reviewed = pending == 0
    if not reviewed:
        print("[warn] %d/%d records still marked pending; results describe the "
              "unreviewed proposals and must not be reported." % (pending, len(pack)))

    src_all = man["source_indices"]
    pairs_keep = [(it, si) for it, si in zip(items, src_all)
                  if by_item.get(it, {}).get("annotated_by") == "human_reviewed"]
    keep_items = [p[0] for p in pairs_keep]
    src_idx = [p[1] for p in pairs_keep]
    if len(keep_items) < len(items):
        print("[note] %d of %d items are reviewed; the comparison uses those %d only."
              % (len(keep_items), len(items), len(keep_items)))
    items = keep_items
    reviewed = all(by_item[it].get("annotated_by") == "human_reviewed" for it in items)

    a1 = load_annot(os.path.join(B1_OUT, "A1", "results.json"))
    a2 = load_annot(os.path.join(B1_OUT, "A2", "results.json"))
    refs = {
        "proposal": [np.asarray(by_item[it]["corr"], dtype=float).reshape(-1, 4) if it in by_item
                     else np.zeros((0, 4)) for it in items],
        "A": [a1.get(it, np.zeros((0, 4))) for it in items],
        "B": [a2.get(it, np.zeros((0, 4))) for it in items],
    }
    # Count-matched control: subsample the proposal reference to the free-placement
    # size (8 points), five seeded draws per pair, so provenance is compared at an
    # equal number of points rather than at 17 against 8.
    rng = np.random.default_rng(20261117)
    target_n = 8
    draws = []
    for i in range(len(items)):
        cand = refs["proposal"][i]
        per_item = []
        for _ in range(5):
            if len(cand) <= target_n:
                per_item.append(cand)
            else:
                idx = rng.choice(len(cand), size=target_n, replace=False)
                per_item.append(cand[np.sort(idx)])
        draws.append(per_item)

    ref_stats = {k: {"mean_points": float(np.mean([len(x) for x in v])),
                     "pairs_with_points": int(sum(1 for x in v if len(x)))}
                 for k, v in refs.items()}
    ref_stats["proposal_n8"] = {"mean_points": float(target_n),
                                "pairs_with_points": int(sum(1 for x in refs["proposal"] if len(x))),
                                "note": "mean over 5 seeded subsamples of the reviewed proposal set"}

    rows, per_pair = [], {}
    for name, fn in METHODS:
        path = os.path.join(RESULTS, fn)
        if not os.path.exists(path):
            print("[skip] %s" % name)
            continue
        try:
            dump = json.load(open(path, encoding="utf-8"))
        except Exception as exc:
            print("[skip] %s (%s)" % (name, type(exc).__name__))
            continue
        for pname in ("proposal", "proposal_n8", "A", "B"):
            for K in BUDGETS:
                vals = []
                for i in range(len(items)):
                    if pname == "proposal_n8":
                        acc = [score(dump[src_idx[i]], ref, K, TRUNC_TOP_K.get(name))
                               for ref in draws[i]]
                        acc = [x[2] for x in acc if x is not None]
                        vals.append(float(np.mean(acc)) if acc else np.nan)
                        continue
                    s = score(dump[src_idx[i]], refs[pname][i], K, TRUNC_TOP_K.get(name))
                    if s is None:
                        vals.append(np.nan)
                    else:
                        vals.append(s[2])
                arr = np.asarray(vals, dtype=float)
                ok = ~np.isnan(arr)
                if ok.sum() == 0:
                    continue
                key = "%s|%s|%s" % (pname, name, "full" if K is None else K)
                per_pair[key] = arr
                ci = boot_ci(list(arr[ok]))
                rows.append([pname, name, "full" if K is None else K, int(ok.sum()),
                             round(float(np.nanmean(arr)), 4),
                             "" if ci is None else round(ci[0], 4),
                             "" if ci is None else round(ci[1], 4)])

    out_dir = os.path.join(RESULTS, "routeA_v3")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "b1_proposal_vs_free.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["reference", "method", "K", "n_pairs", "success5", "ci_lo", "ci_hi"])
        w.writerows(rows)

    # Paired deltas, proposal minus free, on pairs where both are defined.
    deltas = {}
    for ref in ("proposal", "proposal_n8"):
        for name in sorted({r[1] for r in rows}):
            for K in BUDGETS:
                kk = "full" if K is None else K
                a = per_pair.get("%s|%s|%s" % (ref, name, kk))
                b = per_pair.get("A|%s|%s" % (name, kk))
                if a is None or b is None:
                    continue
                m = ~np.isnan(a) & ~np.isnan(b)
                if m.sum() < 3:
                    continue
                d = a[m] - b[m]
                deltas["%s|%s|%s" % (ref, name, kk)] = {
                    "mean_delta": float(d.mean()), "n_pairs": int(m.sum()),
                    "ci": boot_ci(list(d)),
                }

    summary = {"reviewed": reviewed, "n_items": len(items),
               "references": ref_stats, "rows": len(rows),
               "minus_A": deltas,
               "note": "Pair set fixed to the 40 sampled items; predictions are stored dumps."}
    with open(csv_path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(ref_stats, ensure_ascii=False))
    print("reviewed=%s rows=%d -> %s" % (reviewed, len(rows), csv_path))


if __name__ == "__main__":
    main()
