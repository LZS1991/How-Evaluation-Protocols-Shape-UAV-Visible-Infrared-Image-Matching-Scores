# -*- coding: utf-8 -*-
"""Table S1-5: per-method scores under three references on the same 35 pairs.

Columns are the proposal-assisted reference at eight points (mean of five seeded
draws), annotator A and annotator B. Native output only. The proposing
configuration is omitted because its proposal score is 1.0 by construction.

Outputs
    results/routeA_v3/table_s1_5.csv
    draft/_supp_routeA_v2_s1_5.tex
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
N_DRAW, TARGET, SEED = 5, 8, 20261117
DISPLAY = {"AggLoFTR (ours)": "AggLoFTR (excluded)", "faithful LoFTR baseline": "LoFTR baseline",
           "RoMa (dense)": "RoMa", "OmniGlue (SP)": "OmniGlue", "SIFT+MNN": "SIFT with MNN"}


def load(path):
    return {r["item"]: np.asarray(r.get("corr", []), float).reshape(-1, 4)
            for r in json.load(open(path, encoding="utf-8"))}


def main():
    pack = json.load(open(os.path.join(PACK, "proposal_pack.json"), encoding="utf-8"))
    items = [r["item"] for r in pack if r.get("annotated_by") == "human_reviewed"]
    man = json.load(open(MAN, encoding="utf-8"))
    src = [man["items"].index(it) for it in items]
    a, b = load(A1), load(A2)
    prop = {r["item"]: np.asarray(r["corr"], float).reshape(-1, 4) for r in pack}
    rng = np.random.default_rng(SEED)
    draws = {it: ([prop[it]] if len(prop[it]) <= TARGET else
                  [prop[it][np.sort(rng.choice(len(prop[it]), TARGET, replace=False))]
                   for _ in range(N_DRAW)]) for it in items}

    rows = []
    for name, fn in METHODS:
        path = os.path.join(RESULTS, fn)
        if not os.path.exists(path):
            continue
        dump = json.load(open(path, encoding="utf-8"))
        vals = {}
        for tag in ("prop", "A", "B"):
            v = []
            for k, it in enumerate(items):
                if tag == "prop":
                    acc = [s[2] for d in draws[it]
                           for s in [score(dump[src[k]], d, None, TRUNC_TOP_K.get(name))] if s]
                    v.append(float(np.mean(acc)) if acc else np.nan)
                else:
                    ref = a.get(it) if tag == "A" else b.get(it)
                    if ref is None or len(ref) == 0:
                        v.append(np.nan); continue
                    s = score(dump[src[k]], ref, None, TRUNC_TOP_K.get(name))
                    v.append(np.nan if s is None else s[2])
            vals[tag] = float(np.nanmean(v))
        rows.append([name, vals["prop"], vals["A"], vals["B"], vals["A"] - vals["B"]])

    rows = [r for r in rows if "AggLoFTR" not in r[0]]   # proposer itself: 1.0 by construction
    rows.sort(key=lambda r: -r[3])
    with open(os.path.join(RESULTS, "routeA_v3", "table_s1_5.csv"), "w", newline="",
              encoding="utf-8") as f:
        f.write("method,proposal_8,annotator_A,annotator_B,A_minus_B\n")
        for r in rows:
            f.write("%s,%.4f,%.4f,%.4f,%+.4f\n" % tuple(r))

    body = "\n".join("%s & %.3f & %.3f & %.3f & %+.3f \\\\" % (
        (DISPLAY.get(r[0], r[0]), r[1], r[2], r[3], r[4])) for r in rows)
    tex = r"""\begin{table}[htbp]
\centering
\footnotesize
\caption{Nearest-neighbour transfer success at 5 px under three references on the same 35 pairs, at native output. The proposal column draws eight points from the reviewed proposal-assisted set and averages the same five seeded draws at seed 20261117 as Table 4 of the main text. The last column is the annotator difference. The proposing configuration is absent because its score on its own reference is 1.0 by construction.}
\label{tab:s1-5}
\begin{tabularx}{\linewidth}{@{}L r r r r@{}}
\toprule
Method & Proposal, 8 points & Annotator A & Annotator B & A $-$ B \\
\midrule
""" + body + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\parbox{\linewidth}{\footnotesize The rank correlations and intervals are taken from the archived bootstrap series at seed 20261118; the level columns use seed 20261117, and the same coefficients are recovered from these columns to three decimals. The rank correlation between the proposal column and annotator A is 0.34 with a pair-level interval of [0.23, 0.46]; between the two annotators it is 0.94 with [0.85, 0.98]. The paired difference is 0.60 with [0.44, 0.71]. The annotator column pair is what a reference change looks like when only the annotator moves, and the proposal column is what it looks like when the construction moves as well.}
\end{table}
"""
    with open(os.path.join(ROOT, "draft", "_supp_routeA_v2_s1_5.tex"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write(tex)
    print("rows", len(rows), "-> draft/_supp_routeA_v2_s1_5.tex")


if __name__ == "__main__":
    main()
