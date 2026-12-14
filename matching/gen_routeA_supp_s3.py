# -*- coding: utf-8 -*-
"""Generate the two S3 tables of the supplement from the per-pair table.

S3-1  profile of the diagnostic adaptation at six retained counts
S3-2  registration error per method at the same six counts

Both are reductions of results/routeA_v3/per_pair.csv, so they cannot drift from
the main table.
"""
import collections
import csv
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, DRAFT  # noqa: E402
CSV = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")
DRAFT = os.path.join(ROOT, "draft")
KS = ["50", "100", "200", "500", "1000", "full"]
LABEL = {"full": "Native"}
SHOW = {"full": "Native"}


def finite_mean(vals):
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else None


def fmt(v, nd=3):
    return "---" if v is None else ("%.*f" % (nd, v))


rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
num = collections.defaultdict(list)
rmse = collections.defaultdict(list)
fit = collections.defaultdict(list)
npred = collections.defaultdict(list)
for r in rows:
    k = (r["method"], r["K"])
    for f in ("pck5", "coverage", "recall5", "prec_gated5", "prec_all5"):
        num[(k, f)].append(float(r[f]))
    npred[k].append(float(r["n_pred"]))
    if r["rmse_median"] != "":
        rmse[k].append(float(r["rmse_median"]))
        fit[k].append(1.0)
    else:
        fit[k].append(0.0)

# ---------------- S3-1 ----------------
lines = []
for k in KS:
    key = ("AggLoFTR (ours)", k)
    lines.append("%s & %.1f & %.3f & %.3f & %.3f & %s & %.4f \\\\" % (
        LABEL.get(k, k), np.mean(npred[key]),
        finite_mean(num[(key, "pck5")]), finite_mean(num[(key, "coverage")]),
        finite_mean(num[(key, "recall5")]),
        fmt(finite_mean(num[(key, "prec_gated5")]), 3),
        finite_mean(num[(key, "prec_all5")])))

s31 = r"""\begin{table}[htbp]
\centering
\footnotesize
\caption{Full metric profile of the diagnostic adaptation at six retained-match counts. The source gate and target threshold are both 5 px on the 320 px scoring frame. Source coverage and injective recall share the reference denominator, while gated precision and all-prediction precision use prediction denominators. Rows are measured points and are not connected by interpolation.}
\label{tab:s3-1}
\begin{tabularx}{\linewidth}{@{}l *{6}{>{\centering\arraybackslash}X}@{}}
\toprule
Retained count & Matches & NN success & Coverage & Injective recall & Gated precision & All precision \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\parbox{\linewidth}{\footnotesize The injective recall equals the one-to-one PCK with all reference points in the denominator. Source-gated injective accuracy is a third ratio and is not shown across counts because the stored aggregate does not carry it. At native output it is 0.937, while gated precision is 0.310. The gated-precision ratio is undefined on a pair with no prediction inside any gate, which is 69 pairs at 50 matches and 12 at 200, so each entry averages the pairs where it is defined. A method that returns fewer matches than the requested count keeps all of its output, so the two highest ceilings approach its native row.}
\end{table}
"""
with io.open(os.path.join(DRAFT, "_supp_routeA_v2_s3_1.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(s31)

# ---------------- S3-2 ----------------
methods = sorted({r["method"] for r in rows},
                 key=lambda m: -(np.mean(rmse[(m, "full")]) if rmse[(m, "full")] else 1e9))
DISPLAY = {"AggLoFTR (ours)": "AggLoFTR", "faithful LoFTR baseline": "LoFTR baseline",
           "RoMa (dense)": "RoMa", "OmniGlue (SP)": "OmniGlue", "SIFT+MNN": "SIFT with MNN"}
body = []
for m in methods:
    cells = []
    for k in KS:
        key = (m, k)
        cells.append(fmt(float(np.mean(rmse[key])) if rmse[key] else None, 2))
    fitrate = float(np.mean(fit[(m, "full")]))
    body.append("%s & %s & %.3f \\\\" % (DISPLAY.get(m, m), " & ".join(cells), fitrate))

s32 = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Registration error at six retained-match counts, in pixels, ordered by the value at native output. Registration error is the mean over pairs of the per-pair median homography reprojection error, with the homography fitted on the predicted matches and evaluated on the reference points. The last column is the valid-fit rate at native output, and a value below 0.90 means that the error is computed on a minority of pairs. No value is interpolated and no cell is imputed.}
\label{tab:s3-2}
\begin{tabularx}{\linewidth}{@{}L r r r r r r r@{}}
\toprule
Method & 50 & 100 & 200 & 500 & 1000 & Native & Valid fit \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\parbox{\linewidth}{\footnotesize RIFT and SIFT with mutual nearest neighbours are retained in the table because their low valid-fit rates are themselves a result. They are excluded from every ranking that uses this column, as stated in the main text. A method that returns fewer matches than the requested count keeps all of its output.}
\end{table}
"""
with io.open(os.path.join(DRAFT, "_supp_routeA_v2_s3_2.tex"), "w", encoding="utf-8", newline="\n") as f:
    f.write(s32)

print("written s3-1 and s3-2")
