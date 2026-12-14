# -*- coding: utf-8 -*-
"""Generate main Table 5 (routeA v2) from the per-pair table.

Six retained counts are reported: 50, 100, 200, 500, 1000 and native. Every
value is a pair-level mean on the 189 reviewed pairs; nothing is interpolated.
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
OUT = os.path.join(DRAFT, "_routeA_v2_t7.tex")
KS = ["50", "100", "200", "500", "1000", "full"]

DISPLAY = {
    "AggLoFTR (ours)": "AggLoFTR",
    "faithful LoFTR baseline": "LoFTR baseline",
    "RoMa (dense)": "RoMa",
    "OmniGlue (SP)": "OmniGlue",
    "SIFT+MNN": "SIFT+MNN",
}

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
pck = collections.defaultdict(list)
npred = collections.defaultdict(list)
for r in rows:
    pck[(r["method"], r["K"])].append(float(r["pck5"]))
    if r["K"] == "full":
        npred[r["method"]].append(float(r["n_pred"]))

methods = sorted({r["method"] for r in rows},
                 key=lambda m: -np.mean(pck[(m, "full")]))

lines = []
for m in methods:
    name = DISPLAY.get(m, m)
    cells = ["%.3f" % np.mean(pck[(m, k)]) for k in KS]
    lines.append("%s & %.1f & %s \\\\" % (name, np.mean(npred[m]), " & ".join(cells)))

tex = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\caption{Nearest-neighbour transfer success at 5 px under six retained-match counts on the 189 reviewed pairs. The native-matches column gives the mean number of matches each method returns before any common ceiling is applied. Values are pair-level means on the 320 px scoring frame with a 5 px source gate. No cell is interpolated, and a method that returns fewer matches than the requested count keeps all of its output, so the two highest ceilings approach its native value.}
\label{tab:t7}
\begin{tabularx}{\linewidth}{@{}L r r r r r r r@{}}
\toprule
Method & Native matches & 50 & 100 & 200 & 500 & 1000 & Native \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\parbox{\linewidth}{\footnotesize The low ceilings place MatchFormer first at 50 matches and TopicFM-fast first at 100 and 200, with the diagnostic adaptation outside the leading group at all three. At 500 and at 1000 matches the adaptation leads, and the ordering of the last two columns matches the native column. The crossover therefore lies between 200 and 500 retained matches.}
\end{table}
"""

with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
    f.write(tex)
print("written", OUT, "methods", len(methods))
