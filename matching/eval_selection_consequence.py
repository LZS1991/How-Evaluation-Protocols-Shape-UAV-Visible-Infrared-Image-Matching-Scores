# -*- coding: utf-8 -*-
"""Selection consequence of an evaluation table.

Reads the frozen fixed-budget aggregate `results/c1_topk_budget.json` and asks a
decision question that the aggregate already answers without any new inference:
if a practitioner selects a matcher by one endpoint at one retained-match count,
what does that choice cost on the other endpoint at the same count, and what does
it cost when the deployment count differs from the count used for selection.

Two endpoints are used.
  A. nearest-neighbour transfer success at 5 px (higher is better)
  B. registration error, i.e. the mean over pairs of the per-pair median
     homography reprojection error in pixels (lower is better)

Eligibility is fixed before the ranking and does not depend on either endpoint:
a method enters a budget row only if its valid-fit rate at that budget is at
least 0.90. That excludes SIFT+MNN (0.757) and RIFT (0.476) at every budget,
because their registration error is computed on a minority of pairs.

Outputs
  results/routeA_v2_selection_consequence.json
  draft/_routeA_v2_t7b.tex   (table body, zero manual transcription)

No number in this script is an expectation about a population. The table is a
description of the 189 reviewed pairs and the stored predictions on them.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_p = HERE
while not os.path.exists(os.path.join(_p, "_paths.py")):
    _p = os.path.dirname(_p)
sys.path.insert(0, _p)
from _paths import ROOT, RESULTS, DRAFT  # noqa: E402


BUDGETS = ["50", "100", "200", "full"]
MIN_VALID_FIT = 0.90

DISPLAY = {
    "AggLoFTR (ours)": "AggLoFTR",
    "MatchFormer": "MatchFormer",
    "TopicFM-fast": "TopicFM-fast",
    "TopicFM+": "TopicFM+",
    "LoFTR-DS": "LoFTR-DS",
    "EfficientLoFTR": "EfficientLoFTR",
    "RoMa (dense)": "RoMa",
    "OmniGlue (SP)": "OmniGlue",
    "XoFTR": "XoFTR",
    "RIFT": "RIFT",
    "LoFTR-OT": "LoFTR-OT",
    "faithful LoFTR baseline": "LoFTR baseline",
    "SuperPoint+LightGlue": "SuperPoint with LightGlue",
    "DISK+LightGlue": "DISK with LightGlue",
    "SuperPoint+SuperGlue": "SuperPoint with SuperGlue",
    "SIFT+MNN": "SIFT with mutual nearest neighbours",
}


def load():
    with open(os.path.join(RESULTS, "c1_topk_budget.json"), encoding="utf-8") as f:
        return json.load(f)


def rows_at(data, budget):
    out = []
    for name, rec in data["methods"].items():
        b = rec["budgets"].get(budget)
        if b is None:
            continue
        pck = b.get("PCK@5")
        rmse = b.get("RMSE_median")
        fit = b.get("fit_success_rate")
        if pck is None or rmse is None or fit is None:
            continue
        out.append({
            "name": name,
            "display": DISPLAY.get(name, name),
            "pck": float(pck),
            "rmse": float(rmse),
            "fit": float(fit),
            "n_pred": b.get("n_pred_mean"),
            "eligible": float(fit) >= MIN_VALID_FIT,
        })
    return out


def spearman(xs, ys):
    """Rank correlation without scipy, with average ranks for ties."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    data = load()
    report = {"protocol": data.get("protocol"),
              "min_valid_fit": MIN_VALID_FIT,
              "budgets": {}}

    for budget in BUDGETS:
        rows = rows_at(data, budget)
        elig = [r for r in rows if r["eligible"]]
        by_pck = sorted(elig, key=lambda r: -r["pck"])
        by_rmse = sorted(elig, key=lambda r: r["rmse"])
        a, b = by_pck[0], by_rmse[0]
        rho = spearman([r["pck"] for r in elig], [r["rmse"] for r in elig])
        top3_pck = {r["name"] for r in by_pck[:3]}
        top3_rmse = {r["name"] for r in by_rmse[:3]}
        report["budgets"][budget] = {
            "n_rows": len(rows),
            "n_eligible": len(elig),
            "excluded": [r["display"] for r in rows if not r["eligible"]],
            "best_by_transfer": {
                "name": a["display"], "pck": a["pck"], "rmse": a["rmse"]},
            "best_by_registration": {
                "name": b["display"], "pck": b["pck"], "rmse": b["rmse"]},
            "same_choice": a["name"] == b["name"],
            "delta_pck": a["pck"] - b["pck"],
            "delta_rmse": a["rmse"] - b["rmse"],
            "spearman_pck_rmse": rho,
            "top3_overlap": sorted(top3_pck & top3_rmse),
            "ranking_by_transfer": [
                {"name": r["display"], "pck": r["pck"], "rmse": r["rmse"]}
                for r in by_pck],
            "ranking_by_registration": [
                {"name": r["display"], "pck": r["pck"], "rmse": r["rmse"]}
                for r in by_rmse],
        }

    # Cross-budget selection: choose at one count, deploy at another.
    cross = {}
    for sel in ["full", "200", "100", "50"]:
        srows = {r["name"]: r for r in rows_at(data, sel) if r["eligible"]}
        chosen = max(srows.values(), key=lambda r: r["pck"])
        per_dep = {}
        for dep in BUDGETS:
            drows = [r for r in rows_at(data, dep) if r["eligible"]]
            best = max(drows, key=lambda r: r["pck"])
            mine = next((r for r in drows if r["name"] == chosen["name"]), None)
            if mine is None:
                continue
            per_dep[dep] = {
                "selected": chosen["display"],
                "selected_pck": mine["pck"],
                "selected_rmse": mine["rmse"],
                "best_here_name": best["display"],
                "best_here_pck": best["pck"],
                "best_here_rmse": best["rmse"],
                "pck_gap": best["pck"] - mine["pck"],
                "pck_gap_relative": ((best["pck"] - mine["pck"]) / best["pck"]
                                     if best["pck"] else None),
                "rmse_gap": mine["rmse"] - best["rmse"],
            }
        cross[sel] = per_dep
    report["cross_budget"] = cross

    out_json = os.path.join(RESULTS, "routeA_v2_selection_consequence.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ---------------------------------------------------------------- table
    label = {"50": "50", "100": "100", "200": "200", "full": "native"}
    lines = []
    for budget in BUDGETS:
        r = report["budgets"][budget]
        a, b = r["best_by_transfer"], r["best_by_registration"]
        lines.append(
            "%s & %s & %.3f & %.2f & %s & %.3f & %.2f & %+.3f & %+.3f \\\\"
            % (label[budget], a["name"], a["pck"], a["rmse"],
               b["name"], b["pck"], b["rmse"],
               r["delta_pck"], r["delta_rmse"]))
    body = "\n".join(lines)

    tex = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{What a selection made on one endpoint costs on the other at the same retained-match count. Transfer success is the nearest-neighbour success at 5 px and registration error is the mean over pairs of the per-pair median homography reprojection error. The two method columns give the method selected by each endpoint together with that method's value on both endpoints. The last two columns give the difference in transfer success and the difference in registration error between the two selections, signed so that a positive value is the cost of selecting by transfer success. Eligibility is fixed before the ranking at a valid-fit rate of 0.90 or above, which excludes two methods whose error is computed on a minority of pairs. All values come from \texttt{results/c1\_topk\_budget.json}.}
\label{tab:t7b}
\begin{tabularx}{\linewidth}{@{}l l r r @{\hspace{10pt}} l r r r r@{}}
\toprule
Count & By success & Succ. & Err. & By error & Succ. & Err. & $\Delta$ succ. & $\Delta$ err. \\
\midrule
""" + body + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\parbox{\linewidth}{\footnotesize A zero difference marks a count at which both endpoints select the same method. The comparison is descriptive and carries no interval, because the stored aggregate holds one value per method and pair set and the two endpoints do not share a sampling distribution.}
\end{table}
"""
    # ------------------------------------------------ supplementary table
    order = sorted(data["methods"].items(),
                   key=lambda kv: kv[1]["budgets"]["full"]["RMSE_median"])
    rows = []
    for name, rec in order:
        cells = []
        for b in BUDGETS:
            v = rec["budgets"][b]["RMSE_median"]
            cells.append("---" if v is None else "%.2f" % v)
        fit = rec["budgets"]["full"]["fit_success_rate"]
        rows.append("%s & %s & %.3f \\\\" % (
            DISPLAY.get(name, name), " & ".join(cells), fit))
    supp = r"""\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Registration error at four retained-match counts, in pixels, ordered by the value at native output. Registration error is the mean over pairs of the per-pair median homography reprojection error, with the homography fitted on the predicted matches and evaluated on the reference points. The last column is the valid-fit rate at native output, and a value below 0.90 means that the error is computed on a minority of pairs. No value is interpolated and no cell is imputed.}
\label{tab:s3-2}
\begin{tabularx}{\linewidth}{@{}L r r r r r@{}}
\toprule
Method & 50 & 100 & 200 & Native & Valid fit \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabularx}
\par\smallskip
\parbox{\linewidth}{\footnotesize RIFT and SIFT with mutual nearest neighbours are retained in the table because their low valid-fit rates are themselves a result. They are excluded from every ranking that uses this column, as stated in the main text.}
\end{table}
"""
    out_supp = os.path.join(DRAFT, "_supp_routeA_v2_s3_2.tex")
    with open(out_supp, "w", encoding="utf-8") as f:
        f.write(supp)
    print("written", out_supp)

    out_tex = os.path.join(DRAFT, "_routeA_v2_t7b.tex")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(tex)

    print(json.dumps(report, ensure_ascii=False, indent=2)[:6000])
    print("written", out_json)
    print("written", out_tex)


if __name__ == "__main__":
    sys.exit(main())
