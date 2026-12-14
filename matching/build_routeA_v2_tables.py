# -*- coding: utf-8 -*-
"""Generate the Route A v2 supplement tables from stored results.

Source of truth:
  results/c1_topk_budget.json
  results/routeA_v3/per_pair.csv
  results/routeA_v3/inclusion_check.csv (archive only; not used for display)

The script writes compact JSON extracts and LaTeX tables. It performs no
rounding before formatting and does not interpolate unreported operating points.
Main Table 8 (tab:t7) is owned solely by gen_routeA_t7.py, which reads the same
per-pair file; this script deliberately does not write _routeA_v2_t7.tex.

Run:
  python code/main/matching/build_routeA_v2_tables.py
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
OUT_DIR = os.path.join(RESULTS, "routeA_v2_review")

LABELS = {
    "AggLoFTR (ours)": "AggLoFTR",
    "MatchFormer": "MatchFormer",
    "TopicFM-fast": "TopicFM-fast",
    "LoFTR-DS": "LoFTR-DS",
    "EfficientLoFTR": "EfficientLoFTR",
    "RoMa (dense)": "RoMa",
    "OmniGlue (SP)": "OmniGlue",
    "TopicFM+": "TopicFM+",
    "XoFTR": "XoFTR",
    "RIFT": "RIFT",
    "LoFTR-OT": "LoFTR-OT",
    "faithful LoFTR baseline": "LoFTR baseline",
    "SuperPoint+LightGlue": "SuperPoint with LightGlue",
    "DISK+LightGlue": "DISK with LightGlue",
    "SuperPoint+SuperGlue": "SuperPoint with SuperGlue",
    "SIFT+MNN": "SIFT with mutual nearest neighbours",
}
BUDGETS = ("50", "100", "200", "full")
METRICS = ("PCK@5", "coverage_mean", "recall@5",
           "precision_gated@5", "precision_all@5", "n_pred_mean")


def write(path, lines):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


# Main Table 8 (tab:t7) is generated only by gen_routeA_t7.py from
# results/routeA_v3/per_pair.csv, reporting six retained counts
# (50, 100, 200, 500, 1000, native). An earlier four-budget version of that
# table lived in this script; it was removed because it silently overwrote the
# six-budget table on regeneration.

def build_metric_profile(methods):
    agg = next(method for method in methods if method["method"] == "AggLoFTR")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Full metric profile of AggLoFTR across retained-match counts. The "
        r"source gate and target threshold are both 5 px on the 320 px scoring frame. "
        r"Source coverage and injective recall share the reference denominator, while "
        r"gated precision and all-prediction precision use prediction denominators. "
        r"The rows are measured points and are not connected by interpolation.}",
        r"\label{tab:s3-1}",
        r"\begin{tabularx}{\linewidth}{@{}l *{6}{>{\centering\arraybackslash}X}@{}}",
        r"\toprule",
        r"Retained count & Matches & NN success & Coverage & Injective recall & Gated precision & All precision \\",
        r"\midrule",
    ]
    for budget, label in (("50", "50"), ("100", "100"), ("200", "200"), ("full", "Native")):
        m = agg["budgets"][budget]
        lines.append(
            f"{label} & {m['n_pred_mean']:.1f} & {m['PCK@5']:.3f} & "
            f"{m['coverage_mean']:.3f} & {m['recall@5']:.3f} & "
            f"{m['precision_gated@5']:.3f} & {m['precision_all@5']:.4f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\par\smallskip",
        r"\parbox{\linewidth}{\footnotesize The injective recall equals the one-to-one "
        r"PCK with all reference points in the denominator. Source-gated injective "
        r"accuracy is a third ratio and is not shown across counts because the stored "
        r"budget file does not carry it. At native output it is 0.937, while gated "
        r"precision is 0.310. The coefficient of variation in returned matches across "
        r"methods is why a common ceiling is an output rule and not a cost rule.}",
        r"\end{table}",
    ]
    write(os.path.join(DRAFT, "_supp_routeA_v2_s3_1.tex"), lines)


def build_inclusion_table():
    """Sixteen-row inclusion table recomputed from the per-pair record.

    The 189 column must restate the native column of tab:t7, which is generated
    from the same unrounded pair-level means. Re-rounding the archived
    four-decimal CSV would introduce a double-rounding mismatch (TopicFM-fast:
    0.7995408 -> 0.7995 -> 0.799, while tab:t7 shows 0.800). All three columns
    are therefore recomputed at full precision before display; the CSV remains
    the four-decimal archive and is not an input to the table.
    """
    import csv as _csv

    import numpy as np

    gt_path = os.path.join(MANUAL, "gt_annotation",
                           "gt_correspondences_dronevehicle.json")
    pair_path = os.path.join(RESULTS, "routeA_v3", "per_pair.csv")
    gt = json.load(open(gt_path, encoding="utf-8"))
    low = {i for i, g in enumerate(gt) if len(g.get("corr", [])) < 10}
    reviewed = {i for i, g in enumerate(gt)
                if g.get("annotated_by") == "human_reviewed"}
    per_method = {}
    for row in _csv.DictReader(open(pair_path, encoding="utf-8")):
        if row["K"] != "full":
            continue
        per_method.setdefault(row["method"], {})[int(row["pair_index"])] = \
            float(row["pck5"])

    stats = []
    for method, idx in per_method.items():
        s189 = float(np.mean([v for k, v in idx.items() if k in reviewed]))
        s173 = float(np.mean([v for k, v in idx.items()
                              if k in reviewed and k not in low]))
        s16 = float(np.mean([v for k, v in idx.items() if k in low]))
        stats.append((method, s189, s173, s16))
    stats.sort(key=lambda item: -item[1])

    display = {"AggLoFTR (ours)": "AggLoFTR",
               "faithful LoFTR baseline": "LoFTR baseline",
               "RoMa (dense)": "RoMa", "OmniGlue (SP)": "OmniGlue",
               "SIFT+MNN": "SIFT+MNN"}
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Inclusion sensitivity from stored predictions, all sixteen methods. "
        r"The reviewed set is the primary evaluation, and its column restates the native "
        r"column of Table~\ref{tab:t7}. The middle column removes the 16 low-support records; "
        r"the right column evaluates those 16 alone. Both are nested inside the 189 and "
        r"partition it, with 2{,}900 reference points in the former and 112 in the latter. "
        r"The two zeros in the 16-record column are SIFT and RIFT; SIFT scores 0.039 on the "
        r"189 reviewed pairs and 0.000 on that subset, so a zero is a measured value and not "
        r"a missing entry. Values are rounded to three decimals from the unrounded "
        r"pair-level means; the four-decimal archive is "
        r"\texttt{results/routeA\_v3/inclusion\_check.csv}.}",
        r"\label{tab:s4-1}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Method & 189 reviewed & 173 no LS & 16 LS \\",
        r"\midrule",
    ]
    for method, s189, s173, s16 in stats:
        lines.append("%s & %.3f & %.3f & %.3f \\\\" % (
            display.get(method, method), s189, s173, s16))
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    write(os.path.join(DRAFT, "_supp_routeA_v2_s4_1.tex"), lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    source = json.load(open(os.path.join(RESULTS, "c1_topk_budget.json"),
                            encoding="utf-8"))
    methods = []
    for raw_name, payload in source["methods"].items():
        row = {"method": LABELS.get(raw_name, raw_name), "source_method": raw_name,
               "source_dump": payload.get("dump"), "budgets": {}}
        for budget in BUDGETS:
            metrics = payload["budgets"][budget]
            row["budgets"][budget] = {key: metrics.get(key) for key in METRICS}
        methods.append(row)
    methods.sort(key=lambda row: row["budgets"]["full"]["PCK@5"], reverse=True)

    extract = {
        "source": "results/c1_topk_budget.json",
        "reference": "189 human-reviewed DroneVehicle pairs",
        "scoring_frame": "320 px, source gate 5 px",
        "selection": "descending confidence after the published operating point, "
                     "stable ties",
        "budgets": list(BUDGETS),
        "methods": methods,
    }
    with open(os.path.join(OUT_DIR, "topk_budget_table.json"), "w",
              encoding="utf-8") as handle:
        json.dump(extract, handle, indent=2, ensure_ascii=False)

    build_metric_profile(methods)
    build_inclusion_table()
    print("->", os.path.join(OUT_DIR, "topk_budget_table.json"))
    print("->", os.path.join(DRAFT, "_supp_routeA_v2_s3_1.tex"))
    print("->", os.path.join(DRAFT, "_supp_routeA_v2_s4_1.tex"))
    print("(tab:t7 is generated separately by gen_routeA_t7.py; not touched here)")


if __name__ == "__main__":
    main()
