# -*- coding: utf-8 -*-
"""Reference-policy sensitivity for the Route A v2 audit.

This script reports three sensitivities that need no new annotation:
  1. 189 reviewed pairs versus all 200 reviewed-or-accepted pairs;
  2. the 16 pairs with fewer than ten reference points included or excluded;
  3. the four B1 reference policies (A-only, B-only, shared, default policy).

Items 1 and 2 are computable from the stored 640 px prediction dumps. Item 3 is
not computable here because no prediction dump exists on the 120 B1 pairs. This
script reports that absence explicitly rather than substituting the CM cache.

Run from the repository root:
  python code/main/matching/eval_routeA_v2_sensitivity.py

Output:
  results/routeA_v2_review/inclusion_sensitivity.json
  results/routeA_v2_review/inclusion_sensitivity.md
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
from _paths import ROOT, RESULTS, MANUAL

import eval_geometric_gt as E
import run_geometric_benchmark as RGB

GT_PATH = os.path.join(MANUAL, "gt_annotation",
                       "gt_correspondences_dronevehicle.json")
OUT_DIR = os.path.join(RESULTS, "routeA_v2_review")
SCALE = 2.0
TRUNC_TOP_K = {"RoMa": 2000}
METHODS = [
    ("AggLoFTR", "dump_dronevehicle_agg_only_640.json"),
    ("XoFTR", "dump_dronevehicle_640_xoftr.json"),
    ("MatchFormer", "dump_dronevehicle_640_matchformer.json"),
    ("TopicFM-fast", "dump_dronevehicle_640_topicfm_fast.json"),
    ("LoFTR-DS", "dump_dronevehicle_640_loftr_ds.json"),
    ("RoMa", "dump_dronevehicle_640_roma.json"),
    ("SuperPoint+SuperGlue", "dump_dronevehicle_640_superglue.json"),
    ("SIFT+MNN", "dump_dronevehicle_640_sift.json"),
]


def load_predictions(path):
    recs = json.load(open(path, encoding="utf-8"))
    for rec in recs:
        for key in ("m0_fwd", "m1_fwd", "m0_bwd", "m1_bwd"):
            if key in rec:
                rec[key] = (np.asarray(rec[key], float) / SCALE).tolist()
    preds = [RGB.normalize(rec) for rec in recs]
    return preds


def truncate(preds, top_k):
    if not top_k:
        return preds
    out = []
    for pred in preds:
        conf = np.asarray(pred["conf"], float)
        if conf.size <= top_k:
            out.append(pred)
            continue
        keep = np.argsort(-conf, kind="stable")[:top_k]
        m0 = np.asarray(pred["m0"], float).reshape(-1, 2)[keep]
        m1 = np.asarray(pred["m1"], float).reshape(-1, 2)[keep]
        out.append({"m0": m0.tolist(), "m1": m1.tolist(),
                    "conf": conf[keep].tolist(), "n": int(top_k)})
    return out


def subset_summary(preds, gts, mask):
    selected_preds = [preds[i] for i in range(len(preds)) if mask[i]]
    selected_gts = [gts[i] for i in range(len(gts)) if mask[i]]
    summary = RGB.summarize(selected_preds, selected_gts)
    summary["n_reference_points"] = int(sum(
        len(np.asarray(gts[i][1]).reshape(-1, 4)) for i in range(len(gts)) if mask[i]))
    return summary


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_gt = json.load(open(GT_PATH, encoding="utf-8"))
    gts = E.load_gt(GT_PATH)
    if len(raw_gt) != len(gts):
        raise RuntimeError("GT metadata and parsed GT differ in length")

    n_points = np.asarray([len(g["corr"]) for g in raw_gt], int)
    reviewed = np.asarray([g.get("annotated_by") == "human_reviewed" for g in raw_gt])
    accepted = np.asarray([g.get("annotated_by") == "accepted_as_is" for g in raw_gt])
    all_pairs = np.ones(len(raw_gt), dtype=bool)
    dark = n_points < 10
    not_dark = ~dark

    masks = {
        "reviewed_189": reviewed,
        "all_200": all_pairs,
        "reviewed_without_dark_173": reviewed & not_dark,
        "dark_16": dark,
        "accepted_as_is_11": accepted,
    }
    for name, mask in masks.items():
        print(f"{name:30s} pairs={int(mask.sum()):3d} points={int(n_points[mask].sum()):4d}")

    out = {
        "protocol": "Route A v2 inclusion sensitivity, stored 640 px predictions "
                    "scored on the 320 px reference frame, source gate 5 px",
        "gt": os.path.relpath(GT_PATH, ROOT).replace("\\", "/"),
        "scale_640_to_320": SCALE,
        "definitions": {
            "reviewed_189": "annotated_by == human_reviewed",
            "all_200": "all records, including accepted_as_is",
            "reviewed_without_dark_173": "reviewed records with at least ten reference points",
            "dark_16": "records with fewer than ten reference points",
            "accepted_as_is_11": "records whose annotated_by field is accepted_as_is",
        },
        "counts": {
            name: {
                "pairs": int(mask.sum()),
                "reference_points": int(n_points[mask].sum()),
            }
            for name, mask in masks.items()
        },
        "methods": {},
        "b1_reference_policy": {
            "status": "not_identifiable",
            "reason": "The 120 B1 pairs have no stored prediction dump. The CM dumps "
                      "cover a different, pair-level disjoint image set, so scoring them "
                      "against A-only, B-only, shared or default-policy B1 references "
                      "would create a new inference experiment rather than a re-analysis.",
            "required_input": "Per-method predictions on the 120 B1 pairs, or an "
                              "explicitly authorised new inference run.",
        },
    }

    for display, filename in METHODS:
        path = os.path.join(RESULTS, filename)
        if not os.path.exists(path):
            print("missing", filename)
            continue
        preds = truncate(load_predictions(path), TRUNC_TOP_K.get(display))
        if len(preds) != len(gts):
            print("length mismatch", filename, len(preds), len(gts))
            continue
        rows = {name: subset_summary(preds, gts, mask) for name, mask in masks.items()}
        reference = rows["reviewed_189"]
        for name in ("all_200", "reviewed_without_dark_173"):
            for metric in ("PCK@1", "PCK@3", "PCK@5"):
                rows[name][f"delta_{metric}_vs_reviewed_189"] = (
                    rows[name][metric] - reference[metric]
                )
        out["methods"][display] = rows
        print(
            f"{display:24s} "
            f"189={rows['reviewed_189']['PCK@5']:.4f} "
            f"200={rows['all_200']['PCK@5']:.4f} "
            f"no-dark={rows['reviewed_without_dark_173']['PCK@5']:.4f} "
            f"dark={rows['dark_16']['PCK@5']:.4f}"
        )

    json_path = os.path.join(OUT_DIR, "inclusion_sensitivity.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)

    lines = [
        "# Route A v2 inclusion sensitivity",
        "",
        "Stored 640 px predictions, scored on the 320 px reference frame with a 5 px source gate.",
        "",
        "| Method | 189 reviewed | all 200 | change | 173 without dark | change | 16 dark |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for display in out["methods"]:
        rows = out["methods"][display]
        lines.append(
            f"| {display} | {rows['reviewed_189']['PCK@5']:.4f} | "
            f"{rows['all_200']['PCK@5']:.4f} | "
            f"{rows['all_200']['delta_PCK@5_vs_reviewed_189']:+.4f} | "
            f"{rows['reviewed_without_dark_173']['PCK@5']:.4f} | "
            f"{rows['reviewed_without_dark_173']['delta_PCK@5_vs_reviewed_189']:+.4f} | "
            f"{rows['dark_16']['PCK@5']:.4f} |"
        )
    lines += [
        "",
        "The B1 reference-policy sensitivity is not identifiable from the stored caches. "
        "No prediction dump exists on the 120 B1 pairs, and the CM predictions cover a "
        "different image set.",
        "",
    ]
    md_path = os.path.join(OUT_DIR, "inclusion_sensitivity.md")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print("->", json_path)
    print("->", md_path)


if __name__ == "__main__":
    main()
