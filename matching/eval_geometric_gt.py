# -*- coding: utf-8 -*-
"""
Geometric ground-truth scoring pipeline for DroneVehicle RGB-to-IR registration.

The script implements the measurement pipeline used for the released scores.
Human/GCP correspondences are annotation artifacts and are not redistributed.
Two modes use the same math:

  1) real: given a matcher dump and a ground-truth correspondence file, report
     MMA, PCK@1, PCK@3, PCK@5 and registration RMSE.
  2) selftest: drive the same pipeline with synthetic ground truth (random
     homography plus controlled noise and outliers) to verify the math without
     any annotation.

Measures (all coordinates live on the 320x320 scoring frame):
  * PCK@t: for each GT pair (p0 in image 0, p1 in image 1), take the nearest
    predicted source point m0_k. If ||m0_k - p0|| exceeds nn_radius (5 px by
    default), the point is a failure; otherwise the point is correct when
    ||m1_k - p1|| <= t. Thresholds are 1, 3 and 5 px.
  * MMA: the same protocol with a looser threshold t_mma (10 px), reporting
    coarse matching coverage.
  * registration RMSE: fit a homography from predicted matches with
    cv2.findHomography(RANSAC), project GT source points, and measure
    reprojection error on GT points not used in the fit. The median error and
    the RANSAC inlier count are reported as well.

The output JSON contains per-pair records and summary statistics.

Examples (with the environment listed in README.md):
  python eval_geometric_gt.py --mode selftest --size 320
  python eval_geometric_gt.py --mode real --pred <RESULT_DIR>/dump.json \
                              --gt <MANUAL_DIR>/gt_correspondences.json
  python eval_geometric_gt.py --mode make-template --pairs <DATA_DIR>/pairs.json \
                              --out <MANUAL_DIR>/gt_template.json
"""
import os, sys, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = HERE
while not os.path.exists(os.path.join(_ROOT_DIR, "_paths.py")):
    _ROOT_DIR = os.path.dirname(_ROOT_DIR)
sys.path.insert(0, _ROOT_DIR)
from _paths import ROOT, RESULTS, DATA  # noqa: E402

DEFAULT_PRED = os.path.join(RESULTS, "dump_dronevehicle_ours.json")
DEFAULT_GT = os.path.join(RESULTS, "gt_correspondences_dronevehicle.json")
DEFAULT_PAIRS = os.path.join(DATA, "pairs_dronevehicle_200.json")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_predicted(path):
    """Load matcher dumps into a list of (m0, m1, conf, n) arrays."""
    recs = json.load(open(path))
    out = []
    for r in recs:
        # Accept both dump layouts: prefer m0_fwd/m1_fwd, fall back to m0/m1.
        # An empty array would silently drive all scores to zero.
        m0 = np.asarray(r.get("m0_fwd", r.get("m0", [])), dtype=np.float64).reshape(-1, 2)
        m1 = np.asarray(r.get("m1_fwd", r.get("m1", [])), dtype=np.float64).reshape(-1, 2)
        conf = np.asarray(r.get("conf_fwd", r.get("conf", [])), dtype=np.float64)
        out.append((m0, m1, conf, int(r.get("n_fwd", r.get("n", len(m0))))))
    return out


def load_gt(path):
    """Load GT records with pair_index, corr rows and an optional homography."""
    recs = json.load(open(path))
    out = []
    for r in recs:
        corr = np.asarray(r.get("corr", []), dtype=np.float64).reshape(-1, 4)
        H = r.get("H_gt")
        H = np.asarray(H, dtype=np.float64).reshape(3, 3) if H is not None else None
        out.append((int(r.get("pair_index", -1)), corr, H))
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def point_transfer_pck(m0, m1, corr, thresholds=(1, 3, 5), nn_radius=5.0,
                       t_mma=10.0):
    """Per-GT-point keypoint transfer: PCK@t, MMA and source coverage."""
    if len(corr) == 0:
        return {t: float("nan") for t in thresholds}, float("nan"), 0.0
    if len(m0) == 0:
        return {t: 0.0 for t in thresholds}, 0.0, 0.0
    p0 = corr[:, :2]
    p1 = corr[:, 2:]
    pck = {t: [] for t in thresholds}
    mma = []
    covered = 0
    for i in range(len(corr)):
        d = np.linalg.norm(m0 - p0[i], axis=1)
        k = int(np.argmin(d))
        if d[k] > nn_radius:
            for t in thresholds:
                pck[t].append(0.0)
            mma.append(0.0)
            continue
        covered += 1
        err = float(np.linalg.norm(m1[k] - p1[i]))
        for t in thresholds:
            pck[t].append(1.0 if err <= t else 0.0)
        mma.append(1.0 if err <= t_mma else 0.0)
    pck = {t: float(np.mean(v)) for t, v in pck.items()}
    mma = float(np.mean(mma))
    coverage = covered / len(corr)
    return pck, mma, coverage


def registration_rmse(m0, m1, corr, ransac_thr=5.0, min_matches=10):
    """Fit a homography on predictions and score held-out GT points."""
    import cv2  # imported lazily; only this function needs it
    if len(m0) < min_matches or len(corr) == 0:
        return None
    H, mask = cv2.findHomography(
        m0.astype(np.float32), m1.astype(np.float32), cv2.RANSAC, ransac_thr)
    if H is None:
        return None
    p0 = corr[:, :2]
    p1 = corr[:, 2:]
    p0h = np.concatenate([p0, np.ones((len(p0), 1))], 1)
    q = (H @ p0h.T).T
    q = q[:, :2] / q[:, 2:3]
    err = np.linalg.norm(q - p1, axis=1)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {
        "rmse": rmse,
        "rmse_median": float(np.median(err)),
        "n_ransac_inliers": int(mask.sum()) if mask is not None else 0,
    }


# --------------------------------------------------------------------------- #
# Synthetic GT for the self-test
# --------------------------------------------------------------------------- #
def random_homography(rng, size, rot_std=8.0, scale_mean=1.0, scale_std=0.08,
                      tx_std=12.0, ty_std=12.0, persp=1e-7):
    """Mild homography (rotation, scale, translation, tiny perspective term).

    persp is an absolute magnitude; at the 320 px frame the divisor changes by
    less than 1e-4, so the homography stays well conditioned.
    """
    ang = rng.normal(0, rot_std)
    s = rng.normal(scale_mean, scale_std)
    a = s * np.cos(np.radians(ang))
    b = s * np.sin(np.radians(ang))
    tx = rng.normal(0, tx_std)
    ty = rng.normal(0, ty_std)
    H = np.array([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    H[2, 0] += rng.normal(0, persp * size)
    H[2, 1] += rng.normal(0, persp * size)
    return H


def warp_points(H, pts):
    pts = np.asarray(pts, dtype=np.float64)
    ph = np.concatenate([pts, np.ones((len(pts), 1))], 1)
    q = (H @ ph.T).T
    q = q[:, :2] / q[:, 2:3]
    return q


def synth_pair(rng, size=320, n_gt=20, frac_correct=0.8, noise=2.0, n_outlier=10):
    """Create one synthetic (predictions, GT) pair.

    GT points are projected by a random homography. Predictions mix correct
    matches with Gaussian noise, mismatched endpoints and random outliers.
    """
    H = random_homography(rng, size)
    pts0 = rng.uniform(20, size - 20, size=(n_gt, 2))
    pts1 = warp_points(H, pts0)

    pred_m0 = []
    pred_m1 = []
    n_corr = int(round(n_gt * frac_correct))
    # Correct matches with noise
    for i in range(n_corr):
        pred_m0.append(pts0[i] + rng.normal(0, noise, 2))
        pred_m1.append(pts1[i] + rng.normal(0, noise, 2))
    # Mismatches: the source is kept but the target comes from another GT point
    for i in range(n_corr, n_gt):
        j = rng.integers(0, n_gt)
        pred_m0.append(pts0[i] + rng.normal(0, noise, 2))
        pred_m1.append(pts1[j] + rng.normal(0, max(20.0, noise * 10), 2))
    # Random outliers
    for _ in range(n_outlier):
        pred_m0.append(rng.uniform(0, size, 2))
        pred_m1.append(rng.uniform(0, size, 2))
    pred_m0 = np.asarray(pred_m0, dtype=np.float64)
    pred_m1 = np.asarray(pred_m1, dtype=np.float64)

    corr = np.concatenate([pts0, pts1], 1)
    return pred_m0, pred_m1, corr, H


# --------------------------------------------------------------------------- #
# Mode: selftest
# --------------------------------------------------------------------------- #
def run_selftest(args):
    rng = np.random.default_rng(0)
    size = args.size
    # The first three scenarios have a recoverable homography and check the
    # measure itself; the last one triggers RANSAC degradation and checks that
    # the pipeline degrades gracefully (low PCK, high or missing RMSE).
    scenarios = [
        ("clean", dict(frac_correct=1.0, noise=0.5, n_outlier=0)),
        ("mild_noise", dict(frac_correct=1.0, noise=3.0, n_outlier=0)),
        ("partial", dict(frac_correct=0.8, noise=2.0, n_outlier=5)),
        ("heavy_outliers", dict(frac_correct=0.1, noise=5.0, n_outlier=40)),
    ]
    N_PAIRS = 60
    results = {"protocol": "P1 synthetic self-test (no real annotation)",
               "size": size, "n_pairs_per_scenario": N_PAIRS, "scenarios": {}}
    print(f"{'scenario':14s} {'PCK@1':>6s} {'PCK@3':>6s} {'PCK@5':>6s} "
          f"{'MMA@10':>7s} {'RMSE':>7s}")
    for name, kw in scenarios:
        pcks = {t: [] for t in (1, 3, 5)}
        mma_s = []
        rmse_s = []
        for _ in range(N_PAIRS):
            m0, m1, corr, H = synth_pair(rng, size=size, **kw)
            pck, mma, _ = point_transfer_pck(m0, m1, corr, (1, 3, 5))
            r = registration_rmse(m0, m1, corr)
            for t in (1, 3, 5):
                pcks[t].append(pck[t])
            mma_s.append(mma)
            rmse_s.append(r["rmse"] if r else float("nan"))
        sc = {
            "PCK@1": float(np.mean(pcks[1])),
            "PCK@3": float(np.mean(pcks[3])),
            "PCK@5": float(np.mean(pcks[5])),
            "MMA@10": float(np.mean(mma_s)),
            "RMSE_mean": float(np.nanmean(rmse_s)),
            "RMSE_median": float(np.nanmedian(rmse_s)),
        }
        results["scenarios"][name] = sc
        print(f"{name:14s} {sc['PCK@1']:6.3f} {sc['PCK@3']:6.3f} {sc['PCK@5']:6.3f} "
              f"{sc['MMA@10']:7.3f} {sc['RMSE_mean']:7.2f}")

    # Sanity checks: the math is checked on recoverable cases; the heavy-outlier
    # case only has to show the expected degradation trend.
    clean = results["scenarios"]["clean"]
    mild = results["scenarios"]["mild_noise"]
    partial = results["scenarios"]["partial"]
    heavy = results["scenarios"]["heavy_outliers"]
    assert clean["PCK@5"] > 0.95, "clean scenario PCK@5 should be near 1"
    assert clean["RMSE_mean"] < 2.0, "clean scenario RMSE should match injected noise"
    assert mild["RMSE_mean"] > clean["RMSE_mean"], "RMSE should rise with noise"
    assert mild["RMSE_mean"] < 8.0, "mild-noise RMSE should stay near injected noise"
    assert partial["PCK@5"] < clean["PCK@5"], "PCK should fall with fewer correct matches"
    assert partial["PCK@5"] > heavy["PCK@5"], "PCK should fall with more outliers"
    assert heavy["PCK@5"] < 0.25, "PCK should be low with heavy outliers"
    # RMSE should be much higher in the heavy-outlier case when both are estimable
    if not np.isnan(heavy["RMSE_mean"]) and not np.isnan(partial["RMSE_mean"]):
        assert heavy["RMSE_mean"] > partial["RMSE_mean"] + 5.0, \
            "RMSE should be much higher in the heavy-outlier scenario"
    print("[selftest] checks passed: PCK falls with noise and outliers; RMSE tracks "
          "injected noise; heavy outliers degrade RANSAC as expected.")

    out_path = os.path.join(RESULTS, "geometric_gt_selftest.json")
    json.dump(results, open(out_path, "w"), indent=2)
    print("[ok] wrote", out_path)
    return results


# --------------------------------------------------------------------------- #
# Mode: real
# --------------------------------------------------------------------------- #
def run_real(args):
    preds = load_predicted(args.pred)
    gts = load_gt(args.gt)
    assert len(preds) == len(gts), f"prediction count {len(preds)} != GT count {len(gts)}"

    per_pair = []
    agg_pck = {t: [] for t in (1, 3, 5)}
    agg_mma = []
    agg_rmse = []
    for idx in range(len(preds)):
        m0, m1, conf, n = preds[idx]
        _, corr, H = gts[idx]
        if len(corr) == 0:
            per_pair.append({"pair_index": idx, "n_pred": n, "n_gt": 0,
                             "status": "no_gt", "PCK": None, "MMA": None,
                             "RMSE": None})
            continue
        pck, mma, cov = point_transfer_pck(m0, m1, corr, (1, 3, 5))
        r = registration_rmse(m0, m1, corr)
        for t in (1, 3, 5):
            if not np.isnan(pck[t]):
                agg_pck[t].append(pck[t])
        if not np.isnan(mma):
            agg_mma.append(mma)
        if r is not None:
            agg_rmse.append(r["rmse"])
        per_pair.append({
            "pair_index": idx, "n_pred": n, "n_gt": len(corr),
            "coverage": cov,
            "PCK@1": pck[1], "PCK@3": pck[3], "PCK@5": pck[5],
            "MMA@10": mma,
            "RMSE": (r["rmse"] if r else None),
            "RMSE_median": (r["rmse_median"] if r else None),
            "n_ransac_inliers": (r["n_ransac_inliers"] if r else None),
        })

    summary = {
        "PCK@1_mean": float(np.mean(agg_pck[1])) if agg_pck[1] else None,
        "PCK@3_mean": float(np.mean(agg_pck[3])) if agg_pck[3] else None,
        "PCK@5_mean": float(np.mean(agg_pck[5])) if agg_pck[5] else None,
        "MMA@10_mean": float(np.mean(agg_mma)) if agg_mma else None,
        "RMSE_mean": float(np.mean(agg_rmse)) if agg_rmse else None,
        "RMSE_median": float(np.median(agg_rmse)) if agg_rmse else None,
        "n_pairs_total": len(preds),
        "n_pairs_with_gt": sum(1 for p in per_pair if p["n_gt"] > 0),
    }
    out = {"protocol": "P1 real geometric GT (DroneVehicle RGB<->IR)",
           "pred": args.pred, "gt": args.gt, "summary": summary,
           "per_pair": per_pair}
    out_path = os.path.join(RESULTS, "geometric_gt_real.json")
    json.dump(out, open(out_path, "w"), indent=2)
    print("[*] summary:")
    for k, v in summary.items():
        print(f"    {k}: {v}")
    print("[ok] wrote", out_path)
    return out


# --------------------------------------------------------------------------- #
# Mode: make-template
# --------------------------------------------------------------------------- #
def make_template(args):
    pairs = json.load(open(args.pairs))
    from PIL import Image
    out = []
    for i, (p0, p1) in enumerate(pairs):
        try:
            w0, h0 = Image.open(p0).size
            w1, h1 = Image.open(p1).size
        except Exception:
            w0 = h0 = w1 = h1 = None
        out.append({
            "pair_index": i,
            "rgb": p0, "ir": p1,
            "orig_size_rgb": [w0, h0], "orig_size_ir": [w1, h1],
            "frame": 320,
            "corr": [],          # annotators fill in [[x0,y0,x1,y1], ...] on the 320 frame
            "H_gt": None,        # optional 3x3 homography when known
            "annotated_by": None, "note": "",
        })
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"[ok] GT template for {len(out)} pairs -> {args.out}")
    print("Annotation guide: mark at least 20 (x0,y0,x1,y1) correspondences per pair "
          "on the 320x320 frame.")
    print("If annotating at native resolution, scale coordinates by 320/orig_w.")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["selftest", "real", "make-template"])
    ap.add_argument("--pred", default=DEFAULT_PRED)
    ap.add_argument("--gt", default=DEFAULT_GT)
    ap.add_argument("--pairs", default=DEFAULT_PAIRS)
    ap.add_argument("--out", default=DEFAULT_GT)
    ap.add_argument("--size", type=int, default=320)
    args = ap.parse_args()

    if args.mode == "selftest":
        run_selftest(args)
    elif args.mode == "real":
        if not os.path.exists(args.gt):
            sys.exit(f"[ERR] GT file not found: {args.gt} (run --make-template first)")
        run_real(args)
    elif args.mode == "make-template":
        make_template(args)


if __name__ == "__main__":
    main()
