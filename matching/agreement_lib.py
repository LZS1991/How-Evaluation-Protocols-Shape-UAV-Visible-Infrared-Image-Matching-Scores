"""Point-level annotator agreement helpers used by the B1 reference-policy scripts.

These two functions are kept in the scoring release so it does not depend on the
annotation tool package. The logic is identical to the original implementation.
"""

import math
from typing import Any, Dict, List, Tuple


def match_points_directed(pts_a: Dict[int, Tuple[float, float]],
                          pts_b: Dict[int, Tuple[float, float]],
                          tau: float) -> Dict[str, Any]:
    """Match each point in A to its nearest point in B, greedily by distance.

    Each point is used at most once. Returns the matched pairs, the unmatched A
    points, and the radius that was applied.
    """
    candidates: List[Tuple[float, int, int]] = []
    for ia, pa in pts_a.items():
        best_d, best_j = float("inf"), None
        for jb, pb in pts_b.items():
            d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            if d < best_d:
                best_d, best_j = d, jb
        if best_j is not None and best_d <= tau:
            candidates.append((best_d, ia, best_j))
    candidates.sort()
    used_a, used_b, common = set(), set(), {}
    for _, ia, jb in candidates:
        if ia in used_a or jb in used_b:
            continue
        used_a.add(ia)
        used_b.add(jb)
        common[ia] = jb
    return {"common": common, "only_a": [i for i in pts_a if i not in used_a],
            "tau": tau}


def pair_agreement_points(rec_a: Dict[str, Any], rec_b: Dict[str, Any],
                          tau_src: float = 3.0, tau_tgt: float = 3.0) -> Dict[str, Any]:
    """Point-level agreement for one pair of annotator records.

    An item is a source point placed by both annotators within tau_src.
    Agreement records whether the two target endpoints also agree within tau_tgt.
    Coordinates are expected on the 320x320 scoring frame.
    """
    a = [tuple(map(float, c)) for c in rec_a.get("corr", [])]
    b = [tuple(map(float, c)) for c in rec_b.get("corr", [])]
    pts_a = {i: (c[0], c[1]) for i, c in enumerate(a)}
    pts_b = {j: (c[0], c[1]) for j, c in enumerate(b)}
    matches = match_points_directed(pts_a, pts_b, tau_src)
    items = []
    for ia, jb in matches["common"].items():
        distance = math.hypot(a[ia][2] - b[jb][2], a[ia][3] - b[jb][3])
        items.append({"a": ia, "b": jb, "tgt_dist": distance,
                      "agree": int(distance <= tau_tgt)})
    n_a, n_b, n_common = len(a), len(b), len(items)
    agree = sum(item["agree"] for item in items)
    return {
        "n_a": n_a, "n_b": n_b, "n_common": n_common,
        "items": items,
        "n_items": n_common, "n_agree": agree,
        "point_agreement": (agree / n_common) if n_common else None,
        "jaccard": (n_common / (n_a + n_b - n_common)) if (n_a + n_b - n_common) else None,
        "count_ratio": (min(n_a, n_b) / max(n_a, n_b)) if max(n_a, n_b) else None,
    }
