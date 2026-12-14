"""Reciprocal-consistency helper used by the proxy-strict scoring script.

Extracted unchanged from the matcher runner so that the scoring release does
not import model-building code. a = forward direction (image 0 to image 1),
b = backward direction (image 1 to image 0).
"""

import torch


def reciprocal_inlier(a0, a1, b0, b1, thr=3.0):
    """Return the fraction of forward matches with a reciprocal match."""
    n = a0.shape[0]
    if n == 0:
        return 0.0
    distances = torch.cdist(b1.unsqueeze(0), a0.unsqueeze(0))[0]
    min_d, min_idx = distances.min(dim=0)
    inlier = 0
    for k in range(n):
        if min_d[k].item() > thr:
            continue
        j = int(min_idx[k].item())
        if torch.norm(b0[j] - a1[k]).item() <= thr:
            inlier += 1
    return inlier / n
