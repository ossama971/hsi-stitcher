"""M1 overlap alignment: how well overlapping tiles line up with each other.

Independent of the stitcher's SIFT matches: each tile's measurement image is
rendered into the canvas through its stored homography (bilinear, measurement
only), and the residual shift between the two renders is estimated densely by
phase correlation on small textured patches of every overlap.
"""

import itertools
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitcher


def _stats(mags):
    if not mags:
        return {"median_px": None, "rms_px": None, "p95_px": None}
    m = np.asarray(mags)
    return {"median_px": float(np.median(m)), "rms_px": float(np.sqrt(np.mean(m ** 2))),
            "p95_px": float(np.percentile(m, 95))}


def _render(ctx, meas, t, box):
    """Tile t's measurement image on canvas `box`, plus its validity mask."""
    h, w = ctx.loader.shape
    sx, sy = stitcher.tile_source_coords(ctx.Hc[t], ctx.k, ctx.g, box)
    valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    img = cv2.remap(meas, sx.astype(np.float32), sy.astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img.astype(np.float32), valid


def _patch_shift(a, b, cx, cy, patch, window, iters=4):
    """Shift (dx, dy) of b relative to a around centre (cx, cy), and the final
    phase-correlation response.

    One windowed phase correlation on a small patch is biased toward zero (the
    unshifted window correlates with itself), so the estimate is refined: b is
    re-sampled at the current estimate (sub-pixel) and the residual measured
    again until it vanishes."""
    pa = cv2.getRectSubPix(a, (patch, patch), (cx, cy))
    dx = dy = 0.0
    resp = 0.0
    for _ in range(iters):
        pb = cv2.getRectSubPix(b, (patch, patch), (cx + dx, cy + dy))
        (ddx, ddy), resp = cv2.phaseCorrelate(pa, pb, window)
        dx, dy = dx + ddx, dy + ddy
        if abs(ddx) < 0.01 and abs(ddy) < 0.01:
            break
    return dx, dy, resp


def overlap_alignment(ctx, patch=48, stride=24, min_std=8.0, min_response=0.15,
                      max_shift=12.0):
    """M1: per-pair and global residual shift (canvas px) between overlapping tiles."""
    names = ctx.loader.names
    meas = {}
    window = cv2.createHanningWindow((patch, patch), cv2.CV_32F)
    per_pair, points, all_mags = {}, [], []
    failed_total = 0
    for i, j in itertools.combinations(range(len(names)), 2):
        bi, bj = ctx.tile_maps[i][:4], ctx.tile_maps[j][:4]
        box = (max(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), min(bi[3], bj[3]))
        if box[1] - box[0] < patch or box[3] - box[2] < patch:
            continue
        for t in (i, j):
            if t not in meas:
                meas[t] = ctx.loader.measure(t)
        a, va = _render(ctx, meas[i], i, box)
        b, vb = _render(ctx, meas[j], j, box)
        both = va & vb
        if not both.any():
            continue
        mags, failed = [], 0
        Hb, Wb = both.shape
        m = int(np.ceil(max_shift))              # room for the refined window to move
        for y in range(m, Hb - patch - m + 1, stride):
            for x in range(m, Wb - patch - m + 1, stride):
                if not both[y - m:y + patch + m, x - m:x + patch + m].all():
                    continue
                pa, pb = a[y:y + patch, x:x + patch], b[y:y + patch, x:x + patch]
                if pa.std() < min_std or pb.std() < min_std:
                    continue
                cx, cy = x + (patch - 1) / 2, y + (patch - 1) / 2
                dx, dy, resp = _patch_shift(a, b, cx, cy, patch, window)
                mag = float(np.hypot(dx, dy))
                if resp < min_response or mag >= max_shift:
                    failed += 1
                    continue
                mags.append(mag)
                points.append((box[2] + x + patch / 2, box[0] + y + patch / 2, mag))
        if mags or failed:
            # key is for reading only; never parse it (tile names may contain "-")
            per_pair[f"{names[i]}-{names[j]}"] = {"a": names[i], "b": names[j],
                                                  "n_patches": len(mags), "n_failed": failed,
                                                  **_stats(mags)}
            all_mags += mags
            failed_total += failed
    return {"per_pair": per_pair,
            "global": {"n_patches": len(all_mags), "n_failed": failed_total, **_stats(all_mags)},
            "points": points,
            "config": {"patch": patch, "stride": stride, "min_std": min_std,
                       "min_response": min_response, "max_shift": max_shift}}
