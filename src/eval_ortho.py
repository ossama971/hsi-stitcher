"""Ortho-referenced metrics: automatic landmarks, TRE (M2) and similarity (M3).

Landmarks are independent of the stitcher's own matching: candidate points are
Shi-Tomasi corners (not SIFT/DoG) on the mosaic preview, and each is located on
the ortho by normalized cross-correlation template matching (not descriptor
matching + RANSAC). TRE then measures how accurately the delivered mosaic
overlays the ortho through the delivered pano_to_ortho_H.

Pano coordinates here are POST-rotation (the files on disk), like
pano_to_ortho_H itself.
"""

import json
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortho as ortho_mod
from eval_context import RunError

ORTHO_MIN_PX, ORTHO_MAX_PX = 2000, 8000


def _project(H, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    p = pts @ H[:, :2].T + H[:, 2]
    return p[:, :2] / p[:, 2:3]


def rescale_matrix(src_shape, dst_shape):
    """Map pixel coords of an image to the same image resized to dst_shape.

    Pixel-centre aligned, as cv2.resize and image pyramids sample:
    x_dst = (x_src + 0.5) * r - 0.5, per axis."""
    ry = dst_shape[0] / src_shape[0]
    rx = dst_shape[1] / src_shape[1]
    return np.array([[rx, 0, (rx - 1) / 2], [0, ry, (ry - 1) / 2], [0, 0, 1.0]])


@dataclass
class OrthoFrame:
    gray: np.ndarray        # ortho at working scale, uint8
    long_side: int          # actual long side of gray
    H: np.ndarray           # post-rotation pano px -> working-ortho px

    def scale_at(self, p):
        """sqrt|det J_H(p)|: ortho px per pano px around p."""
        p = np.asarray(p, float)
        p0 = _project(self.H, p)[0]
        px = _project(self.H, p + [1.0, 0.0])[0]
        py = _project(self.H, p + [0.0, 1.0])[0]
        return float(np.sqrt(abs(np.linalg.det(np.stack([px - p0, py - p0], axis=1)))))


def ortho_frame(ctx):
    """Ortho loaded so that ortho px ~ pano px (clamped to [2000, 8000] long
    side), with pano_to_ortho_H rescaled to it from the 2000-px ortho."""
    H_po = ctx.report.get("pano_to_ortho_H")
    if H_po is None:
        raise RunError("run has no pano_to_ortho_H (orientation step failed); "
                       "cannot measure against the ortho")
    H_po = np.asarray(H_po, float)
    o2000 = ortho_mod.load_ortho(ctx.ortho_path, 2000)
    base = OrthoFrame(gray=o2000, long_side=max(o2000.shape), H=H_po)
    h, w = ctx.rgb().shape[:2]
    s0 = base.scale_at((w / 2, h / 2))
    L = int(np.clip(round(base.long_side / s0), ORTHO_MIN_PX, ORTHO_MAX_PX))
    g = ortho_mod.load_ortho(ctx.ortho_path, L)
    return OrthoFrame(gray=g, long_side=max(g.shape),
                      H=rescale_matrix(o2000.shape, g.shape) @ H_po)


def grid_cells(mask, n=20):
    """n cells laid over the bounding box of mask (5x4 landscape, 4x5 portrait
    for n=20). Returns [(y0, y1, x0, x1)]."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    aspect = (x1 - x0) / max(y1 - y0, 1)
    cols = max(1, int(round(np.sqrt(n * aspect))))
    rows = int(np.ceil(n / cols))
    ye = np.linspace(y0, y1, rows + 1).round().astype(int)
    xe = np.linspace(x0, x1, cols + 1).round().astype(int)
    return [(ye[r], ye[r + 1], xe[c], xe[c + 1]) for r in range(rows) for c in range(cols)]


def _subpixel(res, mx, my):
    """1-D quadratic peak refinement along x and y of a correlation map."""
    def fit(m1, c, p1):
        d = 2 * c - m1 - p1
        return 0.0 if d <= 0 else 0.5 * (p1 - m1) / d
    dx = fit(res[my, mx - 1], res[my, mx], res[my, mx + 1]) if 0 < mx < res.shape[1] - 1 else 0.0
    dy = fit(res[my - 1, mx], res[my, mx], res[my + 1, mx]) if 0 < my < res.shape[0] - 1 else 0.0
    return dx, dy


def match_landmark(pano_gray, of, p, template=41, min_ncc=0.6, ambiguity=0.9):
    """Locate pano point p on the ortho. Returns (q or None, peak NCC)."""
    half = template // 2
    q0 = _project(of.H, p)[0]
    # template = the pano patch around p, resampled onto the ortho pixel grid
    gx, gy = np.meshgrid(q0[0] + np.arange(-half, half + 1), q0[1] + np.arange(-half, half + 1))
    back = _project(np.linalg.inv(of.H), np.stack([gx.ravel(), gy.ravel()], 1))
    tpl = cv2.remap(pano_gray, back[:, 0].reshape(gx.shape).astype(np.float32),
                    back[:, 1].reshape(gx.shape).astype(np.float32), cv2.INTER_LINEAR)
    if tpl.std() < 5:
        return None, 0.0
    R = int(max(30, 0.03 * of.long_side))
    oh, ow = of.gray.shape
    x0, y0 = int(round(q0[0])) - R - half, int(round(q0[1])) - R - half
    x1, y1 = x0 + 2 * R + template, y0 + 2 * R + template
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, ow), min(y1, oh)
    if cx1 - cx0 < template + 2 or cy1 - cy0 < template + 2:
        return None, 0.0
    res = cv2.matchTemplate(of.gray[cy0:cy1, cx0:cx1], tpl, cv2.TM_CCOEFF_NORMED)
    _, best, _, (mx, my) = cv2.minMaxLoc(res)
    masked = res.copy()
    cv2.circle(masked, (mx, my), 5, -1.0, -1)
    second = float(masked.max())
    if best < min_ncc or second > ambiguity * best:
        return None, float(best)
    dx, dy = _subpixel(res, mx, my)
    return np.array([cx0 + mx + half + dx, cy0 + my + half + dy]), float(best)


def auto_landmarks(ctx, of, n=20, template=41, min_ncc=0.6, ambiguity=0.9,
                   tries_per_cell=30, global_tries=200):
    """n spread, independently matched landmarks (deterministic).

    One accepted landmark per grid cell where possible (the cell's strongest
    corners are tried in order); a cell with none keeps its first candidate as
    a rejected marker; missing ones are filled from the strongest unused
    corners anywhere. Never accepts a match below min_ncc."""
    gray = cv2.cvtColor(ctx.rgb(), cv2.COLOR_RGB2GRAY)
    margin = max(template, 20)
    mask = cv2.erode((ctx.label_post() >= 0).astype(np.uint8),
                     np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=2000, qualityLevel=0.01,
                                      minDistance=10, mask=mask)
    if corners is None or len(corners) == 0:
        return []
    pts = np.asarray(corners, float).reshape(-1, 2)
    cells = grid_cells(mask, n)
    cell_of = np.full(len(pts), -1)
    for ci, (y0, y1, x0, x1) in enumerate(cells):
        inside = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1)
        cell_of[inside & (cell_of < 0)] = ci

    def entry(k, q, ncc):
        return {"pano_xy": [float(pts[k, 0]), float(pts[k, 1])],
                "ortho_xy": None if q is None else [float(q[0]), float(q[1])],
                "ncc": float(ncc), "accepted": q is not None, "source": "auto",
                "cell": int(cell_of[k])}

    out, used = [], set()
    for ci in range(len(cells)):
        rejected = None
        for k in np.nonzero(cell_of == ci)[0][:tries_per_cell]:
            used.add(int(k))
            q, ncc = match_landmark(gray, of, pts[k], template, min_ncc, ambiguity)
            if q is not None:
                out.append(entry(k, q, ncc))
                break
            rejected = rejected or entry(k, None, ncc)
        else:
            if rejected:
                out.append(rejected)
    n_acc = sum(l["accepted"] for l in out)
    tried = 0
    for k in range(len(pts)):
        if n_acc >= n or tried >= global_tries:
            break
        if k in used:
            continue
        tried += 1
        q, ncc = match_landmark(gray, of, pts[k], template, min_ncc, ambiguity)
        if q is not None:
            out.append(entry(k, q, ncc))
            n_acc += 1
    for i, l in enumerate(out):
        l["id"] = i
    return out


def tre(ctx, of, landmarks):
    """M2: landmark TRE of the delivered pano_to_ortho mapping, in pano px and
    % of the pano diagonal."""
    lab = ctx.label_post()
    h, w = lab.shape
    diag = float(np.hypot(w, h))
    names = ctx.loader.names
    per = []
    for l in landmarks:
        if not l.get("accepted") or l.get("ortho_xy") is None:
            continue
        p, q = np.asarray(l["pano_xy"], float), np.asarray(l["ortho_xy"], float)
        vec = (_project(of.H, p)[0] - q) / of.scale_at(p)   # signed, pano px (ortho axes)
        yi, xi = int(np.clip(round(p[1]), 0, h - 1)), int(np.clip(round(p[0]), 0, w - 1))
        tile = int(lab[yi, xi])
        per.append({"id": l.get("id"), "tre_px": float(np.hypot(*vec)),
                    "err_xy_px": [float(vec[0]), float(vec[1])], "tile": tile,
                    "tile_name": names[tile] if tile >= 0 else None})
    e = np.array([x["tre_px"] for x in per])
    stats = {"mean_px": None, "sd_px": None, "median_px": None, "max_px": None,
             "mean_pct_diag": None, "sd_pct_diag": None}
    if e.size:
        sd = float(e.std(ddof=1)) if e.size > 1 else 0.0
        stats = {"mean_px": float(e.mean()), "sd_px": sd, "median_px": float(np.median(e)),
                 "max_px": float(e.max()), "mean_pct_diag": float(100 * e.mean() / diag),
                 "sd_pct_diag": float(100 * sd / diag)}
    return {"n_total": len(landmarks), "n_accepted": len(per), **stats, "per_landmark": per}


def save_landmarks(path, landmarks, of, source, fingerprint=None):
    """Write landmarks.json, recording the ortho scale the points were made at
    and the stitch (run fingerprint) they belong to."""
    keep = [{k: v for k, v in l.items()} for l in landmarks]
    payload = {"source": source, "run_fingerprint": fingerprint,
               "ortho_long_side": int(of.long_side),
               "ortho_shape": [int(v) for v in of.gray.shape[:2]], "landmarks": keep}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def landmarks_match_run(path, fingerprint):
    """True if landmarks.json was saved for the stitch with this fingerprint."""
    with open(path) as f:
        return json.load(f).get("run_fingerprint") == fingerprint


def load_landmarks(path, of):
    """Read landmarks.json; rescale ortho_xy to `of` if made at another scale.

    Returns (landmarks, source)."""
    with open(path) as f:
        payload = json.load(f)
    shape = payload.get("ortho_shape")
    if shape is None:                            # older file: long side only, same aspect
        r = of.long_side / float(payload.get("ortho_long_side") or of.long_side)
        shape = (of.gray.shape[0] / r, of.gray.shape[1] / r)
    A = rescale_matrix(shape, of.gray.shape)
    lms = payload["landmarks"]
    for l in lms:
        if l.get("ortho_xy") is not None:
            l["ortho_xy"] = [float(v) for v in _project(A, l["ortho_xy"])[0]]
    return lms, payload.get("source", "auto")


def similarity(ctx, of, bins=64, frac=0.10):
    """M3: normalized mutual information and NCC between the mosaic (warped
    into the ortho frame) and the ortho, on a seeded pixel sample."""
    gray = cv2.cvtColor(ctx.rgb(), cv2.COLOR_RGB2GRAY)
    oh, ow = of.gray.shape
    warped = cv2.warpPerspective(gray, of.H, (ow, oh), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective((ctx.label_post() >= 0).astype(np.uint8), of.H, (ow, oh),
                                flags=cv2.INTER_NEAREST) > 0
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return {"nmi": None, "ncc": None, "n_pixels": 0}
    rng = np.random.default_rng(0)
    idx = rng.choice(idx, max(1, int(frac * idx.size)), replace=False)
    a = warped.ravel()[idx].astype(np.float64)
    b = of.gray.ravel()[idx].astype(np.float64)
    joint, _, _ = np.histogram2d(a, b, bins=bins, range=[[0, 256], [0, 256]])
    pj = joint / joint.sum()
    pa, pb = pj.sum(1), pj.sum(0)

    def H(p):
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    nmi = (H(pa) + H(pb)) / H(pj.ravel())
    ncc = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    return {"nmi": float(nmi), "ncc": ncc, "n_pixels": int(idx.size)}
