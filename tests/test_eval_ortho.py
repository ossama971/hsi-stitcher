import dataclasses

import cv2
import numpy as np
import pytest

import eval_ortho
from eval_context import load_run
from eval_ortho import (auto_landmarks, load_landmarks, ortho_frame, save_landmarks,
                        similarity, tre)
from tests.conftest import SHIFT_PX


def test_auto_landmarks_spread_and_deterministic(stitched_png_run):
    ctx = load_run(stitched_png_run)
    of = ortho_frame(ctx)
    lms = auto_landmarks(ctx, of)
    acc = [l for l in lms if l["accepted"]]
    assert len(acc) == 20
    assert len({l["cell"] for l in acc}) >= 15
    again = auto_landmarks(ctx, of)
    assert [(l["pano_xy"], l["ortho_xy"]) for l in lms] == \
           [(l["pano_xy"], l["ortho_xy"]) for l in again]


@pytest.mark.parametrize("run", ["stitched_png_run", "stitched_hsi_run", "stitched_rotated_run"])
def test_tre_clean_small(run, request):
    ctx = load_run(request.getfixturevalue(run))
    of = ortho_frame(ctx)
    m2 = tre(ctx, of, auto_landmarks(ctx, of))
    assert m2["n_accepted"] >= 15
    assert m2["mean_px"] < 1.0
    assert m2["mean_pct_diag"] == pytest.approx(
        100 * m2["mean_px"] / np.hypot(*ctx.rgb().shape[:2]))


def test_tre_detects_shifted_tile(stitched_png_run, stitched_shifted_run):
    ctx0 = load_run(stitched_png_run)
    of0 = ortho_frame(ctx0)
    clean = tre(ctx0, of0, auto_landmarks(ctx0, of0))
    run, shifted = stitched_shifted_run
    ctx = load_run(run)
    of = ortho_frame(ctx)
    m2 = tre(ctx, of, auto_landmarks(ctx, of))
    # a local 2 px tile error cannot be absorbed by one global homography
    assert m2["mean_px"] > 0.25 > 10 * clean["mean_px"]
    # the fit spreads part of it over the mosaic (scale/tilt), but the shifted
    # tile's landmarks stay displaced +x relative to the rest by >= 1/4 of it
    dx_bad = [p["err_xy_px"][0] for p in m2["per_landmark"] if p["tile"] == shifted]
    dx_good = [p["err_xy_px"][0] for p in m2["per_landmark"] if p["tile"] != shifted]
    assert dx_bad and dx_good
    assert np.mean(dx_bad) - np.mean(dx_good) > SHIFT_PX / 4


def test_few_landmarks_reported(stitched_png_run, monkeypatch):
    ctx = load_run(stitched_png_run)
    of = ortho_frame(ctx)
    orig = cv2.goodFeaturesToTrack
    monkeypatch.setattr(eval_ortho.cv2, "goodFeaturesToTrack",
                        lambda *a, **kw: orig(*a, **kw)[:5])
    lms = auto_landmarks(ctx, of)
    m2 = tre(ctx, of, lms)
    assert m2["n_total"] == len(lms) <= 5
    assert m2["n_accepted"] <= 5


def test_landmarks_rescaled_on_load(tmp_path, stitched_png_run):
    ctx = load_run(stitched_png_run)
    of = ortho_frame(ctx)
    lms = auto_landmarks(ctx, of)
    path = tmp_path / "landmarks.json"
    save_landmarks(path, lms, of, "auto")
    of2 = dataclasses.replace(of, long_side=of.long_side * 2)
    loaded, source = load_landmarks(path, of2)
    assert source == "auto"
    for a, b in zip(lms, loaded):
        if a["accepted"]:
            assert np.allclose(np.array(b["ortho_xy"]), 2 * np.array(a["ortho_xy"]))
            assert b["pano_xy"] == pytest.approx(a["pano_xy"])


def test_similarity_drops_when_misaligned(stitched_png_run):
    ctx = load_run(stitched_png_run)
    of = ortho_frame(ctx)
    shift = np.array([[1, 0, 20.], [0, 1, 0], [0, 0, 1]])
    good = similarity(ctx, of)
    bad = similarity(ctx, dataclasses.replace(of, H=shift @ of.H))
    assert good["n_pixels"] > 0
    assert bad["nmi"] < good["nmi"] and bad["ncc"] < good["ncc"]
