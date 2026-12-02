import numpy as np
import pytest

from eval_context import load_run
from eval_overlap import overlap_alignment
from tests.conftest import SHIFT_PX


@pytest.mark.parametrize("run", ["stitched_png_run", "stitched_hsi_run"])
def test_clean_overlaps_near_zero(run, request):
    m1 = overlap_alignment(load_run(request.getfixturevalue(run)))
    assert m1["global"]["n_patches"] > 50
    assert m1["global"]["median_px"] < 0.25
    assert len(m1["points"]) == m1["global"]["n_patches"]


def test_detects_injected_shift(stitched_shifted_run):
    run, shifted = stitched_shifted_run
    ctx = load_run(run)
    m1 = overlap_alignment(ctx)
    bad = ctx.loader.names[shifted]
    with_bad = {p: v for p, v in m1["per_pair"].items() if bad in (v["a"], v["b"])}
    others = {p: v for p, v in m1["per_pair"].items() if bad not in (v["a"], v["b"])}
    assert with_bad and others
    for p, v in with_bad.items():
        assert abs(v["median_px"] - SHIFT_PX) <= 0.5, (p, v)
    for p, v in others.items():
        assert v["median_px"] < 0.5, (p, v)


def test_untextured_patches_skipped(stitched_png_run):
    ctx = load_run(stitched_png_run)
    ctx.loader.measure = lambda i: np.full(ctx.loader.shape, 128, np.uint8)
    m1 = overlap_alignment(ctx)
    assert m1["global"]["n_patches"] == 0 and m1["global"]["median_px"] is None
    assert m1["points"] == []
