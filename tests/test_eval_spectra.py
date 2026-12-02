import shutil

import numpy as np
import pytest

import envi_io
import stitcher
from tests.conftest import SYNTH_PARAMS, write_hsi_fixture
from eval_context import load_run
from eval_spectra import lossless_exhaustive, seam_pairs, seam_visibility


@pytest.mark.parametrize("run", ["stitched_png_run", "stitched_hsi_run", "stitched_rotated_run"])
def test_lossless_clean_runs(run, request):
    ctx = load_run(request.getfixturevalue(run))
    m4 = lossless_exhaustive(ctx)
    assert m4["mismatches"] == 0 and m4["bit_exact"] is True
    assert m4["pixels_checked"] == int((ctx.label >= 0).sum())
    assert m4["bands"] == ctx.loader.n_bands


def test_lossless_detects_tamper(tmp_path, stitched_hsi_run):
    run = tmp_path / "run"
    shutil.copytree(stitched_hsi_run, run)
    ctx = load_run(run)
    ys, xs = np.nonzero(ctx.label >= 0)
    y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    hdr = envi_io.read_hdr(str(ctx.pano_path) + ".hdr")
    lines, samples, bands = int(hdr["lines"]), int(hdr["samples"]), int(hdr["bands"])
    mm = np.memmap(ctx.pano_path, dtype=np.float32, mode="r+", shape=(lines, bands, samples))
    mm[y, 2, x] += np.float32(1e-3)                 # rot_k == 0: file px == canvas px
    mm.flush()
    del mm
    m4 = lossless_exhaustive(load_run(run))
    assert m4["mismatches"] == 1 and m4["bit_exact"] is False


def test_seam_pairs_exclude_holes(stitched_png_run):
    lab = load_run(stitched_png_run).label
    assert (lab == -1).any()                        # the fixture has holes to exclude
    ia, ib = seam_pairs(lab)
    assert ia.size > 0
    a, b = lab.ravel()[ia], lab.ravel()[ib]
    assert (a >= 0).all() and (b >= 0).all() and (a != b).all()


def test_seam_visibility_per_band(stitched_hsi_run):
    m5 = seam_visibility(load_run(stitched_hsi_run))
    assert [r["wavelength_nm"] for r in m5["per_band"]] == [450, 500, 550, 600, 650, 700]
    assert m5["n_seam_pairs"] > 0
    assert 0.5 < m5["median_ratio"] < 2.0           # exact crops: seams statistically invisible


def test_seam_ratio_rises_with_gain(tmp_path, stitched_hsi_run):
    tiles_dir, ortho = write_hsi_fixture(tmp_path, gains={0: 1.3, 3: 0.75})
    out = tmp_path / "out"
    stitcher.stitch(str(tiles_dir), str(ortho), str(out), "HSI", params=SYNTH_PARAMS)
    clean = seam_visibility(load_run(stitched_hsi_run))["median_ratio"]
    gained = seam_visibility(load_run(out))["median_ratio"]
    assert gained >= 1.5 * clean


def test_seam_visibility_photo_has_no_wavelengths(stitched_png_run):
    m5 = seam_visibility(load_run(stitched_png_run))
    assert [r["wavelength_nm"] for r in m5["per_band"]] == [None, None, None]


def test_texture_pairs_sampled_with_bounded_memory():
    import tracemalloc
    from eval_spectra import texture_pairs
    lab = np.zeros((6000, 6000), np.int16)     # ~ a 36 MP photographic canvas
    lab[:, 3000:] = 1
    lab[:100] = -1
    tracemalloc.start()
    ia, ib = texture_pairs(lab, 200_000, np.random.default_rng(0))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert ia.size == ib.size == 200_000
    a, b = lab.ravel()[ia], lab.ravel()[ib]
    assert (a >= 0).all() and (a == b).all()
    assert peak < 150e6                         # full enumeration needed ~2.9 GB here
    again = texture_pairs(lab, 200_000, np.random.default_rng(0))
    assert np.array_equal(ia, again[0])
