import json
import shutil

import numpy as np
import pytest

from eval_context import RunError, load_run


def test_load_run_reproduces_canvas(stitched_png_run):
    rep = json.loads((stitched_png_run / "placement.json").read_text())
    ctx = load_run(stitched_png_run)
    assert list(ctx.label.shape[::-1]) == rep["canvas_before_rotation"]
    # rebuilding from the stored canvas-frame homographies adds no translation
    assert np.allclose(ctx.Hc[0], np.array(rep["homographies_T_H"]["tile_00"]))
    assert ctx.rot_k == 0 and ctx.name == "VIS"


@pytest.mark.parametrize("run", ["stitched_png_run", "stitched_hsi_run", "stitched_rotated_run"])
def test_pano_preimage_matches_label_shape(run, request):
    ctx = load_run(request.getfixturevalue(run))
    pano = ctx.pano()
    assert (pano.shape[0], pano.shape[2]) == ctx.label.shape
    assert pano.shape[1] == ctx.loader.n_bands
    assert ctx.rgb().shape[:2] == ctx.label_post().shape


def test_rotated_run_unrotates_to_same_mosaic(stitched_png_run, stitched_rotated_run):
    rot = load_run(stitched_rotated_run)
    assert rot.rot_k == 1
    assert np.array_equal(rot.pano(), load_run(stitched_png_run).pano())


def test_missing_provenance_needs_paths(tmp_path, stitched_png_run):
    run = tmp_path / "old_run"
    shutil.copytree(stitched_png_run, run)
    rep = json.loads((run / "placement.json").read_text())
    prov = rep.pop("provenance")
    (run / "placement.json").write_text(json.dumps(rep))
    with pytest.raises(RunError) as e:
        load_run(run)
    assert "--tiles" in str(e.value) and "--ortho" in str(e.value)
    ctx = load_run(run, tiles_dir=prov["tiles_dir"], ortho_path=prov["ortho_path"])
    assert ctx.label.shape == load_run(stitched_png_run).label.shape


def test_missing_tiles_dir_message(tmp_path, stitched_png_run):
    with pytest.raises(RunError) as e:
        load_run(stitched_png_run, tiles_dir=tmp_path / "nope")
    assert "nope" in str(e.value)


def test_not_a_run_folder(tmp_path):
    with pytest.raises(RunError) as e:
        load_run(tmp_path)
    assert "placement.json" in str(e.value)


def test_measure_has_no_clahe(stitched_hsi_run):
    ctx = load_run(stitched_hsi_run)
    lo, hi = ctx.loader._b_lo, ctx.loader._b_hi
    cube = np.asarray(ctx.loader.cube(0), np.float64)
    img = cube[:, lo:hi, :].mean(axis=1)
    p1, p99 = np.percentile(img, (1, 99))
    expected = (np.clip((img - p1) / (p99 - p1 + 1e-12), 0, 1) * 255).astype(np.uint8)
    assert np.array_equal(ctx.loader.measure(0), expected)


def test_wavelengths_exposed(stitched_hsi_run, stitched_png_run):
    assert list(load_run(stitched_hsi_run).loader.wavelengths) == [450, 500, 550, 600, 650, 700]
    assert load_run(stitched_png_run).loader.wavelengths is None
