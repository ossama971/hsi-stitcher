import hashlib
import json
from pathlib import Path

import numpy as np

import stitcher

HS = [np.eye(3), np.array([[0.99, 0.02, 300.], [-0.02, 0.99, 5.], [1e-6, 0, 1]])]
K = np.array([0.0235, -0.0031])
G = stitcher.Geom.from_shape(512, 512)
# digest of build_maps(HS, K, (512, 512), G) captured BEFORE the refactor
GOLDEN = "f7967079428330204ef2ae3425a984033377bafeee54c9c6c709910252ca5867"


def _digest(label, maps):
    return hashlib.sha256(
        label.tobytes() + b"".join(ix.tobytes() + iy.tobytes() for *_, ix, iy in maps)
    ).hexdigest()


def test_build_maps_bit_identical_after_refactor():
    label, maps, canvas, T = stitcher.build_maps(HS, K, (512, 512), G)
    assert _digest(label, maps) == GOLDEN


def test_tile_source_coords_rounds_to_build_maps():
    label, maps, canvas, T = stitcher.build_maps(HS, K, (512, 512), G)
    for t, (by0, by1, bx0, bx1, ix, iy) in enumerate(maps):
        sx, sy = stitcher.tile_source_coords(T @ HS[t], K, G, (by0, by1, bx0, bx1))
        assert sx.shape == (by1 - by0, bx1 - bx0) and sx.dtype == np.float64
        assert np.array_equal(ix, np.rint(sx).astype(np.int32))
        assert np.array_equal(iy, np.rint(sy).astype(np.int32))


def test_provenance_block_written(stitched_png_run):
    prov = json.loads((stitched_png_run / "placement.json").read_text())["provenance"]
    assert set(prov) >= {"tiles_dir", "ortho_path", "artwork", "params", "stage_seconds",
                         "total_seconds", "peak_rss_mb", "orthostitch_version", "date"}
    assert set(prov["stage_seconds"]) == {"1", "2", "3", "4", "5", "6"}
    assert Path(prov["tiles_dir"]).is_dir() and Path(prov["ortho_path"]).is_file()
    assert prov["params"]["MIN_INLIERS"] == 12
    assert prov["peak_rss_mb"] is None or prov["peak_rss_mb"] > 0


def test_cli_accepts_evaluate_flag(monkeypatch):
    seen = {}
    monkeypatch.setattr(stitcher, "stitch", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr("sys.argv", ["stitcher.py", "--tiles", "t", "--ortho", "o",
                                     "--out", "d", "--name", "n", "--evaluate"])
    stitcher.main()
    assert seen.get("evaluate") is True
