import os
import numpy as np
import cv2
import pytest

# loosened thresholds: the synthetic scene yields fewer SIFT inliers than real data
SYNTH_PARAMS = {"MIN_INLIERS": 12, "MIN_ANCHOR_INLIERS": 10}

TILE_H, TILE_W = 800, 650


def _scene(seed=0, H=1400, W=1100):
    """A SIFT-friendly synthetic painting: many high-contrast random shapes."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 30, np.uint8)
    for _ in range(700):
        c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        col = tuple(int(v) for v in rng.integers(40, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(img, c, int(rng.integers(6, 36)), col, -1, cv2.LINE_AA)
        else:
            c2 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
            cv2.line(img, c, c2, col, int(rng.integers(1, 5)), cv2.LINE_AA)
    return img


def _boxes(H, W):
    """2x2 grid of overlapping crops: name -> (y, x) top-left."""
    return {
        "tile_00": (0, 0),
        "tile_01": (0, W - TILE_W),
        "tile_02": (H - TILE_H, 0),
        "tile_03": (H - TILE_H, W - TILE_W),
    }


def write_png_fixture(root):
    """4 overlapping RGB PNG tiles cropped from one scene + the scene as ortho.

    Returns (tiles_dir, ortho_path)."""
    scene = _scene()
    H, W = scene.shape[:2]
    tiles_dir = root / "VIS"
    tiles_dir.mkdir(parents=True)
    for name, (y, x) in _boxes(H, W).items():
        crop = scene[y:y + TILE_H, x:x + TILE_W]
        cv2.imwrite(str(tiles_dir / f"{name}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    ortho_path = root / "ortho.png"
    cv2.imwrite(str(ortho_path), cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
    return tiles_dir, ortho_path


@pytest.fixture
def synthetic_modality(tmp_path):
    """4 overlapping RGB tiles cut from one scene + the scene as the ortho.

    Tiles are crops, so they overlap pairwise AND match the ortho strongly."""
    tiles_dir, ortho_path = write_png_fixture(tmp_path)
    return dict(tiles_dir=tiles_dir, ortho_path=ortho_path, out_dir=tmp_path / "out")


@pytest.fixture(scope="session")
def stitched_png_run(tmp_path_factory):
    """A finished stitch of the synthetic PNG scene; returns its output folder."""
    import stitcher
    root = tmp_path_factory.mktemp("png_run")
    tiles_dir, ortho_path = write_png_fixture(root)
    out = root / "out"
    stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "VIS", params=SYNTH_PARAMS)
    return out
