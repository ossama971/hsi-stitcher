# Stitching Evaluation (`evaluate`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a separate `evaluate` command that scores any finished OrthoStitch run with six metrics (M1–M6), 20 automatic landmarks, an optional manual landmark tool, paper figures and a summary table, without changing any stitch output.

**Architecture:** `evaluate` rebuilds a run's geometry from `placement.json` (via the existing `stitcher.build_maps`), then runs independent metric modules: overlap alignment (`eval_overlap`), ortho landmarks and similarity (`eval_ortho`), and losslessness and seam visibility (`eval_spectra`). Figures come from `eval_figures`. The stitcher gains only a provenance block, a shared float-coordinate helper and an opt-in `--evaluate` hook. The landmark tool is a pure-Python session model with a thin PyQt6 view.

**Tech Stack:** Python 3.11, numpy, OpenCV, scipy, tifffile, matplotlib (figures only), PyQt6, pytest.

**Spec:** `docs/specs/2026-11-29-evaluation-design.md`. Read it with this plan; section numbers (§) refer to it.

**Prerequisite (user):** the Inmaculada and Croke HSI tiles and orthos must be local (iCloud offloaded ~6.2 GB). Only Task 9 needs real data; Tasks 1–8 run on synthetic fixtures.

**Branch:** work on `feature/evaluation`, not `main`.

## Global Constraints

- Stitch outputs stay bit-identical to today's: `build_maps` must produce the same rounded maps after refactoring (Task 1 test).
- `--evaluate` and the GUI checkbox default to **off**. An exception inside evaluation is caught and logged and never fails a stitch.
- Ground truth never reuses the pipeline's SIFT/RANSAC correspondences (spec anti-goals).
- Starting values, tuned once on the three HSI artworks in Task 9 and then frozen: M1 patch 48, stride 24, min std 8 (0–255 scale), min phaseCorrelate response 0.15, max |shift| 12 px. M2: 20 landmarks, template 41×41 ortho px, search ±max(30 px, 3 % of ortho long side), min NCC 0.5, ambiguity ratio 0.9 with a 5 px exclusion zone. M3: 64 bins, 10 % pixel sample.
- Ortho working long side clamped to [2000, 8000]. Orthos are read only through `ortho.load_ortho`.
- Distances are reported in pano px and % of pano diagonal. mm only from `--mm-per-px` or `evaluation/scale.json`; there is no painting-size flag.
- All randomness seeded (`np.random.default_rng(0)`), so results are reproducible.
- New modules live flat in `src/` and import siblings by flat name (`import stitcher`), like the existing code. Add each to `hiddenimports` in `orthostitch.spec`.
- Commit messages carry no Claude/Anthropic attribution (user rule).

## Review Focus

1. **Old run folder** (no `provenance` block) evaluated without `--tiles/--ortho`: expect a clear error naming both flags, not a `KeyError`. Test in Task 2.
2. **Rotated panorama** (`rotation_k ≠ 0`, when the ortho is sideways, as Pedro José's TIF is): M4 must still find 0 mismatches and M2 must stay small. Test in Tasks 2 and 5 using a fixture whose ortho is `rot90(scene)`.
3. **Too few acceptable landmarks** (dark or low-texture painting): fewer than 20 accepted must be reported (`n_accepted < 20`), with no crash and no padding with weak points. Test in Task 5.
4. **Stale `landmarks.json`** saved at a different ortho working scale: `ortho_xy` must be rescaled, not reused raw. Test in Task 5.
5. **Evaluation failure during `stitch(..., evaluate=True)`**: the stitch still returns its report and writes all outputs. Test in Task 7.

---

### Task 1: Shared float source coordinates and run provenance

**Files:**
- Modify: `src/stitcher.py` (`build_maps` ~L471–511, `stitch` ~L661–794, `main` ~L797)
- Test: `tests/test_provenance.py`

**Interfaces:**
- Produces: `stitcher.tile_source_coords(Ht: np.ndarray, k: np.ndarray, g: Geom, box: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]`. `box = (by0, by1, bx0, bx1)` in canvas px. Returns `(sx, sy)` float64 arrays of shape `(by1-by0, bx1-bx0)` holding continuous sensor coords. `build_maps` calls it and applies `np.rint` exactly as before.
- Produces: `placement.json["provenance"]` with keys `tiles_dir, ortho_path, artwork, params, stage_seconds ({"1": float, …, "6": float}), total_seconds, peak_rss_mb (float | None), orthostitch_version (str), date (ISO 8601)`.
- Produces: `stitcher.stitch(..., evaluate: bool = False)` (the hook body comes in Task 7; here only the parameter and CLI flag `--evaluate`).

- [ ] **Step 0: Capture the golden value BEFORE editing `stitcher.py`.** Run `build_maps` on the fixed input below and print `hashlib.sha256(label.tobytes() + b"".join(ix.tobytes() + iy.tobytes() for *_, ix, iy in maps)).hexdigest()`. Paste the digest into the test as `GOLDEN`.

- [ ] **Step 1: Write the failing tests**

```python
HS = [np.eye(3), np.array([[0.99, 0.02, 300.], [-0.02, 0.99, 5.], [1e-6, 0, 1]])]
K = np.array([0.0235, -0.0031]); G = stitcher.Geom.from_shape(512, 512)
GOLDEN = "<sha256 from Step 0>"

def test_build_maps_bit_identical_after_refactor():
    label, maps, canvas, T = stitcher.build_maps(HS, K, (512, 512), G)
    assert _digest(label, maps) == GOLDEN

def test_tile_source_coords_rounds_to_build_maps():
    label, maps, canvas, T = stitcher.build_maps(HS, K, (512, 512), G)
    for t, (by0, by1, bx0, bx1, ix, iy) in enumerate(maps):
        sx, sy = stitcher.tile_source_coords(T @ HS[t], K, G, (by0, by1, bx0, bx1))
        assert np.array_equal(ix, np.rint(sx).astype(np.int32))
        assert np.array_equal(iy, np.rint(sy).astype(np.int32))

def test_provenance_block_written(stitched_png_run):
    prov = json.loads((stitched_png_run / "placement.json").read_text())["provenance"]
    assert set(prov) >= {"tiles_dir", "ortho_path", "artwork", "params", "stage_seconds",
                         "total_seconds", "peak_rss_mb", "orthostitch_version", "date"}
    assert set(prov["stage_seconds"]) == {"1", "2", "3", "4", "5", "6"}
    assert Path(prov["tiles_dir"]).is_dir() and Path(prov["ortho_path"]).is_file()
```

Add the module-scoped fixture `stitched_png_run` to `tests/conftest.py`. It stitches the existing synthetic PNG scene with `params={"MIN_INLIERS": 12, "MIN_ANCHOR_INLIERS": 10}` into a `tmp_path_factory` dir and returns the out dir. Tasks 2–7 reuse it.

- [ ] **Step 2: Run to verify failure:** `python -m pytest tests/test_provenance.py -v`. Expected: FAIL (`tile_source_coords` / `provenance` missing).
- [ ] **Step 3: Implement.**
  - Extract the canvas→ideal→`distort_pts` block of `build_maps` into `tile_source_coords`.
  - Record per-stage seconds in the existing `step()` closure.
  - Peak RSS via `resource.getrusage(RUSAGE_SELF).ru_maxrss`: bytes on macOS, KiB on Linux; `None` if `resource` is unavailable (Windows).
  - Version: `git describe --always --dirty` run in `src/`, falling back to `"unknown"`.
  - `main()` gets `--evaluate` (store_true), passed to `stitch`.
- [ ] **Step 4: Run all tests:** `python -m pytest tests/ -v`. Expected: all PASS, including the existing 12.
- [ ] **Step 5: Commit** `feat(stitcher): float source-coordinate helper and run provenance`.

### Task 2: Synthetic fixtures and run loading (`eval_context`)

**Files:**
- Modify: `tests/conftest.py`
- Modify: `src/modality.py` (add a `measure` method to both loaders)
- Create: `src/eval_context.py`
- Test: `tests/test_eval_context.py`

**Interfaces:**
- Consumes: Task 1 (`provenance`, `tile_source_coords`).
- Produces: fixtures `stitched_png_run` (Task 1), `stitched_hsi_run`, `stitched_rotated_run`, `stitched_shifted_run`.
  - `stitched_hsi_run`: the same 2×2 crops written as 6-band float32 ENVI BIL with `envi_io.write_bil`. Bands = R, G, B, (R+G)/2, 0.7·B, mean, scaled to [0, 1]. Scene noise σ = 0.005 is added before cropping. Wavelengths 450, 500, 550, 600, 650, 700 nm.
  - `stitched_rotated_run`: the PNG scene with `ortho = rot90(scene)`, which makes `rotation_k ≠ 0`.
  - `stitched_shifted_run`: `stitcher.normalize_scale` is wrapped (via `pytest.MonkeyPatch.context()`, since the fixture is module-scoped) to left-compose a +2 px x-translation onto tile index 1's homography. The mosaic really renders that tile 2 px off. The fixture returns `(out_dir, 1)`.
  - Shared helper `write_hsi_fixture(dir: Path, gains: dict[int, float] | None = None) -> tuple[Path, Path]` returns `(tiles_dir, ortho_path)`. `gains` multiplies a tile's cube before writing; Task 3 uses it.
- Produces: `loader.measure(i) -> np.ndarray` (uint8, full-res, 1–99 % stretch, **no CLAHE**). HSI: mean of `REG_BAND_RANGE`. Photo: luminance.
- Produces: `loader.wavelengths -> np.ndarray | None` (nm for ENVI, `None` for photos).
- Produces: in `eval_context.py`:

```python
class RunError(Exception): ...

@dataclass
class RunContext:
    out_dir: Path; report: dict; name: str; tiles_dir: Path; ortho_path: Path
    loader: object; g: "stitcher.Geom"; k: np.ndarray
    Hc: list            # tile -> canvas homographies, pre-rotation (T' @ H)
    label: np.ndarray   # (H, W) int16, pre-rotation, -1 = hole
    tile_maps: list     # as stitcher.build_maps
    rot_k: int
    def pano(self) -> np.ndarray       # written mosaic, (H, bands, W), PRE-rotation view; BIL = memmap
    def rgb(self) -> np.ndarray        # <name>_pano_rgb.png as RGB uint8, POST-rotation
    def label_post(self) -> np.ndarray # label rotated by rot_k (matches rgb)

def load_run(out_dir, tiles_dir=None, ortho_path=None) -> RunContext
```

- [ ] **Step 1: Write failing tests:**
  - `test_load_run_reproduces_canvas` (canvas shape == `canvas_before_rotation[::-1]`; `T'` is identity);
  - `test_pano_preimage_matches_label_shape` for the PNG, HSI and rotated runs;
  - `test_missing_provenance_needs_paths`: delete `provenance` from a copy of `placement.json`; `load_run` raises `RunError` whose message contains `--tiles` and `--ortho`; it succeeds when both are passed;
  - `test_missing_tiles_dir_message`: `RunError` names the missing path;
  - `test_measure_has_no_clahe`: `measure(i)` equals the plain 1–99 % stretch of the band mean, computed in the test.
- [ ] **Step 2: Run:** `python -m pytest tests/test_eval_context.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `modality.*.measure` and `eval_context.load_run`.
  - `load_run` asserts the rebuilt canvas equals `canvas_before_rotation` and raises `RunError` otherwise.
  - The pano file is `<name>_pano.bil` (via `envi_io.open_bil`) or `<name>_pano.tif` (via `tifffile`, converted to `(H, C, W)`).
  - Un-rotate with `np.rot90(pano, -rot_k, axes=(0, 2))`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): run loader and synthetic evaluation fixtures`.

### Task 3: M4 losslessness and M5 seam visibility (`eval_spectra`)

**Files:**
- Create: `src/eval_spectra.py`
- Test: `tests/test_eval_spectra.py`

**Interfaces:**
- Consumes: `RunContext` (Task 2).
- Produces: `lossless_exhaustive(ctx) -> dict` with keys `pixels_checked, mismatches, bands, dtype_disk, dtype_source, bit_exact`. Compares `src.astype(pano.dtype)` with `pano` for every owned pixel, tile by tile, vectorised.
- Produces: `seam_visibility(ctx, max_pairs=200_000) -> dict` with keys `n_seam_pairs, median_ratio, per_band: list[{band, wavelength_nm|None, seam_step, texture, ratio}]`.
  - Seam pairs: horizontal and vertical 4-neighbours with different labels, both ≥ 0.
  - Texture pairs: same label ≥ 0.
  - Each set is subsampled deterministically to `max_pairs`.
  - `ratio = seam_step / texture`, NaN when `texture == 0`.

- [ ] **Step 1: Write failing tests:**
  - `test_lossless_clean_runs` (PNG, HSI, rotated): `mismatches == 0`, `bit_exact`, `pixels_checked == (label >= 0).sum()`;
  - `test_lossless_detects_tamper`: copy the HSI run, open the BIL memmap `r+`, add 1e-3 to one owned pixel; `mismatches == 1`;
  - `test_seam_ratio_rises_with_gain`: an HSI run stitched from `write_hsi_fixture(dir, gains={0: 1.3})` has `median_ratio` ≥ 1.5 × the clean HSI run's;
  - `test_seam_excludes_holes`: no pair index touches `label == -1`.
- [ ] **Step 2: Run:** `python -m pytest tests/test_eval_spectra.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** both functions. Wavelengths come from `loader.wavelengths`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): exhaustive losslessness check and per-band seam visibility`.

### Task 4: M1 overlap alignment (`eval_overlap`)

**Files:**
- Create: `src/eval_overlap.py`
- Test: `tests/test_eval_overlap.py`

**Interfaces:**
- Consumes: `RunContext`, `loader.measure`, `stitcher.tile_source_coords`.
- Produces: `overlap_alignment(ctx, patch=48, stride=24, min_std=8.0, min_response=0.15, max_shift=12.0) -> dict` with keys:
  - `per_pair: {"<nameA>-<nameB>": {n_patches, n_failed, median_px, rms_px, p95_px}}`;
  - `global: {n_patches, n_failed, median_px, rms_px, p95_px}`;
  - `points: list[(cx, cy, mag_px)]`, patch centres in pre-rotation canvas px, for the heat-map.

- [ ] **Step 1: Write failing tests:**
  - `test_clean_overlaps_near_zero` (PNG and HSI runs): `global.median_px < 0.25`;
  - `test_detects_injected_shift` (shifted run): every pair containing the shifted tile has `median_px` within 2.0 ± 0.5, and every other pair has `median_px < 0.5`;
  - `test_untextured_patches_skipped`: a constant-measure monkeypatch yields `n_patches == 0` with no exception.
- [ ] **Step 2: Run:** `python -m pytest tests/test_eval_overlap.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** For each tile pair with intersecting boxes:
  1. Render both `measure` images into the intersection with `cv2.remap(INTER_LINEAR)` from `tile_source_coords` (float32 maps).
  2. Valid where `0 ≤ sx ≤ w−1` and `0 ≤ sy ≤ h−1` for both tiles.
  3. Tile the region into patches and run `cv2.phaseCorrelate(a, b, window=cv2.createHanningWindow((patch, patch), cv2.CV_32F))`.
  4. Responses below `min_response` or with |shift| ≥ `max_shift` count as `n_failed`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): dense overlap alignment metric independent of SIFT`.

### Task 5: Ortho frame, automatic landmarks, TRE and similarity (`eval_ortho`)

**Files:**
- Create: `src/eval_ortho.py`
- Test: `tests/test_eval_ortho.py`

**Interfaces:**
- Consumes: `RunContext` (`rgb()`, `label_post()`), `ortho.load_ortho`, `report["pano_to_ortho_H"]`.
- Produces:

```python
@dataclass
class OrthoFrame:
    gray: np.ndarray        # ortho at working scale, uint8
    long_side: int          # actual long side of gray
    H: np.ndarray           # post-rotation pano px -> working-ortho px
    def scale_at(self, p) -> float   # sqrt|det J_H(p)|, ortho px per pano px

def ortho_frame(ctx) -> OrthoFrame
def grid_cells(mask: np.ndarray, n: int = 20) -> list[tuple[int, int, int, int]]   # 5x4 (4x5 if portrait) over mask bbox
def match_landmark(pano_gray, of: OrthoFrame, p, template=41, min_ncc=0.5, ambiguity=0.9) -> tuple[np.ndarray | None, float]
def auto_landmarks(ctx, of: OrthoFrame, n: int = 20) -> list[dict]
    # each: {"id", "pano_xy", "ortho_xy" | None, "ncc", "accepted", "source": "auto", "cell"}
def tre(ctx, of: OrthoFrame, landmarks: list[dict]) -> dict
    # n_total, n_accepted, mean_px, sd_px, median_px, max_px, mean_pct_diag, sd_pct_diag,
    # per_landmark: [{id, tre_px, tile}]   (tile = label_post owner at pano_xy)
def save_landmarks(path, landmarks, of: OrthoFrame, source: str) -> None   # stores of.long_side
def load_landmarks(path, of: OrthoFrame) -> tuple[list[dict], str]         # rescales ortho_xy if long_side differs
def similarity(ctx, of: OrthoFrame, bins=64, frac=0.10) -> dict            # {"nmi", "ncc", "n_pixels"}
```

- [ ] **Step 1: Write failing tests:**
  - `test_auto_landmarks_spread_and_deterministic` (PNG run): 20 accepted; ≥ 15 distinct cells; two calls give identical results;
  - `test_tre_clean_small`: PNG and HSI runs have `mean_px < 1.0`; the rotated run has `mean_px < 1.0`;
  - `test_tre_flags_shifted_tile`: in the shifted run, the mean `tre_px` of landmarks with `tile == 1` exceeds the mean of the others by > 1.0;
  - `test_few_landmarks_reported`: patch `cv2.goodFeaturesToTrack` to return 5 candidates; `n_accepted ≤ 5`, `n_total ≤ 5`, no exception;
  - `test_landmarks_rescaled_on_load`: save at `long_side = L`, load with an `OrthoFrame` of `long_side = 2L`; `ortho_xy` doubles;
  - `test_similarity_drops_when_misaligned`: NMI with an `OrthoFrame` copy whose `H` is left-composed with a 20 px translation < NMI with the original frame.
- [ ] **Step 2: Run:** `python -m pytest tests/test_eval_ortho.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Working scale (§4 M2):** `s0 = scale_at(centre)` of `pano_to_ortho_H` on the 2000-px ortho; `L = clip(round(L2000_actual / s0), 2000, 8000)`; reload with `load_ortho(path, L)`; `H = diag(r, r, 1) @ pano_to_ortho_H` with `r = new_width / width_2000` (actual decoded sizes).
  - **Candidates:** `goodFeaturesToTrack(maxCorners=2000, qualityLevel=0.01, minDistance=10)` on `rgb()`→gray. Mask is `label_post() >= 0`, eroded by `max(template, 20)` px.
  - **Selection:** per cell, take the first candidate (in the strongest-first order `goodFeaturesToTrack` returns) whose match is accepted. If a cell yields none, fill from the best unused accepted candidates globally, up to `n`. Never accept below `min_ncc`.
  - **Matching:** warp a `template`-sized patch around p into the ortho frame with `H`, then `matchTemplate(TM_CCOEFF_NORMED)` inside the search window. Sub-pixel by 2-D quadratic fit on the 3×3 peak neighbourhood. Ambiguity uses the second peak outside a 5 px radius.
  - **TRE:** ortho-px error ÷ `scale_at(p)` → pano px; % diag = px / hypot(pano W, H) × 100.
  - **Similarity:** pano gray warped into the ortho frame (`warpPerspective`, bilinear), valid mask from the warped label ≥ 0; NMI = (H(A)+H(B))/H(A,B) on a seeded 10 % sample; NCC on the same sample.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): automatic landmarks, ortho TRE and similarity`.

### Task 6: Figures (`eval_figures`)

**Files:**
- Create: `src/eval_figures.py`
- Modify: `requirements.txt` (add `matplotlib`)
- Test: `tests/test_eval_figures.py`

**Interfaces:**
- Consumes: `RunContext`, `OrthoFrame`, `overlap_alignment(...)` → `m1`, `auto_landmarks`/`load_landmarks` → `landmarks`, `tre(...)` → `m2`, `seam_visibility(...)` → `m5`.
- Produces: `make_figures(ctx, of, m1, landmarks, m2, m5, out_dir: Path) -> list[Path]`. It writes exactly these files: `landmarks.png, tre_vectors.png, overlap_error_map.png, ortho_checkerboard.png, ortho_curtain.png, seam_crops.png, seam_visibility.png`.
  - Curtain: left part ortho, right part pano, at split positions 0.25 / 0.5 / 0.75, in a 1×3 panel.
  - Checkerboard: 8×8 squares over the painted area.
  - Error vectors: magnified ×20, with the factor printed in the caption.
  - Seam crops: worst / median / best pair by M1 `median_px`.
  - Seam visibility: x is wavelength (nm) for HSI, channel for photos; dashed line at ratio = 1.
  - matplotlib uses the `Agg` backend, 200 dpi.

- [ ] **Step 1: Write failing test:** `test_all_figures_written` (PNG and HSI runs). All 7 files exist, are non-empty, and are readable by `cv2.imread`.
- [ ] **Step 2: Run:** `python -m pytest tests/test_eval_figures.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `make_figures`.**
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): paper figures`.

### Task 7: `evaluate` command, summary table and stitch hook

**Files:**
- Create: `src/evaluate.py`
- Modify: `src/stitcher.py` (the `evaluate=True` hook at the end of `stitch`)
- Test: `tests/test_evaluate_cli.py`

**Interfaces:**
- Consumes: Tasks 2–6.
- Produces:

```python
def run(out_dir, tiles_dir=None, ortho_path=None, landmarks="keep", n_landmarks=20,
        mm_per_px=None, figures=True) -> dict
    # landmarks: "keep" (use evaluation/landmarks.json if source manual|mixed, else auto-pick)
    #            | "auto" (force re-pick) | path to a landmarks.json
def resolve_scale(out_dir, mm_per_px=None) -> float | None   # arg > evaluation/scale.json > None
def flatten(metrics: dict) -> dict                           # one flat CSV row
def summarize(run_dirs, out_csv) -> tuple[Path, Path]        # writes out_csv and out_csv.with_suffix(".tex")
def main(argv=None) -> int
```

- `metrics.json` top-level keys: `run` (M6: tiles, anchored, hole %, k1/k2, internal pair RMS labelled `internal_pair_rms_px`, provenance timings and memory), `M1`, `M2`, `M3`, `M4`, `M5`, `landmark_source`, `mm_per_px`, `config` (every threshold used).
- When `mm_per_px` is known, M1 and M2 also gain `*_mm` fields.
- Output dir: `OUT_DIR/evaluation/` with `metrics.json`, `metrics.csv`, `landmarks.json` and `figures/`.
- CLI as §2: `--run`, `--tiles`, `--ortho`, `--landmarks`, `--n-landmarks`, `--mm-per-px`, `--no-figures`; and `--summarize RUN... --out table.csv`.

- [ ] **Step 1: Write failing tests:**
  - `test_cli_writes_outputs` (PNG run): exit 0; `metrics.json` has all keys above; `metrics.csv` has one data row;
  - `test_manual_landmarks_respected`: write a `landmarks.json` with `source: "manual"` and 6 points; `run(... landmarks="keep")` reports `landmark_source == "manual"` and `M2.n_total == 6`;
  - `test_scale_precedence`: `scale.json` 0.5, arg 0.25 → 0.25; no arg → 0.5; neither → `None` and empty mm columns;
  - `test_summarize_two_runs`: CSV with 2 rows, plus a `.tex` containing `\begin{tabular}`;
  - `test_stitch_evaluate_hook`: `stitch(..., evaluate=True)` creates `evaluation/metrics.json`;
  - `test_stitch_survives_evaluation_error`: monkeypatch `evaluate.run` to raise; `stitch(..., evaluate=True)` still returns its report, all stitch outputs exist, and stdout contains `evaluation failed`.
- [ ] **Step 2: Run:** `python -m pytest tests/test_evaluate_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `evaluate.py` and the hook: inside `stitch`, after `placement.json` is written, `import evaluate` lazily and wrap it in `try/except Exception` that prints the traceback.
- [ ] **Step 4: Run the full suite:** `python -m pytest tests/ -v`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(evaluate): evaluate command, summary table and opt-in stitch hook`.

### Task 8: Landmark tool and GUI integration

**Files:**
- Create: `src/landmarks_tool.py`
- Modify: `src/gui.py` (`Worker.__init__/run` ~L329–346; `_inputs_card` button row ~L454–465; `_on_done` ~L560)
- Modify: `orthostitch.spec` (`hiddenimports` ~L60: add `evaluate, eval_context, eval_overlap, eval_ortho, eval_spectra, eval_figures, landmarks_tool`)
- Test: `tests/test_landmarks_tool.py`

**Interfaces:**
- Consumes: `eval_ortho.ortho_frame / auto_landmarks / save_landmarks / load_landmarks / tre`, `evaluate.run`, `gui.ImageViewer`.
- Produces:

```python
class LandmarkSession:                      # pure Python, no Qt
    def __init__(self, out_dir): ...        # loads landmarks.json or auto-picks
    landmarks: list[dict]; source: str      # "auto" | "mixed" | "manual"
    def add(self, pano_xy, ortho_xy) -> int
    def move(self, lid, pano_xy=None, ortho_xy=None) -> None
    def delete(self, lid) -> None
    def repick(self) -> None                # back to auto, clears edits
    def current_tre(self, lid) -> float | None
    def set_scale(self, p1, p2, distance_cm) -> float   # writes evaluation/scale.json {"mm_per_px": …}
    def save(self) -> Path                  # source: no edits -> "auto"; every point added/edited -> "manual"; else "mixed"
class LandmarkWindow(QWidget): ...           # two ImageViewers, numbered overlays, toolbar: Auto-pick again, Set scale, Save & re-evaluate
def main(argv=None) -> int                  # python src/landmarks_tool.py --run OUT_DIR
```

- In the GUI:
  - a checkbox **"Evaluate after stitching"** (unchecked) next to `Advanced…`, passed through `Worker` to `stitch(evaluate=…)`;
  - a button **"Edit landmarks…"**, enabled in `_on_done`, opening `LandmarkWindow(self._out_dir)`.
- The window's "Save & re-evaluate" runs `evaluate.run(out_dir)` in a `QThread` and shows `M2 mean ± sd px (n accepted)` in its status bar.

- [ ] **Step 1: Write failing tests** for `LandmarkSession` on the PNG run:
  - `test_session_source_transitions`: no edits → `auto`; move one → `mixed`; after `repick()`, delete all and add 3 → `manual`;
  - `test_session_set_scale`: two points 100 px apart at 10 cm → `mm_per_px == 1.0`, and `scale.json` is written;
  - `test_window_smoke`: under `QT_QPA_PLATFORM=offscreen`, `LandmarkWindow` constructs and closes.
- [ ] **Step 2: Run:** `QT_QPA_PLATFORM=offscreen python -m pytest tests/test_landmarks_tool.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the session, the window and the GUI wiring.
- [ ] **Step 4: Run the full suite** with `QT_QPA_PLATFORM=offscreen`. Expected: all PASS.
- [ ] **Step 5: Manual check:**
  1. Launch `python src/gui.py`, tick "Evaluate after stitching", stitch the synthetic scene, then open "Edit landmarks…".
  2. Move one point and Save & re-evaluate. The status shows a new TRE and `landmarks.json` says `mixed`.
- [ ] **Step 6: Commit** `feat(evaluate): landmark review tool and GUI hooks`.

### Task 9: Real-data run, threshold freeze and results note

Requires the offloaded data restored (prerequisite above). No new code is planned. Code changes here are threshold values only.

- [ ] **Step 1:** Re-stitch with `--evaluate` into `../Runs/<date>/<artwork>/` (workspace root, outside the repo):
  - Pedro José (`Data/Medium/.../HSIVNIR/bil`, `pedro_ortoimagen-002.tif`);
  - Inmaculada (`Data/Medium/Inmaculada/HSIVNIR/bil`, `Imaculada_ortoimagen2-004.tif`);
  - Ramón Croke (`Data/Medium+/Retrato de Ramón Croke/HSIVNIR/bil`, `RC_ortoimagen.tif`).
  Expected: M4 `mismatches == 0` for all three.
- [ ] **Step 2:** Inspect the figures.
  - If M2 accepts < 15 landmarks on any artwork, or M1 fails > 30 % of patches, adjust only the starting values in Global Constraints, once, and re-run all three.
  - Record the final values in the spec's "Calls made" section.
- [ ] **Step 3:** `python src/evaluate.py --summarize ../Runs/<date>/* --out ../Reports/<date>_evaluation-results.csv`.
- [ ] **Step 4:** Write `../Reports/<date>_evaluation-results.md`: the table, the 3 most telling figures, per-artwork observations, and anything the PI questions (painting sizes, ortho accuracy) still block. Add it to `Reports/README.md`.
- [ ] **Step 5: Commit** `docs: evaluation results on Medium/Medium+ hyperspectral artworks` (threshold changes and the spec note; the `Reports/` folder is outside the repo).
