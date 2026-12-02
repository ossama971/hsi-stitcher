# Stitching Evaluation (`evaluate`) — Design

Date: 2026-11-29
Status: approved 2026-11-30. Implementation plan: `docs/plans/2026-11-30-evaluation.md`

## Intent

OrthoStitch is being prepared for publication. Its original contribution is
**lossless, ortho-anchored stitching of hyperspectral (many-channel) tiles**.
PTGui and similar tools stitch only 1- or 3-channel images. The supervisors
agreed on two additions before writing starts. This document covers the first:
**meaningful, quantifiable evaluation of the stitching**, with both numbers and
figures. The second, optional photometric correction, comes later. It will reuse
the seam-visibility metric defined here to show its effect.

The evaluation style takes cues from de Vries et al., *J. Cultural Heritage* 82
(2026) 23–33. They report landmark Target Registration Error (TRE) in px, mm and %
of the image diagonal, use mutual information as a similarity measure, and add
before/after visual comparisons. We don't copy their protocol. Their hand-picked
landmarks are replaced by automatically picked, independently matched landmarks,
with optional manual picking.

## Goals

1. A separate **`evaluate` command** that scores any finished OrthoStitch run
   folder and writes metrics (JSON + CSV) and paper-ready figures.
2. **Automatic landmarks by default.** 20 well-spread landmarks are picked and
   matched without any user input.
3. **Optional manual landmarks.** A built-in landmark tool lets a reviewer (the PI)
   inspect, move, delete or add landmark pairs. Saved landmarks override the
   automatic ones.
4. Metrics that hold up to review: ground truth that **doesn't reuse the
   pipeline's own SIFT matches**, which would be circular.
5. A **summary mode** that combines several evaluated runs into one table for the
   paper.
6. Works on every modality OrthoStitch supports. Hyperspectral is the primary
   target and the reference for all choices.

## Non-goals

- No comparison with the June prototypes (v1 homography / v2 selfcal / v3). The
  user says that history isn't comparable.
- No PTGui comparison, and no "cost of interpolation" experiment.
- No photometric correction (next design).
- No change to how the mosaic is computed. The stitch output must stay
  bit-identical to today's.
- `spectral_visualizer_front` is out of scope.

## Anti-goals (failure even if it "works")

- An evaluation step that alters, slows down by default, or can break a stitch.
- Ground truth derived from the same SIFT/RANSAC correspondences the stitcher
  optimised. That measures self-consistency, not accuracy.
- A default flow that needs a human to click anything.

## Constraints and facts from the code

- Run folder contents today: `<name>_pano.bil/.hdr` (HSI) or `<name>_pano.tif`
  (photo), `<name>_pano_rgb.png`, `seam_map.png`, `ortho_overlay.png`,
  `placement.json`.
- `placement.json` holds `homographies_T_H` (per tile, canvas frame, **before**
  rotation), `distortion_k1_k2`, `rotation_k`, `canvas_before_rotation`, and
  `pano_to_ortho_H`. That last one maps full-res **post-rotation** pano px to ortho
  px for an ortho loaded by `ortho.load_ortho(path, 2000)`. That loader's output
  size isn't exactly 2000: it picks a pyramid level and skips the resize within 25%.
- It does **not** record the tiles folder, the ortho path, the run parameters or
  timings. `evaluate` needs those.
- `stitcher.build_maps(Hs, k, shape, g)` re-derives canvas, ownership labels and
  rounded source maps from the stored homographies in well under a second for
  HSI. Passing `homographies_T_H` back in must reproduce
  `canvas_before_rotation` exactly. The builder asserts this.
- HSI canvases are at native tile resolution (scale normalisation), so 1 canvas
  px ≈ 1 HSI sensor px. Photographic canvases may be subsampled by
  `MAX_CANVAS_PX`, so canvas px ≠ sensor px there.
- Ortho TIFFs are 1–3 GB, pyramidal where available. Always read them through
  `ortho.load_ortho` at a bounded size, never at full resolution.
- Orthos carry no physical-resolution tags. The Pedro José ortho is RGBA,
  23957×32119 px (stored sideways), 8 pyramid levels, and includes bright
  background around the painting. So mm can't be inferred from the ortho's
  extent (see §6).
- **Data availability.** `Data/` lives on the iCloud-synced Desktop and the disk
  is 98 % full. iCloud has offloaded ("dataless") many files, including several
  `.bil` tiles and the Inmaculada and Croke orthos. Opening one blocks until it
  re-downloads, and a stalled run shows 0 % CPU. Real-data evaluation needs those
  files present locally. Pedro José's HSI tiles and ortho are local (4.0 GB).
  Inmaculada needs 4.2 GB back and Croke 2.0 GB. That fits in the 23 GB free,
  whereas all of `Data/` (29 GB) would not.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | Separate `evaluate` command on a finished run folder. Optional auto-run after a stitch. | Stitcher stays unchanged and fast. Old runs can be re-scored. Metrics are testable on their own. Costs one cheap rebuild of the pixel maps. |
| B | Compute metrics inside `stitch()` | Saves the rebuild. Slows every stitch, mixes measurement into the pipeline, can't re-score existing runs. |
| C | Paper-only scripts or notebooks | Fastest to write. Not part of the tool, so it can't be reproduced by reviewers or lab members. |

Landmarks: **built-in tool (chosen)** vs Fiji/ImageJ + CSV import. The built-in
tool can show both images side by side with zoom and pan, pre-load the automatic
landmarks, and save into the run folder. The user chose automatic landmarks by
default and manual picking only as an option.

## Design

### 1. Run provenance (small, additive change to `stitch()`)

`placement.json` gains a `"provenance"` block. Existing keys are unchanged, so
old runs stay readable:

```json
"provenance": {
  "tiles_dir": "...", "ortho_path": "...", "artwork": "...",
  "params": {<TUNABLE_PARAMS as used>},
  "stage_seconds": {"1": 6.4, ..., "6": 6.1}, "total_seconds": 27.2,
  "peak_rss_mb": 4137, "orthostitch_version": "<git describe or package version>",
  "date": "2026-11-29T23:03:00"
}
```

`evaluate` reads paths from here. CLI `--tiles` / `--ortho` override them, which
is required for older runs that lack the block. Peak RSS comes from
`resource.getrusage` (bytes on macOS, KiB on Linux; normalise). On Windows the
field is `null`.

### 2. Command line

```
python src/evaluate.py --run OUT_DIR [--tiles DIR] [--ortho PATH]
                       [--landmarks auto|FILE] [--n-landmarks 20]
                       [--mm-per-px X]
python src/evaluate.py --summarize RUN_DIR [RUN_DIR ...] --out table.csv
python src/stitcher.py ... --evaluate          # run evaluate after stitching
python src/landmarks_tool.py --run OUT_DIR     # optional manual review/edit
```

Default landmark behaviour:
- If `OUT_DIR/evaluation/landmarks.json` exists with `"source": "manual"` or
  `"mixed"`, use it.
- Otherwise auto-pick and write the file with `"source": "auto"`.
- `--landmarks auto` forces a re-pick.

The GUI gets an **"Evaluate after stitching"** checkbox (off by default) and an
**"Edit landmarks…"** button that opens the tool on the current output folder.

With `--evaluate` (or the checkbox), evaluation runs after all stitch outputs are
written. Any exception in it is caught and logged. A finished stitch is never
reported as failed because evaluation failed.

### 3. Outputs

```
OUT_DIR/evaluation/
  metrics.json        all metrics + config + landmark source
  metrics.csv         one row, flat (for --summarize)
  landmarks.json      [{id, pano_xy, ortho_xy, ncc, source}], ortho scale info
  figures/
    landmarks.png         pano and ortho side by side, numbered points
    tre_vectors.png       pano with magnified error vectors at each landmark
    overlap_error_map.png overlap misregistration heat-map on the pano
    ortho_checkerboard.png pano warped onto ortho, checkerboard composite
    ortho_curtain.png     static "curtain": left half ortho / right half pano,
                          at 3 split positions
    seam_crops.png        zoomed crops at the seams of the tile pairs with the
                          worst / median / best M1 median shift
    seam_visibility.png   seam step vs wavelength (HSI) or channel (photo)
```

### 4. Metrics

All distances are reported in **pano px**, in **% of the pano diagonal** (de Vries
normalisation, comparable across paintings) and in **mm** when a physical scale
is given (see §6).

**M1. Overlap registration accuracy (internal, independent of SIFT).**
- For each overlapping tile pair, find the canvas region where both tiles are
  valid, using the **continuous** (unrounded) inverse maps.
- Render each tile's grayscale measurement image into that region with
  bilinear `cv2.remap`. This is measurement only and never touches the output.
  The measurement image is:
  - HSI: mean of 500–900 nm, 1–99 % stretch, **no CLAHE**;
  - photo: luminance.
- Tile the region into patches of 48×48 canvas px, stride 24, for every
  modality. Keep a patch only if both tiles are valid over the whole patch and
  it is textured (std of the 0–255 measurement image ≥ 8 in both renders;
  starting value).
- Estimate each patch's residual shift with `cv2.phaseCorrelate` and a Hanning
  window. Keep shifts with response ≥ 0.15 (starting value) and |shift| < 12 px.
  Larger values are treated as failed correlations and counted, not averaged.
- Report per pair: n patches, median, RMS and p95 shift magnitude. Globally:
  the same statistics pooled, plus the heat-map figure.
- This needs a helper that returns the float source coordinates. Factor it out
  of `build_maps` (which then rounds them), so the metric and the pipeline share
  one geometry path.
- The NN-rounding quantisation (≤ √2/2 px per tile) is stated analytically, not
  measured.

**M2. Ortho landmark TRE (absolute, independent ground truth).**
- *Ortho working scale.* Load the ortho with `load_ortho` at a long side that
  makes ortho px ≈ pano px (clamped to [2000, 8000]). Rescale `pano_to_ortho_H`
  from the 2000-px ortho to this one using the **actual** decoded sizes of both.
- *Grayscale pano.* `<name>_pano_rgb.png` (already on disk, post-rotation)
  converted to gray. The label map is rotated by `rotation_k` to match.
- *Auto-pick (default, 20 points).*
  1. Candidates are Shi–Tomasi corners (`cv2.goodFeaturesToTrack`) on the
     grayscale pano. This detector differs from the pipeline's SIFT/DoG.
  2. Restrict them to the painted area: label ≥ 0, eroded by a margin from holes
     and the canvas border.
  3. Spread them by laying a grid of 20 cells over the painted area's bounding
     box (5×4, or 4×5 if portrait) and keeping the best candidate per cell. If a
     cell yields no accepted match, try that cell's next candidates, then the
     global best unused candidates, up to 20 accepted.
- *Matching.*
  1. Predict each landmark's ortho position with the rescaled `pano_to_ortho_H`.
  2. Warp a patch around the landmark into the ortho frame with that homography
     (template 41×41 ortho px; starting value).
  3. Template-match it (`cv2.matchTemplate`, `TM_CCOEFF_NORMED`) inside a search
     window of ±max(30 px, 3 % of the ortho long side) around the prediction.
  4. Refine the peak to sub-pixel with a 2-D quadratic fit.
- *Acceptance.* A match is accepted when the peak NCC ≥ 0.5 and the
  second-best peak (outside a 5-px exclusion zone) is ≤ 0.9 × the best. That
  rejects repetitive-texture ambiguity.
- *Metric.* TRE_i = ‖H(p_i) − q_i‖ in ortho px, converted to pano px through the
  local scale of H at p_i. Report mean ± sd, median, max, n accepted, and the
  landmark source.
- *Why it's independent.* Both the landmark locations and the correspondences
  come from a different detector and a different matching principle than the
  pipeline. TRE therefore measures how accurately the delivered mosaic overlays
  the ortho via the delivered `pano_to_ortho_H`, which is what downstream
  co-registration uses.

**M3. Pano–ortho similarity.**
- Normalised mutual information (NMI, 64-bin joint histogram on a random 10 %
  pixel sample inside the valid overlap) and global NCC between the pano and the
  ortho in the ortho frame.
- Absolute values are hard to interpret on their own. This metric is for
  **comparing runs of the same artwork** (e.g. parameter settings, and later
  photometric correction on/off), and is labelled that way.

**M4. Losslessness (exhaustive).**
1. Read the **written** mosaic back from disk (BIL memmap or TIFF).
2. Rebuild the rounded maps and labels in the pre-rotation canvas frame, and
   view the read-back mosaic un-rotated (`np.rot90(pano, -rotation_k, axes=(0, 2))`;
   the BIL memmap stays lazy).
3. Check that every owned pixel's full spectrum equals its source pixel
   bit-for-bit, tile by tile, vectorised.

Report: pixels checked, mismatches (must be 0), bands, and the dtype on disk vs
in the source. The in-pipeline 1000-sample check stays as it is.

**M5. Seam visibility (photometric baseline for the later feature).**
- A seam pixel pair is two 4-neighbours with different labels, both ≥ 0. Pairs
  touching holes (label −1) are excluded. Per band b:
  - seam step S_b = median |pano[a,b] − pano[c,b]| over seam pairs;
  - texture baseline T_b = the same statistic over adjacent pairs of the same tile.
- Report S_b, T_b, and the visibility ratio V_b = S_b / T_b, per band and as a
  median over bands.
- HSI values are reflectance, so S_b is also a reflectance step.
- V ≈ 1 means the seams are statistically invisible. Expect V > 1 today: the
  recon on Pedro José showed tile gains differing by up to ~30 %.

**M6. Run facts.** Tiles, tiles anchored to the ortho, hole %, k1/k2, the
pipeline's own pair RMS (labelled "internal"), stage timings and peak memory
(from provenance).

### 5. Landmark tool (`src/landmarks_tool.py`, PyQt6)

- **Layout:** two synchronised-zoom viewers, the pano (pseudo-RGB preview) on the
  left and the ortho at working scale on the right. Reuse `gui.ImageViewer` /
  `_GraphicsView`.
- **On open:** load `evaluation/landmarks.json`, running auto-pick if it is
  missing, and draw numbered pairs. Red marks rejected candidates, green marks
  accepted pairs.
- **Actions:**
  - click pano then ortho to add a pair;
  - drag to move;
  - Delete key removes a pair;
  - "Auto-pick again";
  - "Save" writes `landmarks.json` with `source` set to `manual` (all edited)
    or `mixed`;
  - "Set scale" (optional, once per artwork): click two points on the pano a
    known distance apart (e.g. the canvas width), type the distance in cm, and
    save `mm_per_px` to `evaluation/scale.json` (see §6).
- `landmarks.json` records the ortho working long side it was made at. When a
  later evaluation uses a different ortho scale, `ortho_xy` is rescaled.
- **Live readout:** the current pair's TRE.
- The tool never edits mosaic outputs.

### 6. Physical scale (mm)

Primary units are pano px and % of diagonal. mm is optional, documented as
order-of-magnitude (the same caveat as de Vries §2), and needs a scale per
artwork. In order of precedence:
1. `--mm-per-px X`;
2. `evaluation/scale.json`, written by the landmark tool's "Set scale";
3. otherwise the mm columns are empty.

No automatic derivation. The orthos have no resolution tags, and both the tiles
and the ortho include frame or background, so neither extent equals the painting
size. Known size for reference: Inmaculada 159 × 106 cm unframed (technical
sheet).

There is deliberately no flag that derives mm from a painting size.

### 7. Summary mode

`--summarize` reads each run's `evaluation/metrics.csv` and writes one table, one
row per run: artwork, modality, bands, tiles, anchored, M1 median/RMS/p95,
M2 mean ± sd (px, % diag, mm), M3 NMI, M4 mismatches, M5 median V, runtime,
memory. It also writes a LaTeX version.

### 8. Testing

Use the existing synthetic fixture (tiles cropped from one scene, ortho = scene),
where the true geometry is known. Add a second fixture: the same crops written as
small ENVI BIL cubes (e.g. 6 bands with per-band scaling) via `envi_io.write_bil`,
so the HSI path (BIL read-back, per-band M5) is tested too.
- M1 ≈ 0 and M2 ≈ 0 px on a clean stitch (within sub-pixel tolerance).
- *Injected error.* Monkeypatch `stitcher.normalize_scale` so its result shifts
  one tile by a known +2 px, then stitch and evaluate. The pano is really
  rendered with the error, so M4 still passes. Check that:
  - M1 on that tile's pairs reports ≈ 2 px (±0.5);
  - M1 on other pairs stays ≈ 0;
  - M2 is larger for landmarks inside that tile's region than elsewhere.
- M4 reports 0 mismatches on a clean run, and >0 when one pixel of the written
  pano file is altered.
- M5: scale one synthetic tile by 1.3 before stitching, so V rises clearly above
  the unscaled run's.
- Auto-pick returns 20 spread points (at least one per grid cell where possible)
  and is deterministic (fixed seeds, no time-based RNG).
- Provenance block present. An old-format `placement.json` plus `--tiles/--ortho`
  still evaluates.
- Real-data checks (not unit tests): run on Pedro José, Inmaculada and Ramón
  Croke HSI. Record results in a short results note.

## Calls made by Claude (open to correction)

- Frame-straightness metric dropped. Ortho TRE already captures global bending.
- Measurement image has no CLAHE. de Vries found CLAHE adds noise for
  intensity-based measures.
- Photo modalities are supported, but every threshold is tuned for HSI first.
- Landmark acceptance thresholds and patch sizes were starting values, tuned once
  on the three HSI artworks (2026-12-02) and now frozen for the paper:
  - **Landmark NCC gate 0.6** (raised from 0.5). At 0.5, Inmaculada accepted one
    false match (NCC 0.516, 28.7 px error, background texture). 0.6 removes it and
    keeps 20/20 landmarks on all three artworks; 0.7 changes nothing further.
  - Ambiguity 0.9 and template 41 px unchanged.
  - M1 values unchanged (patch 48 px, stride 24, min std 8, response ≥ 0.15,
    |shift| < 12 px). Failed patches are 8.0 % / 1.8 % / 12.7 % on Pedro José /
    Inmaculada / Croke, under the 30 % trigger.
- M1 uses iterative phase correlation. A single windowed 48 px correlation is
  biased toward zero: it read a known 2 px shift as 1.17 px.
- `--evaluate` and the GUI checkbox default to off, so stitching speed is
  unchanged.
- mm is never derived automatically. It comes only from `--mm-per-px` or a
  one-time "Set scale" in the landmark tool.
- Builder check done by Claude reading as the builder (no separate reviewer
  agent). Its answers are folded in above: patch and template sizes,
  thresholds, rotation handling, hole exclusion, the HSI test fixture, the
  injected-error test, and evaluation failures never failing a stitch.

## Left to the builder

Module split inside `src/`, exact figure styling, CSV column names, LaTeX table
format, and how the GUI shows the summary (the log panel is enough).
