import csv
import json
import shutil

import pytest

import evaluate
import stitcher
from eval_context import load_run
from eval_figures import FIGURES
from eval_ortho import auto_landmarks, ortho_frame, save_landmarks
from tests.conftest import SYNTH_PARAMS, write_png_fixture

TOP_KEYS = {"run", "M1", "M2", "M3", "M4", "M5", "landmark_source", "mm_per_px", "config"}


def _copy(src, tmp_path, name="run"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def test_cli_writes_outputs(tmp_path, stitched_png_run):
    run = _copy(stitched_png_run, tmp_path)
    assert evaluate.main(["--run", str(run)]) == 0
    ev = run / "evaluation"
    metrics = json.loads((ev / "metrics.json").read_text())
    assert set(metrics) >= TOP_KEYS
    assert metrics["M4"]["mismatches"] == 0 and metrics["landmark_source"] == "auto"
    assert metrics["run"]["internal_pair_rms_px"] == pytest.approx(
        json.loads((run / "placement.json").read_text())["global_rms_px"])
    rows = list(csv.DictReader((ev / "metrics.csv").open()))
    assert len(rows) == 1 and rows[0]["artwork"] == "VIS"
    assert sorted(p.name for p in (ev / "figures").iterdir()) == sorted(FIGURES)
    saved = json.loads((ev / "landmarks.json").read_text())
    assert saved["source"] == "auto" and len(saved["landmarks"]) >= 20


def test_manual_landmarks_respected(tmp_path, stitched_png_run):
    run = _copy(stitched_png_run, tmp_path)
    ctx = load_run(run)
    of = ortho_frame(ctx)
    six = [l for l in auto_landmarks(ctx, of) if l["accepted"]][:6]
    (run / "evaluation").mkdir()
    save_landmarks(run / "evaluation" / "landmarks.json", six, of, "manual",
                   fingerprint=ctx.fingerprint)
    m = evaluate.run(run, landmarks="keep", figures=False)
    assert m["landmark_source"] == "manual" and m["M2"]["n_total"] == 6


def test_scale_precedence(tmp_path, stitched_png_run):
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation" / "scale.json").write_text(json.dumps({"mm_per_px": 0.5}))
    assert evaluate.resolve_scale(tmp_path, 0.25) == 0.25
    assert evaluate.resolve_scale(tmp_path) == 0.5
    run = _copy(stitched_png_run, tmp_path, "noscale")
    assert evaluate.resolve_scale(run) is None
    m = evaluate.run(run, figures=False)
    row = evaluate.flatten(m)
    assert m["mm_per_px"] is None and "m2_mean_mm" in row and row["m2_mean_mm"] is None
    m_mm = evaluate.run(run, mm_per_px=0.5, figures=False)
    assert evaluate.flatten(m_mm)["m2_mean_mm"] == pytest.approx(0.5 * m_mm["M2"]["mean_px"])


def test_summarize_two_runs(tmp_path, stitched_png_run, stitched_hsi_run):
    a, b = _copy(stitched_png_run, tmp_path, "a"), _copy(stitched_hsi_run, tmp_path, "b")
    for r in (a, b):
        evaluate.run(r, figures=False)
    out_csv, out_tex = evaluate.summarize([a, b], tmp_path / "table.csv")
    rows = list(csv.DictReader(out_csv.open()))
    assert [r["artwork"] for r in rows] == ["VIS", "HSI"]
    assert "\\begin{tabular}" in out_tex.read_text()


def test_old_run_cli_error(tmp_path, stitched_png_run, capsys):
    run = _copy(stitched_png_run, tmp_path)
    rep = json.loads((run / "placement.json").read_text())
    rep.pop("provenance")
    (run / "placement.json").write_text(json.dumps(rep))
    assert evaluate.main(["--run", str(run)]) == 2
    assert "--tiles" in capsys.readouterr().err


def test_stitch_evaluate_hook(tmp_path):
    tiles, ortho = write_png_fixture(tmp_path)
    out = tmp_path / "out"
    stitcher.stitch(str(tiles), str(ortho), str(out), "VIS", params=SYNTH_PARAMS, evaluate=True)
    assert (out / "evaluation" / "metrics.json").is_file()


def test_stitch_survives_evaluation_error(tmp_path, monkeypatch, capsys):
    def boom(*a, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(evaluate, "run", boom)
    tiles, ortho = write_png_fixture(tmp_path)
    out = tmp_path / "out"
    report = stitcher.stitch(str(tiles), str(ortho), str(out), "VIS", params=SYNTH_PARAMS,
                             evaluate=True)
    assert report["artwork"] == "VIS"
    for f in ("VIS_pano.tif", "VIS_pano_rgb.png", "seam_map.png", "placement.json"):
        assert (out / f).is_file()
    assert "evaluation failed" in capsys.readouterr().out


def test_stale_manual_landmarks_ignored(tmp_path, stitched_png_run, capsys):
    run = _copy(stitched_png_run, tmp_path)
    ctx = load_run(run)
    of = ortho_frame(ctx)
    six = [l for l in auto_landmarks(ctx, of) if l["accepted"]][:6]
    (run / "evaluation").mkdir()
    # landmarks made for an earlier stitch of this folder
    save_landmarks(run / "evaluation" / "landmarks.json", six, of, "manual",
                   fingerprint="0123456789abcdef")
    m = evaluate.run(run, landmarks="keep", figures=False)
    assert m["landmark_source"] == "auto" and m["M2"]["n_total"] >= 20
    assert "different stitch" in capsys.readouterr().out
    assert m["run_fingerprint"] == ctx.fingerprint


def test_stale_scale_ignored(tmp_path, stitched_png_run, capsys):
    run = _copy(stitched_png_run, tmp_path)
    fp = load_run(run).fingerprint
    (run / "evaluation").mkdir()
    f = run / "evaluation" / "scale.json"
    f.write_text(json.dumps({"mm_per_px": 0.5, "run_fingerprint": "0123456789abcdef"}))
    assert evaluate.resolve_scale(run, fingerprint=fp) is None
    assert "different stitch" in capsys.readouterr().out
    f.write_text(json.dumps({"mm_per_px": 0.5, "run_fingerprint": fp}))
    assert evaluate.resolve_scale(run, fingerprint=fp) == 0.5


def test_summarize_warns_on_stale_evaluation(tmp_path, stitched_png_run, capsys):
    run = _copy(stitched_png_run, tmp_path)
    evaluate.run(run, figures=False)
    rep = json.loads((run / "placement.json").read_text())
    rep["pano_to_ortho_H"][0][2] += 1.0              # the folder was re-stitched since
    (run / "placement.json").write_text(json.dumps(rep))
    capsys.readouterr()
    evaluate.summarize([run], tmp_path / "t.csv")
    assert "stale" in capsys.readouterr().out
