import json
import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from landmarks_tool import LandmarkSession  # noqa: E402


@pytest.fixture
def run(tmp_path, stitched_png_run):
    dst = tmp_path / "run"
    shutil.copytree(stitched_png_run, dst)
    return dst


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_session_source_transitions(run):
    s = LandmarkSession(run)
    assert s.source == "auto"
    first = next(l for l in s.landmarks if l["accepted"])
    s.move(first["id"], pano_xy=[first["pano_xy"][0] + 1, first["pano_xy"][1]])
    assert s.source == "mixed"
    s.repick()
    assert s.source == "auto"
    for l in list(s.landmarks):
        s.delete(l["id"])
    for i in range(3):
        s.add([100 + 50 * i, 100], [100 + 50 * i, 100])
    assert s.source == "manual"
    saved = json.loads(s.save().read_text())
    assert saved["source"] == "manual" and len(saved["landmarks"]) == 3


def test_session_delete_only_is_mixed(run):
    s = LandmarkSession(run)
    s.delete(s.landmarks[0]["id"])
    assert s.source == "mixed"                    # an edited auto set must not be re-picked


def test_session_current_tre_follows_moves(run):
    s = LandmarkSession(run)
    l = next(l for l in s.landmarks if l["accepted"])
    assert s.current_tre(l["id"]) < 0.5
    s.move(l["id"], pano_xy=[l["pano_xy"][0] + 5, l["pano_xy"][1]])
    assert s.current_tre(l["id"]) == pytest.approx(5.0, abs=0.5)


def test_session_set_scale(run):
    s = LandmarkSession(run)
    assert s.set_scale((0, 0), (100, 0), 10.0) == pytest.approx(1.0)
    assert json.loads((run / "evaluation" / "scale.json").read_text())["mm_per_px"] == \
        pytest.approx(1.0)


def test_window_smoke(run, qapp):
    from landmarks_tool import LandmarkWindow
    w = LandmarkWindow(run)
    w.show()
    qapp.processEvents()
    assert w.marker_count() == len(w.session.landmarks)
    w.close()


def test_gui_has_evaluation_controls(qapp):
    import gui
    win = gui.MainWindow()
    assert not win.eval_chk.isChecked()
    assert not win.landmarks_btn.isEnabled()
    win.close()


def test_session_ignores_stale_landmarks(run):
    from eval_ortho import save_landmarks
    s = LandmarkSession(run)
    s.delete(s.landmarks[0]["id"])
    s.ev_dir.mkdir(exist_ok=True)
    save_landmarks(s.ev_dir / "landmarks.json", s.landmarks, s.of, "mixed",
                   fingerprint="0123456789abcdef")    # made for an earlier stitch
    assert LandmarkSession(run).source == "auto"
    s.save()                                         # saved by the tool: current stitch
    assert LandmarkSession(run).source == "mixed"


def test_save_eval_twice_does_not_crash(run, qapp):
    from landmarks_tool import LandmarkWindow
    w = LandmarkWindow(run)
    w._save_eval()
    first = w._thread
    w._save_eval()                                   # clicked again while evaluating
    assert w._thread is first
    assert not w.save_btn.isEnabled()
    first.wait(300000)
    qapp.processEvents()
    assert w.save_btn.isEnabled()
    w.close()


def test_gui_reuses_open_landmark_window(run, qapp):
    import gui
    win = gui.MainWindow()
    win._out_dir = str(run)
    win._open_landmarks()
    first = win._lm_win
    win._open_landmarks()                            # clicked again: raise, don't replace
    assert win._lm_win is first
    first.close()
    win.close()


def _first_accepted(w):
    return next(l for l in w.session.landmarks if l["accepted"])


def test_marker_drag_moves_landmark(run, qapp):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtWidgets import QGraphicsItem
    from landmarks_tool import LandmarkWindow
    w = LandmarkWindow(run)
    l = _first_accepted(w)
    x0, y0 = l["pano_xy"]
    item = w.marker(l["id"], "pano")
    assert item.flags() & QGraphicsItem.GraphicsItemFlag.ItemIsMovable
    item.setPos(item.pos() + QPointF(5.0, 0.0))     # what a drag does to the item
    item.released()                                  # what the mouse release triggers
    moved = next(x for x in w.session.landmarks if x["id"] == l["id"])
    assert moved["pano_xy"] == pytest.approx([x0 + 5.0, y0])
    assert w.session.source == "mixed" and "TRE" in w.status.text()
    w.close()


def test_selection_shows_live_tre(run, qapp):
    from landmarks_tool import LandmarkWindow
    w = LandmarkWindow(run)
    l = _first_accepted(w)
    w.marker(l["id"], "ortho").setSelected(True)
    qapp.processEvents()
    assert f"landmark {l['id']}: TRE" in w.status.text()
    w.close()


def test_zoom_is_synchronised(run, qapp):
    from PyQt6.QtCore import QPointF
    from landmarks_tool import LandmarkWindow
    w = LandmarkWindow(run)
    o0, p0 = w.ortho_view.transform().m11(), w.pano_view.transform().m11()
    w.pano_view.wheel_zoom(1.25, QPointF(100.0, 100.0))
    assert w.pano_view.transform().m11() == pytest.approx(p0 * 1.25)
    assert w.ortho_view.transform().m11() == pytest.approx(o0 * 1.25)
    w.ortho_view.wheel_zoom(0.8, QPointF(100.0, 100.0))
    assert w.ortho_view.transform().m11() == pytest.approx(o0 * 1.25 * 0.8)
    assert w.pano_view.transform().m11() == pytest.approx(p0 * 1.25 * 0.8)
    w.close()
