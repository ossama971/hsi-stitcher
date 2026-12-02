"""Optional landmark review tool (for the PI): inspect, move, delete or add the
landmark pairs used for the ortho TRE (M2), and set the physical scale.

    python src/landmarks_tool.py --run OUT_DIR

Opens with the saved landmarks (evaluation/landmarks.json) or, if none, the
automatic ones. Saved edits replace the automatic set for that artwork
(source "manual" when every point was placed by hand, "mixed" otherwise).
Never touches the mosaic outputs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_context import load_run
from eval_ortho import (auto_landmarks, landmarks_match_run, load_landmarks, ortho_frame,
                        save_landmarks, tre)


class LandmarkSession:
    """Landmark editing state, independent of any GUI."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.ev_dir = self.out_dir / "evaluation"
        self.ctx = load_run(self.out_dir)
        self.of = ortho_frame(self.ctx)
        path = self.ev_dir / "landmarks.json"
        if path.is_file() and landmarks_match_run(path, self.ctx.fingerprint):
            self.landmarks, src = load_landmarks(path, self.of)
            self._dirty = src != "auto"
        else:
            self.landmarks, self._dirty = auto_landmarks(self.ctx, self.of), False

    @property
    def source(self):
        if not self._dirty:
            return "auto"
        if self.landmarks and all(l.get("source") == "manual" for l in self.landmarks):
            return "manual"
        return "mixed"

    def _get(self, lid):
        return next(l for l in self.landmarks if l["id"] == lid)

    def add(self, pano_xy, ortho_xy):
        lid = max((l["id"] for l in self.landmarks), default=-1) + 1
        self.landmarks.append({"id": lid, "pano_xy": [float(v) for v in pano_xy],
                               "ortho_xy": [float(v) for v in ortho_xy], "ncc": None,
                               "accepted": True, "source": "manual", "cell": -1})
        self._dirty = True
        return lid

    def move(self, lid, pano_xy=None, ortho_xy=None):
        l = self._get(lid)
        if pano_xy is not None:
            l["pano_xy"] = [float(v) for v in pano_xy]
        if ortho_xy is not None:
            l["ortho_xy"] = [float(v) for v in ortho_xy]
        l["source"] = "manual"
        l["accepted"] = l.get("ortho_xy") is not None
        self._dirty = True

    def delete(self, lid):
        self.landmarks = [l for l in self.landmarks if l["id"] != lid]
        self._dirty = True

    def repick(self):
        self.landmarks = auto_landmarks(self.ctx, self.of)
        self._dirty = False

    def current_tre(self, lid):
        l = self._get(lid)
        if not l.get("accepted"):
            return None
        per = tre(self.ctx, self.of, [l])["per_landmark"]
        return per[0]["tre_px"] if per else None

    def set_scale(self, p1, p2, distance_cm):
        """Two pano points a known distance apart -> mm per pano px (saved)."""
        d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if d_px <= 0 or distance_cm <= 0:
            raise ValueError("scale needs two distinct points and a positive distance")
        mm_per_px = 10.0 * float(distance_cm) / d_px
        self.ev_dir.mkdir(exist_ok=True)
        (self.ev_dir / "scale.json").write_text(json.dumps(
            {"mm_per_px": mm_per_px, "run_fingerprint": self.ctx.fingerprint, "p1": list(map(float, p1)), "p2": list(map(float, p2)),
             "distance_cm": float(distance_cm)}, indent=2))
        return mm_per_px

    def save(self):
        self.ev_dir.mkdir(exist_ok=True)
        path = self.ev_dir / "landmarks.json"
        save_landmarks(path, self.landmarks, self.of, self.source,
                       fingerprint=self.ctx.fingerprint)
        return path


# ---------------------------------------------------------------------------
# Qt view
# ---------------------------------------------------------------------------
def _qt():
    from PyQt6 import QtCore, QtGui, QtWidgets
    return QtCore, QtGui, QtWidgets


def _pixmap(arr):
    _, QtGui, _ = _qt()
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        img = QtGui.QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0],
                           QtGui.QImage.Format.Format_Grayscale8)
    else:
        img = QtGui.QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0],
                           QtGui.QImage.Format.Format_RGB888)
    return QtGui.QPixmap.fromImage(img.copy())


def _make_window_class():
    QtCore, QtGui, QtWidgets = _qt()
    import gui

    class PickView(gui._GraphicsView):
        """Zoom/pan view that reports clicks in image coordinates while picking."""
        clicked = QtCore.pyqtSignal(float, float)

        def __init__(self):
            super().__init__()
            self.picking = False

        def set_picking(self, on):
            self.picking = on
            self.setDragMode(QtWidgets.QGraphicsView.DragMode.NoDrag if on
                             else QtWidgets.QGraphicsView.DragMode.ScrollHandDrag)

        zoomed = QtCore.pyqtSignal(float, float, float)     # factor, scene x, y

        def wheel_zoom(self, factor, scene_pos):
            """Zoom this view and announce it so the paired view can follow."""
            self.zoom(factor)
            self.zoomed.emit(factor, scene_pos.x(), scene_pos.y())

        def wheelEvent(self, e):
            if self._has:
                self.wheel_zoom(1.25 if e.angleDelta().y() > 0 else 0.8,
                                self.mapToScene(e.position().toPoint()))
            else:
                super().wheelEvent(e)

        def mousePressEvent(self, e):
            if self.picking and e.button() == QtCore.Qt.MouseButton.LeftButton:
                p = self.mapToScene(e.position().toPoint())
                self.clicked.emit(p.x(), p.y())
                return
            super().mousePressEvent(e)

    class Marker(QtWidgets.QGraphicsEllipseItem):
        """A draggable landmark marker; reports its new centre on release."""

        def __init__(self, xy, r, pen, lid, which, on_release):
            super().__init__(xy[0] - r, xy[1] - r, 2 * r, 2 * r)
            self.setPen(pen)
            self.lid, self.which, self._on_release = lid, which, on_release
            self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
            self.setFlag(QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
            self.setData(0, lid)

        def centre(self):
            c = self.mapToScene(self.rect().center())
            return c.x(), c.y()

        def released(self):
            if self.pos() != QtCore.QPointF(0, 0):          # it was actually dragged
                self._on_release(self)

        def mouseReleaseEvent(self, e):
            super().mouseReleaseEvent(e)
            self.released()

    class EvalThread(QtCore.QThread):
        done = QtCore.pyqtSignal(str)

        def __init__(self, out_dir, parent=None):
            super().__init__(parent)                 # parented: never GC'd while running
            self.out_dir = out_dir

        def run(self):
            try:
                import evaluate
                m = evaluate.run(self.out_dir)["M2"]
                msg = ("n/a" if m["mean_px"] is None else
                       f"M2 TRE {m['mean_px']:.2f} ± {m['sd_px']:.2f} px "
                       f"({m['n_accepted']} accepted)")
            except Exception as exc:                     # shown, never raised into Qt
                msg = f"evaluation failed: {exc}"
            self.done.emit(msg)

    class LandmarkWindow(QtWidgets.QWidget):
        def __init__(self, out_dir):
            super().__init__()
            self.setWindowTitle(f"Landmarks — {Path(out_dir).name}")
            self.resize(1300, 760)
            self.session = LandmarkSession(out_dir)
            self._mode = None            # None | "add" | "scale"
            self._pending = None         # first click of an add / scale pair
            self._items = []
            self._thread = None

            lay = QtWidgets.QVBoxLayout(self)
            bar = QtWidgets.QHBoxLayout()
            for text, slot in (("Add pair", self._start_add), ("Auto-pick again", self._repick),
                               ("Set scale", self._start_scale),
                               ("Save && re-evaluate", self._save_eval)):
                b = QtWidgets.QPushButton(text)
                b.clicked.connect(slot)
                bar.addWidget(b)
            self.save_btn = b                        # last button: Save & re-evaluate
            bar.addStretch(1)
            lay.addLayout(bar)
            views = QtWidgets.QSplitter()
            self.pano_view, self.ortho_view = PickView(), PickView()
            self.pano_view.show_pixmap(_pixmap(self.session.ctx.rgb()))
            self.ortho_view.show_pixmap(_pixmap(self.session.of.gray))
            self.pano_view.clicked.connect(lambda x, y: self._clicked("pano", x, y))
            self.ortho_view.clicked.connect(lambda x, y: self._clicked("ortho", x, y))
            H = self.session.of.H
            self.pano_view.zoomed.connect(lambda f, x, y: self._follow(self.ortho_view, f, H, x, y))
            self.ortho_view.zoomed.connect(
                lambda f, x, y: self._follow(self.pano_view, f, np.linalg.inv(H), x, y))
            for v in (self.pano_view, self.ortho_view):
                v.scene().selectionChanged.connect(self._selection_changed)
            self._markers = {}
            views.addWidget(self.pano_view)
            views.addWidget(self.ortho_view)
            lay.addWidget(views, 1)
            self.status = QtWidgets.QLabel("")
            lay.addWidget(self.status)
            self._draw()
            self._status()

        # -- drawing --------------------------------------------------------
        def marker_count(self):
            return len(self._items)

        def marker(self, lid, which):
            """The marker item of landmark lid in the "pano" or "ortho" view."""
            return self._markers[(lid, which)]

        def _follow(self, view, factor, H, x, y):
            """Apply the other view's zoom here, centred on the mapped point."""
            p = H @ np.array([x, y, 1.0])
            view.zoom(factor)
            view.centerOn(p[0] / p[2], p[1] / p[2])

        def _marker_released(self, m):
            xy = m.centre()
            self.session.move(m.lid, pano_xy=xy if m.which == "pano" else None,
                              ortho_xy=xy if m.which == "ortho" else None)
            t = self.session.current_tre(m.lid)
            self._status("" if t is None else f"landmark {m.lid} moved: TRE {t:.2f} px")
            QtCore.QTimer.singleShot(0, self._draw)      # redraw outside the item's event

        def _selection_changed(self):
            sel = [it for v in (self.pano_view, self.ortho_view)
                   for it in v.scene().selectedItems() if isinstance(it, Marker)]
            if sel:
                t = self.session.current_tre(sel[0].lid)
                self._status(f"landmark {sel[0].lid}: TRE "
                             + ("n/a" if t is None else f"{t:.2f} px"))

        def _draw(self):
            for view_items in self._items:
                for it in view_items:
                    if it.scene() is not None:
                        it.scene().removeItem(it)
            self._items = []
            self._markers = {}
            r = 6
            for l in self.session.landmarks:
                color = QtGui.QColor("#3ddc84" if l.get("accepted") else "#ff5c5c")
                pen = QtGui.QPen(color, 2)
                pen.setCosmetic(True)
                group = []
                for view, key in ((self.pano_view, "pano_xy"), (self.ortho_view, "ortho_xy")):
                    xy = l.get(key)
                    if xy is None:
                        continue
                    sc = view.scene()
                    which = "pano" if key == "pano_xy" else "ortho"
                    e = Marker(xy, r, pen, l["id"], which, self._marker_released)
                    sc.addItem(e)
                    self._markers[(l["id"], which)] = e
                    t = sc.addSimpleText(str(l["id"]))
                    t.setBrush(color)
                    t.setPos(xy[0] + r, xy[1] + r)
                    group += [e, t]
                self._items.append(group)

        def _status(self, extra=""):
            n_acc = sum(bool(l.get("accepted")) for l in self.session.landmarks)
            mode = {"add": "click a point on the mosaic, then on the ortho",
                    "scale": "click two points on the mosaic a known distance apart"}.get(
                        self._mode, "select a point and press Delete to remove it")
            self.status.setText(f"{n_acc} accepted / {len(self.session.landmarks)} landmarks "
                                f"(source: {self.session.source}) — {mode}  {extra}")

        # -- actions --------------------------------------------------------
        def _set_mode(self, mode):
            self._mode, self._pending = mode, None
            self.pano_view.set_picking(mode is not None)
            self.ortho_view.set_picking(mode == "add")
            self._status()

        def _start_add(self):
            self._set_mode("add")

        def _start_scale(self):
            self._set_mode("scale")

        def _repick(self):
            self.session.repick()
            self._draw()
            self._status()

        def _clicked(self, which, x, y):
            if self._mode == "add":
                if which == "pano" and self._pending is None:
                    self._pending = (x, y)
                elif which == "ortho" and self._pending is not None:
                    lid = self.session.add(self._pending, (x, y))
                    self._set_mode(None)
                    self._draw()
                    t = self.session.current_tre(lid)
                    self._status("" if t is None else f"new point {lid}: TRE {t:.2f} px")
            elif self._mode == "scale" and which == "pano":
                if self._pending is None:
                    self._pending = (x, y)
                    return
                cm, ok = QtWidgets.QInputDialog.getDouble(
                    self, "Set scale", "Distance between the two points (cm):", 10.0, 0.01,
                    10000.0, 2)
                p1 = self._pending
                self._set_mode(None)
                if ok:
                    mmpp = self.session.set_scale(p1, (x, y), cm)
                    self._status(f"scale saved: {mmpp:.4f} mm/px")

        def keyPressEvent(self, e):
            if e.key() in (QtCore.Qt.Key.Key_Delete, QtCore.Qt.Key.Key_Backspace):
                ids = {it.data(0) for v in (self.pano_view, self.ortho_view)
                       for it in v.scene().selectedItems() if it.data(0) is not None}
                for lid in ids:
                    self.session.delete(lid)
                if ids:
                    self._draw()
                    self._status()
                return
            super().keyPressEvent(e)

        def _save_eval(self):
            if self._thread is not None and self._thread.isRunning():
                return                               # one evaluation at a time
            self.session.save()
            self._status("saved; re-evaluating…")
            self.save_btn.setEnabled(False)
            self._thread = EvalThread(str(self.session.out_dir), parent=self)
            self._thread.done.connect(self._eval_done)
            self._thread.start()

        def _eval_done(self, msg):
            self.save_btn.setEnabled(True)
            self._status(msg)

        def closeEvent(self, e):
            if self._thread is not None:
                self._thread.wait()
            super().closeEvent(e)

    return LandmarkWindow


def __getattr__(name):
    # LandmarkWindow is built lazily so this module imports without Qt
    if name == "LandmarkWindow":
        cls = _make_window_class()
        globals()["LandmarkWindow"] = cls
        return cls
    raise AttributeError(name)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Review / edit evaluation landmarks")
    ap.add_argument("--run", required=True, help="stitch output folder")
    args = ap.parse_args(argv)
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    win = __getattr__("LandmarkWindow")(args.run)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
