"""The main window: state, frame navigation, selection and playback.

The window is deliberately thin — it owns the state and the "what is selected /
which frame are we on" logic, and inherits the rest from one mixin per area:

    LayoutMixin    wormscope/ui/layout.py      builds every widget
    RenderMixin    wormscope/ui/rendering.py   overlay, skeleton, image adjust
    EditingMixin   wormscope/ui/editing.py     brush tools, metric refresh
    HistoryMixin   wormscope/ui/history.py     undo / redo
    WormListMixin  wormscope/ui/worms.py       add / delete / reassign worms
    SamMixin       wormscope/ui/sam.py         SAM2 point prompts
    ManualLengthMixin wormscope/ui/manual_length.py  measure length by hand
    AnnotationModeMixin wormscope/ui/annotation_mode.py  Automatic | Manual view
    IOActionsMixin wormscope/ui/io_actions.py  open, import, units, save, save as, export
    AppMenuMixin   wormscope/ui/app_menu.py    menu bar: SAM2 model, shortcut, updates

To add a feature: put the widget in layout.py and the behaviour in the matching
mixin (or a new one — add it to the bases below).
"""

from collections import deque

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QMainWindow

from ..config import (ACCEL_METRIC, ANNOTATION_AUTOMATIC, HIT_RADIUS,
                      KINEMATIC_METRICS, MAX_PLOTS, SPEED_METRIC)
from ..core.models import Dataset, Worm
from ..core.utils import find_col
from ..widgets import ZoomView
from .annotation_mode import AnnotationModeMixin
from .app_menu import AppMenuMixin
from .editing import EditingMixin
from .history import HistoryMixin
from .io_actions import IOActionsMixin
from .layout import LayoutMixin
from .manual_length import ManualLengthMixin
from .rendering import RenderMixin
from .sam import SamMixin
from .worms import WormListMixin

# Keep references so windows opened from "Continue editing video…" aren't garbage-collected.
WINDOWS: list = []


class MainWindow(LayoutMixin, RenderMixin, EditingMixin, HistoryMixin,
                 WormListMixin, SamMixin, ManualLengthMixin,
                 AnnotationModeMixin, IOActionsMixin, AppMenuMixin, QMainWindow):
    HIT_RADIUS = HIT_RADIUS

    def __init__(self, ds: Dataset):
        super().__init__()
        self._init_state(ds)
        self._build_ui()                     # LayoutMixin
        self._build_menu()                   # AppMenuMixin
        self._finish_setup()
        self._start_update_check()           # AppMenuMixin, in the background

    # --- construction --------------------------------------------------------
    def _init_state(self, ds: Dataset):
        self.ds = ds
        self.frames = ds.frames
        self.worms = ds.worms
        self.masks = ds.masks
        self.n = len(ds.frames)
        self.frame = 0
        self.selected: Worm | None = None
        self._overlay: np.ndarray | None = None
        self._sel_skel: np.ndarray | None = None
        self._last_paint = None
        self._base_title = ds.title
        self._fitted = False
        self.by_id = {w.obj_id: w for w in self.worms}
        self.outline_only = False            # show masks as outlines, not filled
        self.px_to_um = None                 # calibration: µm per pixel
        self.fps = None                      # calibration: frames per second
        self._calibration = {}               # scale image, line, known length (Units…)
        self._data_dir = ds.csv_path.parent if ds.csv_path else None
        self._frames_dir = ds.frames_dir     # on-disk frames for SAM2
        self.sam = None                      # SamWorker: SAM2 on its own thread
        self._sam_ready = False              # its backend finished loading
        self._sam_points = {}                # (obj_id, frame) -> [(x, y, label), ...]
        self._point_jobs = deque()           # SAM clicks awaiting their mask (FIFO)
        self._hand_edited: set = set()       # (obj_id, frame) painted by hand,
        self._anchored: set = set()          # ...and those already given to SAM2
        self._prompted_worms: set = set()    # worms SAM2 has prompts for
        self._tracked: set = set()           # worms touched by the running job
        self._edited_during_run: set = set()  # edits made while it runs — kept
        self._kept_locked: set = set()       # results dropped by “lock edits”
        self._undo: list = []                # (undo_fn, redo_fn)
        self._redo: list = []
        self._stroke_before = None           # mask snapshot at stroke start
        self._stroke_key = None
        self._pending_delete: set = set()    # files to unlink on Save
        self._settings_dirty = False         # calibration / lock changed since Save
        self._manual_dirty = False           # manual lengths changed since Save
        self._measure_drag = None            # (worm, frame, points before a drag)
        self.annotation_mode = ANNOTATION_AUTOMATIC  # set for real in _finish_setup

        self.area_metric = find_col(ds.metric_names, ["area_px", "area"]) or "area_px"
        self.length_metric = find_col(ds.metric_names, ["length_px", "length"]) or "length_px"

        # 4 plot slots: mask metrics (area, length) + kinematics (speed, accel)
        self.plot_metrics = [self.area_metric, self.length_metric]
        for p in KINEMATIC_METRICS:
            if len(self.plot_metrics) < MAX_PLOTS and p not in self.plot_metrics:
                self.plot_metrics.append(p)
        for w in self.worms:                 # populate speed / acceleration
            self._recompute_kinematics(w)

    def _finish_setup(self):
        self.list.setCurrentRow(-1)          # cleared; _start_with_worm picks one
        self.plot.set_worm(None)
        self._apply_session(self.ds.session)  # settings saved with this video
        if self.fps is None and self.ds.source_fps:
            # a video file knows its own frame rate: speeds come out per second
            self.fps = float(self.ds.source_fps)
            self.plot.set_scales(self._unit_scales())
        self._update_save_folder()
        self._update_title()
        self._set_annotation_mode(self._initial_annotation_mode(self.ds.session),
                                  remember=False)
        if self.n:
            self.set_frame(0)
            self._start_with_worm()
            # Load the model and embed frame 0 in the background: that is most
            # of the cost of the first SAM click, and there is no reason to make
            # the user wait for it while they are still looking at the video.
            # Manual mode doesn't need SAM2; switching to Automatic starts it.
            if not self.manual_mode:
                self._start_sam(warm=True)
        else:
            self._show_empty_state()

    def _start_with_worm(self):
        """Open a video with a worm already selected, ready to segment.

        A fresh video (no masks yet) gets an empty worm #0 with the new-worm
        tool armed, so the first click on the video segments it. A video that
        already has worms selects the first one. Not put on the undo stack:
        it is the starting state, not an edit."""
        if self.worms:
            self.select_worm(self.worms[0])
            if self.manual_mode:
                self._arm_measure_tool()
            return
        w = Worm(obj_id=0)
        self._insert_worm(w)                 # WormListMixin
        self.select_worm(w)
        self._arm_new_worm_tool(w.obj_id)

    def _show_empty_state(self):
        """No video loaded: grey out everything that needs frames and say how
        to get one. Only the two upload buttons stay live."""
        for w in (self.prev_btn, self.next_btn, self.play_btn, self.slider,
                  self.export_btn, self.add_btn,
                  self.del_btn, self.id_btn, self.btn_pan, self.btn_draw,
                  self.btn_erase, self.btn_sam_pos, self.btn_sam_neg,
                  self.btn_measure, self.measure_clear_btn,
                  self.mode_auto_btn, self.mode_manual_btn,
                  self.save_as_btn,
                  self.outline_btn, self.brush_slider, self.zoom_in_btn,
                  self.zoom_full_btn,
                  self.zoom_out_btn, self.fit_btn,
                  self.sam_run_btn, self.sam_again_btn, self.sam_mask_btn,
                  self.sam_clear_btn, self.lock_box,
                  self.start_first_btn, self.start_here_btn,
                  self.dir_back_btn, self.dir_both_btn, self.dir_fwd_btn,
                  self.refresh_btn,
                  self.units_btn, self.smooth_box, self.median_box, self.list):
            w.setEnabled(False)
        self.frame_label.setText("no frames")
        self.info.setText("No video loaded.\n\n“Upload video or image…” "
                          "starts from a folder of raw frames or a single "
                          "image; “Continue "
                          "editing video…” opens one you saved before "
                          "(frames/ and usually binary/).")

    # --- frame / selection ---------------------------------------------------
    def set_frame(self, f):
        if not self.n:
            return
        f = max(0, min(self.n - 1, f))
        self.frame = f
        self._refresh_sel_skel()
        self._render_overlay()
        self.video.set_selection(self.selected.centroid(f) if self.selected else None)
        self.plot.set_frame(f)
        self._update_info()
        self.frame_label.setText(f"frame {f} / {self.n - 1}")
        self.slider.blockSignals(True)
        self.slider.setValue(f)
        self.slider.blockSignals(False)

    def select_worm(self, worm):
        self.selected = worm
        row = self.worms.index(worm) if worm is not None else -1
        self.list.blockSignals(True)
        self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        self.plot.set_worm(worm)
        self.plot.set_frame(self.frame)
        self._refresh_sel_skel()
        self._render_overlay()
        self.video.set_selection(worm.centroid(self.frame) if worm else None)
        # Zoom to the worm wherever its data is — mask or manual line, shown
        # in this mode or not — so every worm in the list can be found.
        bbox = self._locate_worm(worm)
        if bbox is not None:
            self.zoomv.frame_bbox(bbox)      # zoom in on the picked worm
        self._update_info()

    def _on_list_row(self, row):
        if 0 <= row < len(self.worms):
            self.select_worm(self.worms[row])

    def _on_video_click(self, x, y):
        if self.manual_mode:                 # only the visible data is clickable
            w = self._worm_at_manual_line(x, y, self.HIT_RADIUS / 3)
            if w is not None:
                self.select_worm(w)
            return
        xi, yi = int(x), int(y)
        # 1) select any worm whose MASK covers the clicked pixel (whole body is
        #    clickable). If bodies overlap, prefer the smaller one.
        hits = []
        for w in self.worms:
            bbox = w.bbox(self.frame)
            if bbox is None:
                continue
            x0, y0, x1, y1 = bbox
            if not (x0 <= xi < x1 and y0 <= yi < y1):
                continue
            m = self.masks.get(w.obj_id, self.frame)
            if 0 <= yi < m.shape[0] and 0 <= xi < m.shape[1] and m[yi, xi]:
                area = w.metrics.get(self.area_metric, {}).get(self.frame) \
                    or (x1 - x0) * (y1 - y0)
                hits.append((area, w))
        if hits:
            hits.sort(key=lambda t: t[0])
            self.select_worm(hits[0][1])
            return
        # 2) fall back to nearest centroid within a small radius (thin masks /
        #    just-missed clicks)
        best, best_d = None, self.HIT_RADIUS
        for w in self.worms:
            c = w.centroid(self.frame)
            if c is None:
                continue
            d = ((c[0] - x) ** 2 + (c[1] - y) ** 2) ** 0.5
            if d < best_d:
                best, best_d = w, d
        if best is not None:
            self.select_worm(best)

    # --- info / title --------------------------------------------------------
    def _update_info(self):
        w = self.selected
        if w is None:
            self.info.setText("Select a worm to inspect or edit it.")
            return
        lines = [f"Worm #{w.obj_id}"]
        if self.manual_mode:
            lines.append(self._manual_info_line(w)
                         or "not measured on this frame")
            self.info.setText("\n".join(lines))
            return
        c = w.centroid(self.frame)
        if c is not None:
            lines.append(f"pos: ({c[0]:.0f}, {c[1]:.0f})")
            scales = self._unit_scales()
            for name in (self.area_metric, self.length_metric,
                         SPEED_METRIC, ACCEL_METRIC):
                v = w.metrics.get(name, {}).get(self.frame)
                if v is None or v != v:
                    continue
                factor, label = scales.get(name, (1.0, name))
                lines.append(f"{label}: {v * factor:.1f}")
        else:
            lines.append("(absent this frame)")
        self.info.setText("\n".join(lines))

    def _update_title(self):
        self.setWindowTitle(self._base_title + (" *" if self._has_unsaved() else ""))

    # --- playback / keys -----------------------------------------------------
    def _step(self, delta):
        self._pause()
        self.set_frame(self.frame + delta)

    def _toggle_play(self):
        self._pause() if self.timer.isActive() else self._play()

    def _play(self):
        if not self.n:
            return
        if self.frame >= self.n - 1:
            self.set_frame(0)
        self.timer.start(self._interval)
        self.play_btn.setText("⏸")

    def _pause(self):
        was_active = self.timer.isActive()
        self.timer.stop()
        self.play_btn.setText("▶")
        if was_active:                       # redraw skeleton now that we stopped
            self._refresh_sel_skel()
            self._render_overlay()

    def _tick(self):
        if self.frame >= self.n - 1:
            self._pause()
            return
        self.set_frame(self.frame + 1)

    def keyPressEvent(self, e):
        shift = e.modifiers() & Qt.KeyboardModifier.ShiftModifier
        key = e.key()
        # Undo / redo / save are window-wide shortcuts (LayoutMixin._build_shortcuts).
        if key == Qt.Key.Key_N and self.add_btn.isEnabled():
            self._add_worm()                 # N: new worm, armed with the + tool
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._zoom_step(1)               # keypad + (the shortcut covers the rest)
        elif key == Qt.Key.Key_Minus:
            self._zoom_step(-1)
        elif key == Qt.Key.Key_Space:
            self._toggle_play()
        elif key == Qt.Key.Key_L and self.n:
            self._arm_measure_tool()         # L: Manual mode + the Measure tool
        elif (key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
              and self.zoomv.mode == ZoomView.MODE_MEASURE):
            self._measure_remove_last()
        elif key == Qt.Key.Key_Left:
            # Normally handled by the window-wide shortcut (LayoutMixin.
            # _build_shortcuts) so a focused slider can't eat it; kept here for
            # key events delivered straight to the window.
            self._step(-10 if shift else -1)
        elif key == Qt.Key.Key_Right:
            self._step(10 if shift else 1)
        else:
            super().keyPressEvent(e)

    # --- window events -------------------------------------------------------
    def showEvent(self, e):
        super().showEvent(e)
        if not self._fitted and self._wants_whole_frame() and self.zoomv.has_image():
            self.zoomv.frame_fit()           # sensible default framing at startup
            self._fitted = True

    def closeEvent(self, e):
        """Closing the window (or quitting) with unsaved edits asks first:
        Save, Don't Save or Cancel."""
        if not getattr(self, "_closing_confirmed", False):
            if not self._confirm_discard("close wormscope"):
                e.ignore()                   # Cancel: keep the window open
                return
        self._shutdown_sam()                 # stop the worker thread cleanly
        super().closeEvent(e)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._wants_whole_frame() and self.zoomv.has_image():
            self.zoomv.frame_fit()

    def _wants_whole_frame(self):
        """True when there is no worm to zoom in on: none is selected, or the
        selected one has no mask on this frame yet (e.g. the empty worm #0 a
        new video starts with). The view then shows the whole frame."""
        return self._locate_worm(self.selected) is None
