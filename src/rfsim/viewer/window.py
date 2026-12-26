"""Main viewer window: diagram and net list on the left, plot panes on the right."""

from __future__ import annotations

import math
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QFileSystemWatcher, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QFont, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                               QToolBar, QVBoxLayout, QWidget)

from .. import __date__, __version__
from ..plots import component_spectrum, waveform_window
from ..units import format_value, parse_value
from .diagram import DiagramView
from .param_pane import ParamPane
from .sweep_pane import SweepPane

pg.setConfigOptions(antialias=True, background="w", foreground="k")
BLUE, GREEN, RED, GREY = "#1f77b4", "#2ca02c", "#d62728", "#7f7f7f"


def _fscale(f):
    f = abs(f)
    for s, u in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if f >= s:
            return s, u
    return 1.0, "Hz"


def _label(fc: float) -> str:
    if fc == 0:
        return "baseband"
    s, u = _fscale(fc)
    return f"{fc / s:.6g} {u}"


def _simulate(path: str, settings: dict, box: list, edits: dict | None = None) -> None:
    """Runs on a worker thread; the GUI thread polls ``box`` for the outcome."""
    from ..edits import load_edited
    from ..engine import run_netlist

    t = time.perf_counter()
    try:
        res = run_netlist(load_edited(path, edits), base_dir=str(Path(path).parent), **settings)
        box.append(("done", res, time.perf_counter() - t))
    except Exception as exc:  # shown to the user, the window stays up
        box.append(("failed", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=4)}", 0.0))


class ViewerWindow(QMainWindow):
    """Results viewer. ``open_diagram(path)`` loads and simulates a schemcap JSON file."""

    finished_run = Signal()

    def __init__(self, parent=None, settings: dict | None = None, watch: bool = True):
        super().__init__(parent)
        self.setWindowTitle("rfsim viewer")
        self.path: str | None = None
        self.result = None
        self.net: str | None = None
        self._pending_net: str | None = None
        self._thread: threading.Thread | None = None
        self._box: list = []
        self._run_settings: dict = {}  # toolbar overrides of the latest run
        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._check_run)
        self._rerun_again = False
        self._watcher = QFileSystemWatcher(self)
        self._watcher.fileChanged.connect(self._file_changed)
        self._build_menu()
        self._build_toolbar(settings or {}, watch)
        self._build_body()
        self.statusBar().showMessage("Open a schemcap-circuit JSON file (Ctrl+O)")

    # ------------------------------------------------------------ layout
    def _build_menu(self):
        self.menuBar().addMenu("&Help").addAction(QAction("&About", self, triggered=self.show_about))

    def show_about(self) -> None:
        QMessageBox.about(self, "About rfsim", (
            f"<b>RF System Simulator (rfsim)</b><br>Revision {__version__}<br>Revision date: {__date__}"
            "<br><br>Developed by Ray Anderson WB6TPU with assistance from Claude.ai"
            "<br>Copyright (C) 2026 Raymond E. Anderson"
            "<br>Licensed under the GNU General Public License v3 or later."))

    def _build_toolbar(self, settings: dict, watch: bool):
        tb = QToolBar("Run")
        tb.setMovable(False)
        self.addToolBar(tb)
        act_open = QAction("Open…", self, shortcut=QKeySequence.Open, triggered=self._open_dialog)
        self.act_run = QAction("Run", self, shortcut=QKeySequence("F5"), triggered=self.run)
        act_export = QAction("Export plots…", self, triggered=self._export)
        act_fit = QAction("Fit diagram", self, triggered=lambda: self.diagram.fit())
        tb.addAction(act_open)
        tb.addAction(self.act_run)
        tb.addSeparator()
        self.ed_fs = QLineEdit(str(settings.get("fs") or ""))
        self.ed_tstop = QLineEdit(str(settings.get("tstop") or ""))
        for ed in (self.ed_fs, self.ed_tstop):
            ed.setMaximumWidth(90)
            ed.returnPressed.connect(self.run)
        self.cb_noise = QComboBox()
        self.cb_noise.addItems(["noise: diagram", "noise: on", "noise: off"])
        self.cb_mode = QComboBox()
        self.cb_mode.addItems(["mode: diagram", "envelope", "passband"])
        self.chk_watch = QCheckBox("Re-run on save")
        self.chk_watch.setChecked(watch)
        self.chk_watch.setToolTip("Simulate again whenever the JSON file changes (for example, a new export)")
        for w in (QLabel(" fs "), self.ed_fs, QLabel(" tstop "), self.ed_tstop, QLabel(" "),
                  self.cb_noise, self.cb_mode, QLabel("  "), self.chk_watch):
            tb.addWidget(w)
        self._show_sim_values()
        tb.addSeparator()
        self.act_up = QAction("Up a level", self, triggered=self._up)
        self.act_up.setToolTip("Back to the diagram that holds this subsystem")
        self.act_up.setVisible(False)
        tb.addAction(self.act_up)
        tb.addAction(act_fit)
        tb.addAction(act_export)

    def _build_body(self):
        # diagram across the top (signal chains run left to right), net list and panes below
        outer = QSplitter(Qt.Vertical)
        self.diagram = DiagramView()
        self.diagram.netClicked.connect(self.show_net)
        self.diagram.levelChanged.connect(self._level_changed)
        outer.addWidget(self.diagram)
        split = QSplitter(Qt.Horizontal)
        self.netlist = QListWidget()
        self.netlist.currentItemChanged.connect(
            lambda cur, _prev: cur is not None and self.show_net(cur.data(Qt.UserRole)))
        split.addWidget(self.netlist)
        self.tabs = QTabWidget()
        # time
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.cb_comp_t = QComboBox()
        self.cb_view_t = QComboBox()
        self.cb_view_t.addItems(["I, Q and |x|", "|x| (envelope)", "RF waveform (a few cycles)"])
        for cb in (self.cb_comp_t, self.cb_view_t):
            cb.currentIndexChanged.connect(self._draw_time)
            cb.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        row.addWidget(QLabel("component"))
        row.addWidget(self.cb_comp_t)
        row.addWidget(QLabel("view"))
        row.addWidget(self.cb_view_t)
        row.addStretch()
        lay.addLayout(row)
        self.p_time = pg.PlotWidget()
        self.p_time.addLegend(offset=(10, 10), brush=pg.mkBrush(255, 255, 255, 220), pen=pg.mkPen(GREY))
        self.p_time.showGrid(x=True, y=True, alpha=0.3)
        lay.addWidget(self.p_time)
        self.tabs.addTab(w, "Time")
        # spectrum
        w = QWidget()
        lay = QVBoxLayout(w)
        self.p_over = pg.PlotWidget(title="carriers on the net (power per carrier group)")
        self.p_over.showGrid(x=True, y=True, alpha=0.3)
        row = QHBoxLayout()
        self.cb_comp_f = QComboBox()
        self.cb_comp_f.currentIndexChanged.connect(self._draw_fine)
        self.cb_comp_f.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.chk_settle = QCheckBox("skip settle")
        self.chk_settle.setChecked(True)
        self.chk_settle.toggled.connect(self._draw_fine)
        row.addWidget(QLabel("fine spectrum of"))
        row.addWidget(self.cb_comp_f)
        row.addWidget(self.chk_settle)
        row.addStretch()
        self.p_fine = pg.PlotWidget()
        self.p_fine.showGrid(x=True, y=True, alpha=0.3)
        lay.addWidget(self.p_over, 2)
        lay.addLayout(row)
        lay.addWidget(self.p_fine, 3)
        self.tabs.addTab(w, "Spectrum")
        # budget
        self.budget = QTableWidget()
        self.budget.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tabs.addTab(self.budget, "RF budget")
        # digital
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.cb_demod = QComboBox()
        self.cb_demod.currentIndexChanged.connect(self._draw_digital)
        row.addWidget(QLabel("receiver"))
        row.addWidget(self.cb_demod)
        self.lbl_meas = QLabel()
        self.lbl_meas.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self.lbl_meas, 1)
        lay.addLayout(row)
        plots = QHBoxLayout()
        self.p_const = pg.PlotWidget(title="constellation")
        self.p_eye_i = pg.PlotWidget(title="eye, I")
        self.p_eye_q = pg.PlotWidget(title="eye, Q")
        for p in (self.p_const, self.p_eye_i, self.p_eye_q):
            p.showGrid(x=True, y=True, alpha=0.3)
            # equal stretch: without it a plot that was hidden returns at its old, narrower width
            plots.addWidget(p, 1)
        self.p_eye_q.setYLink(self.p_eye_i)
        lay.addLayout(plots)
        self.tab_digital = w
        self.tabs.addTab(w, "Constellation and eye")
        # sweep
        self.sweep = SweepPane(self)
        self.tabs.addTab(self.sweep, "Sweep")
        # report
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        f = QFont("Consolas")
        f.setStyleHint(QFont.Monospace)
        self.report.setFont(f)
        self.tabs.addTab(self.report, "Report")
        split.addWidget(self.tabs)
        self.params = ParamPane()
        self.params.edited.connect(self._params_edited)
        self.params.saveRequested.connect(self.save_edits)
        self.diagram.blockClicked.connect(self.show_block)
        split.addWidget(self.params)
        split.setSizes([240, 960, 300])
        outer.addWidget(split)
        outer.setSizes([260, 640])
        self.setCentralWidget(outer)

    def _up(self):
        self.diagram.open_level(self.diagram.level.rpartition(".")[0])

    def _level_changed(self, level: str):
        self.act_up.setVisible(bool(level))
        if self.path:
            name = Path(self.path).name + (f" > {level.replace('.', ' > ')}" if level else "")
            self.setWindowTitle(f"rfsim viewer: {name}")

    # ------------------------------------------------------------ parameters
    def show_block(self, ref: str) -> None:
        self.params.show_block(ref)
        self.diagram.select_block(self.params.ref)

    def _params_edited(self):
        self._mark_edited()
        self.run()

    def _mark_edited(self):
        self.diagram.edited = {k.rpartition(".")[0] for k in self.params.edits}

    def save_edits(self) -> bool:
        """Write the unsaved parameter changes to the schematic and the JSON circuit."""
        from ..edits import save_edits

        if not self.params.edits:
            return True
        try:
            saved = save_edits(self.path, self.params.edits)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Save to schematic", f"Nothing was saved:\n\n{exc}")
            return False
        names = " and ".join(f.name for f in saved.files)
        self.params.saved(f"Saved to {names}.")
        self._mark_edited()
        if self.result is not None:
            self.diagram.show_graph(self.result.graph)
            self.diagram.select(self.net)
        self.statusBar().showMessage(f"Saved to {names}")
        if saved.problem:
            QMessageBox.warning(self, "Save to schematic",
                                f"The changes were saved to the JSON circuit only: {saved.problem}.\n\n"
                                "The next Simulate in schematic-capture will overwrite them.")
        return True

    def _settle_edits(self) -> bool:
        """Before leaving the diagram: save or drop unsaved changes. False means stay."""
        if not self.params.edits:
            return True
        btn = QMessageBox.question(self, "Parameter changes", "Save the parameter changes to the schematic?",
                                   QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if btn == QMessageBox.Save:
            return self.save_edits()
        return btn == QMessageBox.Discard

    def closeEvent(self, ev):
        if self._settle_edits():
            ev.accept()
        else:
            ev.ignore()

    # ------------------------------------------------------------ running
    def _open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open diagram", self.path or "", "schemcap JSON (*.json)")
        if path:
            self.open_diagram(path)

    def open_diagram(self, path: str, select_net: str | None = None) -> None:
        if not self._settle_edits():
            return
        self.params.edits = {}
        self.params.ref = self.diagram.block = None
        self._mark_edited()
        if self._watcher.files():
            self._watcher.removePaths(self._watcher.files())
        self.diagram.level = ""
        self.path = str(Path(path).resolve())
        self._watcher.addPath(self.path)
        self._pending_net = select_net
        self.setWindowTitle(f"rfsim viewer: {Path(self.path).name}")
        self._show_sim_values()
        self.run()

    def _show_sim_values(self, res=None) -> None:
        """Show in grey, in the blank fs and tstop boxes, the values a run uses.

        They come from the diagram's .sim line, or from the finished run ``res``, where
        the planner may have changed them. A box that was filled in for that run keeps
        the diagram's value behind the typed one, to show when it is cleared."""
        from ..edits import load_edited
        from ..engine import settings_from

        diagram = None
        if self.path or res is not None:
            try:
                diagram = settings_from(res.graph.netlist if res is not None else load_edited(self.path))
            except Exception:  # an unreadable diagram: the run reports what is wrong with it
                pass
        for key, ed, tip in (("fs", self.ed_fs, "Sample rate in Hz, e.g. 100k"),
                             ("tstop", self.ed_tstop, "Record length in seconds, e.g. 10m")):
            tip += "; blank uses the diagram's .sim line"
            shown = ""
            if diagram is not None:
                shown = format_value(getattr(diagram, key))
                tip += (f"\nDiagram: {shown}" if getattr(diagram, f"{key}_given")
                        else f"\nNot set in the diagram; the simulator's default is {shown}")
            if res is not None:
                used = format_value(getattr(res.settings, key))
                tip += f"\nLast run: {used}"
                if key not in self._run_settings:
                    shown = used
            ed.setPlaceholderText(shown or "diagram")
            ed.setToolTip(tip)

    def settings(self) -> dict:
        s = {}
        for key, ed in (("fs", self.ed_fs), ("tstop", self.ed_tstop)):
            if ed.text().strip():
                s[key] = parse_value(ed.text())
        if self.cb_noise.currentIndex():
            s["noise"] = self.cb_noise.currentIndex() == 1
        if self.cb_mode.currentIndex():
            s["mode"] = self.cb_mode.currentText()
        return s

    def run(self) -> None:
        if not self.path:
            self._open_dialog()
            return
        if self._thread is not None:  # a run is going: run again when it ends
            self._rerun_again = True
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            QMessageBox.warning(self, "Settings", str(exc))
            return
        self._run_settings = settings
        self.act_run.setEnabled(False)
        self.statusBar().showMessage(f"Simulating {Path(self.path).name}…")
        self._box: list = []
        self._thread = threading.Thread(target=_simulate, args=(self.path, settings, self._box, dict(self.params.edits)),
                                        daemon=True)
        self._thread.start()
        self._poll.start()

    def _check_run(self):
        if not self._box:
            return
        self._poll.stop()
        self._thread = None
        self.act_run.setEnabled(True)
        kind, payload, seconds = self._box.pop()
        try:
            if kind == "done":
                self._on_done(payload, seconds)
            else:
                self._on_failed(payload)
        except Exception:  # a drawing error must not leave the window half updated and silent
            self._on_failed("Could not show the results:\n\n" + traceback.format_exc(limit=6))
        if self._rerun_again:
            self._rerun_again = False
            QTimer.singleShot(0, self.run)

    def _on_failed(self, msg: str):
        self.statusBar().showMessage("Simulation failed")
        self._show_sim_values()
        self.report.setPlainText(msg)
        self.tabs.setCurrentWidget(self.report)
        self.finished_run.emit()

    def _on_done(self, res, seconds: float):
        self.set_result(res)
        n_warn = len(res.warnings)
        self.statusBar().showMessage(
            f"{Path(self.path).name}: {res.settings.mode} mode, fs = {res.settings.fs:g} Hz, "
            f"{res.settings.n} samples, simulated in {seconds:.2f} s"
            + (f", {n_warn} warning{'s' * (n_warn != 1)} (see Report)" if n_warn else ""))
        self.finished_run.emit()

    def _file_changed(self, path: str):
        if path not in self._watcher.files() and Path(path).exists():
            self._watcher.addPath(path)  # editors often replace the file
        if self.chk_watch.isChecked():
            QTimer.singleShot(400, self.run)  # let the writer finish

    # ------------------------------------------------------------ results
    def set_result(self, res) -> None:
        """Show a finished ``rfsim.Result``."""
        from ..budget import cascade, format_cascade

        keep = self._pending_net or self.net
        self._pending_net = None
        self.result = res
        self._show_sim_values(res)
        g = res.graph
        self.diagram.show_graph(g)
        self.sweep.set_result(res)
        self.params.set_result(res, self.path)
        self.diagram.select_block(self.params.ref)
        # sub-diagrams and S-parameter files count as part of the diagram
        used = set(g.netlist.files) | {str(b.path) for b in g.blocks.values() if hasattr(b, "path")}
        new = sorted(used - set(self._watcher.files()))
        if new:
            self._watcher.addPaths(new)
        self.netlist.blockSignals(True)
        self.netlist.clear()
        for net in g.nets_in_order():
            it = QListWidgetItem(g.net_label(net))
            it.setData(Qt.UserRole, net)
            self.netlist.addItem(it)
        self.netlist.blockSignals(False)
        stages = cascade(res) if res.settings.mode == "envelope" else []
        self._fill_budget(stages)
        text = res.report(min_dbm=-180)
        if stages:
            text += "\n\nRF budget along the main path\n" + format_cascade(stages)
        self.report.setPlainText(text)
        self.cb_demod.blockSignals(True)
        self.cb_demod.clear()
        self.cb_demod.addItems(list(res.measurements))
        self.cb_demod.blockSignals(False)
        self.tabs.setTabEnabled(self.tabs.indexOf(self.tab_digital), bool(res.measurements))
        self._draw_digital()
        nets = g.nets_in_order()
        self.show_net(keep if keep in nets else (g.output_nets() or nets or [None])[-1])

    def show_net(self, net: str | None) -> None:
        if self.result is None or net not in self.result.nets:
            return
        self.net = net
        self.diagram.select(net)
        for i in range(self.netlist.count()):
            if self.netlist.item(i).data(Qt.UserRole) == net:
                self.netlist.blockSignals(True)
                self.netlist.setCurrentRow(i)
                self.netlist.blockSignals(False)
        sig = self.result.nets[net]
        comps = [fc for fc, _ in sig.table()]
        for cb in (self.cb_comp_t, self.cb_comp_f):
            cb.blockSignals(True)
            cb.clear()
            for fc in comps:
                cb.addItem(_label(fc), fc)
            cb.blockSignals(False)
        self._draw_time()
        self._draw_over()
        self._draw_fine()

    def _sig(self):
        return self.result.nets[self.net] if self.result is not None and self.net else None

    def _draw_time(self):
        p = self.p_time
        p.clear()
        sig = self._sig()
        if sig is None or self.cb_comp_t.count() == 0:
            return
        fc = self.cb_comp_t.currentData()
        x = sig.comps[fc]
        view = self.cb_view_t.currentIndex()
        p.setTitle(f"{self.net}: {_label(fc)}")
        if view == 2 and fc != 0:
            t, v = waveform_window(sig)
            s, u = _tscale(t[-1] if len(t) else 1.0)
            p.plot(t / s, v, pen=pg.mkPen(BLUE, width=1.2), name="v(t)")
            p.setLabel("bottom", f"time ({u})")
            p.setLabel("left", "V")
            return
        t = sig.t
        s, u = _tscale(t[-1] if len(t) else 1.0)
        ts = t / s
        kw = dict(autoDownsample=True, downsampleMethod="peak")
        if fc == 0:
            p.plot(ts, x.real, pen=pg.mkPen(BLUE, width=1), name="v(t)", **kw)
        else:
            if view == 0:
                p.plot(ts, x.real, pen=pg.mkPen(BLUE, width=1), name="I", **kw)
                p.plot(ts, x.imag, pen=pg.mkPen(GREEN, width=1), name="Q", **kw)
            p.plot(ts, np.abs(x), pen=pg.mkPen(RED if view == 0 else BLUE, width=1), name="|x|", **kw)
        p.setLabel("bottom", f"time ({u})")
        p.setLabel("left", "V peak")
        k = min(len(ts), 2000)  # start on the last 2000 samples; zoom out for the whole record
        if k > 1 and (fc == 0 or np.std(np.abs(x)) > 0.01 * np.mean(np.abs(x))):
            p.setXRange(ts[-k], ts[-1], padding=0)

    def _draw_over(self):
        p = self.p_over
        p.clear()
        sig = self._sig()
        if sig is None:
            return
        rows = [(f, pw) for f, pw in sig.table() if math.isfinite(pw)]  # a silent carrier is -inf dBm
        if not rows:
            return
        fmax = max(f for f, _ in rows) or sig.fs / 2
        s, u = _fscale(fmax)
        floor = min(pw for _, pw in rows) - 10
        for fc, pw in rows:
            x = fc / s
            p.plot([x, x], [floor, pw], pen=pg.mkPen(BLUE, width=2))
            lbl = pg.TextItem(f"{pw:.1f}", color=GREY, anchor=(0.5, 1.0))
            lbl.setPos(x, pw)
            p.addItem(lbl)
        p.plot([f / s for f, _ in rows], [pw for _, pw in rows], pen=None, symbol="o", symbolSize=6,
               symbolBrush=BLUE)
        p.setLabel("bottom", f"frequency ({u})")
        p.setLabel("left", "dBm")
        p.setYRange(floor, max(pw for _, pw in rows) + 8)
        xs = [f / s for f, _ in rows]
        pad = 0.05 * (max(xs) - min(xs)) or 0.05 * max(xs) or 1.0  # one carrier alone needs a width
        p.setXRange(min(xs) - pad, max(xs) + pad, padding=0)

    def _draw_fine(self):
        p = self.p_fine
        p.clear()
        sig = self._sig()
        if sig is None or self.cb_comp_f.count() == 0:
            return
        fc = self.cb_comp_f.currentData()
        skip = int(round(self.result.settings.settle * sig.fs)) if self.chk_settle.isChecked() else 0
        skip = min(skip, max(0, sig.n - 16))
        f, pw = component_spectrum(sig, fc, start=skip)
        rbw = sig.fs / max(1, sig.n - skip)
        if fc == 0:
            s, u = _fscale(f[-1] if len(f) else 1.0)
            x, xl = f / s, f"frequency ({u})"
        else:
            off = f - fc
            s, u = _fscale(np.max(np.abs(off)) if len(off) else 1.0)
            x, xl = off / s, f"offset from {_label(fc)} ({u})"
        p.plot(x, pw, pen=pg.mkPen(BLUE, width=1), autoDownsample=True, downsampleMethod="peak")
        p.setTitle(f"{self.net}: fine spectrum, RBW {rbw:.4g} Hz")
        p.setLabel("bottom", xl)
        p.setLabel("left", "dBm per bin")
        top = float(np.max(pw)) if len(pw) else 0.0
        p.setYRange(max(float(np.min(pw)), top - 160), top + 5)

    def _fill_budget(self, stages):
        cols = ["Stage", "f out (MHz)", "Pout (dBm)", "Gain (dB)", "NF (dB)", "IIP3 (dBm)", "Cum gain",
                "Cum NF", "Cum IIP3", "Noise (dBm/Hz)", "SNR in 1 Hz"]
        t = self.budget
        t.clear()
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setRowCount(len(stages))
        for r, s in enumerate(stages):
            vals = [s.refdes, s.f_out / 1e6, s.p_out_dbm, s.gain_db, s.nf_db, s.iip3_dbm, s.cum_gain_db,
                    s.cum_nf_db, s.cum_iip3_dbm, s.noise_dbm_hz, s.snr_db_hz]
            for c, v in enumerate(vals):
                txt = v if isinstance(v, str) else ("inf" if math.isinf(v) else f"{v:.6f}" if c == 1 else f"{v:.2f}")
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter if c else Qt.AlignLeft | Qt.AlignVCenter)
                t.setItem(r, c, it)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        if not stages:
            t.setRowCount(1)
            t.setItem(0, 0, QTableWidgetItem("The RF budget is available in envelope mode."))

    def _draw_digital(self):
        for p in (self.p_const, self.p_eye_i, self.p_eye_q):
            p.clear()
        self.lbl_meas.clear()
        if self.result is None or not self.cb_demod.count():
            return
        m = self.result.measurements[self.cb_demod.currentText()]
        self.lbl_meas.setText(m.summary())
        if not m.ok:
            return
        fsk = m.scheme in ("2fsk", "4fsk", "msk", "gmsk", "gfsk")
        c = m.constellation
        if fsk:
            y, edges = np.histogram(np.real(c), bins=120)
            self.p_const.plot(edges, y, stepMode="center", fillLevel=0, brush=(31, 119, 180, 120), pen=BLUE)
            for lv in np.real(m.ideal):
                self.p_const.addItem(pg.InfiniteLine(lv, angle=90, pen=pg.mkPen(RED)))
            self.p_const.setTitle(f"{m.scheme} levels at the decision instant")
            self.p_const.getViewBox().setAspectLocked(False)
        else:
            self.p_const.plot(c.real, c.imag, pen=None, symbol="o", symbolSize=3, symbolPen=None,
                              symbolBrush=(31, 119, 180, 110))
            self.p_const.plot(m.ideal.real, m.ideal.imag, pen=None, symbol="+", symbolSize=14,
                              symbolPen=pg.mkPen(RED, width=2), symbolBrush=None)
            self.p_const.setTitle(f"constellation ({m.scheme})")
            self.p_const.getViewBox().setAspectLocked(True)
        eyes = [m.eye] if m.eye_q is None else [m.eye, m.eye_q]
        span = min(np.min(e) for e in eyes), max(np.max(e) for e in eyes)
        self._eye(self.p_eye_i, m.eye, BLUE, "frequency eye" if fsk else "eye, I", span)
        if m.eye_q is not None:
            self._eye(self.p_eye_q, m.eye_q, GREEN, "eye, Q", span)
            self.p_eye_q.show()
        else:
            self.p_eye_q.hide()

    @staticmethod
    def _eye(p, traces, colour, title, span):
        """Draw one eye. ``span`` is the (lowest, highest) level that auto-ranging must fit."""
        n = traces.shape[1]
        t = np.tile(np.append(np.linspace(-1, 1, n), np.nan), traces.shape[0])
        y = np.hstack([traces, np.full((traces.shape[0], 1), np.nan)]).ravel()
        p.plot(t, y, pen=pg.mkPen(colour, width=1), connect="finite")
        p.plot([0, 0], list(span), pen=pg.mkPen(0, 0, 0, 0))  # invisible; gives I and Q the same extent
        p.setTitle(title)
        p.setLabel("bottom", "time (symbols)")

    # ------------------------------------------------------------ export
    def _export(self):
        if self.result is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export plots to", str(Path(self.path).parent))
        if not folder:
            return
        saved = self.export_plots(folder)
        self.statusBar().showMessage("Saved " + ", ".join(Path(s).name for s in saved))

    def export_plots(self, folder: str) -> list[str]:
        """Write the matplotlib signal train (and constellation/eye) PNGs, as ``rfsim run`` does."""
        import matplotlib

        matplotlib.use("Agg")
        from ..plots import plot_digital, plot_signal_train

        stem = Path(self.path).stem
        out = [str(Path(folder) / f"{stem}_signal_train.png")]
        plot_signal_train(self.result, path=out[0])
        if self.result.measurements:
            out.append(str(Path(folder) / f"{stem}_digital.png"))
            plot_digital(self.result, path=out[-1])
        return out


def _tscale(tmax: float):
    for s, u in ((1.0, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns")):
        if tmax >= s:
            return s, u
    return 1e-12, "ps"
