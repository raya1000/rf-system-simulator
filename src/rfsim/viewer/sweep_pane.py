"""The viewer's Sweep tab: set up a parameter sweep, run it and plot the measurements."""

from __future__ import annotations

import threading
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from ..edits import load_edited
from ..sweep import (SweepResult, axis_scale, default_measures, format_sweep, header, parse_measures,
                     parse_sweep_directive, parse_values, run_sweep, write_csv)

COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
NOT_SWEPT = {"file", "params", "inputs"}


def _worker(path: str, params: dict, measures: list[str], settings: dict, box: list, stop: threading.Event,
            edits: dict):
    def progress(i, n):
        box.append(("progress", i, n))
        return not stop.is_set()

    try:
        box.append(("done", run_sweep(load_edited(path, edits), params, measures, progress,
                                          base_dir=str(Path(path).parent), **settings)))
    except Exception as exc:  # shown in the pane
        box.append(("failed", f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=3)}"))


class SweepPane(QWidget):
    """``window`` supplies the diagram path and the run settings."""

    finished = Signal()

    def __init__(self, window):
        super().__init__()
        self._window = window
        self.result: SweepResult | None = None
        self._box: list = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._check)
        self._loaded_from = None  # (path, directive) the fields were last filled from

        lay = QVBoxLayout(self)
        g = QGridLayout()
        self.cb_param = [self._combo(), self._combo()]
        self.ed_values = [QLineEdit(), QLineEdit()]
        for ed in self.ed_values:
            ed.setPlaceholderText("0:5:40 (start:step:stop) or 1M, 2M, 5M")
            ed.returnPressed.connect(self.run)
        self.ed_measure = QLineEdit()
        self.ed_measure.setPlaceholderText("power(NET), power(NET, 10M), freq(NET), gain, nf, iip3, oip3, snr, ber, evm, lock, "
                                           "phase_error, agc_gain")
        self.ed_measure.returnPressed.connect(self.run)
        g.addWidget(QLabel("sweep"), 0, 0)
        g.addWidget(QLabel("for each (optional)"), 1, 0)
        for k in (0, 1):
            g.addWidget(self.cb_param[k], k, 1)
            g.addWidget(QLabel("over"), k, 2)
            g.addWidget(self.ed_values[k], k, 3)
        g.addWidget(QLabel("measure"), 2, 0)
        g.addWidget(self.ed_measure, 2, 1, 1, 3)
        self.bt_run = QPushButton("Run sweep")
        self.bt_run.clicked.connect(self._run_or_stop)
        self.bt_save = QPushButton("Save CSV and plot…")
        self.bt_save.clicked.connect(self._save)
        self.bt_save.setEnabled(False)
        self.lbl = QLabel()
        g.addWidget(self.bt_run, 0, 4)
        g.addWidget(self.bt_save, 1, 4)
        g.addWidget(self.lbl, 2, 4)
        g.setColumnStretch(3, 1)
        lay.addLayout(g)
        split = QSplitter(Qt.Horizontal)
        self.plots = pg.GraphicsLayoutWidget()
        self.table = QPlainTextEdit()
        self.table.setReadOnly(True)
        self.table.setLineWrapMode(QPlainTextEdit.NoWrap)
        f = QFont("Consolas")
        f.setStyleHint(QFont.Monospace)
        self.table.setFont(f)
        split.addWidget(self.plots)
        split.addWidget(self.table)
        split.setSizes([800, 400])
        lay.addWidget(split, 1)

    @staticmethod
    def _combo() -> QComboBox:
        cb = QComboBox()
        cb.setEditable(True)
        cb.setInsertPolicy(QComboBox.NoInsert)
        cb.setMinimumWidth(200)
        cb.lineEdit().setPlaceholderText("REF.param")
        return cb

    # ------------------------------------------------------------ setup
    def set_result(self, res) -> None:
        """Offer the diagram's parameters, and its ``.sweep`` line when that is new."""
        nl = res.graph.netlist
        names = [f"{e.refdes}.{k}" for e in nl.elements for k in e.props if k not in NOT_SWEPT]
        for cb in self.cb_param:
            text = cb.currentText()
            cb.clear()
            cb.addItems(names)
            cb.setCurrentText(text)
        if (self._window.path, nl.directives) != self._loaded_from:
            self._loaded_from = (self._window.path, nl.directives)
            line = next((ln for ln in nl.directives.splitlines() if ln.strip().lower().startswith(".sweep")), "")
            try:
                params, measures = parse_sweep_directive(line)
            except ValueError as exc:
                self.table.setPlainText(f"The diagram's .sweep line has a mistake:\n{exc}")
                return
            tokens = [t.partition("=")[2] for t in line.split() if t.partition("=")[0] in params]
            for k in (0, 1):
                self.cb_param[k].setCurrentText(list(params)[k] if k < len(params) else "")
                self.ed_values[k].setText(tokens[k] if k < len(tokens) else "")
            self.ed_measure.setText(", ".join(measures or default_measures(res)))

    # ------------------------------------------------------------ running
    def _run_or_stop(self):
        if self._thread is not None:
            self._stop.set()
            self.lbl.setText("stopping…")
        else:
            self.run()

    def run(self) -> None:
        if self._thread is not None or not self._window.path:
            return
        try:
            params = {cb.currentText().strip(): parse_values(ed.text())
                      for cb, ed in zip(self.cb_param, self.ed_values) if cb.currentText().strip()}
            measures = parse_measures(self.ed_measure.text())
            settings = self._window.settings()
        except ValueError as exc:
            self.table.setPlainText(str(exc))
            return
        self._stop.clear()
        self._box = []
        self.bt_run.setText("Stop")
        self.lbl.setText("running…")
        self._thread = threading.Thread(target=_worker, daemon=True, args=(
            self._window.path, params, measures, settings, self._box, self._stop,
            dict(self._window.params.edits)))
        self._thread.start()
        self._timer.start()

    def _check(self):
        while self._box:
            msg = self._box.pop(0)
            if msg[0] == "progress":
                self.lbl.setText(f"{msg[1]} of {msg[2]}")
                continue
            self._timer.stop()
            self._thread = None
            self.bt_run.setText("Run sweep")
            if msg[0] == "done":
                self.show_sweep(msg[1])
            else:
                self.lbl.setText("failed")
                self.table.setPlainText(msg[1])
            self.finished.emit()
            return

    # ------------------------------------------------------------ results
    def show_sweep(self, res: SweepResult) -> None:
        self.result = res
        self.bt_save.setEnabled(True)
        self.lbl.setText(f"{len(res.data)} points")
        self.table.setPlainText(format_sweep(res))
        self.plots.clear()
        numeric = all(not isinstance(v, str) for v in res.values[0])
        s, u = axis_scale(res.values[0]) if numeric else (1.0, "")
        first = None
        for row, m in enumerate(res.measures):
            p = self.plots.addPlot(row=row, col=0)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setLabel("left", header(m))
            p.getAxis("left").setWidth(70)
            log = m.startswith("ber")
            if log:
                p.setLogMode(y=True)
            curves = res.curves(m)
            if row == 0 and len(curves) > 1:
                p.addLegend(offset=(-10, 10), brush=pg.mkBrush(255, 255, 255, 220))
            for k, (label, x, y) in enumerate(curves):
                xs = np.array(x, dtype=float) / s if numeric else np.arange(len(x), dtype=float)
                ok = np.isfinite(y) & ((y > 0) | (not log))
                c = COLOURS[k % len(COLOURS)]
                p.plot(xs[ok], y[ok], pen=pg.mkPen(c, width=2), symbol="o", symbolSize=5, symbolBrush=c,
                       symbolPen=None, name=label or None)
            if not numeric:
                p.getAxis("bottom").setTicks([list(enumerate(res.values[0]))])
            if first is None:
                first = p
            else:
                p.setXLink(first)
            if row == len(res.measures) - 1:
                p.setLabel("bottom", res.targets[0] + (f" ({u})" if u else ""))

    def _save(self):
        start = str(Path(self._window.path).with_name(Path(self._window.path).stem + "_sweep.csv"))
        path, _ = QFileDialog.getSaveFileName(self, "Save sweep", start, "CSV (*.csv)")
        if path:
            self.save(path)

    def save(self, path: str) -> list[str]:
        """Write the table to ``path`` (CSV) and the plot beside it (PNG)."""
        import matplotlib

        matplotlib.use("Agg")
        from ..sweep import plot_sweep

        png = str(Path(path).with_suffix(".png"))
        write_csv(self.result, path)
        plot_sweep(self.result, png)
        self.lbl.setText("saved")
        return [path, png]
