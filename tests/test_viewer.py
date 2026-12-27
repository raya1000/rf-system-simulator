"""Desktop viewer, run off-screen. Skipped when PySide6 / pyqtgraph are not installed."""

import json
import os
import shutil
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pyqtgraph")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

import rfsim.viewer as viewer  # noqa: E402
from rfsim.units import format_value, parse_value  # noqa: E402
from rfsim.viewer.window import ViewerWindow  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait_run(win, action, timeout=60):
    loop = QEventLoop()
    win.finished_run.connect(loop.quit)
    QTimer.singleShot(int(timeout * 1000), loop.quit)
    action()
    t = time.time()
    loop.exec()
    win.finished_run.disconnect(loop.quit)
    assert time.time() - t < timeout, "the run did not finish"


def test_opens_and_fills_every_pane(app):
    win = ViewerWindow(watch=False)
    win.resize(1400, 850)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "qpsk_link.json"), select_net="IFA"))
    assert win.result is not None and win.net == "IFA"
    assert set(win.diagram.nets) == set(win.result.graph.driver)
    assert win.netlist.count() == len(win.result.graph.nets_in_order())
    assert win.budget.rowCount() == 7 and win.budget.item(1, 0).text() == "X1"
    assert win.tabs.isTabEnabled(win.tabs.indexOf(win.tab_digital))
    assert "U2 qpsk" in win.lbl_meas.text() and "RF budget" in win.report.toPlainText()
    assert win.cb_comp_t.currentData() == pytest.approx(10.7e6)
    assert win.p_time.getPlotItem().listDataItems() and win.p_fine.getPlotItem().listDataItems()
    win.close()


def test_clicking_a_wire_or_list_entry_selects_the_net(app):
    win = ViewerWindow(watch=False)
    win.resize(1400, 850)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "simple_rx.json")))
    item = win.diagram.nets["N003"]
    pt = item.path().pointAtPercent(0.05)
    QTest.mouseClick(win.diagram.viewport(), Qt.LeftButton, pos=win.diagram.mapFromScene(pt))
    assert win.net == "N003" and win.diagram.selected == "N003"
    row = [win.netlist.item(i).data(Qt.UserRole) for i in range(win.netlist.count())].index("N005")
    win.netlist.setCurrentRow(row)
    assert win.net == "N005"
    assert not win.tabs.isTabEnabled(win.tabs.indexOf(win.tab_digital))  # no digital receiver here
    win.close()


def test_reruns_when_the_file_is_saved_again(app, tmp_path):
    path = tmp_path / "rx.json"
    shutil.copy(EXAMPLES / "simple_rx.json", path)
    win = ViewerWindow(watch=True)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(path), select_net="N004"))
    n1 = win.result.settings.n
    data = json.loads(path.read_text())
    data["directives"] = data["directives"].replace("tstop=10m", "tstop=20m")
    wait_run(win, lambda: path.write_text(json.dumps(data)))
    assert win.result.settings.n == 2 * n1
    assert win.net == "N004"  # the selected net is kept
    win.close()


def test_settings_override_the_diagram_and_errors_are_reported(app, tmp_path):
    win = ViewerWindow(watch=False)
    win.show()
    win.ed_tstop.setText("2m")
    win.cb_noise.setCurrentIndex(2)
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "simple_rx.json")))
    assert win.result.settings.tstop == pytest.approx(2e-3) and not win.result.settings.noise
    bad = tmp_path / "bad.json"
    data = json.loads((EXAMPLES / "simple_rx.json").read_text())
    data["elements"][0]["type"] = "flux_capacitor"
    bad.write_text(json.dumps(data))
    wait_run(win, lambda: win.open_diagram(str(bad)))
    assert "flux_capacitor" in win.report.toPlainText()
    assert win.tabs.currentWidget() is win.report
    win.close()


@pytest.mark.parametrize("value, text", [(100e3, "100k"), (10.7e6, "10.7Meg"), (2e9, "2G"), (0.2, "200m"),
                                         (2.0, "2"), (20e-6, "20u"), (999999.99, "1Meg"), (0.0, "0")])
def test_format_value_reads_back(value, text):
    assert format_value(value) == text and parse_value(text) == pytest.approx(value)


def test_blank_fs_and_tstop_boxes_show_the_values_in_use(app, tmp_path):
    win = ViewerWindow(watch=False)
    win.show()
    shown = lambda: (win.ed_fs.placeholderText(), win.ed_tstop.placeholderText())  # noqa: E731
    assert shown() == ("diagram", "diagram")  # nothing open yet
    win.open_diagram(str(EXAMPLES / "qpsk_link.json"))
    assert shown() == ("48k", "2")  # at once, before the run ends
    wait_run(win, lambda: None)
    assert shown() == ("48k", "2") and win.settings() == {}  # shown, not typed in
    # a typed value leaves the diagram's value to come back to
    win.ed_tstop.setText("1")
    wait_run(win, win.run)
    assert win.result.settings.tstop == 1 and shown() == ("48k", "2")
    assert "Diagram: 2\nLast run: 1" in win.ed_tstop.toolTip()
    win.ed_tstop.clear()
    # no .sim line: the defaults, and in passband mode what the planner chose
    data = json.loads((EXAMPLES / "simple_rx.json").read_text())
    data["directives"] = ""
    path = tmp_path / "plain.json"
    path.write_text(json.dumps(data))
    wait_run(win, lambda: win.open_diagram(str(path)))
    assert shown() == ("100k", "10m") and "Not set in the diagram" in win.ed_fs.toolTip()
    win.cb_mode.setCurrentText("passband")
    wait_run(win, win.run)
    assert parse_value(win.ed_fs.placeholderText()) == pytest.approx(win.result.settings.fs)
    assert shown()[1] == "10u"
    # a diagram that cannot run still shows its own values
    data["directives"] = ".sim fs=20k tstop=5m"
    data["elements"][0]["type"] = "flux_capacitor"
    path.write_text(json.dumps(data))
    wait_run(win, win.run)
    assert shown() == ("20k", "5m")
    win.close()


def test_export_writes_pngs(app, tmp_path):
    win = ViewerWindow(watch=False)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "gmsk_fading.json")))
    files = win.export_plots(str(tmp_path))
    assert [Path(f).name for f in files] == ["gmsk_fading_signal_train.png", "gmsk_fading_digital.png"]
    assert all(Path(f).stat().st_size > 10_000 for f in files)
    win.close()


def test_launch_starts_a_separate_process(monkeypatch):
    calls = []
    monkeypatch.setattr(viewer.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)) or "proc")
    assert viewer.launch("examples/qpsk_link.json", net="IFA") == "proc"
    cmd, kw = calls[0]
    assert cmd[1:3] == ["-m", "rfsim.viewer"] and Path(cmd[3]).is_absolute() and cmd[-2:] == ["--net", "IFA"]
    assert kw.get("start_new_session") or kw.get("creationflags")


def test_subsystems_open_on_double_click_and_from_the_net_list(app):
    win = ViewerWindow(watch=True)
    win.resize(1400, 850)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "receiver.json"), select_net="IFOUT"))
    d = win.diagram
    assert d.level == "" and set(d.nets) == {"ANT", "LO", "IF1", "IF2", "IFOUT"}
    box = next(i for i in d.scene().items() if getattr(i, "ref", "") == "U1")
    QTest.mouseDClick(d.viewport(), Qt.LeftButton, pos=d.mapFromScene(box.rect.center()))
    QTest.qWait(50)
    assert d.level == "U1" and "U1.N002" in d.nets and "ANT" in d.nets  # ANT comes in through a port
    assert win.act_up.isVisible()
    win.show_net("U1.N002")
    assert d.selected == "U1.N002" and d.level == "U1"
    win.show_net("U2.N001")  # picked in the list: the drawing follows
    assert d.level == "U2" and win.net == "U2.N001"
    win.act_up.trigger()
    assert d.level == "" and not win.act_up.isVisible()
    watched = {Path(f).name for f in win._watcher.files()}
    assert {"receiver.json", "front_end.json", "if_strip.json", "lna.s2p"} <= watched
    win.close()


def test_sweep_pane_runs_stops_and_saves(app, tmp_path):
    win = ViewerWindow(watch=False)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "simple_rx.json")))
    pane = win.sweep
    assert pane.cb_param[0].currentText() == "AT1.db" and pane.ed_values[1].text() == "10,20,30"

    def wait(action):
        loop = QEventLoop()
        pane.finished.connect(loop.quit)
        QTimer.singleShot(60000, loop.quit)
        action()
        loop.exec()
        pane.finished.disconnect(loop.quit)

    pane.ed_values[0].setText("50,70")
    wait(pane.run)
    assert len(pane.result.data) == 6 and "AT1.db" in pane.table.toPlainText()
    assert [Path(f).name for f in pane.save(str(tmp_path / "s.csv"))] == ["s.csv", "s.png"]
    pane.ed_values[0].setText("0:0.1:90")
    wait(lambda: (pane.run(), QTimer.singleShot(200, pane._run_or_stop)))
    assert 0 < len(pane.result.data) < 2703  # stopped early, finished points kept
    pane.ed_measure.setText("colour")
    wait(pane.run)
    assert "unknown measurement" in pane.table.toPlainText()
    win.close()


def _copy_receiver(tmp_path):
    for f in ("receiver.json", "front_end.json", "if_strip.json", "lna.s2p", "crystal_filter_10m7.s2p"):
        shutil.copy(EXAMPLES / f, tmp_path)
    return tmp_path / "receiver.json"


def _click_block(win, ref):
    d = win.diagram
    box = next(i for i in d.scene().items() if getattr(i, "ref", "") == ref)
    QTest.mouseClick(d.viewport(), Qt.LeftButton, pos=d.mapFromScene(box.rect.center()))


def _cell(pane, key):
    return pane.table.item([p.key for p in pane._rows].index(key), 1)


def test_click_a_block_edit_it_undo_and_save(app, tmp_path):
    path = _copy_receiver(tmp_path)
    win = ViewerWindow(watch=False)
    win.resize(1400, 850)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(path), select_net="IFOUT"))
    win.cb_noise.setCurrentIndex(2)
    wait_run(win, win.run)
    level = lambda: win.result.tone_dbm("IFOUT", 10.7e6)  # noqa: E731
    start = level()
    _click_block(win, "V1")
    pane = win.params
    assert pane.ref == "V1" and win.diagram.block == "V1" and _cell(pane, "power").text() == "-80"
    wait_run(win, lambda: _cell(pane, "power").setText("-75"))  # typing in the cell runs again
    assert level() - start == pytest.approx(5, abs=0.02)
    assert "1 unsaved change: V1.power" in pane.note.text() and win.net == "ANT"
    _cell(pane, "power").setText("loud")
    QTest.qWait(50)
    assert "needs a number" in pane.note.text() and _cell(pane, "power").text() == "-75"
    wait_run(win, lambda: _cell(pane, "freq").setText("14.2000M"))
    assert pane.edits["V1.freq"] == "14.2000Meg"

    win.show_net("U2.N001")  # into a subsystem: only this copy changes
    _click_block(win, "U2.A1")
    wait_run(win, lambda: _cell(pane, "gain").setText("33"))
    assert "U2 only" in pane.note.text() and level() - start == pytest.approx(8, abs=0.02)
    wait_run(win, pane.undo_block)
    assert list(pane.edits) == ["V1.power", "V1.freq"] and _cell(pane, "gain").text() == "30"
    wait_run(win, lambda: _cell(pane, "gain").setText("33"))

    path.with_suffix(".schx").write_text(json.dumps({
        "format": "schemcap-schematic", "components": [{"refdes": r, "symbol": "x", "props": {}} for r in ("V1", "U2")]}))
    assert win.save_edits() and not pane.edits
    parts = {c["refdes"]: c["props"] for c in json.loads(path.with_suffix(".schx").read_text())["components"]}
    assert parts == {"V1": {"power": "-75", "freq": "14.2000Meg"}, "U2": {"params": "A1.gain=33"}}
    wait_run(win, win.run)
    assert level() - start == pytest.approx(8, abs=0.02)
    assert win.close()


def test_pick_scheme_and_data_pattern_from_lists(app):
    win = ViewerWindow(watch=False)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "qpsk_link.json")))
    pane = win.params
    box = lambda key: pane.table.cellWidget([p.key for p in pane._rows].index(key), 1)  # noqa: E731
    demod = next(r for r, b in win.result.graph.blocks.items() if b.type_name == "dig_demod")
    pane.show_block("U1")
    assert box("scheme").currentText() == "qpsk" and box("data").currentText() == "prbs15 (default)"
    wait_run(win, lambda: box("scheme").setCurrentIndex(box("scheme").findData("16qam")))
    wait_run(win, lambda: box("data").setCurrentIndex(box("data").findData("prbs9")))
    assert pane.edits == {"U1.scheme": "16qam", "U1.data": "prbs9"}
    pane.show_block(demod)
    assert box("scheme").currentText() == "16qam (from U1)" and box("data").currentText() == "prbs9 (from U1)"
    assert win.result.graph.blocks[demod].measurement.scheme == "16qam"
    wait_run(win, lambda: box("data").setCurrentIndex(box("data").findData("prbs9")))
    wait_run(win, lambda: box("data").setCurrentIndex(box("data").findData("")))  # blank again
    assert pane.edits[f"{demod}.data"] == "" and box("data").currentText() == "prbs9 (from U1)"
    pane.edits = {}
    assert win.close()


def test_closing_with_unsaved_changes_asks(app, tmp_path, monkeypatch):
    from rfsim.viewer import window

    path = _copy_receiver(tmp_path)
    win = ViewerWindow(watch=False)
    win.show()
    wait_run(win, lambda: win.open_diagram(str(path)))
    win.show_block("V1")
    wait_run(win, lambda: win.params.set_value("power", "-60"))
    answers = [window.QMessageBox.Cancel, window.QMessageBox.Discard]
    monkeypatch.setattr(window.QMessageBox, "question", lambda *a, **k: answers.pop(0))
    assert not win.close()
    assert win.close() and "-60" not in path.read_text()


def test_clicking_a_loop_shows_how_it_did(app):
    win = ViewerWindow(watch=False)
    wait_run(win, lambda: win.open_diagram(str(EXAMPLES / "costas_bpsk.json")))
    assert win.net == "DATA"  # not the control voltage
    from rfsim.viewer.diagram import layout
    pos = layout(win.result.graph)
    assert pos["PLL1"][1] == 1 and pos["MX1"][1] == 0  # below the wire from A1 to the mixer
    win.params.show_block("PLL1")
    assert "locked at" in win.params.title.text()
    win.close()


def test_about_shows_the_revision_and_its_date(app, monkeypatch):
    import rfsim
    from rfsim.viewer import window
    shown = []
    monkeypatch.setattr(window.QMessageBox, "about", lambda _parent, title, text: shown.append(text))
    win = ViewerWindow(watch=False)
    help_menu = next(a.menu() for a in win.menuBar().actions() if a.text() == "&Help")
    next(a for a in help_menu.actions() if a.text() == "&About").trigger()
    assert len(shown) == 1
    assert f"Revision {rfsim.__version__}" in shown[0] and rfsim.__date__ in shown[0]
    win.close()


def test_eye_plots_keep_equal_widths_and_scales(app):
    win = ViewerWindow(watch=False)
    win.resize(1500, 900)
    win.show()
    plots = (win.p_const, win.p_eye_i, win.p_eye_q)

    def show(name):
        wait_run(win, lambda: win.open_diagram(str(EXAMPLES / name)))
        win.tabs.setCurrentWidget(win.tab_digital)
        QTest.qWait(100)

    def check():
        widths = [p.width() for p in plots]
        assert max(widths) - min(widths) <= 2, widths
        lo, hi = win.p_eye_i.viewRange()[1]
        assert win.p_eye_q.viewRange()[1] == pytest.approx([lo, hi], abs=0.02)
        m = win.result.measurements["U2"]
        assert lo <= min(m.eye.min(), m.eye_q.min()) and hi >= max(m.eye.max(), m.eye_q.max())

    show("qpsk_ber.json")
    check()
    show("gmsk_fading.json")  # no Q eye, so its plot is hidden
    assert win.p_eye_q.isHidden()
    show("qpsk_ber.json")
    check()
    # after zooming, the "A" button on either plot fits both eyes again
    for p in plots[1:]:
        p.setYRange(-0.2, 0.2)
        QTest.qWait(50)
        p.getPlotItem().autoBtnClicked()
        QTest.qWait(50)
        check()
    # the other eye may be the larger one
    m = win.result.measurements["U2"]
    m.eye_q = 3 * m.eye_q
    win._draw_digital()
    QTest.qWait(50)
    check()
    win.close()
