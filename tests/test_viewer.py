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
