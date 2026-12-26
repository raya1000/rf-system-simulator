"""Desktop results viewer (PySide6 + pyqtgraph), in a window of its own.

Install with ``pip install rfsim[viewer]``. Three ways in:

* ``rfsim view diagram.json`` from a terminal;
* ``rfsim.viewer.launch("diagram.json")`` from another program, such as a
  schematic-capture Simulate command: starts the viewer as its own process;
* ``rfsim.viewer.open_window("diagram.json")`` inside a running Qt
  application: opens a separate top-level window in the same process.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def launch(diagram: str | Path, net: str | None = None, auto_rerun: bool = True) -> subprocess.Popen:
    """Open the viewer for ``diagram`` in a new process and return at once."""
    single_file = getattr(sys.modules["rfsim"], "SINGLE_FILE", None)  # set by the one-file build
    start = [single_file, "view"] if single_file else ["-m", "rfsim.viewer"]
    cmd = [sys.executable, *start, str(Path(diagram).resolve())]
    if net:
        cmd += ["--net", net]
    if not auto_rerun:
        cmd += ["--no-watch"]
    kwargs = {}
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def open_window(diagram: str | Path | None = None, net: str | None = None, parent=None, **settings):
    """Show a viewer window inside an existing QApplication and return it.

    Keep a reference to the returned window, or Qt will close it."""
    from .window import ViewerWindow

    win = ViewerWindow(parent=parent, settings=settings)
    win.show()
    if diagram:
        win.open_diagram(str(diagram), select_net=net)
    return win


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="rfsim view", description="RF simulator results viewer")
    ap.add_argument("diagram", nargs="?")
    ap.add_argument("--net", help="net to show first")
    ap.add_argument("--fs")
    ap.add_argument("--tstop")
    ap.add_argument("--no-watch", action="store_true", help="do not re-run when the file changes")
    ap.add_argument("--screenshot", help=argparse.SUPPRESS)  # save a PNG after the first run and quit
    args = ap.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    from .window import ViewerWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("rfsim viewer")
    win = ViewerWindow(settings={"fs": args.fs, "tstop": args.tstop}, watch=not args.no_watch)
    win.resize(1500, 900)
    win.show()
    if args.screenshot:
        win.finished_run.connect(lambda: _shot(win, args.screenshot, app))
    if args.diagram:
        win.open_diagram(args.diagram, select_net=args.net)
    return app.exec()


def _shot(win, path, app):
    from PySide6.QtCore import QTimer

    def grab():
        win.grab().save(path)
        app.quit()

    QTimer.singleShot(300, grab)
