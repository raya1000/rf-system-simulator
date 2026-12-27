"""Parameters of the clicked block: see them, change them, and save them to the schematic."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QLabel, QPushButton, QStyledItemDelegate,
                               QStyleOptionViewItem, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..edits import Param, parameters, spell_mega

EDITED = QColor("#fdf1d8")
GREY = QColor("#8a929b")


class _Choice(QComboBox):
    def wheelEvent(self, ev):  # scrolling the table must not change values
        ev.ignore()


class _DefaultHint(QStyledItemDelegate):
    """Shows the simulator's default in grey where a value is not set."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        hint = index.data(Qt.UserRole)
        if hint and not index.data(Qt.DisplayRole):
            option.text = hint
            option.features |= QStyleOptionViewItem.ViewItemFeature.HasDisplay
            option.palette.setColor(QPalette.Text, GREY)


class ParamPane(QWidget):
    """Holds the unsaved edits. ``edited`` fires when they change and a run is due."""

    edited = Signal()
    saveRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.edits: dict[str, str] = {}  # "REF.param" -> text
        self.ref: str | None = None
        self._graph = None
        self._loops: dict = {}  # refdes -> LoopStatus of the last run
        self._path = ""
        self._rows: list[Param] = []
        self._filling = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        self.title = QLabel("Click a block to see its parameters")
        self.title.setWordWrap(True)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Interactive)
        self.table.setColumnWidth(1, 120)
        self.table.setItemDelegateForColumn(1, _DefaultHint(self.table))
        self.table.itemChanged.connect(self._item_changed)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.bt_undo = QPushButton("Undo this block")
        self.bt_undo.setToolTip("Go back to the saved values of this block")
        self.bt_undo.clicked.connect(self.undo_block)
        self.bt_undo_all = QPushButton("Undo all")
        self.bt_undo_all.clicked.connect(self.undo_all)
        self.bt_save = QPushButton("Save to schematic")
        self.bt_save.setToolTip("Write the changes to the schematic (.schx) and the JSON circuit")
        self.bt_save.clicked.connect(self.saveRequested)
        row = QHBoxLayout()
        row.addWidget(self.bt_undo)
        row.addWidget(self.bt_undo_all)
        lay.addWidget(self.title)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.note)
        lay.addLayout(row)
        lay.addWidget(self.bt_save)
        self._update_state()

    # ------------------------------------------------------------ filling
    def set_result(self, res, path: str) -> None:
        self._graph, self._path, self._loops = res.graph, path, res.loops
        self.show_block(self.ref)

    def show_block(self, ref: str | None) -> None:
        g = self._graph
        if g is None or ref is None or (ref not in g.blocks and ref not in g.netlist.subsystems):
            self.ref = None
            self._rows = []
            self.table.setRowCount(0)
            self.title.setText("Click a block to see its parameters")
            self._update_state()
            return
        self.ref = ref
        sub = g.netlist.subsystems.get(ref)
        text = f"<b>{ref}</b> &nbsp;{sub.title if sub else g.blocks[ref].type_name}"
        if ref in self._loops:  # how the PLL or AGC did in the last run
            text += f"<br>{self._loops[ref].text.removeprefix(ref).strip()}"
        self.title.setText(text)
        self._rows = parameters(g, ref, self._path)
        # a subsystem inside another one is changed through its own blocks
        self._fixed = sub is not None and "." in ref
        self._filling = True
        self.table.setRowCount(len(self._rows))
        for r, p in enumerate(self._rows):
            self._fill_row(r, p)
        self._filling = False
        self._update_state()

    def _fill_row(self, r: int, p: Param) -> None:
        name = QTableWidgetItem((p.label or p.key) + (f" ({p.unit})" if p.unit else ""))
        name.setFlags(Qt.ItemIsEnabled)
        tip = [p.key]
        if p.default:
            tip.append(f"blank uses {p.default}")
        if not p.used:
            tip.append("the last run did not use this parameter")
            name.setForeground(GREY)
        name.setToolTip("\n".join(tip))
        self.table.setItem(r, 0, name)
        text = self.edits.get(f"{self.ref}.{p.key}", p.value)
        hint = f"{p.default} ({p.origin})" if p.default else ""  # what a blank value means
        self.table.removeCellWidget(r, 1)
        item = QTableWidgetItem("" if p.choices else text)
        item.setToolTip("\n".join(tip))
        if self._fixed:
            item.setFlags(Qt.ItemIsEnabled)
        if not text and p.default:
            item.setData(Qt.UserRole, hint)
            item.setToolTip(f"not set: uses {hint}")
        self.table.setItem(r, 1, item)
        if p.choices:
            cb = _Choice()
            if text == "" or p.optional:
                cb.addItem(hint, "")
            for value in p.choices + ([text] if text and text not in p.choices else []):
                cb.addItem(value, value)
            cb.setCurrentIndex(cb.findData(text))
            cb.setToolTip("\n".join(tip))
            cb.currentIndexChanged.connect(lambda i, r=r, cb=cb: self.set_value(self._rows[r].key, cb.itemData(i)))
            self.table.setCellWidget(r, 1, cb)
        if f"{self.ref}.{p.key}" in self.edits:
            name.setBackground(EDITED)
            item.setBackground(EDITED)

    def _update_state(self, message: str = "") -> None:
        n = len(self.edits)
        mine = self.ref is not None and any(k.rpartition(".")[0] == self.ref for k in self.edits)
        self.bt_undo.setEnabled(mine)
        self.bt_undo_all.setEnabled(n > 0)
        self.bt_save.setEnabled(n > 0)
        parts = [message] if message else []
        if self.ref and "." in self.ref:
            parts.append(f"Changes here apply to {self.ref.partition('.')[0]} only, not to other copies of its diagram.")
        if n:
            parts.append(f"{n} unsaved change{'s' * (n != 1)}: " + ", ".join(self.edits))
        self.note.setText("\n".join(parts))

    # ------------------------------------------------------------ editing
    def _item_changed(self, item: QTableWidgetItem) -> None:
        if not self._filling and item.column() == 1:
            self.set_value(self._rows[item.row()].key, item.text())

    def set_value(self, key: str, text: str) -> bool:
        """Change one parameter of the shown block. Returns False if it was refused."""
        p = next(p for p in self._rows if p.key == key)
        text = text.strip()
        target = f"{self.ref}.{key}"
        problem = p.problem(text)
        if problem:
            self._refresh(problem)  # puts the old value back
            return False
        if p.numeric:
            text = spell_mega(text)
        if text == self.edits.get(target, p.value):
            return True
        self.edits[target] = text
        self._refresh()
        self.edited.emit()
        return True

    def _refresh(self, message: str = "") -> None:
        """Redraw the table once the cell that changed has finished its own event."""
        self._update_state(message)

        def later():
            self.show_block(self.ref)
            self._update_state(message)

        QTimer.singleShot(0, later)

    def undo_block(self) -> None:
        self._drop(lambda k: k.rpartition(".")[0] == self.ref)

    def undo_all(self) -> None:
        self._drop(lambda k: True)

    def _drop(self, which) -> None:
        self.edits = {k: v for k, v in self.edits.items() if not which(k)}
        self._update_state()
        self.edited.emit()

    def saved(self, message: str) -> None:
        self.edits = {}
        self.show_block(self.ref)
        self._update_state(message)
