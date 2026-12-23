"""Block diagram drawn from the netlist, with clickable nets.

schemcap-circuit JSON carries no coordinates, so blocks are placed in
columns by signal depth (sources on the left) and nets are routed as
right-angle wires from the driving pin to each load.

A subsystem block is drawn as one box; double-click opens the diagram inside.
"""

from __future__ import annotations

from types import SimpleNamespace

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPainterPathStroker, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView

from ..blocks import IN, LO, OUT
from ..engine import Graph
from ..netlist import Pin

BW, BH = 120.0, 56.0  # block size
DX, DY = 200.0, 100.0  # column and row pitch
WIRE = QColor("#5a6270")
SEL = QColor("#d1495b")


class _Box:
    """What the drawing needs of a block, for boxes that are not simulator blocks."""

    def __init__(self, type_name: str, pins: list[Pin], roles: dict[str, str]):
        self.type_name = type_name
        self.element = SimpleNamespace(pins=pins)
        self._roles = roles

    def pin_role(self, name: str) -> str:
        return self._roles.get(name, "ref")


def level_graph(graph, level: str = "") -> Graph:
    """The graph as drawn at one level of the hierarchy: "" for the top diagram, or a
    subsystem's designator. Subsystems become single boxes, and signals that enter the
    level through its pins come from boxes of type ``port``."""
    subs = graph.netlist.subsystems
    if not subs:
        return graph
    prefix = f"{level}." if level else ""
    children = [r for r in subs if r.startswith(prefix) and "." not in r[len(prefix):]]

    def node(ref: str) -> str:
        return next((c for c in children if ref.startswith(c + ".")), ref)

    blocks, order = {}, []
    for ref in graph.order:
        if not ref.startswith(prefix):
            continue
        name = node(ref)
        if name in blocks:
            continue
        order.append(name)
        if name not in children:
            blocks[name] = graph.blocks[ref]
            continue
        roles = {}
        for p in subs[name].pins:
            inside = [(r, pin) for r, pin in graph.loads.get(p.net, []) if node(r) == name]
            if p.net in graph.driver and node(graph.driver[p.net][0]) == name:
                roles[p.name] = OUT
            elif inside:
                roles[p.name] = LO if all(graph.blocks[r].pin_role(pin) == LO for r, pin in inside) else IN
        blocks[name] = _Box(subs[name].title, subs[name].pins, roles)
    if level:
        for p in subs[level].pins:
            drv = graph.driver.get(p.net)
            if drv is not None and not drv[0].startswith(prefix):
                name = prefix + p.name
                blocks[name] = _Box("port", [Pin(1, p.name, p.net)], {p.name: OUT})
                order.insert(0, name)
    driver, loads = {}, {}
    for name in order:
        for p in blocks[name].element.pins:
            role = blocks[name].pin_role(p.name)
            if p.net == graph.netlist.ground:
                continue
            if role == OUT:
                driver[p.net] = (name, p.name)
            elif role in (IN, LO):
                loads.setdefault(p.net, []).append((name, p.name))
    return Graph(graph.netlist, blocks, driver, loads, order)


def layout(graph) -> dict[str, tuple[int, int]]:
    """Column (signal depth) and row for every block."""
    depth: dict[str, int] = {}
    for ref in graph.order:
        blk = graph.blocks[ref]
        d = 0
        for p in blk.element.pins:
            if blk.pin_role(p.name) in (IN, LO) and p.net in graph.driver:
                d = max(d, depth.get(graph.driver[p.net][0], 0) + 1)
        depth[ref] = d
    # a source that only feeds an LO sits one column before the block it drives
    for ref in graph.order:
        blk = graph.blocks[ref]
        outs = [p.net for p in blk.element.pins if blk.pin_role(p.name) == OUT]
        loads = [r for n in outs for r, _ in graph.loads.get(n, [])]
        if depth[ref] == 0 and loads:
            depth[ref] = max(0, min(depth[r] for r in loads) - 1)
    def lo_only(ref):  # blocks that only feed LO ports go below the main chain
        blk = graph.blocks[ref]
        outs = [p.net for p in blk.element.pins if blk.pin_role(p.name) == OUT]
        loads = [(r, pin) for n in outs for r, pin in graph.loads.get(n, [])]
        return bool(loads) and all(graph.blocks[r].pin_role(pin) == LO for r, pin in loads)

    cols: dict[int, list[str]] = {}
    for ref in sorted(graph.order, key=lambda r: (lo_only(r), graph.order.index(r))):
        cols.setdefault(depth[ref], []).append(ref)
    pos = {}
    for c, refs in cols.items():
        # carrier recovery: keep the wire that passes the PLL by, on its way to the mixer, clear of it
        first = 1 if lo_only(refs[0]) and any(graph.blocks[refs[0]].pin_role(p.name) == IN
                                              for p in graph.blocks[refs[0]].element.pins) else 0
        for r, ref in enumerate(refs, start=first):
            pos[ref] = (c, r)
    return pos


class NetItem(QGraphicsPathItem):
    def __init__(self, net: str, path: QPainterPath, view: "DiagramView"):
        super().__init__(path)
        self.net = net
        self.view = view
        self.setPen(QPen(WIRE, 1.6))
        self.setCursor(Qt.PointingHandCursor)
        self.setAcceptHoverEvents(True)
        self.setToolTip(f"net {net}: click to show it")
        self.setZValue(1)

    def shape(self):  # a wide hit area along the wire
        s = QPainterPathStroker()
        s.setWidth(10)
        return s.createStroke(self.path())

    def mousePressEvent(self, ev):
        self.view.netClicked.emit(self.net)

    def hoverEnterEvent(self, ev):
        if self.net != self.view.selected:
            self.setPen(QPen(WIRE.darker(150), 2.6))

    def hoverLeaveEvent(self, ev):
        if self.net != self.view.selected:
            self.setPen(QPen(WIRE, 1.6))


class BlockItem(QGraphicsItem):
    def __init__(self, ref: str, type_name: str, rect: QRectF, view: "DiagramView", out_net: str | None,
                 subsystem: bool = False):
        super().__init__()
        self.ref, self.type_name, self.rect, self.view, self.out_net = ref, type_name, rect, view, out_net
        self.subsystem = subsystem
        self.edited = any(r == ref or r.startswith(ref + ".") for r in view.edited)
        self.label = ref[len(view.prefix):]
        self.setToolTip(f"{ref} ({type_name})" + (": click to see its parameters" if type_name != "port" else "")
                        + (", double-click to open the diagram inside" if subsystem else ""))
        self.setCursor(Qt.PointingHandCursor)
        self.setZValue(2)

    def boundingRect(self):
        return self.rect.adjusted(-2, -2, 2, 2)

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        picked = self.ref == self.view.block
        p.setPen(QPen(SEL if picked else QColor("#2f3640"), 2.4 if picked else 1.4))
        p.setBrush(QBrush(QColor("#fdf1d8" if self.edited else "#eef3f8")))
        if self.type_name == "port":
            p.setBrush(QBrush(QColor("#f4f1e6")))
        p.drawRoundedRect(self.rect, 6, 6)
        if self.subsystem:  # a double outline marks a box with a diagram inside
            p.drawRoundedRect(self.rect.adjusted(4, 4, -4, -4), 4, 4)
        p.setPen(QColor("#2f3640"))
        f = QFont()
        f.setBold(True)
        p.setFont(f)
        p.drawText(self.rect.adjusted(0, 6, 0, -self.rect.height() / 2), Qt.AlignCenter, self.label)
        f.setBold(False)
        f.setPointSizeF(f.pointSizeF() * 0.9)
        p.setFont(f)
        p.setPen(QColor("#56606b"))
        r = self.rect.adjusted(6, self.rect.height() / 2 - 4, -6, -4)
        p.drawText(r, Qt.AlignCenter, p.fontMetrics().elidedText(self.type_name, Qt.ElideRight, int(r.width())))

    def mousePressEvent(self, ev):
        if self.type_name != "port":
            self.view.blockClicked.emit(self.ref)
        if self.out_net:
            self.view.netClicked.emit(self.out_net)

    def mouseDoubleClickEvent(self, ev):
        if self.subsystem:
            ref, view = self.ref, self.view  # opening the level deletes this item
            QTimer.singleShot(0, lambda: view.open_level(ref))


class DiagramView(QGraphicsView):
    netClicked = Signal(str)
    levelChanged = Signal(str)
    blockClicked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(QColor("white")))
        self.nets: dict[str, NetItem] = {}
        self.selected: str | None = None
        self.block: str | None = None  # block whose parameters are shown
        self.edited: set[str] = set()  # blocks with changes that are not saved yet
        self.full_graph = None
        self.level = ""  # designator of the subsystem being shown; "" is the top diagram

    @property
    def prefix(self) -> str:
        return f"{self.level}." if self.level else ""

    def open_level(self, level: str) -> None:
        """Show the diagram inside a subsystem, or the top diagram for ""."""
        if self.full_graph is None or (level and level not in self.full_graph.netlist.subsystems):
            return
        self.level = level
        self.show_graph(self.full_graph)
        if self.selected in self.nets:  # otherwise leave it: selecting it would leave this level
            self.select(self.selected)

    def select_block(self, ref: str | None) -> None:
        self.block = ref
        self.scene().update()

    def show_graph(self, graph) -> None:
        self.full_graph = graph
        subs = graph.netlist.subsystems
        if self.level and self.level not in subs:
            self.level = ""
        graph = level_graph(graph, self.level)
        self.levelChanged.emit(self.level)
        sc = self.scene()
        sc.clear()
        self.nets.clear()
        pos = layout(graph)
        pins: dict[tuple[str, str], QPointF] = {}
        for ref, (c, r) in pos.items():
            blk = graph.blocks[ref]
            rect = QRectF(c * DX, r * DY, BW, BH)
            ins = [p for p in blk.element.pins if blk.pin_role(p.name) == IN]
            los = [p for p in blk.element.pins if blk.pin_role(p.name) == LO]
            outs = [p for p in blk.element.pins if blk.pin_role(p.name) == OUT]
            for i, p in enumerate(ins):
                pins[(ref, p.name)] = QPointF(rect.left(), rect.top() + BH * (i + 1) / (len(ins) + 1))
            for i, p in enumerate(los):
                pins[(ref, p.name)] = QPointF(rect.left() + BW * (i + 1) / (len(los) + 1), rect.bottom())
            for i, p in enumerate(outs):
                pins[(ref, p.name)] = QPointF(rect.right(), rect.top() + BH * (i + 1) / (len(outs) + 1))
            sc.addItem(BlockItem(ref, blk.type_name, rect, self, outs[0].net if outs else None,
                                 subsystem=ref in subs))
        font = QFont()
        font.setPointSizeF(font.pointSizeF() * 0.85)
        for k, (net, (dref, dpin)) in enumerate(graph.driver.items()):
            start = pins.get((dref, dpin))
            if start is None:
                continue
            path = QPainterPath(start)
            loads = graph.loads.get(net, [])
            xm = start.x() + 18 + 6 * (k % 4)
            if not loads:  # an output: a short stub
                path.lineTo(start.x() + 40, start.y())
            for lref, lpin in loads:
                end = pins.get((lref, lpin))
                if end is None:
                    continue
                path.moveTo(start)
                if graph.blocks[lref].pin_role(lpin) == LO:  # up into the bottom of the block
                    path.lineTo(xm, start.y())
                    path.lineTo(xm, end.y() + 22)
                    path.lineTo(end.x(), end.y() + 22)
                    path.lineTo(end)
                else:
                    x2 = min(xm, end.x() - 10) if end.x() > start.x() else xm
                    path.lineTo(x2, start.y())
                    if end.x() > start.x():
                        path.lineTo(x2, end.y())
                    else:  # route below the rows and back
                        low = max(p.y() for p in pins.values()) + 40
                        path.lineTo(x2, low)
                        path.lineTo(end.x() - 14, low)
                        path.lineTo(end.x() - 14, end.y())
                    path.lineTo(end)
            item = NetItem(net, path, self)
            sc.addItem(item)
            self.nets[net] = item
            label = sc.addSimpleText(net.removeprefix(self.prefix), font)
            label.setBrush(QBrush(QColor("#3c6e91")))
            label.setPos(start.x() + 4, start.y() - 16)
            label.setZValue(3)
        self.setSceneRect(sc.itemsBoundingRect().adjusted(-30, -30, 30, 30))
        self.fit()

    def fit(self):
        r = self.sceneRect()
        if r.width() > 0:
            self.fitInView(r, Qt.KeepAspectRatio)
            if self.transform().m11() > 1.2:  # do not blow small diagrams up
                self.resetTransform()
                self.scale(1.2, 1.2)

    def select(self, net: str | None) -> None:
        if self.selected in self.nets:
            self.nets[self.selected].setPen(QPen(WIRE, 1.6))
        self.selected = net
        if net not in self.nets and self.full_graph is not None and net in self.full_graph.driver:
            # the net is on another level: open the one that holds its driver
            subs = self.full_graph.netlist.subsystems
            ref = self.full_graph.driver[net][0].rpartition(".")[0]
            if ref in subs and ref != self.level:
                self.open_level(ref)
            elif not ref and self.level:
                self.open_level("")
        if net in self.nets:
            self.nets[net].setPen(QPen(SEL, 3.2))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit()

    def wheelEvent(self, ev):
        f = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)
