"""Block diagram drawn from the netlist, with clickable nets.

schemcap-circuit JSON carries no coordinates, so blocks are placed in
columns by signal depth (sources on the left) and nets are routed as
right-angle wires from the driving pin to each load.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPainterPathStroker, QPen
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem, QGraphicsScene, QGraphicsView

from ..blocks import IN, LO, OUT

BW, BH = 120.0, 56.0  # block size
DX, DY = 200.0, 100.0  # column and row pitch
WIRE = QColor("#5a6270")
SEL = QColor("#d1495b")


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
        for r, ref in enumerate(refs):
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
    def __init__(self, ref: str, type_name: str, rect: QRectF, view: "DiagramView", out_net: str | None):
        super().__init__()
        self.ref, self.type_name, self.rect, self.view, self.out_net = ref, type_name, rect, view, out_net
        self.setToolTip(f"{ref} ({type_name})" + (f": click to show {out_net}" if out_net else ""))
        if out_net:
            self.setCursor(Qt.PointingHandCursor)
        self.setZValue(2)

    def boundingRect(self):
        return self.rect.adjusted(-2, -2, 2, 2)

    def paint(self, p: QPainter, *_):
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#2f3640"), 1.4))
        p.setBrush(QBrush(QColor("#eef3f8")))
        p.drawRoundedRect(self.rect, 6, 6)
        f = QFont()
        f.setBold(True)
        p.setFont(f)
        p.drawText(self.rect.adjusted(0, 6, 0, -self.rect.height() / 2), Qt.AlignCenter, self.ref)
        f.setBold(False)
        f.setPointSizeF(f.pointSizeF() * 0.9)
        p.setFont(f)
        p.setPen(QColor("#56606b"))
        p.drawText(self.rect.adjusted(0, self.rect.height() / 2 - 4, 0, -4), Qt.AlignCenter, self.type_name)

    def mousePressEvent(self, ev):
        if self.out_net:
            self.view.netClicked.emit(self.out_net)


class DiagramView(QGraphicsView):
    netClicked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(QColor("white")))
        self.nets: dict[str, NetItem] = {}
        self.selected: str | None = None

    def show_graph(self, graph) -> None:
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
            sc.addItem(BlockItem(ref, blk.type_name, rect, self, outs[0].net if outs else None))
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
            label = sc.addSimpleText(net, font)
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
        if net in self.nets:
            self.nets[net].setPen(QPen(SEL, 3.2))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit()

    def wheelEvent(self, ev):
        f = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        self.scale(f, f)
