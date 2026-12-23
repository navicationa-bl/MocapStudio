"""Video view with the solved skeleton drawn on top, and the confidence timeline."""
import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QBrush, QFont, QPolygonF
from PySide6.QtWidgets import QWidget
from ..engine.skeleton import I, NAMES, PARENTS, NBODY
from ..engine.motion import Motion

COL = dict(L=QColor(70, 160, 255), R=QColor(255, 130, 70), C=QColor(120, 230, 150))
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61]
LIPS_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78]
EYEL = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263]
EYER = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33]
BROWS = [[276, 283, 282, 295, 285], [46, 53, 52, 65, 55], [300, 293, 334, 296, 336], [70, 63, 105, 66, 107]]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]


class VideoView(QWidget):
    personClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 180); self.img = None; self.boxes = []; self.sel = 0; self.lines = []; self.face = None; self.iris = None; self.zoom = 1.0; self.pan = QPointF(0, 0); self.last = None
        self.show_skel = self.show_face = True; self.setMouseTracking(False)
        self.hint = 'Videoyu buraya sürükleyin'

    def set_image(self, rgb):
        if rgb is None:
            self.img = None
        else:
            rgb = np.ascontiguousarray(rgb); self._buf = rgb; h, w = rgb.shape[:2]; self.img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self.update()

    def set_overlay(self, lines, face=None, iris=None):
        self.lines, self.face, self.iris = lines, face, iris; self.update()

    def set_boxes(self, boxes, sel=0):
        """[(index, x0, y0, x1, y1)]"""
        self.boxes, self.sel = boxes, sel; self.update()

    def _map(self):
        w, h = self.img.width(), self.img.height(); k = min(self.width() / w, self.height() / h) * self.zoom
        return k, (self.width() - w * k) / 2 + self.pan.x(), (self.height() - h * k) / 2 + self.pan.y()

    def paintEvent(self, _):
        p = QPainter(self); p.fillRect(self.rect(), QColor(20, 22, 27)); p.setRenderHint(QPainter.Antialiasing)
        if self.img is None:
            p.setPen(QColor(130, 138, 152)); p.setFont(QFont(self.font().family(), 13)); p.drawText(self.rect(), Qt.AlignCenter, self.hint); return
        k, ox, oy = self._map(); p.setRenderHint(QPainter.SmoothPixmapTransform); p.drawImage(QRectF(ox, oy, self.img.width() * k, self.img.height() * k), self.img)
        q = lambda a: QPointF(a[0] * k + ox, a[1] * k + oy)
        if self.show_skel:
            for a, b, c, w in self.lines:
                p.setPen(QPen(QColor(0, 0, 0, 130), w + 2, Qt.SolidLine, Qt.RoundCap)); p.drawLine(q(a), q(b)); p.setPen(QPen(COL[c], w, Qt.SolidLine, Qt.RoundCap)); p.drawLine(q(a), q(b))
        if self.show_face and self.face is not None:
            f = self.face
            for idx, col in ([(LIPS, QColor(255, 105, 125)), (LIPS_IN, QColor(255, 105, 125)), (EYEL, QColor(90, 220, 255)), (EYER, QColor(90, 220, 255)), (OVAL, QColor(255, 255, 255, 90))] + [(b, QColor(255, 210, 90)) for b in BROWS]):
                p.setPen(QPen(col, 1.4)); p.drawPolyline(QPolygonF([q(f[i]) for i in idx]))
            if self.iris is not None:
                p.setPen(QPen(QColor(60, 255, 160), 1.6))
                for x, y, r, s in self.iris:
                    if s > .15:
                        p.drawEllipse(q((x, y)), r * k, r * k)
        for i, x0, y0, x1, y1 in self.boxes:
            on = i == self.sel; p.setPen(QPen(QColor(90, 200, 255) if on else QColor(200, 200, 200, 150), 3 if on else 1.5)); a, b = q((x0, y0)), q((x1, y1)); p.drawRect(QRectF(a, b))
            p.setFont(QFont(self.font().family(), 11, QFont.Bold)); p.drawText(a + QPointF(5, 17), f'Kişi {i + 1}')

    def mousePressEvent(self, e):
        self.last = e.position()
        if self.img is not None and self.boxes and e.button() == Qt.LeftButton:
            k, ox, oy = self._map(); x, y = (e.position().x() - ox) / k, (e.position().y() - oy) / k
            hit = [(abs((b[1] + b[3]) / 2 - x) + abs((b[2] + b[4]) / 2 - y), b[0]) for b in self.boxes if b[1] <= x <= b[3] and b[2] <= y <= b[4]]
            if hit:
                self.personClicked.emit(min(hit)[1])

    def mouseMoveEvent(self, e):
        if self.last is not None and self.zoom > 1:
            self.pan += e.position() - self.last; self.last = e.position(); self.update()

    def mouseDoubleClickEvent(self, _):
        self.zoom = 1.0; self.pan = QPointF(0, 0); self.update()

    def wheelEvent(self, e):
        if self.img is None:
            return
        z = float(np.clip(self.zoom * 1.15 ** (e.angleDelta().y() / 120), 1, 14)); c = e.position() - QPointF(self.width() / 2, self.height() / 2)
        self.pan = c - (c - self.pan) * (z / self.zoom) if z > 1 else QPointF(0, 0); self.zoom = z; self.update()


def overlay(motion, i, cam=0):
    """Projected skeleton of motion frame i: [(p, q, side, width)]."""
    if not motion.cams or cam >= len(motion.cams):
        return []
    K, R, t, _ = motion.cams[cam]
    if not hasattr(motion, '_pos'):
        motion._pos = motion.positions()
    P = motion._pos[i]; ex = motion.extra; G = motion.G[i]
    pts = [(P[PARENTS[j]], P[j], NAMES[j], 2.6 if j < NBODY else 1.5) for j in range(1, len(NAMES)) if NAMES[j] not in ('LeftShoulder', 'RightShoulder')]
    if 'tips' in ex:
        q = 0
        for S in ('Left', 'Right'):
            for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                b = I[f'{S}Hand{f}3']; pts.append((P[b], P[b] + G[b] @ ex['tips'][q], NAMES[b], 1.5)); q += 1
        for b, k in (('LeftToeBase', 'toe_l'), ('RightToeBase', 'toe_r')):
            pts.append((P[I[b]], P[I[b]] + G[I[b]] @ ex[k], b, 2.6))
    A = np.array([[a, b] for a, b, *_ in pts]) @ R[i].T + t[i]; z = A[..., 2]; uv = A[..., :2] / np.maximum(z[..., None], .05) * [K[0, 0], K[1, 1]] + K[:2, 2]
    return [(uv[k, 0], uv[k, 1], 'L' if n.startswith('Left') else ('R' if n.startswith('Right') else 'C'), w) for k, (_, _, n, w) in enumerate(pts) if z[k].min() > .05]


class Timeline(QWidget):
    seek = Signal(int)
    selection = Signal(int, int)
    ROWS = [('govde', 'Gövde'), ('sol_el', 'Sol el'), ('sag_el', 'Sağ el'), ('yuz', 'Yüz'), ('gozler', 'Gözler')]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(136); self.setMaximumHeight(150); self.n = 0; self.i = 0; self.motion = None; self.first = 0; self.sel = None; self.marks = {}; self.ignore = []; self.left = 64; self.strip = {}; self.drag = None; self.fps = 30.0
        self.setToolTip('Tıkla: kareye git  ·  Shift + sürükle: aralık seç')

    def set_clip(self, n, fps):
        self.n, self.fps = n, fps; self.sel = None; self.motion = None; self.strip = {}; self.update()

    def set_motion(self, m, first):
        self.motion, self.first = m, first; self.strip = {}
        if m is not None:
            for k, _ in self.ROWS:
                c = np.clip(np.asarray(m.conf.get(k, np.zeros(len(m)))), 0, 1); r = np.clip(2 - 2 * c, 0, 1); g = np.clip(2 * c, 0, 1)
                a = np.stack([60 + 175 * r, 62 + 130 * g, 80 + 10 * g, np.full(len(c), 255)], -1).astype(np.uint8)[None].copy(); a[0, c <= .02] = [58, 62, 72, 255]
                self.strip[k] = (a, QImage(a.data, len(c), 1, 4 * len(c), QImage.Format_RGBA8888))
        self.update()

    def set_frame(self, i):
        self.i = i; self.update()

    def _x(self, f):
        return self.left + (self.width() - self.left - 10) * f / max(self.n - 1, 1)

    def paintEvent(self, _):
        p = QPainter(self); p.fillRect(self.rect(), QColor(27, 30, 36)); fnt = QFont(self.font()); fnt.setPointSize(8); p.setFont(fnt); y = 18
        if self.n > 1:
            sec = self.n / self.fps; step = next((s for s in (.1, .2, .5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if sec / s < 14), 600); p.setPen(QColor(140, 147, 160)); t = 0
            while t <= sec:
                x = self._x(t * self.fps); p.drawLine(QPointF(x, 13), QPointF(x, 17)); p.drawText(QPointF(x + 3, 12), f'{t:g} sn'); t += step
        for k, nm in self.ROWS:
            p.setPen(QColor(175, 182, 195)); p.drawText(QRectF(6, y, self.left - 10, 15), Qt.AlignVCenter, nm); r = QRectF(self._x(0), y + 1, self.width() - self.left - 10, 13); p.fillRect(r, QColor(42, 46, 54))
            if k in self.strip:
                p.drawImage(QRectF(self._x(self.first), y + 1, max(self._x(self.first + len(self.motion) - 1) - self._x(self.first), 1), 13), self.strip[k][1])
            y += 17
        p.setPen(QColor(175, 182, 195)); p.drawText(QRectF(6, y, self.left - 10, 15), Qt.AlignVCenter, 'Ayak')
        if self.motion is not None:
            for s in (0, 1):
                c = np.r_[0, self.motion.contacts[:, s].astype(int), 0]; d = np.diff(c)
                for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                    p.fillRect(QRectF(self._x(self.first + a), y + 1 + 7 * s, max(self._x(b - 1) - self._x(a), 1.5), 5), COL['L'] if s == 0 else COL['R'])
        for a, b in self.ignore:
            p.fillRect(QRectF(self._x(a), 18, max(self._x(b) - self._x(a), 2), y - 4), QBrush(QColor(255, 80, 80, 130), Qt.BDiagPattern))
        if self.sel:
            p.fillRect(QRectF(self._x(self.sel[0]), 16, max(self._x(self.sel[1]) - self._x(self.sel[0]), 2), y), QColor(90, 170, 255, 60))
        for nm, f in self.marks.items():
            if f is not None:
                x = self._x(f); p.setPen(QPen(QColor(255, 220, 90), 1.5, Qt.DashLine)); p.drawLine(QPointF(x, 16), QPointF(x, y + 16)); p.drawText(QPointF(x + 3, y + 14), nm)
        if self.n:
            x = self._x(self.i); p.setPen(QPen(QColor(255, 255, 255), 1.6)); p.drawLine(QPointF(x, 2), QPointF(x, self.height()))

    def _f(self, e):
        return int(np.clip(round((e.position().x() - self.left) / max(self.width() - self.left - 10, 1) * (self.n - 1)), 0, max(self.n - 1, 0)))

    def mousePressEvent(self, e):
        if not self.n:
            return
        f = self._f(e)
        if e.modifiers() & Qt.ShiftModifier or e.button() == Qt.RightButton:
            self.drag = f; self.sel = (f, f)
        else:
            self.drag = None; self.sel = None; self.selection.emit(-1, -1); self.seek.emit(f)
        self.update()

    def mouseMoveEvent(self, e):
        if not self.n:
            return
        f = self._f(e)
        if self.drag is not None:
            self.sel = (min(f, self.drag), max(f, self.drag)); self.selection.emit(*self.sel); self.update()
        else:
            self.seek.emit(f)
