"""Draws the application icon (skeleton figure on a blue tile) -> simge.ico"""
import os, sys
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt, QPointF, QRectF, QBuffer
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QLinearGradient, QGuiApplication
import struct
app = QGuiApplication([]); out = []
for n in (256, 64, 48, 32, 16):
    im = QImage(n, n, QImage.Format_ARGB32); im.fill(Qt.transparent); p = QPainter(im); p.setRenderHint(QPainter.Antialiasing); p.scale(n / 256, n / 256)
    g = QLinearGradient(0, 0, 0, 256); g.setColorAt(0, QColor('#3f97ff')); g.setColorAt(1, QColor('#1a4fae')); p.setBrush(g); p.setPen(Qt.NoPen); p.drawRoundedRect(QRectF(6, 6, 244, 244), 52, 52)
    J = dict(h=(128, 58), n=(128, 92), a=(88, 100), b=(58, 70), c=(40, 38), d=(168, 100), e=(200, 126), f=(214, 92), p=(128, 150), k=(100, 188), l=(82, 228), m=(158, 186), o=(178, 226)); q = lambda k: QPointF(*J[k])
    p.setPen(QPen(QColor('white'), 15 if n > 40 else 20, Qt.SolidLine, Qt.RoundCap))
    for a, b in ('na', 'ab', 'bc', 'nd', 'de', 'ef', 'np', 'pk', 'kl', 'pm', 'mo'):
        p.drawLine(q(a), q(b))
    p.setPen(Qt.NoPen); p.setBrush(QColor('white')); p.drawEllipse(q('h'), 23, 23)
    if n > 40:
        p.setBrush(QColor('#ffb347')); [p.drawEllipse(q(k), 10, 10) for k in 'abdekm' ]
    p.end(); b = QBuffer(); b.open(QBuffer.WriteOnly); im.save(b, 'PNG'); out.append((n, bytes(b.data())))
h = struct.pack('<HHH', 0, 1, len(out)); o = 6 + 16 * len(out)
for n, d in out:
    h += struct.pack('<BBBBHHII', n % 256, n % 256, 0, 0, 1, 32, len(d), o); o += len(d)
open(sys.argv[1], 'wb').write(h + b''.join(d for _, d in out)); open(sys.argv[1][:-3] + 'png', 'wb').write(out[0][1])
