"""MocapStudio desktop application."""
import copy
import html
import os
import sys
import traceback
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QSettings, QUrl
from PySide6.QtGui import QAction, QKeySequence, QShortcut, QDesktopServices, QIcon
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QLabel, QPushButton, QComboBox, QListWidget, QFileDialog,
                               QProgressBar, QTabWidget, QGroupBox, QFormLayout, QDoubleSpinBox, QSpinBox, QSlider, QCheckBox, QMessageBox, QScrollArea, QToolButton, QLineEdit, QFrame)
from .. import __version__, update
from ..engine.detect import Cancelled, QUALITY
from ..engine.errors import UserError
from ..engine.pipeline import Take, export
from ..engine.solve import DEFAULTS
from .widgets import VideoView, Timeline, overlay

VIDEO = ('.mp4', '.mov', '.m4v', '.avi', '.mkv', '.webm', '.mts', '.m2ts', '.wmv', '.mpg', '.mpeg', '.3gp')
QSS = """
* { font-size: 10pt; } QMainWindow, QWidget { background: #1b1e24; color: #dfe3ea; } QGroupBox { border: 1px solid #333843; border-radius: 6px; margin-top: 9px; padding-top: 7px; }
QGroupBox::title { subcontrol-origin: margin; left: 9px; color: #9fb0c8; } QPushButton { background: #2c323d; border: 1px solid #3d4553; border-radius: 5px; padding: 6px 11px; }
QPushButton:hover { background: #37404e; } QPushButton:disabled { color: #666d79; background: #23272f; } QPushButton#ana { background: #2f7de1; border: none; font-weight: 600; padding: 10px; }
QPushButton#ana:hover { background: #4a90ea; } QPushButton#ana:disabled { background: #2b3d57; color: #8292a8; } QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QListWidget { background: #23272f; border: 1px solid #3a414e; border-radius: 4px; padding: 3px 5px; }
QTabBar::tab { background: #23272f; padding: 7px 13px; border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; } QTabBar::tab:selected { background: #323947; } QTabWidget::pane { border: 1px solid #333843; }
QProgressBar { background: #23272f; border: 1px solid #3a414e; border-radius: 4px; text-align: center; } QProgressBar::chunk { background: #2f7de1; border-radius: 3px; } QToolButton { background: transparent; border-radius: 4px; padding: 4px 7px; } QToolButton:hover { background: #333a46; } QToolButton#dar { padding: 4px 3px; }
QLabel#not { color: #99a3b3; font-size: 9pt; } QSplitter::handle { background: #2a2e37; } QToolTip { background: #333a46; color: #fff; border: 1px solid #4b5565; } QScrollArea { border: none; } QFrame#yeni { background: #24405f; border-radius: 6px; } QFrame#yeni QLabel { background: transparent; }
"""


class Worker(QThread):
    step = Signal(float, str); ok = Signal(object); fail = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent); self.fn = fn; self.stop = False

    def run(self):
        awake(True); r = None; bad = None
        try:
            r = self.fn(self)
        except (Cancelled, InterruptedError):
            bad = ''
        except UserError as e:
            bad = str(e)
        except Exception as e:
            traceback.print_exc(); m = str(e).lower()                    # goes to gunluk.txt
            if isinstance(e, MemoryError) or 'memory' in m or 'bad allocation' in m:
                bad = 'Bellek yetmedi. Açık başka programları kapatın ya da daha kısa bir video deneyin.'
            elif isinstance(e, OSError):
                bad = str(e)
            else:
                bad = f'Beklenmeyen bir hata oluştu. Bu, programdaki bir kusurdur.\n\nAyrıntı: {type(e).__name__}: {str(e)[:400]}\n\nKusurun giderilmesi için şu dosya gerekir:\n{LOG}'
        awake(False)
        self.ok.emit(r) if bad is None else self.fail.emit(bad)

    def report(self, f, s):
        if self.stop:
            raise Cancelled
        self.step.emit(float(f), s)


LOG = os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'MocapStudio', 'gunluk.txt')


def awake(on):
    """Windows must not go to sleep in the middle of a long measurement."""
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
        except Exception:
            pass


def duration(s):
    s = int(max(s, 0)); return f'{s // 3600} sa {s % 3600 // 60} dk' if s >= 3600 else (f'{s // 60} dk {s % 60} sn' if s >= 60 else f'{s} sn')


def note(t):
    l = QLabel(t); l.setObjectName('not'); l.setWordWrap(True); return l


class Main(QMainWindow):
    def __init__(self, models=None):
        super().__init__()
        from ..engine.models import default_dir
        self.models = models or default_dir(); self.set = QSettings('MocapStudio', 'MocapStudio'); self.setWindowTitle('MocapStudio'); self.setAcceptDrops(True); a = QApplication.primaryScreen().availableGeometry(); self.resize(min(1480, a.width() - 20), min(900, a.height() - 60))
        self.take = None; self.motion = None; self.first = 0; self.i = 0; self.n = 0; self.w = None; self.an = None; self.cam = 0; self.opt = copy.deepcopy(DEFAULTS); self.hist = []; self.path = None; self.play = False; self.dirty_opts = False; self.kept = False; self.upd = None; self.setup = None
        self._build(); self._enable()
        self.timer = QTimer(self); self.timer.timeout.connect(self._tick)
        self.resolve = QTimer(self); self.resolve.setSingleShot(True); self.resolve.setInterval(500); self.resolve.timeout.connect(self.run_solve)
        self.utimer = QTimer(self); self.utimer.setInterval(6 * 3600 * 1000); self.utimer.timeout.connect(self.check_update); self.utimer.start()

    # ------------------------------------------------------------------------------------------------ layout
    def _build(self):
        from .view3d import View3D
        c = QWidget(); s = QScrollArea(); s.setWidgetResizable(True); s.setWidget(c); self.setCentralWidget(s); L = QHBoxLayout(c)      # scrolls only if the screen is smaller than everything needs; L.setContentsMargins(8, 8, 8, 8)
        side = QWidget(); side.setFixedWidth(316); low = QVBoxLayout(side); low.setContentsMargins(0, 0, 4, 0); left = QWidget(); l = QVBoxLayout(left); l.setContentsMargins(0, 0, 4, 0)
        self.u_box = QFrame(); self.u_box.setObjectName('yeni'); u = QVBoxLayout(self.u_box); self.u_text = QLabel(); self.u_text.setWordWrap(True); u.addWidget(self.u_text); self.u_btn = QPushButton('Şimdi yeniden başlat'); self.u_btn.clicked.connect(self.apply_update); u.addWidget(self.u_btn); self.u_box.hide(); low.addWidget(self.u_box)
        g = QGroupBox('1 · Video'); v = QVBoxLayout(g); self.lst = QListWidget(); self.lst.setMaximumHeight(84); self.lst.currentRowChanged.connect(self._pick_cam); v.addWidget(self.lst)
        h = QHBoxLayout(); b = QPushButton('Video aç…'); b.clicked.connect(self.add_videos); h.addWidget(b); self.b_rem = QPushButton('Çıkar'); self.b_rem.setToolTip('Listede seçili videoyu çıkarır, kalanların ölçümleri korunur.'); self.b_rem.clicked.connect(self.remove_video); h.addWidget(self.b_rem); b = QPushButton('Temizle'); b.clicked.connect(self.clear); h.addWidget(b); v.addLayout(h)
        v.addWidget(note('Aynı anı çeken birden fazla kamera eklerseniz doğruluk belirgin artar. Eşleme ve kalibrasyon otomatiktir.')); l.addWidget(g)
        g = QGroupBox('2 · Yakalama'); f = QFormLayout(g); f.setLabelAlignment(Qt.AlignLeft)
        self.q = QComboBox()
        for t, k in (('En yüksek doğruluk', 'en_yuksek'), ('Dengeli', 'dengeli'), ('Hızlı önizleme', 'hizli')):
            self.q.addItem(t, k)
        self.q.setToolTip('3B gövde ağı saniyede kaç kez çalışır: En yüksek 30, Dengeli 10, Hızlı 4. Aradaki karelerde 2B ağlar ölçmeyi sürdürür.'); self.q.setCurrentIndex(1); f.addRow('Kalite', self.q)
        self.height_ = QDoubleSpinBox(); self.height_.setRange(0, 250); self.height_.setSuffix(' cm'); self.height_.setSpecialValueText('Otomatik'); self.height_.setDecimals(0); self.height_.valueChanged.connect(lambda x: self._opt('height', x / 100 if x > 50 else None))
        self.height_.setToolTip('Kişinin gerçek boyu. Girilirse ölçek ve adım uzunlukları birebir olur.'); f.addRow('Kişinin boyu', self.height_)
        self.lens = QComboBox()
        for t, k in (('Otomatik', 'otomatik'), ('Telefon – ana kamera', 'telefon'), ('Telefon – ultra geniş', 'telefon_genis'), ('Telefon – tele', 'telefon_tele'), ('Web kamerası', 'webcam'), ('Aksiyon kamerası', 'aksiyon'),
                     ('35 mm lens', '35mm'), ('50 mm lens', '50mm'), ('85 mm lens', '85mm')):
            self.lens.addItem(t, k)
        f.addRow('Kamera lensi', self.lens)
        self.move_ = QComboBox()
        for t, k in (('Otomatik', 'otomatik'), ('Sabit (tripod)', 'sabit'), ('Yalnızca dönüyor', 'donuyor'), ('Geziyor (elde)', 'geziyor')):
            self.move_.addItem(t, k)
        self.move_.currentIndexChanged.connect(lambda _: self._opt('camera_moves', self.move_.currentData())); f.addRow('Kamera hareketi', self.move_)
        self.person = QComboBox(); self.person.currentIndexChanged.connect(self._person); f.addRow('Kişi', self.person)
        self.b_find = QPushButton('Kişileri bul'); self.b_find.clicked.connect(self.run_find); f.addRow(self.b_find)
        self.b_run = QPushButton('Hareketi yakala'); self.b_run.setObjectName('ana'); self.b_run.clicked.connect(self.run_capture); l.addWidget(g)
        self.info = note(''); l.addWidget(self.info); l.addStretch(1); s = QScrollArea(); s.setWidgetResizable(True); s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); s.setWidget(left); low.addWidget(s, 1); l = low; l.addWidget(self.b_run)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.bar.setFormat(''); l.addWidget(self.bar); self.stat = note('Hazır'); self.stat.setMinimumHeight(34); l.addWidget(self.stat)
        self.b_stop = QPushButton('Durdur'); self.b_stop.clicked.connect(self.stop); l.addWidget(self.b_stop); L.addWidget(side)
        mid = QWidget(); m = QVBoxLayout(mid); m.setContentsMargins(0, 0, 0, 0); sp = QSplitter(Qt.Horizontal)
        a = QWidget(); av = QVBoxLayout(a); av.setContentsMargins(0, 0, 0, 0); self.vv = VideoView(); self.vv.personClicked.connect(lambda i: self.person.setCurrentIndex(i)); av.addWidget(self.vv, 1)
        h = QHBoxLayout(); self.c_sk = QCheckBox('İskelet'); self.c_sk.setChecked(True); self.c_sk.toggled.connect(self._layers); self.c_f = QCheckBox('Yüz'); self.c_f.setChecked(True); self.c_f.toggled.connect(self._layers); h.addWidget(self.c_sk); h.addWidget(self.c_f); h.addStretch(1); self.vv.setToolTip('Fare tekerleği yakınlaştırır'); av.addLayout(h); sp.addWidget(a)
        a = QWidget(); av = QVBoxLayout(a); av.setContentsMargins(0, 0, 0, 0); self.v3 = View3D(); av.addWidget(self.v3, 1); h = QHBoxLayout(); h.setSpacing(1)
        for t, k in (('Serbest', 'serbest'), ('Ön', 'on'), ('Yan', 'yan'), ('Arka', 'arka'), ('Yüz', 'yuz'), ('Sol el', 'sol_el'), ('Sağ el', 'sag_el')):
            b = QToolButton(); b.setObjectName('dar'); b.setText(t); b.clicked.connect(lambda _=0, k=k: self.v3.set_view(k)); h.addWidget(b)
        h.addStretch(1); av.addLayout(h); sp.addWidget(a); sp.setSizes([600, 600]); m.addWidget(sp, 1)
        h = QHBoxLayout()
        for t, tip, fn in (('⏮', 'Başa dön', lambda: self.seek(0)), ('◀', 'Önceki kare (←)', lambda: self.seek(self.i - 1)), ('▶ Oynat', 'Oynat / durdur (Boşluk)', self.toggle), ('▶', 'Sonraki kare (→)', lambda: self.seek(self.i + 1)), ('⚠ Sonraki zayıf kare', 'Güveni düşük bir sonraki bölgeye git (Z)', self.next_weak)):
            b = QToolButton(); b.setText(t); b.setToolTip(tip); b.clicked.connect(fn); h.addWidget(b)
            if 'Oynat' in t:
                self.b_play = b
        self.speed = QComboBox(); [self.speed.addItem(t, k) for t, k in (('1×', 1.), ('0,5×', .5), ('0,25×', .25), ('2×', 2.))]; h.addWidget(self.speed); h.addStretch(1); self.lab = QLabel(''); h.addWidget(self.lab); m.addLayout(h)
        self.tl = Timeline(); self.tl.seek.connect(self.seek); self.tl.selection.connect(lambda a, b: self._enable()); m.addWidget(self.tl); L.addWidget(mid, 1)
        self.tabs = QTabWidget(); self.tabs.setFixedWidth(312); L.addWidget(self.tabs); self._tab_fix(); self._tab_export()
        for k, fn in (('Space', self.toggle), ('Left', lambda: self.seek(self.i - 1)), ('Right', lambda: self.seek(self.i + 1)), ('Home', lambda: self.seek(0)), ('End', lambda: self.seek(self.n - 1)), ('Z', self.next_weak), ('Ctrl+Z', self.undo)):
            QShortcut(QKeySequence(k), self, fn)
        mb = self.menuBar(); f = mb.addMenu('Dosya')
        for t, k, fn in (('Video aç…', 'Ctrl+O', self.add_videos), ('Görüntü dizisi klasörü aç…', '', self.add_folder), ('Projeyi aç…', 'Ctrl+Shift+O', self.open_project), ('Projeyi kaydet…', 'Ctrl+S', self.save_project)):
            a = QAction(t, self); a.triggered.connect(fn); a.setShortcut(k) if k else None; f.addAction(a)
        y = mb.addMenu('Yardım'); a = QAction('Güncellemeleri denetle', self); a.triggered.connect(lambda: self.check_update(True)); y.addAction(a); self.a_auto = QAction('Kendiliğinden güncelle', self); self.a_auto.setCheckable(True); self.a_auto.setChecked(self.set.value('guncelle', 'evet') != 'hayir'); self.a_auto.toggled.connect(lambda x: self.set.setValue('guncelle', 'evet' if x else 'hayir')); y.addAction(self.a_auto); y.addSeparator()
        a = QAction('Kullanım kılavuzu', self); a.triggered.connect(self.guide); y.addAction(a); a = QAction('Hakkında ve lisanslar', self); a.triggered.connect(self.about); y.addAction(a)

    def _tab_fix(self):
        w = QWidget(); v = QVBoxLayout(w)
        g = QGroupBox('Seçili aralık'); q = QVBoxLayout(g); q.addWidget(note('Zaman çizelgesinde Shift + sürükleyerek aralık seçin.')); self.rng = QLabel('Seçim yok'); q.addWidget(self.rng); self.sel_b = []
        for t, tip, fn in (('Hatalı: yok say ve aradan geçir', 'Aralıktaki ölçümleri atar; hareket iki uçtan pürüzsüz tamamlanır.', lambda: self._add('ignore', None)),
                           ('Sol ayak yerde', '', lambda: self._add('contact_edit', (0, True))), ('Sol ayak havada', '', lambda: self._add('contact_edit', (0, False))), ('Sağ ayak yerde', '', lambda: self._add('contact_edit', (1, True))), ('Sağ ayak havada', '', lambda: self._add('contact_edit', (1, False)))):
            b = QPushButton(t); b.setToolTip(tip); b.clicked.connect(fn); q.addWidget(b); self.sel_b.append(b)
        v.addWidget(g)
        g = QGroupBox('Yüz ve göz kalibrasyonu'); q = QVBoxLayout(g); q.addWidget(note('En iyi yüz sonucu için bu iki kareyi gösterin. Videonun başında 1 sn nötr yüzle kameraya bakmak yeterlidir.'))
        b1 = QPushButton('Bu karede yüz ifadesiz (nötr)'); b1.clicked.connect(lambda: self._opt('neutral', self.i, True)); b2 = QPushButton('Bu karede kameraya bakıyor'); b2.clicked.connect(lambda: self._opt('look', self.i, True)); q.addWidget(b1); q.addWidget(b2); self.cal = [b1, b2]
        self.gain = self._slider(q, 'İfade gücü', 50, 160, 100, lambda x: self._opt('face_gain', x / 100), '%'); v.addWidget(g)
        g = QGroupBox('Genel'); q = QVBoxLayout(g); self.sm = self._slider(q, 'Yumuşatma', 20, 300, 100, lambda x: self._opt('smooth', x / 100), '%')
        self.tw = self._slider(q, 'Ön kol burulma payı', 0, 100, 50, lambda x: self._opt('twist', x / 100), '%')
        self.k_con = QCheckBox('Ayak kaymasını önle'); self.k_con.setChecked(True); self.k_con.toggled.connect(lambda x: self._opt('contacts', x)); q.addWidget(self.k_con)
        self.k_floor = QCheckBox('Zemini otomatik düzelt'); self.k_floor.setChecked(True); self.k_floor.toggled.connect(lambda x: self._opt('floor', x)); q.addWidget(self.k_floor)
        self.k_front = QCheckBox('Başlangıçta öne baksın'); self.k_front.setChecked(True); self.k_front.toggled.connect(lambda x: self._opt('face_front', x)); q.addWidget(self.k_front); v.addWidget(g)
        h = QHBoxLayout(); self.b_undo = QPushButton('Geri al'); self.b_undo.clicked.connect(self.undo); self.b_clear = QPushButton('Düzeltmeleri sıfırla'); self.b_clear.clicked.connect(self.reset_fix); h.addWidget(self.b_undo); h.addWidget(self.b_clear); v.addLayout(h); v.addStretch(1)
        s = QScrollArea(); s.setWidgetResizable(True); s.setWidget(w); self.tabs.addTab(s, 'Düzeltme')

    def _slider(self, lay, t, a, b, d, fn, suf):
        h = QHBoxLayout(); l = QLabel(t); x = QLabel(f'{d}{suf}'); x.setMinimumWidth(42); s = QSlider(Qt.Horizontal); s.setRange(a, b); s.setValue(d); s.valueChanged.connect(lambda v: x.setText(f'{v}{suf}')); s.valueChanged.connect(fn); h.addWidget(l); h.addWidget(s, 1); h.addWidget(x); lay.addLayout(h); return s

    def _tab_export(self):
        w = QWidget(); v = QVBoxLayout(w); g = QGroupBox('Hedef'); f = QFormLayout(g); self.ps = QComboBox()
        for t, k in (('Blender', 'blender'), ('Unity (Humanoid)', 'unity'), ('Unreal Engine (UE4/UE5 Manken)', 'unreal'), ('Mixamo adları', 'mixamo')):
            self.ps.addItem(t, k)
        self.ps.currentIndexChanged.connect(self._preset); f.addRow('Program', self.ps); self.fm = {}
        for k, t in (('fbx', 'FBX (iskelet + yüz)'), ('glb', 'GLB / glTF'), ('bvh', 'BVH (yalnızca iskelet)'), ('csv', 'Yüz CSV (Live Link Face düzeni)')):
            self.fm[k] = QCheckBox(t); f.addRow(self.fm[k])
        self.fps = QComboBox(); self.fps.addItem('Videoyla aynı', None); [self.fps.addItem(f'{x} fps', float(x)) for x in (24, 25, 30, 60, 120)]; f.addRow('Kare hızı', self.fps)
        self.k_sel = QCheckBox('Yalnızca seçili aralık'); f.addRow(self.k_sel); self.k_place = QCheckBox('Yerinde (in-place)'); self.k_place.setToolTip('Yatay ilerlemeyi kaldırır; oyun karakterini motor hareket ettirir.'); f.addRow(self.k_place)
        self.k_mesh = QCheckBox('Manken modelini ekle'); self.k_mesh.setChecked(True); self.k_mesh.setToolTip('Yüz ifadeleri FBX/GLB içinde bu modelin blendshape eğrileriyle taşınır.'); f.addRow(self.k_mesh); v.addWidget(g)
        self.name = QLineEdit('Hareket1'); f.addRow('Ad', self.name); self.b_exp = QPushButton('Dışa aktar…'); self.b_exp.setObjectName('ana'); self.b_exp.clicked.connect(self.do_export); v.addWidget(self.b_exp); self.tip = note(''); v.addWidget(self.tip); v.addStretch(1); self.tabs.addTab(w, 'Dışa aktar'); self._preset()

    def _preset(self):
        k = self.ps.currentData(); on = dict(blender=('glb', 'fbx'), unity=('fbx',), unreal=('fbx', 'csv'), mixamo=('fbx',))[k]
        for f, c in self.fm.items():
            c.setChecked(f in on)
        self.tip.setText(dict(blender='Dosya › İçe Aktar ile açın ya da birlikte gelen “MocapStudio” eklentisiyle hareketi ve yüz ifadelerini kendi karakterinize tek tıkla aktarın.',
                              unity='FBX’i Assets’e atın. Rig sekmesinde Animation Type: Humanoid seçin. Yüz eğrilerini kendi karakterinize taşımak için eklentiler/unity içindeki betiği kullanın.',
                              unreal='İçe aktarırken Skeleton alanını boş bırakın, ardından IK Retargeter ile kendi karakterinize aktarın. Yüz için eğriler ARKit adlarıyla gelir (MetaHuman uyumlu).',
                              mixamo='Kemik adları mixamorig: önekiyle yazılır; Mixamo karakterlerine doğrudan uyar.')[k])

    # ------------------------------------------------------------------------------------------------ state
    def _enable(self):
        run = self.w is not None; hv = self.take is not None; hm = self.motion is not None; sel = bool(self.tl.sel and self.tl.sel[1] > self.tl.sel[0])
        self.b_find.setEnabled(hv and not run); self.b_run.setEnabled(hv and not run); self.b_stop.setVisible(run); self.u_btn.setEnabled(not run); self.b_rem.setEnabled(hv and not run and len(self.take.paths) > 1); self.b_exp.setEnabled(hm and not run); self.k_sel.setEnabled(sel)
        for b in self.sel_b:
            b.setEnabled(hm and sel and not run)
        for b in self.cal:
            b.setEnabled(hm and not run)
        self.b_undo.setEnabled(bool(self.hist) and not run); self.b_clear.setEnabled(hm and not run); self.person.setEnabled(self.person.count() > 1 and not run)
        if self.n:
            s = self.tl.sel; self.rng.setText(f'{s[0]} – {s[1]}. kareler ({(s[1] - s[0] + 1) / self.tl.fps:.2f} sn)' if sel else 'Seçim yok')

    def _start(self, fn, done, name):
        if self.w is not None:
            return
        self.pause(); self.w = Worker(fn, self); self.w.step.connect(lambda f, s: (self.bar.setValue(int(f * 1000)), self.stat.setText(s)))
        self.w.ok.connect(lambda r: self._finish(done, r)); self.w.fail.connect(self._failed); self.stat.setText(name); self.bar.setValue(0); self._enable(); self.w.start()

    def _finish(self, done, r):
        self.w.wait(); self.w = None; self.bar.setValue(1000); self.stat.setText('Hazır'); done(r); self._enable()
        if self.dirty_opts and self.w is None and self.motion is not None:
            self.dirty_opts = False; self.resolve.start()

    def _failed(self, msg):
        if self.w is not None:
            self.w.wait(); self.w = None
        kept, self.kept = self.kept, False; self.bar.setValue(0); self.stat.setText(('Durduruldu' if not msg else 'Tamamlanamadı') + (' · ölçümler saklandı, “Hareketi yakala” kaldığı yerden sürdürür' if kept else '')); self._enable()
        if msg:
            msg += '\n\nYapılan ölçümler saklandı. “Hareketi yakala” düğmesine yeniden bastığınızda kaldığı yerden sürer.' if kept else ''; self.last_error = msg
            if not getattr(self, 'quiet', False):
                QMessageBox.warning(self, 'MocapStudio', msg)

    def stop(self):
        if self.w is not None:
            self.w.stop = True; self.stat.setText('Durduruluyor…')

    # ------------------------------------------------------------------------------------------------ video
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = [u.toLocalFile() for u in e.mimeData().urls()]; prj = [x for x in p if x.endswith('.mocapstudio')]
        self.load_project(prj[0]) if prj else self.load_videos([x for x in p if x.lower().endswith(VIDEO) or os.path.isdir(x)])

    def add_videos(self):
        p, _ = QFileDialog.getOpenFileNames(self, 'Video seç', self.set.value('dir', ''), 'Videolar (%s);;Tüm dosyalar (*)' % ' '.join('*' + x for x in VIDEO))
        self.load_videos(p)

    def add_folder(self):
        p = QFileDialog.getExistingDirectory(self, 'Görüntü dizisi klasörü'); self.load_videos([p] if p else [])

    def load_videos(self, paths):
        if not paths or self.w is not None:
            return
        self.set.setValue('dir', os.path.dirname(paths[0])); allp = (self.take.paths if self.take else []) + list(paths)
        t = Take(self.models, allp, self._settings(), self.opt)
        self._start(lambda w: t.open(), self._opened, 'Video okunuyor…')

    def _opened(self, t):
        new = self.take is None; self.take = t; self.motion = None; self.v3.set_motion(None); self.lst.blockSignals(True); self.lst.clear()
        for i, (p, v) in enumerate(zip(t.paths, t.videos)):
            self.lst.addItem(f'{"Kamera %d: " % (i + 1) if len(t.paths) > 1 else ""}{os.path.basename(p)}  ({v.w}×{v.h}, {v.fps:.4g} fps)')
        self.lst.setCurrentRow(0); self.lst.blockSignals(False); self.cam = 0; v = t.videos[0]; self.n = len(v); self.tl.set_clip(self.n, v.fps); self.person.clear(); self.vv.set_boxes([]); self.i = 0
        if new:
            self.name.setText(os.path.splitext(os.path.basename(t.paths[0].rstrip('/\\')))[0])
        self.info.setText(f'{self.n} kare · {self.n / v.fps:.1f} sn'); self.seek(0)

    def clear(self):
        if self.w is not None:
            return
        self.pause(); self.take = self.motion = None; self.n = 0; self.lst.clear(); self.person.clear(); self.vv.set_image(None); self.vv.set_overlay([]); self.vv.set_boxes([]); self.v3.set_motion(None); self.tl.set_clip(0, 30); self.tl.ignore = []; self.tl.marks = {}
        self.opt = copy.deepcopy(DEFAULTS); self.hist = []; self._sync(); self.info.setText(''); self._enable()

    def remove_video(self):
        """Takes one camera out; the measurements of the others stay valid."""
        t, r = self.take, self.lst.currentRow()
        if self.w is not None or t is None or len(t.paths) < 2 or not 0 <= r < len(t.paths):
            return
        rest = [i for i in range(len(t.paths)) if i != r]; s = {**t.settings, 'fps': t.videos[0].fps, 'persons': None}
        if r == 0:                                                      # corrections belong to the time line of the first camera
            s['person'] = max(t.persons()[0][1], 0) if t.people else s['person']; o = copy.deepcopy(DEFAULTS); o.update({k: self.opt[k] for k in ('height', 'camera_moves')}); self.opt = o; self.hist = []
        q = Take(self.models, [t.paths[i] for i in rest], s, self.opt)

        def done(_):
            self._opened(q); q.people = [t.people[i] for i in rest] if t.people else []; self._sync(); self._people_list()
            if len(t.raws) == len(t.paths):
                q.raws = [t.raws[i] for i in rest]; q.measured = [t.measured[0], t.measured[1], t.measured[2], s['person'], []] if t.measured else None; self.run_solve()
        self._start(lambda w: q.open(), done, 'Video okunuyor…')

    def _pick_cam(self, r):
        if self.take is not None and 0 <= r < len(self.take.videos):
            self.cam = r; self._people_list(); self.seek(self.i)

    def _settings(self):
        return dict(quality=self.q.currentData(), lens=self.lens.currentData())

    def _person(self, i):
        if self.take is not None and i >= 0 and self.take.people:
            s = self.take.settings
            if self.cam == 0:
                s['person'] = i; s['persons'] = None                        # another person: the other cameras are matched again
            else:
                h = list(s.get('persons') or []); h += [None] * (len(self.take.videos) - len(h)); h[self.cam] = i; s['persons'] = h
            self._boxes(); self._people_note()

    def _boxes(self):
        t = self.take
        if t is None or not t.people or self.motion is not None or self.cam >= len(t.people):
            self.vv.set_boxes([]); return
        b = []
        for k, tr in enumerate(t.people[self.cam]['tracks'][:12]):
            j = self.i - tr['start']
            if 0 <= j < len(tr['box']):
                b.append((k, *tr['box'][j][:4]))
        self.vv.set_boxes(b, max(self.person.currentIndex(), 0))

    # ------------------------------------------------------------------------------------------------ capture
    def analyzer(self):
        from ..engine.detect import Analyzer
        if self.an is None:
            self.an = Analyzer(self.models, os.environ.get('MOCAP_DEVICE', 'auto'))
        return self.an

    def _models_ready(self):
        from ..engine import models as M
        miss = M.missing(self.models)
        if not miss:
            return True
        gb = sum(m['bytes'] for m in miss) / 1e9
        if not getattr(self, 'quiet', False):
            r = QMessageBox(self); r.setWindowTitle('Yapay zekâ modelleri'); r.setText(f'İlk kullanım için {gb:.1f} GB model indirilecek. Sonrasında internet gerekmez; videolarınız bilgisayarınızdan çıkmaz.')
            r.setInformativeText('SAM 3D Body modeli Meta “SAM License” ile gelir: ticari kullanım serbesttir; askeri, silah ve ITAR kapsamındaki kullanımlar yasaktır. Devam ederek bu lisansı kabul edersiniz.')
            ok = r.addButton('Kabul et ve indir', QMessageBox.AcceptRole); r.addButton('Vazgeç', QMessageBox.RejectRole); b = r.addButton('Lisansı oku', QMessageBox.HelpRole); b.clicked.disconnect(); b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl('https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE'))); r.exec()
            if r.clickedButton() is not ok:
                return False

        def fn(w):
            M.download(self.models, lambda a, b, s: w.report(a / b, f'Modeller indiriliyor: {a / 1e9:.2f} / {b / 1e9:.2f} GB' + (f' · {s}' if s.startswith('sunucu') else '')), lambda: w.stop); return True
        self._start(fn, lambda _: self.after(), 'Modeller indiriliyor…')
        return False

    def run_find(self):
        self.after = self.run_find
        if self.take is None or not self._models_ready():
            return
        t = self.take; t.settings.update(self._settings())

        def fn(w):
            t.find_people(self.analyzer(), lambda f, e: w.report(f, f'Kişiler aranıyor… %{100 * f:.0f}')); return t
        self._start(fn, self._found, 'Kişiler aranıyor…')

    def _found(self, t):
        self.motion = None; self.v3.set_motion(None); self.tl.set_motion(None, 0); self.vv.set_overlay([]); t.settings['persons'] = None
        t.settings['person'] = min(t.settings.get('person', 0), len(t.people[0]['tracks']) - 1); self._people_list(); self._boxes(); self._people_note()

    def _people_list(self):
        """Fills the person box for the camera on screen."""
        t = self.take; self.person.blockSignals(True); self.person.clear()
        if t is not None and self.cam < len(t.people):
            f = t.videos[self.cam].fps
            for k, x in enumerate(t.people[self.cam]['tracks'][:12]):
                self.person.addItem(f'Kişi {k + 1}  ({x["start"] / f:.1f}–{(x["start"] + len(x["box"])) / f:.1f} sn)')
            self.person.setCurrentIndex(min(t.persons()[0][self.cam], 11))
        self.person.blockSignals(False); self._enable()

    def _people_note(self):
        t = self.take; k = [len(p['tracks']) for p in t.people]
        s = f'{k[0]} kişi bulundu. Listeden ya da videoda tıklayarak seçin.' if k[0] > 1 else '1 kişi bulundu.'
        if len(k) > 1 and max(k) > 1:
            p, ok = t.persons(); s += '\nSeçilen kişi: ' + ', '.join(f'kamera {i + 1} → ' + ('bulunamadı' if x < 0 else f'Kişi {x + 1}{"" if o else " (emin değilim)"}') for i, (x, o) in enumerate(zip(p, ok)))
            s += '\nYanlışsa soldaki listeden kamerayı, sonra kişiyi seçin.'
        self.info.setText(s)

    def run_capture(self):
        self.after = self.run_capture
        if self.take is None or not self._models_ready():
            return
        t = self.take; t.settings.update(self._settings()); t.options = self.opt
        if t.ready():                                                   # nothing the networks see has changed
            self.run_solve(); return

        def fn(w):
            an = self.analyzer()
            if not t.people:
                t.find_people(an, lambda f, e: w.report(.1 * f, f'Kişiler aranıyor… %{100 * f:.0f}'))
            w.report(.1, 'Süre tahmin ediliyor…'); r = t.estimate(an), an.slow(); print('tahmini süre (sn):', {k: round(v) for k, v in r[0].items()}, an.make.device, r[1], len(t.videos[0]), 'kare', len(t.videos), 'kamera'); return r
        self._start(fn, lambda r: self._plan(*r), 'Modeller yükleniyor…')

    def _plan(self, est, slow):
        """Long measurements start only after the user has seen how long they take."""
        t = self.take; q = t.settings['quality']; names = [(self.q.itemText(i), self.q.itemData(i)) for i in range(self.q.count())]
        if est.get(q, 0) > 900 and not getattr(self, 'quiet', False):
            b = QMessageBox(self); b.setWindowTitle('Tahmini süre'); b.setText('Bu ölçüm bu bilgisayarda uzun sürecek:\n\n' + '\n'.join(f'•  {n}: yaklaşık {duration(est[k])}' for n, k in names))
            b.setInformativeText((f'Yapay zekâ işlemciyle çalışıyor ({slow}).\n\n' if slow else '') + 'Süre videonun uzunluğuyla orantılıdır; önce kısa bir bölümle denemek en iyisidir. Ölçümler ara ara saklanır: durdurursanız ya da bilgisayar kapanırsa kaldığı yerden sürer.')
            pick = {b.addButton(n, QMessageBox.AcceptRole): k for n, k in names}; b.addButton('Vazgeç', QMessageBox.RejectRole); b.exec(); q = pick.get(b.clickedButton())
            if q is None:
                self.bar.setValue(0); self.stat.setText('Hazır'); return
            self.q.setCurrentIndex(self.q.findData(q)); t.settings['quality'] = q
        tail = f' · {slow}, işlemciyle çalışıyor' if slow else ''

        def step(w, f, e):
            self.kept = True; w.report(.1 + .82 * f, f'Yakalanıyor… %{100 * f:.0f} · kalan yaklaşık {duration(e)}' + tail)

        def fn(w):
            t.detect(self.analyzer(), None, lambda f, e: step(w, f, e)); self.kept = True
            return t.solve(lambda f, s: w.report(.92 + .08 * f, s + '…'))
        self._start(fn, self._solved, 'Yakalanıyor…')

    def run_solve(self):
        if self.take is None or not self.take.raws:
            return
        if self.w is not None:
            self.dirty_opts = True; return
        t = self.take; t.options = copy.deepcopy(self.opt); self._start(lambda w: t.solve(lambda f, s: w.report(f, s + '…')), self._solved, 'Çözülüyor…')

    def _solved(self, m):
        self.kept = False; self.motion = m; self.first = m.meta.get('first', 0); self.tl.set_motion(m, self.first); self.tl.ignore = self.opt['ignore']; self.tl.marks = {'nötr': self.opt['neutral'], 'bakış': self.opt['look']}
        if self.person.count() == 0 and self.take.people:
            self._people_list()
        self.v3.set_motion(m); self._boxes(); c = m.conf; q = lambda k: f'%{100 * float(np.mean(c[k])):.0f}'
        s = f'Güven — gövde {q("govde")}, sol el {q("sol_el")}, sağ el {q("sag_el")}, yüz {q("yuz")}, gözler {q("gozler")}\nBoy {m.meta["height"] * 100:.0f} cm · görüntüyle fark {m.meta["reproj_px"]:.1f} piksel'
        if not m.meta.get('legs', True):
            s += '\nBacaklar görünmüyor: ayakta duruş varsayıldı.'
        if m.meta.get('moving_camera'):
            s += '\nHareketli kamera algılandı ve telafi edildi.'
        if self.take.match == 'yok':
            s += '\nVideolar aynı anı göstermiyor gibi duruyor: yalnızca 1. kamera kullanıldı. Ötekini kullanmak için 1. videoyu seçip “Çıkar” deyin.'
        if len(self.take.raws) == 1 or self.take.match == 'yok':
            s += '\nTek kamera: güven derinlik hatasını göstermez, sonucu yandan da izleyin.'
        elif self.take.shifts:
            s += f'\n{len(self.take.raws)} kamera birleştirildi (kayma: {", ".join(str(x) for x in self.take.shifts)} kare).'
            if self.take.match == 'zayif':
                s += ' Uyum zayıf: videoların aynı anı gösterdiğini denetleyin.'
        self.info.setText(s); self.seek(self.i)

    # ------------------------------------------------------------------------------------------------ corrections
    def _opt(self, k, v, now=False):
        if self.opt.get(k) == v:
            return
        self.hist.append(copy.deepcopy(self.opt)); self.hist = self.hist[-60:]; self.opt[k] = v
        if self.motion is not None:
            self.run_solve() if now else self.resolve.start()
        self._enable()

    def _add(self, k, extra):
        a, b = self.tl.sel; cur = list(self.opt.get(k) or []); self._opt(k, cur + [[a, b] if extra is None else [a, b, extra[0], extra[1]]], True)

    def undo(self):
        if self.hist and self.w is None:
            self.opt = self.hist.pop(); self._sync(); self.run_solve(); self._enable()

    def reset_fix(self):
        self.hist.append(copy.deepcopy(self.opt)); h = self.opt.get('height'); self.opt = copy.deepcopy(DEFAULTS); self.opt['height'] = h; self._sync(); self.run_solve()

    def _sync(self):
        o = self.opt
        for w, v in ((self.sm, round(o['smooth'] * 100)), (self.gain, round(o['face_gain'] * 100)), (self.tw, round(o['twist'] * 100)), (self.height_, (o['height'] or 0) * 100)):
            w.blockSignals(True); w.setValue(v); w.blockSignals(False)
        for w, k in ((self.k_con, 'contacts'), (self.k_floor, 'floor'), (self.k_front, 'face_front')):
            w.blockSignals(True); w.setChecked(o[k]); w.blockSignals(False)
        self.move_.blockSignals(True); self.move_.setCurrentIndex(self.move_.findData(o['camera_moves'])); self.move_.blockSignals(False)

    # ------------------------------------------------------------------------------------------------ playback
    def seek(self, f):
        if not self.n or self.take is None or not self.take.videos:
            return
        self.i = int(np.clip(f, 0, self.n - 1)); v = self.take.videos[min(self.cam, len(self.take.videos) - 1)]; sh = self.take.shifts[self.cam] if self.take.shifts and self.cam < len(self.take.shifts) else 0; k = self.i + sh
        try:
            self.vv.set_image(v.frame(int(np.clip(k, 0, len(v) - 1))))
        except Exception:
            pass
        self.tl.set_frame(self.i); fps = self.tl.fps; self.lab.setText(f'Kare {self.i} / {self.n - 1}   ·   {self.i / fps:.2f} sn')
        m = self.motion
        if m is not None:
            j = self.i - self.first
            if 0 <= j < len(m):
                face = iris = None; r = self.take.raws[self.cam] if self.cam < len(self.take.raws) else None
                if r is not None and 0 <= k < r.n and r.face_ok[k]:
                    face, iris = r.face_pts[k], r.iris[k]
                self.vv.set_overlay(overlay(m, j, self.cam), face, iris); self.v3.set_frame(j)
            else:
                self.vv.set_overlay([])
        else:
            self._boxes()

    def _tick(self):
        if self.i >= self.n - 1:
            self.seek(0); return
        self.acc += self.speed.currentData() * self.timer.interval() / 1000 * self.tl.fps; k = int(self.acc)
        if k:
            self.acc -= k; self.seek(min(self.i + k, self.n - 1))

    def toggle(self):
        self.pause() if self.play else self.start_play()

    def start_play(self):
        if self.n > 1:
            self.play = True; self.acc = 0.; self.timer.start(33); self.b_play.setText('⏸ Durdur')

    def pause(self):
        self.play = False; self.timer.stop() if hasattr(self, 'timer') else None; self.b_play.setText('▶ Oynat')

    def next_weak(self):
        m = self.motion
        if m is None:
            return
        c = np.minimum.reduce([np.where(np.max(m.conf[k]) > .25, m.conf[k], 1) for k in m.conf]); w = c < .4; j = self.i - self.first; s = np.nonzero(w & ~np.r_[False, w[:-1]])[0]
        if len(s):
            n = s[s > j]; self.seek(self.first + int(n[0] if len(n) else s[0]))
        else:
            self.stat.setText('Güveni düşük bölge yok.')

    def _layers(self):
        self.vv.show_skel, self.vv.show_face = self.c_sk.isChecked(), self.c_f.isChecked(); self.vv.update()

    # ------------------------------------------------------------------------------------------------ files
    def do_export(self, _=False, folder=None):
        fm = [k for k, c in self.fm.items() if c.isChecked()]
        if not fm:
            QMessageBox.information(self, 'Dışa aktar', 'En az bir dosya biçimi seçin.'); return
        d = folder or QFileDialog.getExistingDirectory(self, 'Kayıt klasörü', self.set.value('out', ''))
        if not d:
            return
        self.set.setValue('out', d); m = self.motion; a = b = None; nm = ''.join(c if c.isalnum() or c in ' _-.' else '_' for c in self.name.text()).strip() or 'Hareket'
        if self.k_sel.isChecked() and self.k_sel.isEnabled():
            a, b = [(x - self.first) / m.fps for x in self.tl.sel]
        arg = dict(preset=self.ps.currentData(), formats=fm, fps=self.fps.currentData(), start=a, end=b, in_place=self.k_place.isChecked(), with_mesh=self.k_mesh.isChecked())

        def done(r):
            self.exported = r; self.stat.setText('Kaydedildi: ' + ', '.join(os.path.basename(x) for x in r))
        self._start(lambda w: export(m, d, nm, **arg), done, 'Dışa aktarılıyor…')

    def save_project(self, _=False, path=None):
        if self.take is None or not self.take.raws:
            self.stat.setText('Kaydedilecek ölçüm yok. Yarım kalan ölçümler zaten ayrıca saklanır.'); return
        p = path or QFileDialog.getSaveFileName(self, 'Projeyi kaydet', self.path or self.name.text() + '.mocapstudio', 'MocapStudio projesi (*.mocapstudio)')[0]
        if p:
            self.path = p; t = self.take; t.options = self.opt; self._start(lambda w: t.save(p), lambda _: self.stat.setText('Proje kaydedildi'), 'Kaydediliyor…')

    def open_project(self):
        p, _ = QFileDialog.getOpenFileName(self, 'Projeyi aç', '', 'MocapStudio projesi (*.mocapstudio)')
        if p:
            self.load_project(p)

    def load_project(self, p):
        def done(t):
            self._opened(t); self.path = p; self.opt = {**copy.deepcopy(DEFAULTS), **t.options}; self.hist = []; self._sync()
            for w, k in ((self.q, 'quality'), (self.lens, 'lens')):
                w.setCurrentIndex(max(w.findData(t.settings.get(k)), 0))
            if t.motion is not None:
                self._solved(t.motion)
            elif len(t.raws) == len(t.paths):                           # measured, but never solved
                self.run_solve()
        self._start(lambda w: Take.load(p, self.models).open(), done, 'Proje açılıyor…')

    def guide(self):
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'KILAVUZ.html'); QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    def about(self):
        QMessageBox.about(self, 'MocapStudio', f'<b>MocapStudio {__version__}</b><br>Videodan gövde, parmak, yüz ve göz hareketi yakalama.<br><br>Kullanılan bileşenler: SAM 3D Body (Meta, SAM License), MHR gövde modeli (Apache-2.0), RTMW ve YOLOX (OpenMMLab, Apache-2.0), MediaPipe (Apache-2.0), '
                          'ICT-FaceKit yüz modeli (USC, MIT), ONNX Runtime (MIT), Qt / PySide6 (LGPL-3.0). Tam metinler LISANSLAR klasöründedir.')

    # ------------------------------------------------------------------------------------------------ updates
    def check_update(self, ask=False):
        """Looks for a newer version in the background. Never disturbs a running capture: files are exchanged at the next start."""
        if self.upd is not None or self.setup or self.u_box.isVisible() or not ask and not self.a_auto.isChecked():
            return
        if not update.installed():
            if ask:
                QMessageBox.information(self, 'MocapStudio', 'Bu kopya kaynak koddan çalışıyor, kendini güncelleyemez.')
            return

        def fn(w):
            m = update.check(__version__); return m and (m, *update.prepare(m, lambda f: w.report(f, ''), lambda: w.stop))

        def end(r=None, bad=None):
            self.upd.wait(); self.upd = None
            if r:
                self.setup = r[2] if r[1] == 'kurulum' else None; self.u_text.setText(f'<b>Sürüm {r[0]["version"]} hazır.</b><br>' + html.escape(r[0].get('notes', '')) + ('' if self.setup else '<br>Programı bir sonraki açışınızda da kendiliğinden kurulur.')); self.u_box.show(); self._enable()
            elif ask and not getattr(self, 'quiet', False):
                QMessageBox.information(self, 'MocapStudio', f'En yeni sürümü kullanıyorsunuz ({__version__}).' if bad is None else 'Güncelleme denetlenemedi:\n' + bad)
        self.upd = Worker(fn, self); self.upd.ok.connect(end); self.upd.fail.connect(lambda s: end(None, s)); self.upd.start()

    def apply_update(self):
        if self.w is None and self.close():
            update.restart(self.setup); QApplication.quit()

    def closeEvent(self, e):
        if self.w is not None:
            if self.kept and not getattr(self, 'quiet', False) and QMessageBox.question(self, 'MocapStudio', 'Ölçüm sürüyor. Şimdi kapatırsanız yapılan kısım saklanır ve aynı videoyla kaldığı yerden sürer.\n\nProgram kapatılsın mı?') != QMessageBox.Yes:
                e.ignore(); return
        if self.w is not None:                                          # the picture being measured is finished, then the state is written
            self.stop(); QApplication.setOverrideCursor(Qt.WaitCursor); self.w.wait(180000); QApplication.restoreOverrideCursor()
        if self.upd is not None:
            self.upd.stop = True; self.upd.wait(20000)
        if self.an is not None:
            self.an.close()
        e.accept()


def main():
    from PySide6.QtGui import QSurfaceFormat
    f = QSurfaceFormat(); f.setVersion(3, 3); f.setProfile(QSurfaceFormat.CoreProfile); f.setSamples(4); f.setDepthBufferSize(24); QSurfaceFormat.setDefaultFormat(f)
    app = QApplication(sys.argv); app.setApplicationName('MocapStudio'); app.setStyle('Fusion'); app.setStyleSheet(QSS); w = Main(); w.showMaximized() if app.primaryScreen().availableGeometry().width() < 1500 else w.show()
    print(f'MocapStudio {__version__} açıldı'); QTimer.singleShot(1500, update.confirm); QTimer.singleShot(4000, w.check_update)
    p = [x for x in sys.argv[1:] if os.path.exists(x)]
    if p:
        QTimer.singleShot(200, lambda: w.load_project(p[0]) if p[0].endswith('.mocapstudio') else w.load_videos(p))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
