"""Mashup Studio v2 — crea mashups de música de forma visual."""
import os, sys, json, tempfile, traceback
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QUrl, QRectF
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QProgressBar, QMessageBox, QFrame, QScrollArea, QSlider, QSpinBox, QStackedWidget, QDoubleSpinBox, QComboBox)
import soundfile as sf
import engine as E

CACHE = os.path.join(os.path.expanduser("~"), ".mashup_studio_cache")
PALETTE = ["#ff6b81", "#ffa502", "#2ed573", "#1e90ff", "#a55eea", "#00d2d3", "#ff7f50", "#eccc68"]
STYLE = """
* { font-family:'Segoe UI','Inter',sans-serif; font-size:13px; color:#ecebf5 }
QMainWindow, QWidget#root { background:#12121a }
QScrollArea { border:0; background:transparent } QScrollArea > QWidget > QWidget { background:transparent }
QFrame#card { background:#1c1c28; border-radius:14px }
QFrame#mode { background:#1c1c28; border-radius:14px; border:2px solid #1c1c28 }
QFrame#mode[active="true"] { border:2px solid #7c6cff; background:#232338 }
QPushButton { background:#2a2a3c; border:0; border-radius:10px; padding:8px 14px; font-weight:600 }
QPushButton:hover { background:#34344a } QPushButton:disabled { background:#22222e; color:#666 }
QPushButton#big { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #7c6cff,stop:1 #ff6bd6); font-size:16px; padding:14px 26px; border-radius:14px; color:white }
QPushButton#big:hover { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #8d7fff,stop:1 #ff82de) }
QPushButton#big:disabled { background:#2a2a3c; color:#777 }
QPushButton#icon { padding:4px 9px; border-radius:8px; background:#262636 }
QLabel#chip { background:#2a2a3c; border-radius:9px; padding:2px 9px; font-size:12px }
QLabel#muted { color:#8b8aa5 }
QSlider::groove:horizontal { height:6px; background:#2a2a3c; border-radius:3px }
QSlider::sub-page:horizontal { background:#7c6cff; border-radius:3px }
QSlider::handle:horizontal { width:16px; margin:-5px 0; border-radius:8px; background:#fff }
QSpinBox, QDoubleSpinBox, QComboBox { background:#262636; border:0; border-radius:8px; padding:5px 8px }
QProgressBar { background:#262636; border:0; border-radius:5px; height:10px; text-align:center; color:transparent }
QProgressBar::chunk { background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #00d2d3,stop:1 #7c6cff); border-radius:5px }
QToolTip { background:#262636; color:white; border:1px solid #7c6cff }
"""


class Worker(QThread):
    progress = Signal(float, str); done = Signal(object); failed = Signal(str)
    def __init__(self, fn): super().__init__(); self.fn = fn
    def run(self):
        try: self.done.emit(self.fn(lambda p, m: self.progress.emit(p, m)))
        except Exception as e: traceback.print_exc(); self.failed.emit(str(e))


def peaks_of(y, n=420):
    m = np.abs(y).max(axis=0); k = max(1, len(m) // n)
    p = m[: k * n].reshape(-1, k).max(axis=1) if len(m) >= k * n else m
    return p / (p.max() or 1)


class Wave(QWidget):
    """Forma de onda: secciones detectadas, mejor tramo resaltado y cabezal. Clic = escuchar desde ahí."""
    clicked = Signal(float)
    def __init__(self, t, color):
        super().__init__(); self.t, self.c = t, QColor(color); self.p = peaks_of(t.y); self.play = None
        self.setMinimumHeight(60); self.setCursor(Qt.PointingHandCursor); self.setToolTip("Clic para escuchar desde ese punto")
    def mousePressEvent(self, e): self.clicked.emit(e.position().x() / self.width())
    def paintEvent(self, _):
        q = QPainter(self); q.setRenderHint(QPainter.Antialiasing); w, h = self.width(), self.height(); n = len(self.p); bw = w / n
        t = self.t; dur = max(t.duration, 1)
        if len(t.bar_energy) > 16:                         # mejor tramo (el que usará el modo automático)
            sb, nb = E.best_segment(t, 16); x0 = (t.first_beat + sb * t.bar_dur) / dur * w; x1 = (t.first_beat + (sb + nb) * t.bar_dur) / dur * w
            hl = QColor(self.c); hl.setAlpha(45); q.setPen(Qt.NoPen); q.setBrush(hl); q.drawRoundedRect(QRectF(x0, 0, x1 - x0, h), 6, 6)
        q.setBrush(self.c)
        for i, v in enumerate(self.p):
            bh = max(2, v * h * 0.9); q.drawRoundedRect(QRectF(i * bw, (h - bh) / 2, max(1, bw - 0.6), bh), 1, 1)
        q.setPen(QPen(QColor(255, 255, 255, 90), 1, Qt.DashLine))
        for s in t.sections[1:]:
            x = (t.first_beat + s * t.bar_dur) / dur * w; q.drawLine(int(x), 2, int(x), h - 2)
        if self.play is not None: q.setPen(QPen(QColor("#ffffff"), 2)); q.drawLine(int(self.play * w), 0, int(self.play * w), h)


class TrackCard(QFrame):
    changed = Signal(); removed = Signal(object); moved = Signal(object, int); preview = Signal(object, float); tempo = Signal(object, float)
    def __init__(self, t, i):
        super().__init__(); self.setObjectName("card"); self.t = t; self.col = PALETTE[i % len(PALETTE)]
        lay = QVBoxLayout(self); lay.setContentsMargins(14, 12, 14, 12)
        top = QHBoxLayout(); dot = QLabel("●"); dot.setStyleSheet(f"color:{self.col};font-size:16px"); top.addWidget(dot)
        top.addWidget(QLabel(f"<b>{t.name}</b>"), 1)
        b = QPushButton("½×"); b.setObjectName("icon"); b.setToolTip("Si el tempo detectado es el doble del real"); b.clicked.connect(lambda: self.tempo.emit(self.t, self.t.bpm / 2)); top.addWidget(b)
        self.bpm = QDoubleSpinBox(); self.bpm.setRange(40, 240); self.bpm.setDecimals(1); self.bpm.setSuffix(" BPM"); self.bpm.setValue(t.bpm)
        self.bpm.setToolTip("Tempo detectado: puedes corregirlo"); self.bpm.editingFinished.connect(lambda: self.tempo.emit(self.t, self.bpm.value())); top.addWidget(self.bpm)
        b = QPushButton("×2"); b.setObjectName("icon"); b.setToolTip("Si el tempo detectado es la mitad del real"); b.clicked.connect(lambda: self.tempo.emit(self.t, self.t.bpm * 2)); top.addWidget(b)
        c = QLabel(f"🎼 {t.key_name}"); c.setObjectName("chip"); top.addWidget(c)
        self.badge = QLabel(""); self.badge.setObjectName("chip"); top.addWidget(self.badge)
        for s, d in (("▲", -1), ("▼", 1)):
            b = QPushButton(s); b.setObjectName("icon"); b.clicked.connect(lambda _, d=d: self.moved.emit(self, d)); top.addWidget(b)
        x = QPushButton("✕"); x.setObjectName("icon"); x.clicked.connect(lambda: self.removed.emit(self)); top.addWidget(x)
        lay.addLayout(top)
        self.wave = Wave(t, self.col); self.wave.clicked.connect(lambda f: self.preview.emit(self.t, f)); lay.addWidget(self.wave)
        row = QHBoxLayout()
        self.pb = QPushButton("▶"); self.pb.setObjectName("icon"); self.pb.setToolTip("Escuchar esta canción"); self.pb.clicked.connect(lambda: self.preview.emit(self.t, -1)); row.addWidget(self.pb)
        row.addWidget(QLabel("🔊")); self.vol = QSlider(Qt.Horizontal); self.vol.setRange(0, 150); self.vol.setValue(int(t.volume * 100))
        self.vol.valueChanged.connect(lambda v: setattr(self.t, "volume", v / 100)); row.addWidget(self.vol, 1)
        row.addWidget(QLabel("Tono")); self.st = QSpinBox(); self.st.setRange(-12, 12); self.st.setSuffix(" st"); self.st.setValue(t.semitones)
        self.st.valueChanged.connect(lambda v: setattr(self.t, "semitones", v)); row.addWidget(self.st)
        row.addWidget(QLabel("Fade")); self.fi = QDoubleSpinBox(); self.fi.setRange(0, 30); self.fi.setSuffix(" s"); self.fi.setValue(t.fade_in)
        self.fi.valueChanged.connect(lambda v: setattr(self.t, "fade_in", v)); row.addWidget(self.fi)
        lay.addLayout(row)
    def refresh(self): self.bpm.blockSignals(True); self.bpm.setValue(self.t.bpm); self.bpm.blockSignals(False); self.wave.update()
    def set_compat(self, ref):
        if ref is None or ref is self.t: self.badge.setText("🎯 Base"); return
        sc, _ = E.compat(self.t, ref)
        self.badge.setText("✅ Encaja muy bien" if sc > .75 else "🟡 Encaja con ajuste" if sc > .4 else "🟠 Difícil de mezclar")


class Arrange(QWidget):
    """Mesa manual: arrastra cada canción para moverla; arrastra sus bordes para recortarla. Se ajusta a compases."""
    changed = Signal()
    H = 34
    def __init__(self): super().__init__(); self.tracks = []; self.drag = None; self.setMouseTracking(True)
    def set_tracks(self, tracks): self.tracks = tracks; self.setFixedHeight(max(60, len(tracks) * (self.H + 6) + 26)); self.update()
    def _master(self): return self.tracks[0].bpm if self.tracks else 120
    def _len(self, t):
        e = E.eff_bpm(t.bpm, self._master()); end = t.trim_end if t.trim_end > 0 else t.duration
        return max(1.0, (end - t.trim_start) / (240 / e)) if t.sync else (end - t.trim_start) / (240 / self._master())
    def _px(self): return max(self.width() - 20, 100) / max(32.0, max((t.start_bar + self._len(t) for t in self.tracks), default=32) + 4)
    def _rect(self, i):
        t = self.tracks[i]; px = self._px(); return QRectF(10 + t.start_bar * px, 22 + i * (self.H + 6), self._len(t) * px, self.H)
    def mousePressEvent(self, e):
        for i in range(len(self.tracks)):
            r = self._rect(i)
            if r.contains(e.position()):
                x = e.position().x(); mode = "l" if x < r.left() + 8 else "r" if x > r.right() - 8 else "m"
                t = self.tracks[i]; self.drag = (i, mode, x, t.start_bar, t.trim_start, t.trim_end, self._len(t)); return
    def mouseMoveEvent(self, e):
        for i in range(len(self.tracks)):
            r = self._rect(i); x = e.position().x()
            if r.contains(e.position()): self.setCursor(Qt.SizeHorCursor if (x < r.left() + 8 or x > r.right() - 8) else Qt.OpenHandCursor); break
        else: self.setCursor(Qt.ArrowCursor)
        if not self.drag: return
        i, mode, x0, sb, ts, te, ln = self.drag; t = self.tracks[i]; px = self._px(); d = round((e.position().x() - x0) / px)
        e_bpm = E.eff_bpm(t.bpm, self._master()); bar_s = 240 / e_bpm
        if mode == "m": t.start_bar = max(0, sb + d)
        elif mode == "l":
            d = int(np.clip(d, -min(sb, ts / bar_s), ln - 1)); t.trim_start = max(0.0, ts + d * bar_s); t.start_bar = sb + d
        else:
            end = te if te > 0 else t.duration; t.trim_end = max(t.trim_start + bar_s, end + d * bar_s)
            if t.trim_end >= t.duration - 0.01: t.trim_end = 0.0
        self.update(); self.changed.emit()
    def mouseReleaseEvent(self, _): self.drag = None
    def paintEvent(self, _):
        q = QPainter(self); q.setRenderHint(QPainter.Antialiasing); w = self.width()
        q.setBrush(QColor("#1c1c28")); q.setPen(Qt.NoPen); q.drawRoundedRect(0, 0, w, self.height(), 12, 12)
        px = self._px(); q.setPen(QPen(QColor(255, 255, 255, 25)))
        step = next(s_ for s_ in (4, 8, 16, 32, 64) if s_ * px >= 34)
        for b in range(0, int((w - 20) / px) + 1, step):
            q.drawLine(int(10 + b * px), 18, int(10 + b * px), self.height() - 4)
            q.setPen(QColor("#6d6c88")); q.drawText(int(12 + b * px), 14, f"compás {b}" if b == 0 else f"{b}"); q.setPen(QPen(QColor(255, 255, 255, 25)))
        for i, t in enumerate(self.tracks):
            c = QColor(PALETTE[i % len(PALETTE)]); r = self._rect(i); c.setAlpha(190); q.setBrush(c); q.setPen(Qt.NoPen); q.drawRoundedRect(r, 7, 7)
            q.setPen(QColor("#10101a")); q.drawText(r.adjusted(10, 0, -6, 0), Qt.AlignVCenter | Qt.AlignLeft, t.name[:48])


class Timeline(QWidget):
    seek = Signal(float)
    def __init__(self): super().__init__(); self.setMinimumHeight(110); self.y = None; self.layout_ = []; self.pos = 0.0
    def set_result(self, y, layout): self.y = peaks_of(y, 900); self.layout_ = layout; self.total = y.shape[1]; self.pos = 0; self.update()
    def mousePressEvent(self, e):
        if self.y is not None: self.seek.emit(e.position().x() / self.width())
    def paintEvent(self, _):
        q = QPainter(self); q.setRenderHint(QPainter.Antialiasing); w, h = self.width(), self.height()
        q.setBrush(QColor("#1c1c28")); q.setPen(Qt.NoPen); q.drawRoundedRect(0, 0, w, h, 12, 12)
        if self.y is None:
            q.setPen(QColor("#6d6c88")); q.drawText(self.rect(), Qt.AlignCenter, "Aquí verás tu mashup: cada color es una canción"); return
        for s, n, idx in self.layout_:
            c = QColor(PALETTE[idx % len(PALETTE)]); c.setAlpha(70); q.setBrush(c)
            q.drawRoundedRect(QRectF(s / self.total * w, 6, max(2, n / self.total * w), h - 12), 6, 6)
        q.setBrush(QColor("#ffffffcc")); bw = w / len(self.y)
        for i, v in enumerate(self.y):
            bh = max(2, v * (h - 24)); q.drawRoundedRect(QRectF(i * bw, (h - bh) / 2, max(1, bw - 0.5), bh), 1, 1)
        x = self.pos * w; q.setPen(QPen(QColor("#ff6bd6"), 2)); q.drawLine(int(x), 4, int(x), h - 4)


MODES = [("auto", "✨", "Automático", "No tienes que hacer nada: la app elige lo mejor de cada canción y las enlaza"),
         ("manual", "🎚", "Manual (DJ)", "Arrastra cada canción en la mesa: tú decides cuándo entra y sale"),
         ("voice", "🎤", "Voz + Base", "La voz de una canción sobre la música de otra")]


class ModeCard(QFrame):
    clicked = Signal(str)
    def __init__(self, key, icon, title, desc):
        super().__init__(); self.key = key; self.setObjectName("mode"); self.setCursor(Qt.PointingHandCursor)
        l = QVBoxLayout(self); l.addWidget(QLabel(f"<span style='font-size:22px'>{icon}</span>  <b style='font-size:15px'>{title}</b>"))
        d = QLabel(desc); d.setObjectName("muted"); d.setWordWrap(True); l.addWidget(d)
    def set_active(self, a): self.setProperty("active", a); self.style().unpolish(self); self.style().polish(self)
    def mousePressEvent(self, _): self.clicked.emit(self.key)


class Main(QMainWindow):
    DROP_S = "border:2px dashed #3d3d5c;border-radius:14px;background:#171722;font-size:14px;color:#9a99b8;"
    def __init__(self):
        super().__init__(); self.setWindowTitle("Mashup Studio"); self.resize(1180, 900); self.setAcceptDrops(True)
        self.tracks, self.cards, self.mode, self.result, self.worker, self.pv_track = [], [], "auto", None, None, None
        self.player = QMediaPlayer(); self.audio = QAudioOutput(); self.player.setAudioOutput(self.audio); self.player.positionChanged.connect(self.on_pos)
        self.pv = QMediaPlayer(); self.pv_audio = QAudioOutput(); self.pv.setAudioOutput(self.pv_audio); self.pv.positionChanged.connect(self.on_pv_pos)
        self.pv_pending = None; self.pv.mediaStatusChanged.connect(self.pv_loaded)
        root = QWidget(); root.setObjectName("root"); outer = QScrollArea(); outer.setWidgetResizable(True); outer.setWidget(root); self.setCentralWidget(outer); L = QVBoxLayout(root); L.setContentsMargins(22, 16, 22, 16); L.setSpacing(10)

        hr = QHBoxLayout(); hr.addWidget(QLabel("<span style='font-size:26px;font-weight:700'>🎛 Mashup Studio</span>")); hr.addStretch()
        for txt, fn, tip in (("📂 Abrir proyecto", self.open_project, ""), ("💾 Guardar proyecto", self.save_project, ""),
                             ("🪄 Ordenar por compatibilidad", self.order, "Coloca las canciones para que los saltos de tempo y tono sean mínimos")):
            b = QPushButton(txt); b.clicked.connect(fn); b.setToolTip(tip); hr.addWidget(b)
        L.addLayout(hr)
        L.addWidget(self._step("1", "Añade tus canciones"))
        self.drop = QPushButton(); self.drop.clicked.connect(self.add_files); L.addWidget(self.drop)
        self.scroll = QScrollArea(); self.scroll.setWidgetResizable(True); self.holder = QWidget(); self.vl = QVBoxLayout(self.holder); self.vl.setSpacing(10)
        self.vl.addStretch(); self.scroll.setWidget(self.holder); self.scroll.setVisible(False); self.scroll.setMinimumHeight(330); L.addWidget(self.scroll, 1)

        L.addWidget(self._step("2", "Elige cómo mezclar"))
        mr = QHBoxLayout(); self.mcards = {}
        for k, i, t, d in MODES:
            c = ModeCard(k, i, t, d); c.clicked.connect(self.set_mode); self.mcards[k] = c; mr.addWidget(c)
        L.addLayout(mr)
        self.opts = QStackedWidget(); self.opts.setFixedHeight(46)
        a = QWidget(); ar = QHBoxLayout(a); ar.setContentsMargins(0, 0, 0, 0)
        self.style_cb = QComboBox(); self.style_cb.addItems(["Una canción pasa a la siguiente", "Todas juntas, entrando por turnos"])
        self.bars_sp = QSpinBox(); self.bars_sp.setRange(8, 64); self.bars_sp.setValue(16); self.bars_sp.setSuffix(" compases por canción")
        for x in (QLabel("Estilo:"), self.style_cb, self.bars_sp): ar.addWidget(x)
        ar.addStretch()
        mw = QWidget(); ml = QHBoxLayout(mw); ml.setContentsMargins(0, 0, 0, 0); mm = QLabel("Arrastra las barras de la mesa: mover = cuándo entra · bordes = recortar. El tempo es el de la 1ª canción."); mm.setObjectName("muted"); ml.addWidget(mm)
        v = QWidget(); vr = QHBoxLayout(v); vr.setContentsMargins(0, 0, 0, 0); self.voc_cb, self.inst_cb = QComboBox(), QComboBox()
        for x in (QLabel("🎤 Voz de:"), self.voc_cb, QLabel("🎵 Música de:"), self.inst_cb): vr.addWidget(x)
        vr.addStretch()
        for w_ in (a, mw, v): self.opts.addWidget(w_)
        L.addWidget(self.opts)
        self.arr = Arrange(); self.arr.setVisible(False); L.addWidget(self.arr)

        L.addWidget(self._step("3", "Crea y escucha"))
        self.go = QPushButton(); self.go.setObjectName("big"); self.go.clicked.connect(self.run_mode); L.addWidget(self.go)
        self.status = QLabel(""); self.status.setObjectName("muted"); self.pbar = QProgressBar(); self.pbar.setRange(0, 100); L.addWidget(self.status); L.addWidget(self.pbar)
        self.tl = Timeline(); self.tl.seek.connect(self.do_seek); L.addWidget(self.tl)
        r = QHBoxLayout()
        self.play = QPushButton("▶  Escuchar"); self.play.clicked.connect(self.toggle)
        self.save_b = QPushButton("💾  Guardar (MP3 / WAV)"); self.save_b.clicked.connect(self.save)
        self.lay_b = QPushButton("📦  Capas para DaVinci"); self.lay_b.setToolTip("Guarda cada canción por separado, alineada, para montarla en DaVinci Resolve"); self.lay_b.clicked.connect(self.save_layers)
        for b in (self.play, self.save_b, self.lay_b): b.setEnabled(False); r.addWidget(b)
        r.addStretch(); L.addLayout(r)
        self.refresh_drop(); self.set_mode("auto")

    def _step(self, n, text):
        return QLabel(f"<span style='background:#7c6cff;border-radius:11px;padding:2px 9px;font-weight:700'>{n}</span>  <b style='font-size:15px'>{text}</b>")

    # ---------- canciones ----------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()
    def dropEvent(self, e):
        self.load([u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith((".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"))])
    def add_files(self):
        p, _ = QFileDialog.getOpenFileNames(self, "Elegir canciones", "", "Audio (*.mp3 *.wav *.flac *.m4a *.ogg *.aac)"); self.load(p)

    def load(self, paths, restore=None):
        if not paths: return
        def job(pr):
            out = []
            for i, p in enumerate(paths):
                pr(i / len(paths), f"Analizando «{os.path.basename(p)}»: tempo, tono y estructura…"); out.append(E.load_track(p))
            return out
        def done(ts):
            if restore:
                for t, d in zip(ts, restore):
                    for k, v in d.items(): setattr(t, k, v)
                    if "bpm" in d: E.restructure(t)
            self.tracks.extend(ts); self.rebuild(); self.pbar.setValue(0); self.status.setText(f"{len(self.tracks)} canciones listas.")
        self.run(job, done)

    def refresh_drop(self):
        has = bool(self.tracks); self.drop.setFixedHeight(46 if has else 100); self.drop.setStyleSheet("QPushButton{" + self.DROP_S + ("padding:6px;}" if has else "padding:22px;}") + "QPushButton:hover{border-color:#7c6cff;color:white}")
        self.drop.setText("＋  Añadir más canciones" if has else "＋  Arrastra aquí tus canciones o haz clic para elegirlas\nMP3 · WAV · FLAC · M4A")

    def rebuild(self):
        for c in self.cards: c.setParent(None)
        self.cards = []
        for i, t in enumerate(self.tracks):
            c = TrackCard(t, i); c.removed.connect(self.rm); c.moved.connect(self.mv); c.preview.connect(self.preview); c.tempo.connect(self.set_tempo)
            self.vl.insertWidget(self.vl.count() - 1, c); self.cards.append(c); c.set_compat(E.base_track(self.tracks))
        self.scroll.setVisible(bool(self.tracks)); self.refresh_drop(); self.arr.set_tracks(self.tracks)
        names = [t.name for t in self.tracks]
        for cb, ix in ((self.voc_cb, 0), (self.inst_cb, 1)):
            cb.clear(); cb.addItems(names)
            if len(names) > 1: cb.setCurrentIndex(min(ix, len(names) - 1))

    def rm(self, c):
        if self.pv_track is c.t: self.pv.stop()
        self.tracks.remove(c.t); self.rebuild()
    def mv(self, c, d):
        i = self.tracks.index(c.t); n = i + d
        if 0 <= n < len(self.tracks): self.tracks[i], self.tracks[n] = self.tracks[n], self.tracks[i]; self.rebuild()
    def order(self):
        if len(self.tracks) > 2: self.tracks = E.auto_order(self.tracks); self.rebuild(); self.status.setText("🪄 Canciones ordenadas por tempo y tono.")
    def set_tempo(self, t, bpm):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try: E.restructure(t, float(np.clip(bpm, 40, 240)))
        finally: QApplication.restoreOverrideCursor()
        for c in self.cards: c.refresh(); c.set_compat(E.base_track(self.tracks))
        self.arr.update()

    # ---------- escuchar una canción ----------
    def preview(self, t, frac):
        if self.player.playbackState() == QMediaPlayer.PlayingState: self.player.pause(); self.play.setText("▶  Escuchar")
        if self.pv_track is t and frac < 0 and self.pv.playbackState() == QMediaPlayer.PlayingState: self.pv.pause(); return
        if frac < 0: frac = (self.pv.position() / 1000 / t.duration) if self.pv_track is t else 0.0
        ms = int(frac * t.duration * 1000)
        if self.pv_track is t: self.pv.setPosition(ms); self.pv.play()
        else:
            self.pv_pending = ms; self.pv_track = t; self.pv.setSource(QUrl.fromLocalFile(t.path))
    def pv_loaded(self, st):
        if st == QMediaPlayer.LoadedMedia and self.pv_pending is not None: self.pv.setPosition(self.pv_pending); self.pv_pending = None; self.pv.play()
    def on_pv_pos(self, ms):
        for c in self.cards: c.wave.play = (ms / 1000 / c.t.duration) if (c.t is self.pv_track and self.pv.playbackState() == QMediaPlayer.PlayingState) else None; c.wave.update()

    # ---------- modos ----------
    def set_mode(self, k):
        self.mode = k
        for kk, c in self.mcards.items(): c.set_active(kk == k)
        self.opts.setCurrentIndex({"auto": 0, "manual": 1, "voice": 2}[k]); self.arr.setVisible(k == "manual")
        if k == "manual" and self.tracks and all(t.start_bar == 0 for t in self.tracks):   # colocarlas en fila con solape
            pos = 0
            for t in self.tracks:
                if t.trim_start == 0 and t.trim_end == 0 and len(t.bar_energy) > 40:
                    sb, nb = E.best_segment(t, 32); t.trim_start = t.first_beat + sb * t.bar_dur; t.trim_end = t.trim_start + nb * t.bar_dur
                t.start_bar = pos; pos += max(8, int(self.arr._len(t)) - 8)
            self.arr.update()
        self.go.setText({"auto": "✨  Crear mashup automático", "manual": "🎚  Crear mi mashup", "voice": "🎤  Crear voz + base"}[k])

    def run(self, fn, done):
        if self.worker and self.worker.isRunning(): return
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda p, m: (self.pbar.setValue(int(p * 100)), self.status.setText(m)))
        self.worker.done.connect(done)
        self.worker.failed.connect(lambda m: (QMessageBox.warning(self, "Ups", m), self.status.setText("Algo ha fallado."), self.pbar.setValue(0)))
        self.worker.start()

    def run_mode(self):
        need = 1 if self.mode == "manual" else 2
        if len(self.tracks) < need: QMessageBox.information(self, "Faltan canciones", f"Añade al menos {need} canciones."); return
        tr = list(self.tracks)
        if self.mode == "auto":
            st = "transition" if self.style_cb.currentIndex() == 0 else "layers"; nb = self.bars_sp.value()
            fn = lambda p: E.render_auto(tr, st, nb, "median", p)
        elif self.mode == "manual": fn = lambda p: E.render_manual(tr, None, p)
        else:
            a, b = self.voc_cb.currentIndex(), self.inst_cb.currentIndex()
            if a == b: QMessageBox.information(self, "Elige dos distintas", "La voz y la música deben ser de canciones diferentes."); return
            fn = lambda p: E.render_acapella(tr[a], tr[b], CACHE, 1.0, 0.9, p, a, b)
        self.lane_names = [t.name for t in tr]; self.run(fn, self.got)

    def got(self, y):
        self.result = y; self.pbar.setValue(100); self.status.setText("🎉 ¡Tu mashup está listo!")
        self.pv.pause(); self.tmp = os.path.join(tempfile.gettempdir(), "mashup_preview.wav"); sf.write(self.tmp, y.T, E.SR)
        self.player.setSource(QUrl.fromLocalFile(self.tmp)); self.tl.set_result(y, getattr(E.mix, "layout", []))
        for b in (self.play, self.save_b, self.lay_b): b.setEnabled(True)
        self.play.setText("▶  Escuchar")

    def toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState: self.player.pause(); self.play.setText("▶  Escuchar")
        else: self.pv.pause(); self.player.play(); self.play.setText("⏸  Pausar")
    def on_pos(self, ms):
        d = self.player.duration()
        if d > 0: self.tl.pos = ms / d; self.tl.update()
    def do_seek(self, f): self.player.setPosition(int(f * self.player.duration()))

    def save(self):
        p, _ = QFileDialog.getSaveFileName(self, "Guardar mashup", "mi_mashup.mp3", "MP3 (*.mp3);;WAV (*.wav)")
        if not p: return
        try: E.export(self.result, p); self.status.setText(f"💾 Guardado en {p}")
        except Exception as e: QMessageBox.warning(self, "No se pudo guardar", str(e))

    def save_layers(self):
        d = QFileDialog.getExistingDirectory(self, "Carpeta donde guardar las capas")
        if not d: return
        try:
            lanes = E.lanes_from_last_mix(self.lane_names); paths = E.export_layers(lanes, d)
            self.status.setText(f"📦 {len(paths)} capas guardadas en {d} (todas con la misma duración, listas para DaVinci)")
        except Exception as e: QMessageBox.warning(self, "No se pudieron guardar las capas", str(e))

    # ---------- proyectos ----------
    FIELDS = ("name", "bpm", "key", "mode", "first_beat", "start_bar", "volume", "sync", "semitones", "fade_in", "fade_out", "trim_start", "trim_end")
    def save_project(self):
        if not self.tracks: return
        p, _ = QFileDialog.getSaveFileName(self, "Guardar proyecto", "mi_mashup.mashup", "Proyecto Mashup (*.mashup)")
        if not p: return
        json.dump({"mode": self.mode, "tracks": [dict(path=t.path, **{k: getattr(t, k) for k in self.FIELDS}) for t in self.tracks]}, open(p, "w", encoding="utf-8"), indent=1)
        self.status.setText(f"💾 Proyecto guardado: {p}")
    def open_project(self):
        p, _ = QFileDialog.getOpenFileName(self, "Abrir proyecto", "", "Proyecto Mashup (*.mashup)")
        if not p: return
        d = json.load(open(p, encoding="utf-8")); ok = [x for x in d["tracks"] if os.path.exists(x["path"])]
        if len(ok) < len(d["tracks"]): QMessageBox.information(self, "Faltan archivos", "Algunas canciones ya no están en su sitio y se omiten.")
        self.tracks = []; self.rebuild(); self.set_mode(d.get("mode", "auto"))
        self.load([x["path"] for x in ok], restore=[{k: x[k] for k in self.FIELDS if k in x} for x in ok])


if __name__ == "__main__":
    import multiprocessing; multiprocessing.freeze_support()
    app = QApplication(sys.argv); app.setStyleSheet(STYLE); w = Main(); w.show(); sys.exit(app.exec())
