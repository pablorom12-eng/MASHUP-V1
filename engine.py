"""Motor de audio de Mashup Studio v2: análisis de estructura, sincronía con Rubber Band,
transiciones con intercambio de graves, orden automático, mezcla y exportación."""
import os, subprocess, sys, shutil
from dataclasses import dataclass, field
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR = 44100


def setup_ffmpeg():
    """Deja un ffmpeg incluido (imageio-ffmpeg) en el PATH para MP3 y Demucs."""
    try:
        import imageio_ffmpeg
        src = imageio_ffmpeg.get_ffmpeg_exe()
        d = os.path.join(os.path.expanduser("~"), ".mashup_studio_cache", "bin")
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not os.path.exists(dst): shutil.copy(src, dst)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


setup_ffmpeg()

NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Track:
    path: str
    name: str = ""
    y: np.ndarray = None          # (2, n) float32
    bpm: float = 120.0
    key: int = 0
    mode: str = "major"
    first_beat: float = 0.0       # primer tiempo fuerte (inicio de compás), en segundos, < 1 compás
    sections: list = field(default_factory=list)   # inicios de sección (compás nº, desde first_beat)
    bar_energy: np.ndarray = None
    # ajustes del usuario
    start_bar: float = 0.0
    volume: float = 1.0
    sync: bool = True
    semitones: int = 0
    fade_in: float = 0.0
    fade_out: float = 0.0
    trim_start: float = 0.0
    trim_end: float = 0.0

    @property
    def duration(self): return self.y.shape[1] / SR if self.y is not None else 0.0
    @property
    def bar_dur(self): return 4 * 60 / self.bpm
    @property
    def key_name(self): return f"{NOTES[self.key]} {'mayor' if self.mode == 'major' else 'menor'}"


# ---------------- carga y análisis ----------------
def load_audio(path, sr=SR):
    y, _ = librosa.load(path, sr=sr, mono=False)
    if y.ndim == 1: y = np.stack([y, y])
    return y.astype(np.float32)


def structure(mono, first, bar_s):
    """Secciones (nº de compás) y energía por compás a partir de la rejilla de compases."""
    nb = int((len(mono) / SR - first) // bar_s)
    sections, energy = [0], np.zeros(max(nb, 1))
    if nb >= 8:
        a = int(first * SR); L = int(bar_s * SR); mf, en = [], []
        for k in range(nb):
            seg = mono[a + k * L: a + (k + 1) * L]
            en.append(float(np.sqrt((seg ** 2).mean())))
            m = librosa.feature.mfcc(y=seg, sr=SR, n_mfcc=12).mean(axis=1)
            c = librosa.feature.chroma_stft(y=seg, sr=SR).mean(axis=1)
            mf.append(np.concatenate([m / 40, c]))
        energy = np.array(en); F = np.array(mf).T
        k_sec = int(np.clip(nb // 12, 2, 12))
        try:
            bnd = librosa.segment.agglomerative(F, k_sec); sections = []
            for b in sorted(set(int(b) for b in bnd) | {0}):      # sin secciones diminutas (<4 compases)
                if not sections or b - sections[-1] >= 4: sections.append(b)
        except Exception:
            sections = list(range(0, nb, 8))
    return sections, energy


def restructure(t, bpm=None):
    """Recalcula la rejilla de compases si el usuario corrige el tempo."""
    if bpm: t.bpm = float(bpm)
    t.first_beat = t.first_beat % t.bar_dur
    t.sections, t.bar_energy = structure(t.y.mean(axis=0), t.first_beat, t.bar_dur)


def analyze(y):
    """Devuelve dict con bpm, key, mode, first_beat (inicio de compás), sections, bar_energy."""
    mono = y.mean(axis=0)
    tempo, beats = librosa.beat.beat_track(y=mono, sr=SR, units="time")
    bpm = float(np.atleast_1d(tempo)[0])
    # voto por ventanas de 40 s: el tempo más repetido es el de la canción
    try:
        m22 = librosa.resample(mono, orig_sr=SR, target_sr=22050)
        oe = librosa.onset.onset_strength(y=m22, sr=22050); w = int(40 * 22050 / 512); votes = []
        for a in range(0, max(len(oe) - w, 1), int(20 * 22050 / 512)):
            votes.append(round(float(librosa.feature.tempo(onset_envelope=oe[a:a + w], sr=22050, start_bpm=120)[0]), 0))
        if votes:
            vals, cnt = np.unique(votes, return_counts=True); bpm = float(vals[int(np.argmax(cnt))])
    except Exception:
        pass
    if len(beats) > 8:  # afinar con los pulsos detectados (solo si coinciden con el tempo votado)
        iv = np.diff(beats); iv = iv[(iv > 0.8 * np.median(iv)) & (iv < 1.2 * np.median(iv))]
        if len(iv) and abs(60 / float(np.median(iv)) / bpm - 1) < 0.03: bpm = 60 / float(np.median(iv))
    while bpm < 70: bpm *= 2
    while bpm > 180: bpm /= 2
    bar = 4 * 60 / bpm
    # tiempo fuerte: de cada 4 pulsos, el que tiene más energía de graves/ataque
    first = 0.0
    if len(beats) >= 8:
        oenv = librosa.onset.onset_strength(y=mono, sr=SR)
        fr = np.clip(librosa.time_to_frames(beats, sr=SR), 0, len(oenv) - 1)
        sc = [oenv[fr[k::4]].mean() for k in range(4)]
        first = float(beats[int(np.argmax(sc))]) % bar
    elif len(beats): first = float(beats[0]) % bar
    # tonalidad
    chroma = librosa.feature.chroma_cqt(y=mono[: SR * 120], sr=SR).mean(axis=1)
    best, bk, bm = -2, 0, "major"
    for k in range(12):
        for prof, m in ((_MAJ, "major"), (_MIN, "minor")):
            c = np.corrcoef(chroma, np.roll(prof, k))[0, 1]
            if c > best: best, bk, bm = c, k, m
    sections, energy = structure(mono, first, bar)
    return dict(bpm=bpm, key=bk, mode=bm, first_beat=first, sections=sections, bar_energy=energy)


def load_track(path):
    t = Track(path=path, name=os.path.splitext(os.path.basename(path))[0])
    t.y = load_audio(path)
    for k, v in analyze(t.y).items(): setattr(t, k, v)
    return t


# ---------------- compatibilidad ----------------
def _rel_key(k, m): return k if m == "major" else (k + 3) % 12   # relativa mayor

def semitone_shift(src: Track, dst: Track):
    d = (_rel_key(dst.key, dst.mode) - _rel_key(src.key, src.mode)) % 12
    if src.mode != dst.mode: pass  # relativa mayor/menor comparten notas: no hace falta mover
    return d - 12 if d > 6 else d


def eff_bpm(bpm, master):
    """Mitad/doble de tempo si queda más cerca del maestro."""
    return min((bpm * 2.0 ** k for k in (-1, 0, 1)), key=lambda b: abs(np.log(b / master)))


def compat(a: Track, b: Track):
    """Puntuación 0-1 (1 = encaja perfecto) y estirado necesario."""
    r = abs(np.log(eff_bpm(a.bpm, b.bpm) / b.bpm))
    k = abs(semitone_shift(a, b))
    return float(np.clip(1 - r / 0.35 - max(k - 1, 0) * 0.1, 0, 1)), float(r)


def base_track(tracks):
    """Canción de referencia: la de tempo más central (es la que menos hay que estirar al resto)."""
    med = float(np.median([t.bpm for t in tracks]))
    return min(tracks, key=lambda t: abs(np.log(eff_bpm(t.bpm, med) / med)))


def auto_order(tracks):
    """Orden que minimiza saltos de tempo y tono (de menos a más rápido)."""
    if len(tracks) < 3: return list(tracks)
    left = sorted(tracks, key=lambda t: t.bpm); path = [left.pop(0)]
    while left:
        nxt = max(left, key=lambda t: compat(t, path[-1])[0] - 0.02 * abs(t.bpm - path[-1].bpm) / 10)
        left.remove(nxt); path.append(nxt)
    return path


# ---------------- tempo y tono (Rubber Band) ----------------
def _rb(y, time_ratio, pitch_scale, block=16384):
    from pylibrb import RubberBandStretcher, Option
    s = RubberBandStretcher(SR, 2, Option.PROCESS_OFFLINE | Option.ENGINE_FINER | Option.TRANSIENTS_CRISP |
                            Option.PHASE_LAMINAR | Option.WINDOW_STANDARD, time_ratio, pitch_scale)
    s.set_max_process_size(block); s.set_expected_input_duration(y.shape[1]); n = y.shape[1]
    for i in range(0, n, block): s.study(np.ascontiguousarray(y[:, i:i + block]), final=(i + block >= n))
    out = []
    for i in range(0, n, block):
        s.process(np.ascontiguousarray(y[:, i:i + block]), final=(i + block >= n))
        while s.available() > 0: out.append(s.retrieve_available())
    while s.available() > 0: out.append(s.retrieve_available())
    return np.concatenate(out, axis=1).astype(np.float32)


def warp(y, rate=1.0, semis=0):
    """rate>1 acelera. semis: cambio de tono. Usa Rubber Band; si no está, librosa."""
    if abs(rate - 1) < 1e-3 and semis == 0: return y
    try:
        return _rb(y, 1 / rate, 2 ** (semis / 12))
    except Exception:
        z = y
        if abs(rate - 1) >= 1e-3: z = np.stack([librosa.effects.time_stretch(c, rate=rate) for c in z])
        if semis: z = np.stack([librosa.effects.pitch_shift(c, sr=SR, n_steps=semis) for c in z])
        return z.astype(np.float32)


# ---------------- filtros / loudness ----------------
def _split(y, fc=180):
    lo = sosfiltfilt(butter(4, fc, "low", fs=SR, output="sos"), y, axis=1).astype(np.float32)
    return lo, y - lo

def highpass(y, fc=140): return sosfiltfilt(butter(4, fc, "high", fs=SR, output="sos"), y, axis=1).astype(np.float32)

def norm_rms(y, target=0.14, max_gain=4.0):
    r = float(np.sqrt((y ** 2).mean()) + 1e-9)
    return y * min(target / r, max_gain)


# ---------------- mezcla ----------------
@dataclass
class Clip:
    y: np.ndarray
    start: int
    gain: float = 1.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    idx: int = 0
    swap: bool = False            # intercambio de graves en los fades (para transiciones DJ)


def _shape(clip):
    y = clip.y.copy() * clip.gain
    n = y.shape[1]
    fi, fo = min(int(clip.fade_in * SR), n), min(int(clip.fade_out * SR), n)
    for length, side in ((fi, "in"), (fo, "out")):
        if length < 64: continue
        sl = slice(0, length) if side == "in" else slice(n - length, n)
        reg = y[:, sl]; t = np.linspace(0, 1, length, dtype=np.float32)
        if side == "out": t = 1 - t
        mid = np.sin(t * np.pi / 2)                       # equal-power
        if clip.swap:
            lo, hi = _split(reg)
            bass = np.clip((t - 0.55) / 0.3, 0, 1) if side == "in" else np.clip(t / 0.45, 0, 1)
            reg = hi * mid + lo * bass.astype(np.float32)
        else:
            reg = reg * mid
        y[:, sl] = reg
    return y


def mix(clips, tail=0.0):
    if not clips: raise ValueError("No hay nada que mezclar")
    n = max(c.start + c.y.shape[1] for c in clips) + int(tail * SR)
    out = np.zeros((2, n), np.float32)
    for c in clips:
        y = _shape(c); s = max(c.start, 0); y = y[:, (s - c.start):]
        out[:, s:s + y.shape[1]] += y
    mix.layout = [(max(c.start, 0), c.y.shape[1], c.idx) for c in clips]; mix.clips = list(clips); mix.length = n
    peak = float(np.abs(out).max())
    if peak > 0.9: out = np.tanh(out / peak * 1.1) / np.tanh(1.1) * 0.95     # limitador suave
    return out


def export(y, path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav": sf.write(path, y.T, SR, subtype="PCM_16")
    else:
        tmp = path + ".tmp.wav"; sf.write(tmp, y.T, SR)
        subprocess.run([shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-b:a", "320k", path],
                       check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        os.remove(tmp)


def lanes_from_last_mix(names):
    """Una pista por canción/capa, alineadas y con la misma duración que el mashup (para DaVinci)."""
    lanes = []
    for c in mix.clips:
        y = _shape(c); lane = np.zeros((2, mix.length), np.float32); s = max(c.start, 0); y = y[:, s - c.start:]
        lane[:, s:s + y.shape[1]] = y; lanes.append((names[c.idx] if c.idx < len(names) else f"pista {c.idx+1}", lane))
    return lanes


def export_layers(layers, folder, prefix="mashup"):
    """Guarda cada pista/capa por separado (WAV) alineadas, listas para DaVinci Resolve."""
    os.makedirs(folder, exist_ok=True); paths = []
    for name, y in layers:
        p = os.path.join(folder, f"{prefix} - {name}.wav".replace("/", "_")); sf.write(p, y.T, SR, subtype="PCM_24"); paths.append(p)
    return paths


# ---------------- selección de tramos ----------------
def best_segment(t: Track, nbars, prefer=None):
    """Compás de inicio (en sección) del tramo de nbars con más energía; empieza en un cambio de sección."""
    en = t.bar_energy; nb = len(en)
    if nb <= nbars: return 0, nb
    cands = [s for s in t.sections if s + nbars <= nb] or [0]
    cs = np.concatenate([[0], np.cumsum(en)])
    scores = [(cs[s + nbars] - cs[s]) / nbars for s in cands]
    return int(cands[int(np.argmax(scores))]), nbars


def cut_bars(t: Track, start_bar, nbars):
    a = int((t.first_beat + start_bar * t.bar_dur) * SR); b = int((t.first_beat + (start_bar + nbars) * t.bar_dur) * SR)
    return t.y[:, max(a, 0): b]


def segment_audio(t, start_bar, nbars, master, semis):
    seg = cut_bars(t, start_bar, nbars)
    return warp(seg, master / eff_bpm(t.bpm, master), semis)


# ---------------- modo manual ----------------
def render_manual(tracks, master_bpm=None, progress=lambda p, m: None):
    master = master_bpm or tracks[0].bpm; bar = 4 * 60 / master * SR; clips = []
    for i, t in enumerate(tracks):
        progress(i / len(tracks), f"Procesando «{t.name}»…")
        a = int(t.trim_start * SR); b = int(t.trim_end * SR) if t.trim_end > 0 else t.y.shape[1]
        z = t.y[:, a:b]; fb = max(t.first_beat - t.trim_start, 0.0) % t.bar_dur
        rate = master / eff_bpm(t.bpm, master) if t.sync else 1.0
        z = warp(z, rate, t.semitones); fb /= rate
        start = int(t.start_bar * bar - fb * SR) if t.sync else int(t.start_bar * bar)
        clips.append(Clip(z, start, t.volume, t.fade_in, t.fade_out, i))
    progress(0.95, "Mezclando…")
    return mix(clips)


# ---------------- modo automático ----------------
def render_auto(tracks, style="transition", bars=16, target="median", progress=lambda p, m: None, return_layers=False):
    med = float(np.median([x.bpm for x in tracks]))
    master = tracks[0].bpm if target == "first" else float(np.median([eff_bpm(t.bpm, med) for t in tracks]))
    bar_s = 4 * 60 / master; bar = bar_s * SR; ref = base_track(tracks); clips, layers = [], []
    xf_bars = max(1, min(4, bars // 4)); xf = int(xf_bars * bar); cursor = 0
    for i, t in enumerate(tracks):
        progress(i / len(tracks), f"Eligiendo el mejor tramo de «{t.name}» y sincronizando…")
        semis = 0 if t is ref else semitone_shift(t, ref)
        if abs(semis) > 4: semis = 0
        sb, nb = best_segment(t, bars)
        seg = norm_rms(segment_audio(t, sb, nb, master, semis))
        if style == "transition":
            first, last = i == 0, i == len(tracks) - 1
            clips.append(Clip(seg, cursor, 1.0, 0.0 if first else xf / SR, 0.0 if last else xf / SR, i, swap=True))
            cursor += seg.shape[1] - (0 if last else xf)
        else:                                           # capas: la base entera + las demás con graves recortados
            step = max(2, bars // 4)
            y = seg if i == 0 else highpass(seg)
            clips.append(Clip(y, int(i * step * bar), 0.85 if i else 1.0, 2 * bar_s, 0.0, i))
    progress(0.95, "Mezclando…")
    return mix(clips)


# ---------------- voz + base ----------------
def separate_stems(path, outdir, progress=lambda p, m: None):
    """Demucs 4 stems (voz, batería, bajo, otros). Devuelve dict nombre -> audio (2, n)."""
    os.makedirs(outdir, exist_ok=True); base = os.path.splitext(os.path.basename(path))[0]
    d = os.path.join(outdir, "htdemucs", base); names = ["vocals", "drums", "bass", "other"]
    if not all(os.path.exists(os.path.join(d, n + ".wav")) for n in names):
        progress(0.0, f"Separando voz, batería y bajo de «{base}» (unos minutos, solo la primera vez)…")
        try:
            if getattr(sys, "frozen", False):                      # versión .exe: Demucs va dentro del programa
                home = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)), "torch_home")
                os.environ["TORCH_HOME"] = home; os.environ["HF_HOME"] = os.path.join(home, "hf"); os.environ["HF_HUB_OFFLINE"] = "1"
                import demucs.separate as ds
                ds.main(["-o", outdir, "-n", "htdemucs", path]); err = ""
            else:
                r = subprocess.run([sys.executable, "-m", "demucs", "-o", outdir, path], capture_output=True, text=True,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                err = "" if r.returncode == 0 else r.stderr[-500:]
        except Exception as ex:
            err = str(ex)[-500:]
        if err or not all(os.path.exists(os.path.join(d, n + ".wav")) for n in names):
            raise RuntimeError("No se pudo separar la voz. Si es la primera vez, comprueba la conexión a internet.\n\n" + err)
    return {n: load_audio(os.path.join(d, n + ".wav")) for n in names}


def render_acapella(voc_track, inst_track, cache_dir, voc_gain=1.0, inst_gain=0.9, progress=lambda p, m: None, vi=0, ii=1,
                    return_layers=False):
    sv = separate_stems(voc_track.path, cache_dir, progress)
    progress(0.4, "Separando la música base…")
    si = separate_stems(inst_track.path, cache_dir, lambda p, m: progress(0.4, m))
    master = inst_track.bpm; semis = semitone_shift(voc_track, inst_track)
    if abs(semis) > 5: semis = 0
    progress(0.8, "Sincronizando voz con la base…")
    rate = master / eff_bpm(voc_track.bpm, master)
    v = warp(sv["vocals"][:, int(voc_track.first_beat * SR):], rate, semis)
    base = sum(si[k] for k in ("drums", "bass", "other"))
    base = base[:, int(inst_track.first_beat * SR):]
    clips = [Clip(base, 0, inst_gain, idx=ii), Clip(v, 0, voc_gain, idx=vi)]
    out = mix(clips)
    if return_layers: return out, [("Voz", v), ("Base", base)]
    return out
