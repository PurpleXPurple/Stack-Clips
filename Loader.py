"""Loader: gets audio ready for the model. Everything here runs on your own machine.

Order of work (see prepare()):
  1. load        any audio/video file -> mono 16 kHz float32 (needs ffmpeg)
  2. denoise     spectral gate built on numpy, no outside library
  3. normalize   steady loudness
  4. fillers     cut "um", "uh", "eh" (and close variants: umm, uhh, uhm, ehh, ehm, er, erm)
  5. silence     right after the fillers, trim silent gaps
"""
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16_000

# um / umm, uh / uhh / uhm, eh / ehh / ehm, er / erm. Nothing else counts as a filler.
FILLER_RE = re.compile(r"^(?:u+m+|u+h+m*|e+h+m*|e+r+m*)$")

# Silence trimming. Every silent gap longer than MIN_SILENCE_S is cut down to
# 2 * KEEP_PAD_S so neighbouring words do not glue together.
MIN_SILENCE_S = 0.15
KEEP_PAD_S = 0.06
FRAME_S = 0.02


def is_filler(word: str) -> bool:
    return bool(FILLER_RE.match(re.sub(r"[^a-z]", "", word.lower())))


# --------------------------------------------------------------------------- io
_EXE = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
# Extra places to look when ffmpeg is not on PATH. The project folder is always searched too.
EXTRA_FFMPEG_DIRS = [r"C:\Anas\ffmpeg"]
_ffmpeg_cache = None


def find_ffmpeg() -> str:
    """Order: FFMPEG_PATH env var, PATH, then a scan of the project folder and EXTRA_FFMPEG_DIRS."""
    global _ffmpeg_cache
    if _ffmpeg_cache:
        return _ffmpeg_cache

    env = os.environ.get("FFMPEG_PATH")
    if env:
        p = Path(env)
        p = p / _EXE if p.is_dir() else p
        if p.is_file():
            _ffmpeg_cache = str(p)
            return _ffmpeg_cache

    on_path = shutil.which("ffmpeg")
    if on_path:
        _ffmpeg_cache = on_path
        return on_path

    roots = [Path.cwd(), Path(__file__).parent] + [Path(d) for d in EXTRA_FFMPEG_DIRS]
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if len(Path(dirpath).relative_to(root).parts) >= 3:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if d not in {"__pycache__", "Static", "outputs", ".git"}]
            if _EXE in filenames:
                _ffmpeg_cache = str(Path(dirpath) / _EXE)
                return _ffmpeg_cache
    raise RuntimeError(
        "ffmpeg was not found. Put ffmpeg.exe in the project folder, or set the FFMPEG_PATH "
        "environment variable to ffmpeg.exe (or the folder that contains it).")


def load_audio(path) -> np.ndarray:
    cmd = [find_ffmpeg(), "-nostdin", "-threads", "0", "-i", str(path),
           "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise RuntimeError("ffmpeg could not be started: " + cmd[0])
    except subprocess.CalledProcessError as e:
        raise RuntimeError("Could not read that file as audio: " + e.stderr.decode(errors="ignore")[-300:])
    audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if audio.size == 0:
        raise RuntimeError("The file contains no audio.")
    return audio


def save_wav(path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


# ------------------------------------------------------------------ clean-up
def denoise(audio: np.ndarray, strength: float = 1.5, n_fft: int = 1024, hop: int = 256,
            floor: float = 0.1) -> np.ndarray:
    """Spectral gating. The quietest frames define the noise; bins under that are turned down."""
    if audio.size < n_fft * 4:
        return audio
    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft // 2
    x = np.pad(audio, (pad, pad), mode="reflect")
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    spec = np.fft.rfft(x[idx] * win, axis=1)
    mag = np.abs(spec)

    quiet = np.argsort(mag.sum(axis=1))[: max(8, n_frames // 10)]
    noise = mag[quiet]
    thresh = noise.mean(axis=0) + strength * noise.std(axis=0)

    mask = (mag > thresh).astype(np.float32)
    k = 5  # smooth over time so the gate does not flutter
    c = np.cumsum(np.pad(mask, ((k // 2, k // 2), (0, 0)), mode="edge"), axis=0)
    c = np.vstack([np.zeros((1, c.shape[1]), np.float32), c])
    mask = (c[k:] - c[:-k]) / k
    gain = floor + (1.0 - floor) * mask

    frames = np.fft.irfft(spec * gain, n=n_fft, axis=1).astype(np.float32) * win
    out = np.zeros(x.size, np.float32)
    norm = np.zeros(x.size, np.float32)
    np.add.at(out, idx, frames)
    np.add.at(norm, idx, np.broadcast_to(win ** 2, idx.shape).copy())
    out = out / np.maximum(norm, 1e-6)
    return out[pad:-pad]


def normalize(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
    out = audio * (10 ** (target_db / 20) / rms)
    peak = float(np.max(np.abs(out)))
    if peak > 0.97:
        out *= 0.97 / peak
    return out.astype(np.float32)


# -------------------------------------------------------------------- cutting
def _cut(audio: np.ndarray, cuts) -> np.ndarray:
    """Remove (start_sample, end_sample) ranges, with tiny fades so there are no clicks."""
    keep, pos = [], 0
    for a, b in sorted(cuts):
        a, b = max(a, 0), min(b, audio.size)
        if a > pos:
            keep.append((pos, a))
        pos = max(pos, b)
    if pos < audio.size:
        keep.append((pos, audio.size))
    fade = int(0.008 * SAMPLE_RATE)
    parts = []
    for a, b in keep:
        seg = audio[a:b].copy()
        n = min(fade, seg.size // 2)
        if n:
            ramp = np.linspace(0, 1, n, dtype=np.float32)
            seg[:n] *= ramp
            seg[-n:] *= ramp[::-1]
        parts.append(seg)
    return np.concatenate(parts) if parts else audio[:0]


def remove_fillers(audio: np.ndarray, words):
    """words: [{"text", "start", "end"}] with times in seconds. Returns (audio, removed_words)."""
    hits = [w for w in words if w.get("start") is not None and w.get("end") is not None
            and is_filler(w["text"])]
    if not hits:
        return audio, []
    cuts = [(int(w["start"] * SAMPLE_RATE), int(w["end"] * SAMPLE_RATE)) for w in hits]
    return _cut(audio, cuts), [w["text"].strip() for w in hits]


def trim_silence(audio: np.ndarray) -> np.ndarray:
    frame = int(FRAME_S * SAMPLE_RATE)
    n = audio.size // frame
    if n < 10:
        return audio
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    thr = max(np.percentile(db, 95) - 35.0, -65.0)  # relative to how loud the speech is
    silent = db < thr

    cuts, i = [], 0
    min_frames = int(MIN_SILENCE_S / FRAME_S)
    pad = int(KEEP_PAD_S * SAMPLE_RATE)
    while i < n:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n and silent[j]:
            j += 1
        if j - i >= min_frames:
            a, b = i * frame + pad, j * frame - pad
            if b > a:
                cuts.append((a, b))
        i = j
    return _cut(audio, cuts) if cuts else audio


# ------------------------------------------------------------------- pipeline
@dataclass
class Prepared:
    audio: np.ndarray
    stats: dict = field(default_factory=dict)


def prepare(path, find_words=None, do_denoise=True, do_fillers=True, do_silence=True) -> Prepared:
    """find_words(audio) -> word list with timestamps. Only needed when do_fillers is on."""
    audio = load_audio(path)
    stats = {"original_s": round(audio.size / SAMPLE_RATE, 2)}

    if do_denoise:
        audio = denoise(audio)
    audio = normalize(audio)

    stats["fillers_removed"] = []
    if do_fillers and find_words is not None:
        before = audio.size
        audio, removed = remove_fillers(audio, find_words(audio))
        stats["fillers_removed"] = removed
        stats["fillers_s"] = round((before - audio.size) / SAMPLE_RATE, 2)

    if do_silence:  # right after the fillers
        before = audio.size
        audio = trim_silence(audio)
        stats["silence_s"] = round((before - audio.size) / SAMPLE_RATE, 2)

    stats["final_s"] = round(audio.size / SAMPLE_RATE, 2)
    return Prepared(audio, stats)
