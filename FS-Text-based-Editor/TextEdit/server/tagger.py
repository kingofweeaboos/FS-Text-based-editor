"""Naming the sounds in a pause (laughter, breath, cough, music...) with EfficientAT.

The model: EfficientAT's mn10_as (Florian Schmid, MIT licence), trained on AudioSet's 527 sound
types, as an ONNX file with its audio front end built in (Chris-Kode/efficientat-mn10-as-onnx).
It takes 32 kHz mono audio and gives the probability of each of the 527 types. It's small
(20 MB) and runs on the CPU. The download is checked against its published SHA-256, and refused
if it doesn't match.

It was trained on 10-second clips, so a sound is classified with at least a second of audio
around it. It names a sound; where to cut is still decided from the levels (it can't place edges
finer than its window).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

REPO = "Chris-Kode/efficientat-mn10-as-onnx"
FILE = "efficientat-mn10-as.onnx"
SHA256 = "bec20620ab8be5e41297b45845f6fb116fbe42cd4da339ad7d44f27630b7a504"
RATE = 32000
MIN_WINDOW = 1.0   # seconds of audio at least, around a sound (shorter windows give poor answers)
MAX_WINDOW = 6.0
CACHE_VERSION = 1

# AudioSet's sound types (from EfficientAT's metadata/class_labels_indices.csv), grouped as
# Remove Silence needs them
GROUPS = {
    "laughter": [16, 17, 18, 19, 20, 21],        # Laughter, Baby laughter, Giggle, Snicker, Belly laugh, Chuckle
    "breath": [41, 42, 44, 45, 26, 46, 50],      # Breathing, Wheeze, Gasp, Pant, Sigh, Snort, Sniff
    "cough": [47, 48, 49, 59, 58],               # Cough, Throat clearing, Sneeze, Hiccup, Burp
    "music": [137, 27],                          # Music, Singing
    "applause": [67, 63],                        # Applause, Clapping
    "speech": [0, 1, 2, 3, 4, 5, 15],            # Speech (and its kinds), Whispering
    "voice": [37, 38, 39, 22],                   # Humming, Groan, Grunt, Crying
}

_lock = threading.Lock()
_state = {"session": None, "error": None, "failed_at": 0.0}
RETRY_AFTER = 300  # seconds: after a failed load (offline, say), the pitch check is used without retrying until then


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _model_path(report=lambda text: None):
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(REPO, FILE, local_files_only=True)
    except Exception:
        import downloads
        path = downloads.fetch(REPO, lambda: hf_hub_download(REPO, FILE), "the sound classifier", report, 20)
    ok = path + ".verified"
    if not os.path.exists(ok):  # checked once; the mark sits beside the file in the download cache
        if _sha256(path) != SHA256:
            raise RuntimeError("The sound classifier's download doesn't match its published fingerprint, "
                               "so it wasn't used. Remove Silence uses the pitch check alone.")
        with open(ok, "w") as f:
            f.write(SHA256)
    return path


def load(report=lambda text: None):
    """The model, ready (downloaded the first time). Raises with a plain explanation if it can't be."""
    import time
    with _lock:
        if _state["session"] is not None:
            return _state["session"]
        if _state["error"] and time.time() - _state["failed_at"] < RETRY_AFTER:
            raise RuntimeError(_state["error"])  # (tried a moment ago: don't wait on it again)
        try:
            import onnxruntime as ort
            path = _model_path(report)
            _state["session"] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        except ImportError:
            _state.update(error="ONNX Runtime isn't installed.", failed_at=time.time())
            raise RuntimeError(_state["error"])
        except Exception as e:
            _state.update(error=str(e), failed_at=time.time())
            raise
        _state["error"] = None
        return _state["session"]


def classify(windows, session=None):
    """{group: probability} for each window (a 1-D float32 array of 32 kHz audio)."""
    import numpy as np
    s = session or load()
    name = s.get_inputs()[0].name
    out = []
    for w in windows:
        probs = s.run(None, {name: np.asarray(w, dtype=np.float32)[None, :]})[0][0]
        out.append({g: round(float(max(probs[i] for i in idx)), 3) for g, idx in GROUPS.items()})
    return out


def extract(path, spans, rate=RATE):
    """The audio of a recording at the given stretches (source seconds), as 32 kHz mono arrays,
    decoded in one pass without holding the whole file in memory."""
    import av
    import numpy as np
    want = sorted(((max(0.0, a), b, k) for k, (a, b) in enumerate(spans)), key=lambda x: x[0])
    out = [None] * len(spans)
    bufs = {k: [] for k in range(len(spans))}
    pos = 0  # samples so far
    with av.open(path) as c:
        st = next((x for x in c.streams if x.type == "audio"), None)
        if st is None:
            return [np.zeros(int((b - a) * rate), dtype=np.float32) for a, b in spans]
        rs = av.AudioResampler(format="flt", layout="mono", rate=rate)
        last = max((b for _, b, _ in want), default=0.0)
        for frame in c.decode(st):
            for r in rs.resample(frame):
                x = r.to_ndarray().reshape(-1)
                p0, p1 = pos, pos + len(x)
                for a, b, k in want:
                    i0, i1 = int(a * rate), int(b * rate)
                    lo, hi = max(i0, p0), min(i1, p1)
                    if hi > lo:
                        bufs[k].append(x[lo - p0:hi - p0])
                pos = p1
            if pos / rate > last + 1:
                break
    for a, b, k in want:
        n = int((b - a) * rate)
        got = np.concatenate(bufs[k]) if bufs[k] else np.zeros(0, dtype=np.float32)
        out[k] = np.pad(got, (0, max(0, n - len(got))))[:n].astype(np.float32)
    return out


def window(a, b, lo, hi):
    """A window around a sound at [a, b]: at least MIN_WINDOW long, at most MAX_WINDOW, kept
    inside [lo, hi] (the pause) where it can be, so neighbouring speech colours it as little as
    possible."""
    mid, half = (a + b) / 2, max(MIN_WINDOW, min(MAX_WINDOW, b - a)) / 2
    w0, w1 = mid - half, mid + half
    if w0 < lo and w1 + (lo - w0) <= hi:
        w0, w1 = lo, w1 + (lo - w0)
    elif w1 > hi and w0 - (w1 - hi) >= lo:
        w0, w1 = w0 - (w1 - hi), hi
    return max(0.0, w0), w1


def _cache_file(path):
    import transcriber
    return transcriber._cache_path(path)[:-5] + ".tags.json"


def cached(path):
    try:
        with open(_cache_file(path), encoding="utf-8") as f:
            data = json.load(f)
        return data.get("tags", {}) if data.get("v") == CACHE_VERSION else {}
    except (OSError, ValueError):
        return {}


def remember(path, tags):
    p = _cache_file(path)
    try:
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"v": CACHE_VERSION, "tags": tags}, f)
        os.replace(p + ".tmp", p)
    except OSError:
        pass


def key(a, b):
    return f"{a:.2f}-{b:.2f}"
