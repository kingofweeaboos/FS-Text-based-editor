"""Voice recognition for Mute bleed: whose voice a doubtful moment is.

The model: WeSpeaker's ResNet34-LM trained on VoxCeleb (CC-BY-4.0: Wespeaker,
huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM), as ONNX, 26.5 MB, downloaded the first
time and checked against its published SHA-256. It turns a second or two of speech into a voice
"fingerprint" (256 numbers); two stretches of the same person's voice give similar fingerprints.

Features exactly as WeSpeaker computes them for this model (wespeaker/bin/infer_onnx.py): 16 kHz
audio scaled to 16-bit range, Kaldi filterbank (80 mel bands, 25 ms frames every 10 ms, Hamming
window, pre-emphasis 0.97, DC removed, no dither, no energy), then each band's mean subtracted.

How it's used: each person's voice is learned from their own clear turns (on their own mic);
then each doubtful moment - a short "mhm" during someone else's turn, a stretch the levels and the
signal comparison disagree on - is compared with each person's voice, and given to whoever it
matches clearly better. If it isn't clear, it's left as the other evidence says.
"""
from __future__ import annotations

import hashlib
import os
import threading

import numpy as np

REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
FILE = "voxceleb_resnet34_LM.onnx"
SHA256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068"
RATE = 16000
MIN_SECONDS = 1.0      # a fingerprint from less than this isn't reliable
MATCH = 0.35           # cosine similarity: at least this like a voice...
MARGIN = 0.10          # ...and this much more like it than anyone else's
RETRY_AFTER = 300

_lock = threading.Lock()
_state = {"session": None, "error": None, "failed_at": 0.0}


# ---------- Kaldi filterbank, as WeSpeaker uses it ----------
def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def _mel_banks(num_bins=80, n_fft=512, rate=RATE, low=20.0, high=0.0):
    """Kaldi's triangular mel filters (on the mel scale), [num_bins, n_fft // 2 + 1]."""
    nyq = rate / 2.0
    high = high if high > 0 else nyq + high
    lo_m, hi_m = _mel(low), _mel(high)
    delta = (hi_m - lo_m) / (num_bins + 1)
    half = n_fft // 2
    freqs = np.arange(half) * rate / n_fft
    m = _mel(freqs)
    banks = np.zeros((num_bins, half + 1), dtype=np.float64)
    for b in range(num_bins):
        left, centre, right = lo_m + b * delta, lo_m + (b + 1) * delta, lo_m + (b + 2) * delta
        up = (m - left) / (centre - left)
        down = (right - m) / (right - centre)
        w = np.maximum(0.0, np.minimum(up, down))
        w[(m <= left) | (m >= right)] = 0.0
        banks[b, :half] = w
    return banks


_BANKS = None


def fbank(audio, rate=RATE):
    """[frames, 80] log mel filterbank of float audio (-1..1), Kaldi-style (snip_edges)."""
    global _BANKS
    x = np.asarray(audio, dtype=np.float64) * 32768.0
    flen, shift, n_fft = int(rate * 0.025), int(rate * 0.010), 512
    if len(x) < flen:
        return np.zeros((0, 80), dtype=np.float32)
    n = 1 + (len(x) - flen) // shift
    idx = np.arange(flen)[None, :] + shift * np.arange(n)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)                     # DC removed
    fr = np.concatenate([fr[:, :1] - 0.97 * fr[:, :1], fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)  # pre-emphasis
    fr = fr * (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(flen) / (flen - 1)))  # Hamming
    power = np.abs(np.fft.rfft(fr, n_fft)) ** 2
    if _BANKS is None:
        _BANKS = _mel_banks()
    mel = power @ _BANKS.T
    return np.log(np.maximum(mel, np.finfo(np.float32).eps)).astype(np.float32)


def features(audio, rate=RATE):
    """What the model takes: the filterbank with each band's mean subtracted (CMN)."""
    f = fbank(audio, rate)
    return f - f.mean(axis=0, keepdims=True) if len(f) else f


# ---------- the model ----------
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
        path = downloads.fetch(REPO, lambda: hf_hub_download(REPO, FILE), "the voice recognition model", report, 27)
    ok = path + ".verified"
    if not os.path.exists(ok):
        if _sha256(path) != SHA256:
            raise RuntimeError("The voice recognition model's download doesn't match its published fingerprint, "
                               "so it wasn't used.")
        with open(ok, "w") as f:
            f.write(SHA256)
    return path


def load(report=lambda text: None):
    import time
    with _lock:
        if _state["session"] is not None:
            return _state["session"]
        if _state["error"] and time.time() - _state["failed_at"] < RETRY_AFTER:
            raise RuntimeError(_state["error"])
        try:
            import onnxruntime as ort
            path = _model_path(report)
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
            want = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            try:
                _state["session"] = ort.InferenceSession(path, sess_options=so, providers=want)
            except Exception:  # (a GPU that can't run it: the CPU)
                _state["session"] = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        except ImportError:
            _state.update(error="ONNX Runtime isn't installed.", failed_at=time.time())
            raise RuntimeError(_state["error"])
        except Exception as e:
            _state.update(error=str(e), failed_at=time.time())
            raise
        _state["error"] = None
        return _state["session"]


def embed(audio, session=None):
    """A voice fingerprint (unit length) of 16 kHz audio, or None if it's too short."""
    if len(audio) < MIN_SECONDS * RATE:
        return None
    s = session or load()
    feats = features(audio)[None, :, :]
    inp = s.get_inputs()[0].name
    e = np.asarray(s.run(None, {inp: feats})[0], dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(e))
    return e / norm if norm > 0 else None


def embed_batch(clips, session=None, batch=32):
    """Fingerprints (unit length) of equal-length 16 kHz clips, run in batches: [array or None]."""
    s = session or load()
    inp = s.get_inputs()[0].name
    out = []
    for i in range(0, len(clips), batch):
        feats = np.stack([features(c) for c in clips[i:i + batch]]).astype(np.float32)
        e = np.asarray(s.run(None, {inp: feats})[0], dtype=np.float32).reshape(len(feats), -1)
        norms = np.linalg.norm(e, axis=1, keepdims=True)
        out += [row / nm[0] if nm[0] > 0 else None for row, nm in zip(e, norms)]
    return out


def voiceprint(embeddings):
    """A person's voice from several fingerprints of them: their normalised mean."""
    es = [e for e in embeddings if e is not None]
    if len(es) < 2:
        return None
    m = np.mean(np.stack(es), axis=0)
    norm = float(np.linalg.norm(m))
    return m / norm if norm > 0 else None


def whose(e, prints):
    """Whose voice a fingerprint is: the key in prints (person -> voiceprint) it clearly matches
    best, or None if it isn't clear (too unlike anyone, or too like two people)."""
    if e is None or len(prints) < 2:
        return None
    scores = sorted(((float(np.dot(e, p)), k) for k, p in prints.items()), reverse=True)
    (best, k), (second, _) = scores[0], scores[1]
    return k if best >= MATCH and best - second >= MARGIN else None
