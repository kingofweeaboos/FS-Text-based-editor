"""Detailed waveforms for the panel's timeline.

Resolve's scripting can't hand over audio or its own waveforms, so they're worked out from the
source files: the loudest point of every 5 ms stretch (a peak, as Resolve draws, rather than an
average), as one byte. That's a small summary next to the transcripts - about 0.7 MB per hour
of audio - not a copy of the sound, which is read and let go.

The panel asks for the stretch on screen at the detail its zoom needs: level 0 is one value per
5 ms, and each level up is four times coarser. Values come in chunks of CHUNK, so scrolling and
zooming only fetch what's new.
"""
from __future__ import annotations

import os
import threading

import numpy as np

import transcriber

HOP = 0.005          # seconds per value at the finest level
RATE = 16000         # samples a second the audio is read at (plenty for a waveform's shape)
CHUNK = 2048         # values per chunk the panel fetches
FLOOR_DB = -60.0     # quieter than this draws as nothing

_memo = {}           # path -> the finest level, in memory (the last few used)
_lock = threading.Lock()
_building = set()
_failed = {}


def peaks_path(path):
    return transcriber._cache_path(path)[:-5] + ".peaks"


def ready(path):
    return os.path.exists(peaks_path(path))


def from_audio(audio, rate=RATE):
    """One byte per HOP: the loudest point in it, in decibels mapped FLOOR_DB..0 -> 0..255."""
    n = int(round(rate * HOP))
    k = len(audio) // n
    if k == 0:
        return np.zeros(0, dtype=np.uint8)
    peak = np.abs(audio[: k * n].astype(np.float32)).reshape(k, n).max(axis=1)
    db = 20 * np.log10(np.maximum(peak, 1e-6))
    return np.clip((db - FLOOR_DB) / -FLOOR_DB * 255.0, 0, 255).astype(np.uint8)


def build(path):
    """Read the file's audio and store its peaks. Returns the number of values."""
    audio = transcriber.decode_pcm(path, RATE)
    data = from_audio(audio)
    tmp = peaks_path(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data.tobytes())
    os.replace(tmp, peaks_path(path))
    with _lock:
        _memo.pop(path, None)
    return len(data)


def build_soon(path, log=lambda *a: None):
    """Start building in the background, once, unless it's ready or already under way."""
    with _lock:
        if path in _building or ready(path) or _failed.get(path, 0) >= 2:
            return
        _building.add(path)

    def run():
        try:
            n = build(path)
            log(f"[waveform] {os.path.basename(path)}: {n} peaks ({n * HOP:.0f} s at {HOP * 1000:.0f} ms)")
        except Exception as e:  # unreadable file: the coarse waveform stays
            with _lock:
                _failed[path] = _failed.get(path, 0) + 1
            log(f"[waveform] couldn't read {os.path.basename(path)}: {e}")
        finally:
            with _lock:
                _building.discard(path)
    threading.Thread(target=run, daemon=True).start()


def _finest(path):
    with _lock:
        hit = _memo.get(path)
    if hit is not None:
        return hit
    data = np.fromfile(peaks_path(path), dtype=np.uint8)
    with _lock:
        _memo[path] = data
        while len(_memo) > 6:
            _memo.pop(next(iter(_memo)))
    return data


def chunk(path, level, index):
    """Values `index*CHUNK .. +CHUNK` at `level` (each value covers HOP * 4**level seconds)."""
    level = max(0, min(8, int(level)))
    index = max(0, int(index))
    fine = _finest(path)
    group = 4 ** level
    a, b = index * CHUNK * group, (index + 1) * CHUNK * group
    part = fine[a:b]
    if group > 1 and len(part):
        pad = (-len(part)) % group
        if pad:
            part = np.concatenate([part, np.zeros(pad, dtype=np.uint8)])
        part = part.reshape(-1, group).max(axis=1)
    return {"level": level, "index": index, "hop": HOP * group, "start": a * HOP,
            "peaks": part.tolist(), "total": int(np.ceil(len(fine) / group))}
