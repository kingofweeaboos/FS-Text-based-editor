"""Buddy's sync (server/buddy_sync) end to end, on a timeline in Resolve's own export format.

Two recordings of one conversation, the second started 7.3 s after the first: real LibriSpeech
voices (the files real_voices_check.py uses), each mic hearing the other. Checks that sound,
timecode, and timecode-checked-by-sound (with the second recording's timecode set wrong) all
place the second recording 7.3 s after the first.

    FS_REAL_VOICES=folder python sync_check.py
"""
import copy
import json
import os
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import transcriber  # noqa: E402
from buddy_sync import podcast_sync  # noqa: E402

D = os.environ.get("FS_REAL_VOICES", os.path.join(HERE, "real_voices")) + os.sep
R, RATE = 48000, 23.976023976023978
OFFSET = 7.3


def recordings(folder):
    a = transcriber.decode_pcm(D + "198-209-0000.ogg", R)
    b = transcriber.decode_pcm(D + "5703-47212-0000.ogg", R)
    T = 45.0
    A, B = np.zeros(int(T * R)), np.zeros(int(T * R))
    t = 1.0
    for who, x in ((A, a[:6 * R]), (B, b[:6 * R]), (A, a[6 * R:12 * R]), (B, b[6 * R:12 * R]), (A, a[:5 * R]), (B, b[:5 * R])):
        who[int(t * R):int(t * R) + len(x)] += x
        t += len(x) / R + 0.5
    mic1 = A + 0.2 * B
    mic2 = (B + 0.2 * A)[int(OFFSET * R):]  # (started OFFSET s later)
    paths = []
    for name, m in (("mic1", mic1), ("mic2", mic2)):
        p = os.path.join(folder, name + ".wav")
        with wave.open(p, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(R)
            w.writeframes((np.clip(m, -1, 1) * 32767).astype("<i2").tobytes())
        paths.append((p, len(m) / R))
    return paths


def rt(v):
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": RATE, "value": float(v)}


def clip(path, seconds, tc_seconds):
    frames = int(seconds * RATE)
    return {"OTIO_SCHEMA": "Clip.2", "metadata": {"Resolve_OTIO": {"Channels": [{"Source Channel ID": 0, "Source Track ID": 0}]}},
            "name": os.path.basename(path), "enabled": True, "markers": [], "effects": [],
            "source_range": {"OTIO_SCHEMA": "TimeRange.1", "duration": rt(frames), "start_time": rt(round(tc_seconds * RATE))},
            "media_references": {"DEFAULT_MEDIA": {"OTIO_SCHEMA": "ExternalReference.1", "metadata": {}, "name": os.path.basename(path),
                                                   "available_range": {"OTIO_SCHEMA": "TimeRange.1", "duration": rt(frames),
                                                                       "start_time": rt(round(tc_seconds * RATE))},
                                                   "available_image_bounds": None, "target_url": path}},
            "active_media_reference_key": "DEFAULT_MEDIA"}


def document(paths, tcs):
    tracks = []
    for k, ((p, sec), tc) in enumerate(zip(paths, tcs), 1):
        tracks.append({"OTIO_SCHEMA": "Track.1", "metadata": {"Resolve_OTIO": {"Audio Type": "Mono", "Locked": False, "SoloOn": False}},
                       "name": f"Audio {k}", "source_range": None, "effects": [], "markers": [], "enabled": True,
                       "children": [clip(p, sec, tc)], "kind": "Audio"})
    return {"OTIO_SCHEMA": "Timeline.1", "metadata": {"Resolve_OTIO": {"Resolve OTIO Meta Version": "1.0"}}, "name": "test",
            "global_start_time": rt(0), "tracks": {"OTIO_SCHEMA": "Stack.1", "name": "", "children": tracks}}


def starts(doc):
    """Each clip's start on the synced timeline, seconds, by file name."""
    out = {}
    for tr in doc["tracks"]["children"]:
        pos = 0.0
        for c in tr["children"]:
            if c["OTIO_SCHEMA"].startswith("Transition"):
                continue
            if c["OTIO_SCHEMA"].startswith("Clip"):
                out[c["name"]] = pos / RATE
            pos += c["source_range"]["duration"]["value"]
    return out


if __name__ == "__main__":
    paths = recordings(tempfile.mkdtemp())
    ok = True
    real_groups = podcast_sync.oe.build_sync_groups

    def no_sound(*a, **k):
        raise AssertionError("sound was read although every clip has timecode")
    for label, method, tcs, fine in (("by sound", "waveform", (3600.0, 0.0), True),
                                     ("by timecode, fine-tuned", "timecode", (3600.0, 3600.0 + OFFSET), True),
                                     ("timecode then sound, all have timecode (no sound read)", "timecode+sound",
                                      (3600.0, 3600.0 + OFFSET), False)):
        podcast_sync.oe.build_sync_groups = no_sound if method == "timecode+sound" else real_groups
        out, result = podcast_sync.sync(copy.deepcopy(document(paths, tcs)), method, ffmpeg_path="pyav", fine=fine)
        s = starts(out)
        gap = s["mic2.wav"] - s["mic1.wav"]
        good = abs(gap - OFFSET) < 0.05
        ok &= good
        print(f"{label:58s}: mic2 placed {gap:+.3f} s after mic1 (should be +{OFFSET}) {'OK' if good else 'WRONG'}"
              + (f" | {result['warnings']}" if result["warnings"] else ""))
    sys.exit(0 if ok else 1)
