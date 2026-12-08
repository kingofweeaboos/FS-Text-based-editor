"""Carrying an analysis over to another timeline that uses the same audio.

What the analysis found is about moments of the recordings (who's speaking, what's bleed), not
about a particular timeline. So for any timeline whose dialogue comes from analyzed recordings -
a clip or short made from an episode, or the episode after a trim or ripple delete - each moment
looks up what was found at that same moment of the same recording. Instant: nothing is analyzed
again. If part of the timeline's dialogue wasn't analyzed (another recording, or a part of one
that wasn't on the analyzed timeline), it can't be carried over, and Analyze is needed (which
still reuses the voice fingerprints).

Pure functions on the helper's analysis dicts and timeline items.
"""
from __future__ import annotations

import numpy as np

HOP = 0.05
UNCOVERED_OK = 0.01  # (a hundredth of the dialogue may fall just outside, at cut edges)


def _runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def derive(bp, items, info, min_mute=0.4):
    """A new analysis for this timeline from bp, or None if its dialogue isn't all covered.
    bp: {"n", "raw", "floors", "plan", "moments", "info"}; items: the timeline's clips."""
    old_fps = float((bp.get("info") or {}).get("fps") or info["fps"])
    old_start = int((bp.get("info") or {}).get("start") or 0)
    n_old = int(bp["n"])
    muted_old = {}
    for t, spans in bp["plan"].items():
        m = np.zeros(n_old, bool)
        for a, b in spans:
            m[max(0, int(round(a / HOP))):min(n_old, int(round(b / HOP)))] = True
        muted_old[int(t)] = m
    # where each recording's moments are on the analyzed timeline: media -> [(track, src0, src1, off)] (seconds)
    where = {}
    for t, segs in bp["moments"].items():
        for media, start, end, off in segs:
            where.setdefault(media, []).append((int(t), (start + off) / old_fps, (end + off) / old_fps, off))
    fps, start = float(info["fps"]), int(info["start"])
    # every dialogue track must be covered (a mic that wasn't analyzed: Analyze instead)
    if not any(it.kind == "audio" and it.media_key in where for it in items):
        return None
    tracks = sorted({it.track for it in items if it.kind == "audio" and not getattr(it, "locked", False)})
    ends = [it.rec_s + it.dur for it in items if it.kind == "audio" and it.track in tracks]
    n = int(np.ceil((max(ends) - start) / fps / HOP)) + 1
    raw = {t: np.full(n, -120.0) for t in tracks}
    muted = {t: np.zeros(n, bool) for t in tracks}
    floors, need, got = {}, 0, 0
    for it in (i for i in items if i.kind == "audio" and i.track in tracks and not getattr(i, "locked", False)):
        k0 = max(0, int(np.ceil((it.rec_s - start) / fps / HOP)))
        k1 = min(n, int(np.floor((it.rec_s + it.dur - start) / fps / HOP)))
        if k1 <= k0:
            continue
        ks = np.arange(k0, k1)
        need += len(ks)
        if it.media_key not in where:
            continue
        src = it.s_f / (it.clip_fps or fps) + (ks * HOP * fps + start - it.rec_s) / fps  # (seconds into the recording)
        done = np.zeros(len(ks), bool)
        for t_old, s0, s1, off in where[it.media_key]:
            sel = ~done & (src >= s0) & (src < s1)
            if not sel.any():
                continue
            old_k = np.clip(np.round((src[sel] * old_fps - off - old_start) / old_fps / HOP).astype(int), 0, n_old - 1)
            raw[it.track][ks[sel]] = np.asarray(bp["raw"][t_old], float)[old_k]
            muted[it.track][ks[sel]] = muted_old.get(t_old, np.zeros(n_old, bool))[old_k]
            floors.setdefault(it.track, bp["floors"].get(t_old, -100.0))
            done |= sel
        got += int(done.sum())
    if need == 0 or got < (1 - UNCOVERED_OK) * need:
        return None
    plan = {t: [(round(a * HOP, 3), round(b * HOP, 3)) for a, b in _runs(muted[t]) if (b - a) * HOP >= min_mute]
            for t in tracks}
    return {"n": n, "raw": raw, "floors": {t: floors.get(t, -100.0) for t in tracks}, "plan": plan, "tracks": tracks}
