"""Remove Silence: finding dead air from the transcript and the sound on every dialogue mic.

A stretch is cut only where there are no words AND every dialogue mic is quiet: near its own room
noise. Each gap between words is looked at 50 ms at a time, on every mic:

  silent  - the mic is near its room noise
  breath  - a short, quiet burst with no pitch (air)
  voiced  - a burst with a pitch (laughter, an "um", a reaction, a sigh with voice)
  sound   - anything else that isn't quiet (a cough, a clap, a rustle)

Voiced sounds and other sounds are always kept; breaths as the breaths setting says; speech the
transcription skipped is never cut. What's left of each dead stretch is the gap you set, half on
each side, so words keep room to breathe.
"""
from __future__ import annotations

import numpy as np

HOP = 0.05          # seconds per reading (as the levels)
VOICED = 45         # pitch score from which a reading counts as voiced
VOICED_SHARE = 0.3  # a burst this much voiced is a voice (laughter, "um"), not air
BREATH_MAX = 1.2    # seconds: a breath is shorter than this...
BREATH_BELOW = 6.0  # ...and at least this many dB below the person's speaking level
BEFORE_SPEECH = 0.6  # a breath ending this close to the next word is "the breath before speech"
MIN_CUT = 0.15      # cuts shorter than this aren't worth an edit

SILENT, BREATH, VOICE, SOUND = 0, 1, 2, 3
REASONS = {BREATH: "breath", VOICE: "voiced sound", SOUND: "sound"}
# what the sound classifier named a sound (a more precise reason than the generic one above)
DETAIL = {1: "laughter", 2: "cough", 3: "music", 4: "applause", 5: "speech", 6: "other voice sound"}


def decide(tags, code):
    """The classifier's verdict on a burst ({group: probability}) against the pitch check's (code):
    (code, detail). The classifier wins where it's reasonably sure; otherwise the pitch check stands."""
    if tags.get("laughter", 0) >= 0.2:
        return VOICE, 1
    if tags.get("cough", 0) >= 0.3:
        return SOUND, 2
    if tags.get("music", 0) >= 0.3:
        return SOUND, 3
    if tags.get("applause", 0) >= 0.3:
        return SOUND, 4
    if tags.get("breath", 0) >= 0.2 and tags.get("speech", 0) < 0.5:
        return BREATH, 0
    if tags.get("speech", 0) >= 0.5:
        return VOICE, 5
    if tags.get("voice", 0) >= 0.3:
        return VOICE, 6
    return code, 0


def runs(lab, i0, i1):
    """The non-silent stretches of lab[i0:i1], as [(start index, end index)]."""
    out, k = [], i0
    while k < i1:
        if lab[k] == SILENT:
            k += 1
            continue
        j = k
        while j < i1 and lab[j] != SILENT:
            j += 1
        out.append((k, j))
        k = j
    return out
BREATH_MODES = ("keep_before", "cut", "keep")


def mic_labels(db, vox, speak, floor):
    """Label each reading of one mic: SILENT, BREATH, VOICE or SOUND. db/vox: arrays (NaN where
    the mic has no clip, which counts as silent)."""
    n = len(db)
    lab = np.full(n, SILENT, dtype=np.int8)
    quiet = floor + max(6.0, 0.25 * (speak - floor))
    loud = np.nan_to_num(db, nan=-200.0) >= quiet
    i = 0
    while i < n:
        if not loud[i]:
            i += 1
            continue
        j = i
        while j < n and loud[j]:
            j += 1
        burst_db, burst_vox = db[i:j], vox[i:j]
        voiced = np.mean(burst_vox >= VOICED) if j > i else 0.0
        if voiced >= VOICED_SHARE:
            kind = VOICE
        elif (j - i) * HOP <= BREATH_MAX and np.nanmean(burst_db) <= speak - BREATH_BELOW:
            kind = BREATH
        else:
            kind = SOUND
        lab[i:j] = kind
        i = j
    return lab


def combine(labels):
    """One label per reading across all mics: the most significant sound on any of them."""
    if not labels:
        return np.zeros(0, dtype=np.int8)
    return np.max(np.stack(labels), axis=0)


def plan(pauses, lab, gap=0.3, breaths="keep_before", missed=(), min_cut=MIN_CUT, detail=None):
    """Cuts for each pause: [{"id", "t0", "t1", "cuts": [[a, b]...], "cut": seconds, "kept": [...]}].
    pauses: [(token id, start, end)] in timeline seconds; lab: combined labels on the timeline's
    50 ms grid; missed: [(t0, t1)] speech the transcription skipped (never cut)."""
    out = []
    n = len(lab)
    for tid, s, e in pauses:
        i0, i1 = max(0, int(np.floor(s / HOP))), min(n, int(np.ceil(e / HOP)))
        if i1 <= i0:
            continue
        seg = lab[i0:i1].copy()
        kept = set()
        # speech the transcription skipped: never cut
        skip = np.zeros(len(seg), dtype=bool)
        for m0, m1 in missed:
            a, b = max(i0, int(m0 / HOP)), min(i1, int(np.ceil(m1 / HOP)))
            if b > a:
                skip[a - i0:b - i0] = True
        if skip.any():
            kept.add("speech not transcribed")
        dead = (seg == SILENT) & ~skip
        if breaths != "keep":
            # breaths: cut, except (keep_before) the one just before the next word
            k = 0
            while k < len(seg):
                if seg[k] != BREATH or skip[k]:
                    k += 1
                    continue
                j = k
                while j < len(seg) and seg[j] == BREATH:
                    j += 1
                ends = (i0 + j) * HOP
                if breaths == "keep_before" and e - ends <= BEFORE_SPEECH:
                    kept.add("breath before speech")
                else:
                    dead[k:j] = True
                k = j
        det = detail[i0:i1] if detail is not None else np.zeros(len(seg), dtype=np.int8)
        for code, why in REASONS.items():
            if code == BREATH and breaths != "keep":
                continue  # (said above, more precisely)
            here = (seg == code) & ~dead & ~skip
            if np.any(here & (det == 0)):
                kept.add(why)
            for d in set(det[here].tolist()) - {0}:
                kept.add(DETAIL[d])
        # each dead run gives up all but half the gap on each side
        cuts = []
        k = 0
        while k < len(seg):
            if not dead[k]:
                k += 1
                continue
            j = k
            while j < len(seg) and dead[j]:
                j += 1
            r0, r1 = max(s, (i0 + k) * HOP), min(e, (i0 + j) * HOP)
            c0, c1 = r0 + gap / 2, r1 - gap / 2
            if c1 - c0 >= min_cut:
                cuts.append([round(c0, 3), round(c1, 3)])
            k = j
        out.append({"id": tid, "t0": round(s, 3), "t1": round(e, 3), "cuts": cuts,
                    "cut": round(sum(b - a for a, b in cuts), 3), "kept": sorted(kept)})
    return out
