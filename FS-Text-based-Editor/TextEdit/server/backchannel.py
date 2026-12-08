"""Backchannels softened: a listener's short "mm", "mhm", "hmm" or "uh-huh" on its own is turned down 5 dB,
unless it's already more than 5 dB quieter than that person's average speech on their own mic.

Found from the transcript (the word, and that it stands alone: no other words from that person
within half a second, and the whole of it short) and the analysis' levels (each mic's loudness on
the 50 ms grid). Pure functions; nothing about Resolve here.
"""
from __future__ import annotations

import re

import numpy as np

HOP = 0.05
WORDS = {"mm", "mmm", "mhm", "mhmm", "mmhmm", "mm-hm", "mm-hmm", "hm", "hmm", "hmmm",
         "uh-huh", "uhhuh", "uh-hu", "mhm-hmm"}  # (hummed agreement only: not "ah", "oh" or words)
ALONE = 0.5        # s: no other words from the same person this close before or after
LONGEST = 1.5      # s: a backchannel longer than this isn't a short one
PAD = (0.1, 0.15)  # s: taken in before and after the word (its sound starts and ends a little outside)
DB = -5.0          # dB: how much each is turned down
QUIETER = 5.0      # dB under the speaker's average: one already this much quieter is left as it is
ACTIVE = 6.0       # dB above the mic's quiet: sound


def _norm(t):
    return re.sub(r"[^\w'-]", "", str(t).lower().replace("’", "'")).strip("'-")


def loud(tokens, raw, floors, plan, n, over=-QUIETER):
    """{track: [(start s, end s, dB change)]}: the isolated backchannels louder than their
    speaker's average speech on that mic plus `over` dB (by default: no more than 5 dB quieter
    than it), each turned down DB. Nothing inside what Mute Bleed switches off."""
    out = {}
    by_track = {}
    for t in tokens:
        if t.get("k") == "word" and t.get("tr") in raw:
            by_track.setdefault(t["tr"], []).append((t.get("ws", t["s"]), t.get("we", t["e"]), _norm(t["t"])))
    for tr, ws in by_track.items():
        ws.sort()
        joined = []  # ("uh" "huh" written as two words: one)
        for w in ws:
            if joined and joined[-1][2] == "uh" and w[2] == "huh" and w[0] - joined[-1][1] < 0.3:
                joined[-1] = (joined[-1][0], w[1], "uh-huh")
            else:
                joined.append(w)
        ws = joined
        r = np.asarray(raw[tr], float)[:n]
        audible = r > floors.get(tr, -100.0) + ACTIVE
        muted = np.zeros(n, bool)
        for a, b in plan.get(tr, []):
            muted[max(0, int(a / HOP)):min(n, int(np.ceil(b / HOP)))] = True

        def level(a, b):  # (mean loudness of the audible part, in power)
            k0, k1 = max(0, int(a / HOP)), min(n, int(np.ceil(b / HOP)))
            sel = r[k0:k1][audible[k0:k1]]
            return float(10 * np.log10(np.mean(10 ** (sel / 10)))) if len(sel) else None
        # their average speech on this mic: the audible frames of their other words
        speech = np.zeros(n, bool)
        for a, b, w in ws:
            if w not in WORDS:
                speech[max(0, int(a / HOP)):min(n, int(np.ceil(b / HOP)))] = True
        sel = r[speech & audible & ~muted]
        if len(sel) < 20:
            continue
        usual = float(10 * np.log10(np.mean(10 ** (sel / 10))))
        spans = []
        for i, (a, b, w) in enumerate(ws):
            if w not in WORDS or b - a > LONGEST:
                continue
            if i > 0 and a - ws[i - 1][1] < ALONE:
                continue
            if i + 1 < len(ws) and ws[i + 1][0] - b < ALONE:
                continue
            a0, b0 = max(0.0, a - PAD[0]), min(n * HOP, b + PAD[1])
            k0, k1 = int(a0 / HOP), int(np.ceil(b0 / HOP))
            if muted[k0:k1].any():
                continue
            lv = level(a0, b0)
            if lv is not None and lv > usual + over:
                db = DB
                spans.append((round(a0, 3), round(b0, 3), db))
        if spans:
            out[tr] = spans
    return out
