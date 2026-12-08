"""Mute bleed: which stretches of each dialogue track carry only the other person's voice.

Decided the way an editor would: by turns.

  1. Who's speaking, moment to moment (every 50 ms): where two mics' relationship has been
     learned (the level difference between them that separates one person talking from the
     other - the same calibration the transcript's bleed filter uses), that decides, whatever
     the mics' gains and however loud the bleed. Where it hasn't, each mic's level against its
     own speaker's usual level does. Both mics clearly in use with neither ahead = both talking.
  2. Who has the floor: it passes to someone only once they've spoken for TURN_MIN seconds. An
     "mhm", a laugh or a single word from the listener doesn't take it, so the speaker's mic is
     never switched off for one, and never mid-turn.
  3. A mic is muted only during someone else's turn, and never where its own speaker makes a
     sound (their "mhm" is heard on their own mic), with MARGIN around it.
"""
from __future__ import annotations

import numpy as np

HOP = 0.05
TURN_MIN = 1.0        # seconds of someone speaking before the floor is theirs
TURN_GAP = 0.6        # seconds of silence after which a would-be turn starts counting again
MARGIN = 0.15         # seconds kept around a mic's own sound
MIN_MUTE = 0.4        # seconds: shorter stretches aren't muted
ACTIVE = 12.0         # dB above a mic's room noise: something's coming through it
AHEAD = 6.0           # dB: without a learned line, how far ahead (against its speaker's level) a mic must be
DOMINANCE = 10.0      # dB: a word another mic hears this much louder is the other person's


def _mask(spans, n):
    m = np.zeros(n, dtype=bool)
    for a, b in spans:
        i0, i1 = max(0, int(np.floor(a / HOP))), min(n, int(np.ceil(b / HOP)))
        if i1 > i0:
            m[i0:i1] = True
    return m


def _dilate(mask, frames):
    if frames <= 0 or not mask.any():
        return mask
    return np.convolve(mask.astype(int), np.ones(2 * frames + 1, dtype=int), mode="same") > 0


def _fit(a, n, fill):
    a = np.asarray(a, dtype=float)[:n]
    return np.pad(a, (0, n - len(a)), constant_values=fill) if len(a) < n else a


def speakers(tracks, raw, floors, rel, pairs, n, xsrc=None, ident=None):
    """Who's speaking each 50 ms: {track: mask}, plus a mask of both talking at once.

    xsrc: {(x, y): +1 / -1 / 0 each 50 ms} from comparing the two mics' signals (+1: x's own
    speaker, heard as bleed on y; -1: y's; 0: can't tell) - where it can tell, it decides that pair.
    ident: whose voice each 50 ms is (a track, or -1 where it wasn't checked or isn't clear), from
    voice recognition - where it's known, it decides."""
    active = {t: raw[t] > floors.get(t, -100.0) + ACTIVE for t in tracks}
    dom = {}
    for x in tracks:
        d = active[x].copy()
        for y in tracks:
            if y == x:
                continue
            pr = pairs.get((x, y)) if pairs else None
            if pr:
                diff = (raw[x] - raw[y]) - pr[0]
                ahead = diff > pr[1] / 4                    # clearly on x's side of the line
            else:
                ahead = rel[x] > rel[y] + AHEAD
            s = (xsrc or {}).get((x, y))
            if s is not None:  # the signals say whose voice it is: that decides
                ahead = np.where(s > 0, True, np.where(s < 0, False, ahead))
            d &= ~active[y] | ahead
        dom[x] = d
    if ident is not None:
        known = ident >= 0
        heard = np.any(np.stack([active[t] for t in tracks]), axis=0)
        for x in tracks:
            dom[x] = np.where(known, (ident == x) & heard, dom[x])
    count_active = np.sum(np.stack([active[t] for t in tracks]), axis=0)
    anyone = np.any(np.stack([dom[t] for t in tracks]), axis=0)
    both = (count_active >= 2) & ~anyone                    # two mics in use, neither ahead: talking together
    if pairs:  # (a pair's bleed alone also makes both mics active: only "both" if neither is near its bleed side)
        for x in tracks:
            for y in tracks:
                pr = pairs.get((x, y))
                if pr and x < y:
                    diff = (raw[x] - raw[y]) - pr[0]
                    both &= ~((diff < -pr[1] / 4) | (diff > pr[1] / 4))
    for s in (xsrc or {}).values():  # (one voice on both mics isn't two people talking)
        both &= s == 0
    if ident is not None:
        both &= ident < 0
    return dom, both


def floor_holder(tracks, dom, n, turn_min=TURN_MIN, turn_gap=TURN_GAP):
    """Who has the floor each 50 ms (-1 before anyone has). It passes to someone once they've been
    the one speaking for turn_min seconds (pauses up to turn_gap don't reset that)."""
    who = np.full(n, -1, dtype=int)
    order = list(tracks)
    sp = np.full(n, -1, dtype=int)
    for t in order:
        sp[dom[t]] = t
    need, gap_max = int(round(turn_min / HOP)), int(round(turn_gap / HOP))
    cur, cand, got, first, quiet = -1, -1, 0, 0, 0
    for f in range(n):
        s = sp[f]
        if s >= 0 and s != cur:
            if s != cand:
                cand, got, first = s, 0, f
            got += 1
            quiet = 0
            if got >= need:  # the floor passes, from where they started
                cur = cand
                who[first:f] = cur
                cand, got = -1, 0
        elif s == cur and s >= 0:
            cand, got, quiet = -1, 0, 0  # the one holding the floor carries on: a would-be turn is over
        else:
            quiet += 1
            if quiet > gap_max:
                cand, got = -1, 0
        who[f] = cur
    return who


def plan(words, rel, n, margin=MARGIN, min_mute=MIN_MUTE, pairs=None, raw=None, floors=None, xsrc=None, ident=None):
    """{track: [(start, end)]} in timeline seconds: the stretches to mute on each dialogue track.

    words: {track: [(start, end)]} each track's words; rel: {track: level against its speaker's
    usual level, dB, 50 ms grid}; raw: {track: dB}; floors: {track: room noise dB}; pairs:
    {(x, y): (dividing line, separation)} where the two mics' relationship has been learned."""
    tracks = sorted(set(words) | set(rel))
    rel = {t: _fit(rel.get(t, []), n, -200.0) for t in tracks}
    if raw is None:  # (no raw levels: each mic against its own speaker's level stands in)
        raw = {t: rel[t] for t in tracks}
        floors = {t: -45.0 for t in tracks}
    raw = {t: _fit(raw.get(t, []), n, -200.0) for t in tracks}
    floors = floors or {}
    out, why, own_sound = {}, {}, {}
    if len(tracks) < 2:
        plan.last_why = {}
        return {t: [] for t in tracks}
    xsrc = {k: _fit(v, n, 0) for k, v in (xsrc or {}).items()}
    ident = _fit(ident, n, -1).astype(int) if ident is not None else None
    dom, both = speakers(tracks, raw, floors, rel, pairs or {}, n, xsrc, ident)
    who = floor_holder(tracks, dom, n)
    pad = int(round(margin / HOP))
    for x in tracks:
        others = [y for y in tracks if y != x]
        loudest_other = np.max(np.stack([rel[y] for y in others]), axis=0)
        # its own words - but a word another mic hears far louder is the other person's,
        # put on this track by the transcription
        own_words, dropped = np.zeros(n, dtype=bool), 0
        for a, b in words.get(x, []):
            i0, i1 = max(0, int(np.floor(a / HOP))), min(n, int(np.ceil(b / HOP)))
            if i1 <= i0:
                continue
            if np.mean(rel[x][i0:i1]) < np.mean(loudest_other[i0:i1]) - DOMINANCE:
                dropped += 1
                continue
            own_words[i0:i1] = True
        if ident is not None:  # (a word in a moment recognised as someone else's voice isn't this mic's)
            own_words &= ~((ident >= 0) & (ident != x))
        # This mic's own sound by the levels against each pair's learned line: louder, relative to
        # the other mic, than bleed alone ever makes it. That's the one thing that shows a quiet
        # voice under a louder one (an "mhm" while the other person talks), which the signal
        # comparison and voice recognition, judging the louder voice, can't - so they can't
        # override it, only settle what it leaves unclear.
        own_line = own_sound_mask(x, others, raw, floors, pairs, n)
        own_sound[x] = own_line
        own = _dilate(dom[x] | both | own_words | own_line, pad)
        mute = (who >= 0) & (who != x) & ~own
        spans, i = [], 0
        while i < n:
            if not mute[i]:
                i += 1
                continue
            j = i
            while j < n and mute[j]:
                j += 1
            if (j - i) * HOP >= min_mute:
                spans.append((round(i * HOP, 3), round(j * HOP, 3)))
            i = j
        out[x] = spans
        why[x] = {"bleed_words_ignored": dropped}
    plan.last_why = why
    plan.last_own_sound = own_sound  # (each mic's own sound by the levels: plan_voice keeps it, whatever the voice check says)
    return out


def doubtful(tracks, raw, floors, dom, dom_levels, n, min_len=0.2, join=0.3, short=TURN_MIN):
    """Moments worth voice recognition: [(start frame, end frame)]. Where something's heard but
    it's unclear whose it is: no one ahead, a burst too short to be a turn (an "mhm" - or a moment
    of loud bleed), or the levels and the signal comparison disagree."""
    active = np.any(np.stack([raw[t] > floors.get(t, -100.0) + ACTIVE for t in tracks]), axis=0)
    anyone = np.any(np.stack([dom[t] for t in tracks]), axis=0)
    q = active & ~anyone
    for t in tracks:
        q |= dom[t] != dom_levels[t]
        i = 0
        while i < n:  # short runs of one person between others' speech
            if not dom[t][i]:
                i += 1
                continue
            j = i
            while j < n and dom[t][j]:
                j += 1
            if (j - i) * HOP < short:
                q[i:j] = True
            i = j
    out, i, gap = [], 0, int(round(join / HOP))
    while i < n:
        if not q[i]:
            i += 1
            continue
        j = i
        while j < n and (q[j] or (j + gap < n and q[j:j + gap + 1].any())):
            j += 1
        if (j - i) * HOP >= min_len:
            out.append((i, j))
        i = j
    return out


def clear_turns(tracks, dom, n, least=3.0, most=12):
    """Each person's clearest turns, for learning their voice: {track: [(start frame, end frame)]},
    the longest runs where they alone are speaking, at least `least` seconds."""
    out = {}
    for t in tracks:
        others = np.any(np.stack([dom[y] for y in tracks if y != t]), axis=0) if len(tracks) > 1 else np.zeros(n, bool)
        alone = dom[t] & ~others
        runs, i = [], 0
        while i < n:
            if not alone[i]:
                i += 1
                continue
            j = i
            while j < n and alone[j]:
                j += 1
            if (j - i) * HOP >= least:
                runs.append((i, j))
            i = j
        out[t] = sorted(runs, key=lambda r: r[0] - r[1])[:most]
    return out


def word_turns(t, spans, rel, n, least=3.0, join=0.6, most=12):
    """Runs of one track's words (gaps under `join` s), at least `least` s long, where its own mic
    is louder than the others: [(start frame, end frame)], longest first."""
    runs = []
    for a, b in sorted(spans):
        if runs and a - runs[-1][1] <= join:
            runs[-1][1] = max(runs[-1][1], b)
        else:
            runs.append([a, b])
    out = []
    for a, b in runs:
        f0, f1 = max(0, int(a / HOP)), min(n, int(b / HOP))
        if (f1 - f0) * HOP < least:
            continue
        others = [rel[y][f0:f1] for y in rel if y != t]
        if others and np.mean(rel[t][f0:f1]) > np.mean(np.max(np.stack(others), axis=0)):
            out.append((f0, f1))
    return sorted(out, key=lambda r: r[0] - r[1])[:most]


# ---------- voice first ----------
# Each mic's own audible sound is fingerprinted in overlapping 1 s windows, from that mic alone,
# and compared with each person's voice. A mic stays on only where its own person is heard.
VOICE_WIN = 1.0       # seconds per window
VOICE_STEP = 0.5      # seconds between windows (each 50 ms gets the average of the windows over it)
OWN_SCORE = 0.20      # at least this like its own person's voice...
VOICE_MARGIN = 0.06   # ...and this much more than like anyone else's, to count as theirs (and the reverse)
BRIDGE_OWN = 0.8      # seconds: a pause within someone's own speech shorter than this stays on
ONSET = 0.3           # seconds: kept on before its own sound starts (the start of a phrase)
QUIET_OTHER = True    # nothing's muted where every other mic is silent: no bleed to remove there
QUIET_PAD = 0.5       # seconds either side of the other mics' sound that still counts as "not silent"
RELEASE = 0.2         # seconds: a sound's fade-out kept on while its level keeps falling (tuned on a real podcast)


def windows(heard, n, win=VOICE_WIN, step=VOICE_STEP, join=0.3):
    """Windows (start frame, end frame) over a mic's audible stretches: [(a, b)]. A stretch
    shorter than a window gets one window, over itself (the audio is repeated to fill it)."""
    w, s, g = int(round(win / HOP)), int(round(step / HOP)), int(round(join / HOP))
    runs, i = [], 0
    while i < n:
        if not heard[i]:
            i += 1
            continue
        j = i
        while j < n and (heard[j] or (j + g < n and heard[j:j + g + 1].any())):
            j += 1
        runs.append((i, j))
        i = j
    out = []
    for a, b in runs:
        if b - a <= w:
            out.append((a, b))
            continue
        k = a
        while k + w < b:
            out.append((k, k + w))
            k += s
        out.append((b - w, b))
    return out


UNSURE_EXCESS = 6.0   # dB above a mic's own bleed level: where the voice check is unsure, this means its own person
BLEED_SPREAD = 12.0    # dB: bleed is never more than this above its usual level against the other mic
SHORT_EXCESS = 8.0    # dB: a short sound this far above it is kept unless voice recognition is sure it's the other


def level_excess(tracks, raw, floors, margin_score, n):
    """For each mic, how much louder it is than bleed would make it, each 50 ms (dB).

    The bleed level is learned from the recording: where voice recognition is sure a mic only hears
    the other person, the mic's level against the loudest other mic is its bleed level (bleed is
    always quieter than the voice on its own mic). Real speech into the mic is far above it.
    {track: array}; also the learned level, as excess.bleed_level."""
    out, learned, thresholds, bleed_tops = {}, {}, {}, {}
    k = np.ones(3) / 3
    for x in tracks:
        others = [y for y in tracks if y != x]
        if not others:
            out[x] = np.full(n, 99.0)
            continue
        loud = np.max(np.stack([raw[y] for y in others]), axis=0)
        diff = raw[x] - loud
        heard = raw[x] > floors.get(x, -100.0) + ACTIVE
        m = np.nan_to_num(margin_score.get(x, np.full(n, np.nan)), nan=0.0)
        other_sure = np.zeros(n, bool)
        other_heard = np.zeros(n, bool)  # (bleed needs someone else to be heard: only there is
        for y in others:                 #  the comparison meaningful; with gated audio, a silent
            other_sure |= np.nan_to_num(margin_score.get(y, np.full(n, np.nan)), nan=0.0) >= 0.15
            other_heard |= raw[y] > floors.get(y, -100.0) + ACTIVE  # other mic reads -120 dB)
        sure = heard & (m <= -0.1) & other_sure & other_heard
        if sure.sum() < 40:
            sure = heard & (m <= -0.1) & other_heard
        level = float(np.median(diff[sure])) if sure.sum() >= 40 else -12.0
        learned[x] = round(level, 1)
        out[x] = np.convolve(diff, k, mode="same") - level
        # where this mic's own person starts, against where its bleed tops out (both from the
        # stretches voice recognition is sure of): the threshold sits between them
        mine = heard & (m >= 0.15) & other_heard
        # (bleed is the other voice turned down by the same amount each time, so it bunches tightly
        #  around its level: its top is taken no further than BLEED_SPREAD above the middle, so a
        #  few of the mic's own sounds that the voice check misread can't raise it)
        b95 = min(float(np.percentile(out[x][sure], 95)), BLEED_SPREAD) if sure.sum() >= 40 else UNSURE_EXCESS
        o10 = float(np.percentile(out[x][mine], 10)) if mine.sum() >= 40 else b95 + 2 * UNSURE_EXCESS
        thr = (b95 + o10) / 2 if o10 > b95 else b95
        thresholds[x] = round(max(4.0, thr), 1)
        bleed_tops[x] = round(b95, 1)  # (where its bleed tops out: short sounds are looked at from here)
    level_excess.bleed_level = learned
    level_excess.thresholds = thresholds
    level_excess.bleed_tops = bleed_tops
    return out


def lasting(mask, frames=3):
    """Only runs of at least `frames` (a gate's edge or a click makes brief spikes)."""
    out, i, n = np.zeros(len(mask), bool), 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        if j - i >= frames:
            out[i:j] = True
        i = j
    return out


ISOLATED = 0.15   # a mic heard less than this share of the time someone else is clearly speaking hardly picks them up
BURST_JOIN = 0.3  # seconds: gaps this short within a sound on such a mic don't split it
BURST_ABOVE = 8.0  # dB above its usual bleed level: on such a mic, a sound that reaches this is its own


def isolated(x, tracks, raw, floors, margin_score, n):
    """Does mic x hardly pick up anyone else (a gate, a close or directional mic, a quiet room)?
    While someone else is clearly speaking (their own voice on their mic), x is mostly silent."""
    hx = raw[x] > floors.get(x, -100.0) + ACTIVE
    mx = np.nan_to_num(margin_score.get(x, np.full(n, np.nan)), nan=0.0)
    others = np.zeros(n, bool)
    for y in tracks:
        if y != x:
            my = np.nan_to_num(margin_score.get(y, np.full(n, np.nan)), nan=0.0)
            others |= (raw[y] > floors.get(y, -100.0) + ACTIVE) & (my >= 0.15)
    others &= mx < VOICE_MARGIN
    return others.sum() * HOP >= 30 and float(np.mean(hx[others])) < ISOLATED


def own_bursts(heard, own, excess, above, n):
    """On a mic that hardly picks anyone else up, a sound that opens up on it is its own person's
    (a laugh or "mhm" over the other person's speech): each burst of sound (short gaps joined) kept
    whole where any of it is the mic's own voice or louder than bleed could ever be there."""
    out = np.zeros(n, bool)
    join = int(round(BURST_JOIN / HOP))
    i = 0
    while i < n:
        if not heard[i]:
            i += 1
            continue
        j = i
        while j < n:
            if heard[j]:
                j += 1
                continue
            k = j
            while k < n and not heard[k] and k - j < join:
                k += 1
            if k < n and heard[k] and k - j < join:
                j = k
                continue
            break
        if own[i:j].any() or (excess[i:j] >= above).any():
            out[i:j] = True
        i = j
    return out


MATCH_OWN = 0.15    # the two mics' waveforms this unalike while both are heard: not a copy of the other
MATCH_ABOVE = 9.0   # dB above the mic's usual bleed level against the other (bleed this loud would match)
MATCH_HOLD = 6      # readings in a row (0.3 s)


def by_signal(x, tracks, raw, floors, match, n):
    """Where comparing the waveforms shows mic x has a sound of its own, each 50 ms: bleed is the
    other mic's sound again (the same waveform, a little later and quieter), so where every other
    mic that's heard has next to nothing in common with x, and x is well above the level its bleed
    usually has, x isn't carrying anyone's bleed: a laugh or "mhm" over the other person.
    (Matching the other way, "a copy, so bleed", adds nothing: the voice check already finds that.
    And a room's echo smears quiet bleed, so "unalike" alone isn't enough: hence the level too.)"""
    hx = raw[x] > floors.get(x, -100.0) + ACTIVE
    lvl = getattr(level_excess, "bleed_level", {}).get(x, -12.0)
    unlike, any_heard = np.ones(n, bool), np.zeros(n, bool)
    for y in tracks:
        c = match.get((x, y)) if match else None
        if y == x or c is None:
            continue
        c = _fit(np.asarray(c, float), n, 0.0)
        hy = raw[y] > floors.get(y, -100.0) + ACTIVE
        unlike &= ~hy | ((c < MATCH_OWN) & (raw[x] - raw[y] >= lvl + MATCH_ABOVE))
        any_heard |= hy
    return lasting(hx & any_heard & unlike, MATCH_HOLD)


def plan_voice(tracks, raw, floors, margin_score, own_score, n, fallback_keep=None,
               margin=MARGIN, min_mute=MIN_MUTE, own_sound=None, match=None):
    """{track: [(start, end)]}: each mic muted except where its own person is heard.

    margin_score[x]: each 50 ms, how much more like x's own person than anyone else the sound on
    x's mic is (NaN where nothing was checked); own_score[x]: how like x's own person.
    fallback_keep[x]: where the other evidence would keep x on, for what the voice check can't call.
    own_sound[x]: where the levels show x's own sound for sure (louder against the other mic than
    bleed alone ever makes it): kept whatever the voice check says - a short "mhm" over the other
    person's voice is mostly the other voice in a 1 s window, but the levels still show it."""
    out = {}
    excess = level_excess(tracks, raw, floors, margin_score, n)
    pad, onset = int(round(margin / HOP)), int(round(ONSET / HOP))
    bridge = int(round(BRIDGE_OWN / HOP))
    for x in tracks:
        heard = raw[x] > floors.get(x, -100.0) + ACTIVE
        m, o = margin_score[x], own_score[x]
        known = ~np.isnan(m)
        own = heard & known & (np.nan_to_num(m, nan=0) >= VOICE_MARGIN) & (np.nan_to_num(o, nan=0) >= OWN_SCORE)
        other = heard & known & (np.nan_to_num(m, nan=0) <= -VOICE_MARGIN)
        unclear = heard & ~own & ~other
        # unsure: on only if clearly louder than this mic's own bleed level (learned from the recording)
        thr = getattr(level_excess, "thresholds", {}).get(x, UNSURE_EXCESS)
        keep = own | lasting(unclear & (excess[x] >= thr))
        if own_sound is not None and x in own_sound:
            keep |= own_sound[x] & heard
        if isolated(x, tracks, raw, floors, margin_score, n):
            keep |= own_bursts(heard, own, excess[x], BURST_ABOVE, n)
        if match:
            keep |= by_signal(x, tracks, raw, floors, match, n)
        # a pause within its own speech stays on, unless the other person is heard in it
        i = 0
        while i < n:
            if keep[i]:
                i += 1
                continue
            j = i
            while j < n and not keep[j]:
                j += 1
            if 0 < i and j < n and j - i <= bridge and not other[i:j].any():
                keep[i:j] = True
            i = j
        # the start of each phrase (a soft onset can be below what's checked), then the margin
        starts = np.flatnonzero(keep[1:] & ~keep[:-1]) + 1
        for s0 in starts:
            a = s0
            while a > 0 and s0 - a < onset and heard[a - 1] and not other[a - 1]:
                a -= 1
            keep[max(0, a - pad):s0] = True
        # each sound's fade-out: kept while the level keeps falling steadily, up to RELEASE (an
        # "ohh" decays well below where it's recognised; bleed starting up afterwards isn't a fall)
        rel_n = int(round(RELEASE / HOP))
        ends = np.flatnonzero(keep[:-1] & ~keep[1:]) + 1
        for e0 in ends:
            k = e0
            while k < n and k - e0 < rel_n and heard[k] and raw[x][k] <= raw[x][k - 1] + 1.0 and not own[k:k + 1].any() and not keep[k]:
                k += 1
            keep[e0:k] = True
        keep = _dilate(keep, pad)
        if QUIET_OTHER:  # (breaths after speech into a silent room aren't cut up: no bleed there)
            others_heard = np.zeros(n, bool)
            for y in tracks:
                if y != x:
                    others_heard |= raw[y] > floors.get(y, -100.0) + ACTIVE
            keep |= ~_dilate(others_heard, int(round(QUIET_PAD / HOP)))
        # a kept stretch with no sound in it at all (only padding between mutes) is muted with
        # them: an "on" piece of silence is just one more cut
        i = 0
        while i < n:
            if not keep[i]:
                i += 1
                continue
            j = i
            while j < n and keep[j]:
                j += 1
            if not heard[i:j].any() and i > 0 and j < n:
                keep[i:j] = False
            i = j
        spans, i = [], 0
        while i < n:
            if keep[i]:
                i += 1
                continue
            j = i
            while j < n and not keep[j]:
                j += 1
            if (j - i) * HOP >= min_mute:
                spans.append((round(i * HOP, 3), round(j * HOP, 3)))
            i = j
        out[x] = spans
    return out


def own_sound_mask(x, others, raw, floors, pairs, n):
    """Where the levels show mic x's own sound: averaged over 150 ms, x louder against each other
    mic than the pair's learned line (bleed alone stays below it), then held for the rest of that
    sound, up to half a second (a voice fades below the line before it ends)."""
    own_line = np.zeros(n, dtype=bool)
    if not pairs:
        return own_line
    heard = raw[x] > floors.get(x, -100.0) + ACTIVE
    mine, checked = heard.copy(), False
    k = np.ones(3) / 3
    for y in others:
        pr = pairs.get((x, y))
        if pr:
            diff = np.convolve((raw[x] - raw[y]) - pr[0], k, mode="same")
            mine &= diff > 0
            checked = True
    if not checked:
        return own_line
    hold, i = int(round(0.5 / HOP)), 0
    while i < n:
        if not mine[i]:
            i += 1
            continue
        j = i
        while j < n and (mine[j] or (heard[j] and j - i < hold)):
            j += 1
        own_line[i:j] = True
        i = j
    return own_line


AUDIBLE = 30.0  # dB below a mic's usual speaking level: quieter than this is silence (a gate's tail, hiss)


def audible_floors(raw, floors):
    """Floors raised so that "heard" (ACTIVE above the floor) means within AUDIBLE dB of the mic's
    usual speaking level. With gated audio a mic's quietest level is digital silence, and "12 dB
    above it" would count inaudible gate tails as sound."""
    out = dict(floors)
    for t, r in raw.items():
        r = np.asarray(r, float)
        ok = np.isfinite(r) & (r > -150)
        if ok.sum() > 20:
            speak = float(np.percentile(r[ok], 90))
            out[t] = max(floors.get(t, -100.0), speak - AUDIBLE - ACTIVE)
    return out
