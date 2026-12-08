"""The multi-camera edit: which camera is live when, from who's speaking.

Works on the 50 ms grid Mute bleed uses. Input: for each speaker, where their own voice is heard
(Mute bleed's voice recognition: where their mic would stay on); the transcript's words; the
cameras and settings. Output: shots [(start s, end s, camera track)] covering the timeline, and
the audio changes the intro and outro rules call for.

  Who has the floor passes to someone after a second of speech (bleed.floor_holder), and the cut
  is placed where they started, so an "mhm" doesn't move the camera by itself. Where the conversation goes back and
  forth faster than usual for the episode: the wide shot, for as long as the back-and-forth lasts,
  starting and ending where the speaker changes - the liveliest first; then, until about the wide
  setting's share of the time is on the wide, stretches with a lot of reactions and confirmations
  from the listener, and last, breaks in the longest one-person stretches, from one pause to another. A listener's short sound or filler during
  the other's turn: a brief cut to them and back (which ones, by the reactions setting: word
  reactions like "oh" or "I see" from minimal up, and a share of the "ah"s and "mhm"s). A person with
  two cameras alternates between them shot to shot; cameras with no audio are extra wides. No shot
  is shorter than 1.5 s (SHOT_MIN): a shorter one joins the one before it.

Pure functions; nothing about Resolve here.
"""
from __future__ import annotations

import re

import numpy as np

HOP = 0.05

# wide-shot frequency: (about one wide per this many minutes; at most this share of the time on the
# wide; a wide break in one person's long stretch after this many s, or None). Low matches AutoPod's
# low on a real 73-minute interview: 14 wides between the intro and the outro, 10% of the time.
# wide shots: (about one back-and-forth wide per this many minutes; about this share of the time
# on the wide in all - back-and-forths first, then breaks in the longest one-person stretches)
WIDE = {
    "very low": (8.0, 0.05),
    "low": (4.0, 0.10),
    "medium": (2.5, 0.15),
    "high": (1.5, 0.22),
    "very high": (1.0, 0.30),
}
WIDE_BREAK = (6.0, 12.0)  # s: a wide break in one person's stretch, from one pause to another
BREAK_SPAN = 20.0       # s: only a one-person stretch at least this long gets a wide break
REACTIONS_FOR_WIDE = 3  # listener reactions (within EXCHANGE_GAP of each other) that make a stretch a wide candidate
WIDE_MIN = 5.0          # s: a wide shot lasts at least this long
WIDE_MAX = 90.0         # s: ... and at most this long
EXCHANGE_GAP = 12.0     # s: exchanges this close together are one back-and-forth (with 12 s, low matched
                        # AutoPod's low on a real episode: ~10% of the time, wides of ~20 s)
OVERLAP_RUN = 0.3      # s: talking over each other counts as interplay from this long (and as a
                        # change of turn by itself from 1.5 s); a back-and-forth needs real changes
REAL_TURNS = 1          # ... at least this many real changes of turn in a back-and-forth
EXCHANGE_RUN = 0.5      # s: a turn in a back-and-forth (one person alone this long)
# back-and-forths are taken livelier first: exchanges at least this many times the episode's usual
# rate, then less lively ones while the share isn't reached yet
LIVELY = {"very low": 1.5, "low": 1.5, "medium": 1.25, "high": 1.0, "very high": 1.0}
SHOT_MIN = 1.5          # s: no shot - camera, wide or reaction - is shorter than this
# cuts to the listener's reactions during the other's turn, by kind: (word reactions - "oh",
# "I see", "really", "wow", "yeah", "okay", "right"; the share of backchannels - "ah", "mm", "mhm", or a short
# sound the transcript has no words for - that get a cut, spread evenly), or None for no cuts
FILLER = {"none": None, "minimal": (True, 0.0), "very low": (True, 0.15), "low": (True, 0.25), "medium": (True, 0.5),
          "high": (True, 0.75), "all": (True, 1.0)}
REACTION_WORDS = {"yeah", "yea", "yes", "yep", "yup", "right", "okay", "ok", "oh", "ohh", "ooh", "wow", "really",
                  "sure", "exactly", "true", "nice", "cool", "huh", "i", "see", "totally", "absolutely", "indeed", "no",
                  "ah", "ahh", "mm", "mmm", "mhm", "hmm", "uh-huh", "mm-hmm", "yeah,", "interesting"}
BACKCHANNEL = {"ah", "ahh", "aah", "a", "mm", "mmm", "mhm", "mhmm", "mmhmm", "mm-hm", "mm-hmm", "hm", "hmm",
               "uh", "uhh", "um", "umm", "er", "erm", "eh", "uh-huh", "uhhuh", "uh-hu", "mhm-hmm"}
# ("yeah", "okay", "right" and the like count as reactions in words, like "oh")
LOUDER_DB = 6.0         # dB: where both mics have sound, the one this much louder (against its own quiet) is the speaker
LEADIN_S = 3.0          # s: a reaction followed this soon by the same person's turn opens it (no cut for it)
SPEECH_WORDS = 3        # words close together (not a reaction) that get the camera even under a second
WORD_RUN_GAP = 0.6      # s: words this close are one stretch of speech
TURN_MIN = 1.0          # s: how long someone must speak before the camera moves to them (the cut is
                        # then placed where they started, so it's never late)
REACTION_AFTER = 1.5    # s: the speaker's shot must have run this long before a cut away (no ping-pong)
REACTION = 1.5          # s: how long a cut to the listener lasts
REACTION_MAX_SOUND = 3.0  # s: a sound up to this long from the listener, while the other keeps the turn, is a
                          # reaction ("interesting" drawn out over the other's talk is 2 s); longer isn't
SPLIT_LONG = 25.0       # s: a person with two cameras gets a second angle in a shot longer than this

INTRO_START = "welcome to unpacking japan"
INTRO_END = "i'm tobi and"
OUTRO = "thank you everyone for listening and watching"
OUTRO_TAIL = "take care"
OUTRO_WIDE_BEFORE = 60.0  # s of wide before the outro phrase
TAIL_SECONDS = 7.5        # s of audio after "take care", at TAIL_DB, faded out, then cut
TAIL_DB = -18.0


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


def _close_gaps(mask, frames):
    m = mask.copy()
    for a, b in _runs(~m):
        if a > 0 and b < len(m) and b - a <= frames:
            m[a:b] = True
    return m


# ---------- the words ----------
def _norm(w):
    return re.sub(r"[^\w']", "", w.lower().replace("’", "'"))


def find_phrase(words, phrase, lo=None, hi=None, last=False):
    """Where a phrase is said: (start s, end s) of its words, or None. words: [(text, start, end)].
    Tolerant of punctuation and capitals, and of one word heard differently in a longer phrase."""
    want = [_norm(w) for w in phrase.split()]
    seq = [(_norm(t), s, e) for t, s, e in words if _norm(t)]
    found = []
    for i in range(len(seq) - len(want) + 1):
        if lo is not None and seq[i][1] < lo:
            continue
        if hi is not None and seq[i][1] > hi:
            break
        got = [seq[i + k][0] for k in range(len(want))]
        wrong = sum(1 for a, b in zip(got, want) if a != b)
        if wrong == 0 or (len(want) >= 4 and wrong <= 1 and got[0] == want[0]):
            found.append((seq[i][1], seq[i + len(want) - 1][2]))
            if not last:
                break
    return (found[-1] if last else found[0]) if found else None


def intro_outro(words, end):
    """The intro and outro rules, from the transcript: {"wide": [(a, b)], "audio_off": [(a, b)],
    "tail": (a, b) or None, "notes": [...]}, all in timeline seconds."""
    out = {"wide": [], "audio_off": [], "tail": None, "notes": []}
    start = find_phrase(words, INTRO_START, hi=300.0)
    if start:
        out["audio_off"].append((0.0, max(0.0, start[0] - 0.1)))
        until = find_phrase(words, INTRO_END, lo=start[0], hi=start[0] + 180.0)
        wide_end = until[0] if until else start[1]
        out["wide"].append((0.0, wide_end))
        out["notes"].append(f"intro: “Welcome to Unpacking Japan” at {start[0]:.1f} s; wide until "
                            + (f"“I'm Tobi and” at {until[0]:.1f} s" if until else "the end of that phrase (no “I'm Tobi and” found)")
                            + "; the audio before it switched off")
    outro = find_phrase(words, OUTRO, lo=max(0.0, end - 600.0), last=True)
    if outro:
        out["wide"].append((max(0.0, outro[0] - OUTRO_WIDE_BEFORE), end))
        note = f"outro: “Thank you everyone for listening and watching” at {outro[0]:.1f} s; wide from a minute before"
        tail = find_phrase(words, OUTRO_TAIL, lo=outro[0])
        if tail:
            out["tail"] = (tail[1], min(end, tail[1] + TAIL_SECONDS))
            out["audio_off"].append((min(end, tail[1] + TAIL_SECONDS), end))
            note += f"; after “take care” at {tail[1]:.1f} s, {TAIL_SECONDS} s at {TAIL_DB:.0f} dB fading out, then cut"
        out["notes"].append(note)
    return out


# ---------- the shots ----------
def reaction_kind(texts):
    """"word" (a reaction in words: "oh", "I see", "really", "yeah", "okay") or "back" (only "ah",
    "mm", "mhm"..., or nothing transcribed)."""
    ws = [_norm(t).strip("'") for t in texts]
    ws = [w for w in ws if w]
    return "word" if any(w not in BACKCHANNEL for w in ws) else "back"


def back_and_forth(act, spk, n, every, share, lively=1.5):
    """The back-and-forth stretches of the conversation, where the wide shot goes first: where
    the turn passes between them faster than usual for this episode, each for as long as it lasts,
    starting and ending where the speaker changes. The liveliest are taken first, about one per
    `every` minutes and at most `share` of the time, never two within `every` / 2 minutes of each
    other. [(start, end)] frames."""
    if len(spk) < 2 or n == 0 or share <= 0:
        return []
    # turns: runs where one person is speaking alone (both at once counts as an exchange each way)
    who = np.full(n, -1, int)
    for s in spk:
        who[act[s] & (who == -1)] = s
    both = np.zeros(n, bool)
    for i, s in enumerate(spk):
        for t in spk[i + 1:]:
            both |= act[s] & act[t]
    who[both] = -2
    runs, i = [], 0
    while i < n:
        j = i
        while j < n and who[j] == who[i]:
            j += 1
        # (one person alone: a turn from EXCHANGE_RUN; both at once: kept here, judged below)
        if who[i] == -2 or (who[i] >= 0 and (j - i) * HOP >= EXCHANGE_RUN):
            runs.append((i, j, int(who[i])))
        i = j
    # exchanges: the speaker changes (within a few seconds, talking over each other or not), or
    # they argue over each other for a while. A short sound over the other's speech that doesn't
    # take the turn (A - both - A: an "mhm") is a reaction, not an exchange.
    ex = []  # (frame, run before, run after, a real change of turn?)
    solo = [r for r in runs if r[2] >= 0]
    for (a0, b0, w0), (a1, b1, w1) in zip(solo, solo[1:]):
        if w1 != w0 and (a1 - b0) * HOP <= 3.0:
            ex.append((a1, (a0, b0), (a1, b1), True))
    real = {e[0] for e in ex}
    for a, b, w in runs:  # (talking over each other: interplay, though not a change of turn by itself)
        if w == -2 and (b - a) * HOP >= OVERLAP_RUN and a not in real:
            ex.append((a, (a, a), (a, b), (b - a) * HOP >= 1.5))
    ex.sort()
    if not ex:
        return []
    minutes = n * HOP / 60
    usual = len(ex) / max(minutes, 1e-9)  # exchanges a minute, over the episode
    # back-and-forths: exchanges close together
    groups, cur = [], [ex[0]]
    for e in ex[1:]:
        if (e[0] - cur[-1][0]) * HOP <= EXCHANGE_GAP:
            cur.append(e)
        else:
            groups.append(cur)
            cur = [e]
    groups.append(cur)
    changes = [e[0] for e in ex if e[3]]  # (the moments the speaker changes: wides start and end there)
    lo, hi = int(WIDE_MIN / HOP), int(WIDE_MAX / HOP)
    cands = []
    for g in groups:
        if len(g) < 2 or sum(1 for e in g if e[3]) < REAL_TURNS:
            continue  # (a monologue with "mhm"s over it isn't a back-and-forth)
        # the wide starts and ends where the speaker changes: from the first change of the
        # back-and-forth to the last (the cut after it goes to whoever takes the next turn, as
        # they start)
        turns = [e[0] for e in g if e[3]]
        a, b = turns[0], turns[-1]
        span = max(g[-1][0] - g[0][0], int(1 / HOP))
        rate = len(g) / (span * HOP / 60)
        if len(g) < 3 or rate < lively * usual:
            continue
        k0, k1 = changes.index(a), changes.index(b)
        while b - a < lo:  # too short: out to the nearest change either side
            before = a - changes[k0 - 1] if k0 > 0 else None
            after = changes[k1 + 1] - b if k1 + 1 < len(changes) else None
            if before is None and after is None:
                b = min(n, a + lo)
                break
            if after is not None and (before is None or after <= before):
                k1 += 1
                b = changes[k1]
            else:
                k0 -= 1
                a = changes[k0]
        if b - a > hi:  # too long: end at the last change that keeps it within the longest wide
            fits = [c for c in changes[k0:k1 + 1] if lo <= c - a <= hi]
            b = fits[-1] if fits else a + hi
        cands.append((len(g) * min(3.0, rate / max(usual, 1e-9)), a, min(b, n)))
    # the liveliest first, spaced out, within the budget
    want = max(1, int(round(minutes / every)))
    budget = share * n
    out, used = [], 0
    for _, a, b in sorted(cands, key=lambda c: -c[0]):
        if len(out) >= want or (out and used + (b - a) > budget):  # (the liveliest always gets one)
            continue
        if any(abs(a - x) * HOP < every * 60 / 2 for x, _ in out):
            continue
        out.append((a, b))
        used += b - a
    return sorted(out)


def shots(speaking, n, cameras, wide_level="low", filler_level="low", shortest=SHOT_MIN,
          words=None, rules=None, levels=None):
    """[(start s, end s, camera track)] covering the timeline.

    speaking: {speaker: bool array} where each person's own voice is heard. cameras: [{"track": n,
    "speaker": speaker or None}] (None: a wide camera). words: {speaker: [(text, start s, end s)]}
    each speaker's words from the transcript [(text, start s, end s)]. rules: intro_outro()'s
    result (its "wide" stretches)."""
    import bleed
    spk = sorted(speaking)
    own = {s: [c["track"] for c in cameras if c.get("speaker") == s] for s in spk}
    wides = [c["track"] for c in cameras if c.get("speaker") is None] or \
        [c["track"] for c in cameras][-1:]
    act = {s: _close_gaps(np.asarray(speaking[s], bool)[:n], int(0.4 / HOP)) for s in spk}
    # who's speaking where both mics have sound: the clearly louder one (against its own mic's
    # quiet), not whoever is first on the list - a quieter echo on the other mic doesn't hold the turn
    dom = {s: act[s].copy() for s in spk}
    if levels and len(spk) >= 2:
        lv = {s: np.asarray(levels.get(s, np.zeros(n)), float)[:n] for s in spk}
        for s in spk:
            for o in spk:
                if o != s:
                    dom[s] &= ~(act[o] & (lv[o] > lv[s] + LOUDER_DB))
    # (someone takes the floor after a second of speech; backdated to where they started)
    who = bleed.floor_holder(spk, dom, n, turn_min=TURN_MIN)
    # speech in words gets the camera over someone who's only reacting: a stretch of three words
    # or more from one person (pauses up to 1.5 s, where the other only reacts, don't break it),
    # their own sound confirming it, while the other says nothing but reactions ("Yeah, right.")
    # - even if the reactions are the louder sound. Where both are really talking, the turn rules
    # above decide.
    said_ = {s: sorted((ws0, we0, _norm(t).strip("'")) for t, ws0, we0 in (words or {}).get(s, [])) for s in spk}

    def only_reacting(o, t0, t1):
        return all(w in REACTION_WORDS for w0, w1, w in said_[o] if w1 > t0 and w0 < t1)
    for s in spk:
        others = [o for o in spk if o != s]
        groups, g = [], []
        for w in said_[s]:
            if g:
                gap = w[0] - g[-1][1]
                if gap > WORD_RUN_GAP and not (gap <= 1.5 and all(only_reacting(o, g[-1][1], w[0]) for o in others)):
                    groups.append(g)
                    g = []
            g.append(w)
        if g:
            groups.append(g)
        for g in groups:
            if sum(1 for w in g if w[2] not in REACTION_WORDS) < SPEECH_WORDS:
                continue
            t0, t1 = g[0][0], g[-1][1]
            a, b = int(t0 / HOP), min(n, int(np.ceil(t1 / HOP)))
            if b <= a or not (who[a:b] != s).any() or act[s][a:b].mean() < 0.5:
                continue
            if not all(only_reacting(o, t0, t1) for o in others):
                continue  # (both really talking: the turn rules decide)
            who[a:b] = s
    wide = np.zeros(n, bool)
    every, share = WIDE.get(wide_level, WIDE["low"])
    for a, b in back_and_forth(act, spk, n, every, share, LIVELY.get(wide_level, 1.5)):
        wide[a:b] = True
    # live speaker (before wides and reactions): who holds the floor; before anyone has, the first to speak
    # a turn that opens with only reaction words ("Yeah, right.") while the one speaking carries on
    # after it ("...to feel good.") isn't a turn yet: the one speaking keeps it until the real
    # speech starts. (A reaction that runs straight into speech - "Yeah, and suddenly..." - is.)
    leadins = []
    k = 1
    while k < n:
        if who[k] == who[k - 1] or who[k - 1] < 0 or who[k] < 0:
            k += 1
            continue
        p_, s_ = int(who[k - 1]), int(who[k])
        a = k
        while a > 0 and who[a - 1] == s_:
            a -= 1
        ws_ = sorted((w0, w1, t) for t, w0, w1 in (words or {}).get(s_, []) if w0 >= a * HOP - 0.3)
        lead = []
        for w0, w1, t in ws_:
            if lead and act[p_][int(np.ceil(lead[-1][1] / HOP)):int(w0 / HOP)].any():
                sub = w0  # (the one speaking carried on after the reaction: this is where the turn starts)
                break
            if lead and w0 - lead[-1][1] > 1.5:
                break
            if _norm(t).strip("'") in REACTION_WORDS:
                lead.append((w0, w1))
            else:
                sub = w0  # (the real speech)
                break
        else:
            sub = None
        if lead and sub is not None:
            r_end, sub_f = int(np.ceil(lead[-1][1] / HOP)), int(sub / HOP)
            if sub_f > r_end and act[p_][r_end:sub_f].any():  # (the one speaking carried on in between)
                who[a:sub_f] = p_
                leadins.append((a, sub_f))
                k = sub_f + 1
                continue
        k += 1
    # (before anyone has the floor: whoever gets it first - not whoever is first on the list)
    held = np.flatnonzero(who >= 0)
    cur = np.where(who >= 0, who, int(who[held[0]]) if len(held) else (spk[0] if spk else -1))
    target = share * n
    lo_f, hi_f = int(WIDE_BREAK[0] / HOP), int(WIDE_BREAK[1] / HOP)
    talking = np.zeros(n, bool)
    for s_ in spk:
        talking |= act[s_]

    def phrase_end_near(k, back, limit):  # a pause in the talk (where a phrase ends) near frame k
        rng = range(k, max(0, k - limit), -1) if back else range(k, min(n, k + limit))
        for x in rng:
            if 0 < x < n and not talking[x] and talking[x - 1]:
                return x
        return k
    # second: stretches with a lot of reactions and confirmations from the listener ("mhm",
    # "yeah", "right" during the other's turn), most first, until about `share` of the time is wide
    rx = []
    for s_ in spk:
        for a, b in _runs(act[s_]):
            if (b - a) * HOP <= REACTION_MAX_SOUND and 0 <= cur[a] != s_:
                rx.append((a, b))
    rx.sort()
    clusters, cl = [], []
    for r in rx:
        if cl and (r[0] - cl[-1][1]) * HOP > EXCHANGE_GAP:
            clusters.append(cl)
            cl = []
        cl.append(r)
    if cl:
        clusters.append(cl)
    near = int(10 / HOP)
    for cl in sorted((c for c in clusters if len(c) >= REACTIONS_FOR_WIDE), key=lambda c: (-len(c), c[0][0])):
        if wide.sum() >= target * 0.95 or target <= 0:
            break
        a = phrase_end_near(cl[0][0], True, int(3 / HOP))
        b = phrase_end_near(cl[-1][1] + int(0.5 / HOP), False, int(3 / HOP))
        if b - a < int(WIDE_MIN / HOP):
            b = phrase_end_near(a + int(WIDE_MIN / HOP), False, int(3 / HOP))
        b = min(b, a + int(45 / HOP), n)
        if wide[max(0, a - near):min(n, b + near)].any():
            continue
        wide[a:b] = True
    # last: wide breaks in the longest one-person stretches, from a pause near the middle to a
    # pause 6-12 s on (never mid-word), until about `share` of the time is wide
    for _ in range(200):
        if wide.sum() >= target * 0.95 or target <= 0:
            break
        best, i = None, 0
        while i < n:  # the longest stretch of one person, not on the wide
            j = i
            while j < n and cur[j] == cur[i] and not wide[j]:
                j += 1
            if j == i:
                i += 1
                continue
            if cur[i] >= 0 and (best is None or j - i > best[1] - best[0]):
                best = (i, j)
            i = j
        if best is None or (best[1] - best[0]) * HOP < BREAK_SPAN:
            break
        a0, b0 = best
        mid = (a0 + b0) // 2
        pauses = [k for k in range(max(a0 + lo_f, mid - int(8 / HOP)), min(b0 - 2 * lo_f, mid + int(8 / HOP)))
                  if not talking[k] and talking[k - 1]]  # (where a phrase ends)
        a = min(pauses, key=lambda k: abs(k - mid)) if pauses else mid
        ends = [k for k in range(a + lo_f, min(a + hi_f, b0 - lo_f)) if not talking[k] and talking[k - 1]]
        b = ends[0] if ends else min(a + (lo_f + hi_f) // 2, b0 - lo_f)
        if b - a < lo_f:
            break
        wide[a:b] = True
    for a, b in (rules or {}).get("wide", []):
        wide[max(0, int(a / HOP)):min(n, int(np.ceil(b / HOP)))] = True
    # reactions: the listener's short sounds during the other's turn, by kind
    react = np.full(n, -1, int)
    lv = FILLER.get(filler_level)
    self_kinds = {"word": 0, "back": 0, "taken_word": 0, "taken_back": 0}
    if lv is not None and len(spk) >= 2:
        events = []
        for s in spk:
            ws = (words or {}).get(s, [])
            for a, b in _runs(act[s]):
                if (b - a) * HOP > REACTION_MAX_SOUND:
                    continue
                if a >= n or cur[a] == s or wide[a]:
                    continue
                t0, t1 = a * HOP - 0.2, b * HOP + 0.2
                said = [t for t, ws0, we0 in ws if we0 > t0 and ws0 < t1]
                events.append((a, b, s, reaction_kind(said)))
        acc = 0.5  # (the backchannels taken are spread evenly through the episode)
        for a, b, s, kind in sorted(events):
            if any(x <= a < y for x, y in leadins) or (cur[b:min(n, b + int(LEADIN_S / HOP))] == s).any():
                continue  # (a reaction opening their own turn, the speaker carrying on till then: let them finish)
            k0 = a  # how long the current speaker's shot has been running
            while k0 > 0 and cur[k0 - 1] == cur[a] and not wide[k0 - 1] and react[k0 - 1] < 0:
                k0 -= 1
            e = min(n, max(b + int(0.5 / HOP), a + int(REACTION / HOP)))
            if (a - k0) * HOP < REACTION_AFTER or (react[max(0, a - int(0.2 / HOP)):e] >= 0).any():
                continue  # (too soon after a cut: not counted either way)
            self_kinds[kind] += 1
            if kind == "word":
                if not lv[0]:
                    continue
            else:
                acc += lv[1]
                if acc < 1.0 - 1e-9:
                    continue
                acc -= 1.0
            react[max(0, a - int(0.2 / HOP)):e] = s
            self_kinds["taken_" + kind] += 1
    shots.reactions = self_kinds
    # each 50 ms: a camera
    live = np.zeros(n, int)
    alt = {s: 0 for s in spk}
    wide_alt = 0
    prev = None
    i = 0
    seg = []
    def show(f):  # what to show at frame f
        return ("wide",) if wide[f] else (("react", int(react[f])) if react[f] >= 0 else ("spk", int(cur[f])))
    while i < n:  # stretches of one "what to show"
        what = show(i)
        j = i
        while j < n and show(j) == what:
            j += 1
        seg.append((i, j, what))
        i = j
    for a, b, what in seg:
        if what[0] == "wide" or what[1] not in own or not own[what[1]]:
            cams = wides
            pick = cams[wide_alt % len(cams)]
            if what != prev:
                wide_alt += 1
        else:
            s = what[1]
            cams = own[s]
            if what != prev:
                alt[s] += 1
            pick = cams[alt[s] % len(cams)]
        live[a:b] = pick
        # a second angle in a long shot, at the quietest moment near the middle
        if what[0] == "spk" and len(cams) >= 2 and (b - a) * HOP > SPLIT_LONG:
            s = what[1]
            m0, m1 = a + (b - a) // 3, b - (b - a) // 3
            quiet = int(m0 + np.argmin(act[s][m0:m1].astype(int) * 1 + 0)) if m1 > m0 else (a + b) // 2
            live[quiet:b] = cams[(alt[s] + 1) % len(cams)]
            alt[s] += 1
        prev = what
    # no shot shorter than SHOT_MIN (1.5 s), whatever's asked. A short one (someone's 1.2 s line
    # between the other's) borrows the time from a neighbour that can spare it - starting a little
    # earlier, or else ending a little later - so it's still shown; only if neither can spare it
    # does it join the one before.
    shortest_f = max(1, int(round(max(SHOT_MIN, float(shortest or SHOT_MIN)) / HOP)))
    runs = []
    i = 0
    while i < n:
        j = i
        while j < n and live[j] == live[i]:
            j += 1
        runs.append([i, j, int(live[i])])
        i = j
    k = 0
    while k < len(runs):
        a, b, cam = runs[k]
        need = shortest_f - (b - a)
        if need > 0:
            prev = runs[k - 1] if k > 0 else None
            nxt = runs[k + 1] if k + 1 < len(runs) else None
            if prev and prev[1] - prev[0] - need >= shortest_f:
                prev[1] -= need
                runs[k][0] = prev[1]
            elif nxt and nxt[1] - nxt[0] - need >= shortest_f:
                nxt[0] += need
                runs[k][1] = nxt[0]
            elif prev and nxt and (prev[1] - prev[0]) + (nxt[1] - nxt[0]) - need >= 2 * shortest_f:
                take = max(0, (prev[1] - prev[0]) - shortest_f)  # (some from each)
                prev[1] -= take
                nxt[0] += need - take
                runs[k][0], runs[k][1] = prev[1], nxt[0]
            elif prev:
                prev[1] = b
                runs.pop(k)
                continue
            elif nxt:  # (a short first shot joins the next)
                nxt[0] = a
                runs.pop(k)
                continue
        k += 1
    out = []
    for a, b, cam in runs:
        if out and out[-1][2] == cam:
            out[-1] = (out[-1][0], b, cam)
        else:
            out.append((a, b, cam))
    return [(round(a * HOP, 3), round(b * HOP, 3), t) for a, b, t in out]


def enabled_tracks(shot_track, camera_tracks):
    """Which camera tracks are on while `shot_track` is live: Resolve shows the topmost track that's
    on, so only the cameras ABOVE the live one are switched off; those below can stay on."""
    return {t: t <= shot_track for t in camera_tracks}
