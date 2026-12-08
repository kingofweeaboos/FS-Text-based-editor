"""Transcript <-> timeline model. No Resolve imports here so it can be unit-tested.

The transcript covers every managed track at once. Words from all audio tracks are
merged in timeline order, then the timeline span is split into a gap-free run of tokens:
  word   - a spoken word, plus the short silence before it
  pause  - a stretch where nobody speaks for at least `pause_threshold` seconds

Deleting tokens removes their stretch of timeline time from every managed track
(a ripple delete), so two mics, or a mic plus camera audio, always stay in sync.
"""
from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass, field

PAD = 0.08  # seconds of air kept on each side of a word next to a long pause
FILLERS = {"um", "uh", "uhm", "umm", "er", "erm", "ah", "hmm", "hm", "mm", "mhm",
           # Japanese: only the unambiguous ones (plain あの "that" and まあ "well" are ordinary words too)
           "えー", "えーと", "えーっと", "えっと", "えと", "あのー", "あのう", "あー", "うーん", "んー"}
BLEED_DB = 12.0  # a word this much quieter than overlapping speech on another mic is treated as bleed


class LockedError(Exception):
    pass


@dataclass
class Item:
    kind: str  # "audio" | "video"
    track: int
    media_id: str | None
    media_key: str | None  # source file path
    name: str
    clip_fps: float
    s_f: int  # source in (clip frames, 0 = first frame of file)
    e_f: int  # source out, exclusive
    rec_s: int  # timeline record start (absolute frame)
    dur: int  # timeline frames
    locked: bool = False
    obj: object = field(default=None, repr=False, compare=False)
    enabled: bool = field(default=True, compare=False)  # (an audio piece switched off: muted as bleed)

    @property
    def key(self):
        return (self.kind, self.track)

    @property
    def state(self):
        if self.locked:
            return (None, 0, 0, self.rec_s, self.dur)
        return (self.media_id, self.s_f, self.e_f, self.rec_s, self.dur)


def snapshot(items):
    out = {}
    for it in sorted(items, key=lambda i: i.rec_s):
        out.setdefault(it.key, []).append(it.state)
    return out


def _norm(word):
    return re.sub(r"[^\w']", "", word.lower())


_CONTRACTION = re.compile(r"^['’](s|t|re|ve|ll|d|m|em)\b", re.I)
_PUNCT_ONLY = re.compile(r"^[^\w]+$")


def joins_previous(prev, cur):
    """Is `cur` the rest of `prev` rather than a word of its own? Whisper hands words over in pieces
    ("wishy" + "-washy", "don" + "'t"); a piece with no space before it carries on the word before.
    New transcripts record that ("g"); for older ones, the telltale shapes are used."""
    if cur.get("g"):
        return True
    a, b = prev["w"], cur["w"]
    if not a or not b or cur["s"] - prev["e"] > 0.3:
        return False
    if b[0] in "-–" and len(b) > 1 and a[-1].isalnum():
        return True                      # wishy -washy
    if a[-1] in "-–" and b[0].isalnum() and len(a) > 1:
        return True                      # wishy- washy
    return bool(_CONTRACTION.match(b)) or bool(_PUNCT_ONLY.match(b) and b not in ("-", "–", "—"))


def join_pieces(words):
    """A transcript's words with pieces that belong together joined into one (in a copy)."""
    out = []
    for i, w in enumerate(words):
        if out and joins_previous(out[-1], w):
            prev = out[-1]
            prev["w"] = prev["w"] + w["w"]
            prev["e"] = max(prev["e"], w["e"])
            prev["p"] = min(prev.get("p", 1.0), w.get("p", 1.0))
            if w.get("db") is not None:
                prev["db"] = max(prev.get("db") if prev.get("db") is not None else -999, w["db"])
            prev["pieces"].append(i)
        else:
            out.append(dict(w, pieces=[i]))
    return out


_I_FORMS = {"i": "I", "i'm": "I'm", "i've": "I've", "i'll": "I'll", "i'd": "I'd",
            "i’m": "I’m", "i’ve": "I’ve", "i’ll": "I’ll", "i’d": "I’d"}
_EDGE = re.compile(r"^(\W*)(.*?)(\W*)$", re.S)


_ARROW = re.compile(r"\s*(?:→|->|=>|=)\s*")


def glossary_parts(entries):
    """A glossary's lines as (names, replacements): a plain line is a name or term spelled your
    way ("Tobi", "DaVinci Resolve"); "wrong → right" (or ->, =>, =) replaces a word the
    transcription gets wrong ("cento → sento"). replacements: {the wrong word, lowercase: the right
    one as typed}. A right word with capitals counts as a name too."""
    names, repl = [], {}
    for e in entries or ():
        e = str(e).strip()
        if not e:
            continue
        parts = _ARROW.split(e, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            wrong = _EDGE.match(parts[0].strip()).group(2).lower()
            right = parts[1].strip()
            if wrong:
                repl[wrong] = right
                if any(ch.isupper() for ch in right):
                    names.append(right)
            continue
        names.append(e)
    return names, repl


def glossary_hints(entries):
    """The words to give the transcription model as hints: names, and the right side of replacements."""
    names, repl = glossary_parts(entries)
    out = list(names)
    for right in repl.values():
        if right not in out:
            out.append(right)
    return out


def fix_casing(texts, names=(), english=True, fixed=()):
    """Capital letters Whisper sometimes leaves out, in a list of word texts (a copy is returned):
    "I" and its contractions (English), each sentence's first word, and the names and terms you
    listed, spelled your way (one word, or several in a row). Indices in `fixed` (your own
    corrections) are left exactly as typed."""
    out = list(texts)
    fixed = set(fixed)
    names, repl = glossary_parts(names)
    singles, multi = {}, []
    for n in names:
        parts = n.split()
        if len(parts) == 1:
            singles[parts[0].lower()] = parts[0]
        elif parts:
            multi.append([p.lower() for p in parts] + [None] + parts)
    split = [_EDGE.match(t).groups() for t in out]
    core = [m[1] for m in split]
    if repl:  # the glossary's replacements first ("cento" -> "sento"); capitals are sorted out below
        for i, c in enumerate(core):
            if i not in fixed and c.lower() in repl:
                core[i] = repl[c.lower()]
    low = [c.lower() for c in core]
    for i in range(len(out)):  # several-word names first: "davinci resolve" -> "DaVinci Resolve"
        for m in multi:
            k = m.index(None)
            want, forms = m[:k], m[k + 1:]
            if low[i:i + k] == want and not any(j in fixed for j in range(i, i + k)):
                for j in range(k):
                    core[i + j] = forms[j]
    for i, c in enumerate(core):
        if i in fixed:
            continue
        lc = c.lower()
        if lc in singles:
            core[i] = singles[lc]
        elif english and lc in _I_FORMS:
            core[i] = _I_FORMS[lc]
        prev = out[i - 1] if i else None
        if (prev is None or prev.rstrip("\"”’)").endswith((".", "?", "!"))) and core[i][:1].islower():
            core[i] = core[i][0].upper() + core[i][1:]  # a sentence starts with a capital
    return [m[0] + core[i] + m[2] if i not in fixed else out[i] for i, m in enumerate(split)]


# Very common words, which are never taken for names however Whisper capitalised them (bleed from
# the other mic, for one, comes through without punctuation, so a capital there looks mid-sentence).
COMMON = set("""
a about above after again against all also am an and any are aren't as at back be because been before
being below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't
down during each even ever every few for from further get gets getting go goes going gonna gotta got
had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself
his how how's i if in into is isn't it it's its itself just know let let's like look made make many me
more most much must mustn't my myself need never new no nor not now of off oh ok okay on once one only
or other ought our ours ourselves out over own really right said same say says see she she'd she'll
she's should shouldn't so some something such sure take than thank thanks that that's the their theirs
them themselves then there there's these they they'd they'll they're they've thing things think this
those though through time to too um uh er erm ah hmm mm mhm under until up upon us very was wasn't way
we we'd we'll we're we've well were weren't what what's when when's where where's which while who who's
whom why why's will with won't would wouldn't yeah yes yep yet you you'd you'll you're you've your
yours yourself yourselves actually basically literally kind sort mean
""".split())


def learn_names(text_lists):
    """Names the transcripts themselves show: words Whisper wrote with a capital in the middle of a
    sentence at least twice, and at least twice as often as without one ("tobi" fixed to "Tobi"
    when it wrote "Tobi" most of the time). Sentence starts don't count as evidence. Words that are
    also ordinary words ("Will", "May") rarely pass: those are mostly written lowercase."""
    from collections import Counter
    counts = {}
    for texts in text_lists:
        prev = None
        for t in texts:
            core = _EDGE.match(t).group(2)
            mid = prev is not None and not prev.rstrip("\"”’)").endswith((".", "?", "!"))
            prev = t
            if not mid or len(core) < 2 or not core[0].isalpha() or core.lower() in _I_FORMS \
                    or core.lower() in COMMON or _norm(core) in FILLERS:
                continue
            c = counts.setdefault(core.lower(), [0, 0, Counter()])
            if core[0].isupper():
                c[0] += 1
                c[2][core] += 1
            else:
                c[1] += 1
    return [forms.most_common(1)[0][0] for cap, low, forms in counts.values() if cap >= 2 and cap >= 2 * low]


def source_on_timeline(items, key, s, e, tl_fps, tl_start):
    """Where a stretch of a recording (source seconds) is on the timeline: [(start, end)] in
    timeline seconds, for every clip of it that covers some of the stretch."""
    out = []
    for it in items:
        if it.kind != "audio" or it.media_key != key or it.locked:
            continue
        a, b = it.s_f / it.clip_fps, it.e_f / it.clip_fps
        lo, hi = max(a, s), min(b, e)
        if hi - lo <= 0.05:
            continue
        rec0 = (it.rec_s - tl_start) / tl_fps
        scale = (it.dur / tl_fps) / (b - a)
        out.append((rec0 + (lo - a) * scale, rec0 + (hi - a) * scale))
    return out


def collect_words(items, transcripts, tl_fps, tl_start, names=()):
    """All transcribed words on audio items, placed in timeline seconds (relative to timeline start).

    Pieces of one word are joined, and the capital letters Whisper sometimes misses are put back
    (see fix_casing); your own corrections are used exactly as typed."""
    words = []
    prepared, raw = {}, {}
    for key, tr in transcripts.items():
        if tr is None:
            continue
        joined = join_pieces(tr["words"])
        overrides = tr.get("overrides", {})
        texts = [overrides.get(str(w["pieces"][0]), w["w"]) for w in joined]
        fixed = [n for n, w in enumerate(joined) if str(w["pieces"][0]) in overrides]
        raw[key] = (joined, texts, fixed, tr)
    # the names the transcripts show by themselves, then yours (yours win where they differ)
    every = learn_names([texts for _, texts, _, _ in raw.values()]) + list(names)
    for key, (joined, texts, fixed, tr) in raw.items():
        texts = fix_casing(texts, every, english=(tr.get("language") or "en") == "en", fixed=fixed)
        prepared[key] = [(w, t) for w, t in zip(joined, texts)]
    for it in items:
        if it.kind != "audio" or it.locked:
            continue
        tr = transcripts.get(it.media_key)
        if tr is None:
            continue
        a, b = it.s_f / it.clip_fps, it.e_f / it.clip_fps
        if b <= a:
            continue
        rec0 = (it.rec_s - tl_start) / tl_fps
        scale = (it.dur / tl_fps) / (b - a)
        for w, text in prepared.get(it.media_key, []):
            if not a <= (w["s"] + w["e"]) / 2 < b:
                continue
            ws, we = max(w["s"], a), min(w["e"], b)
            if we <= ws:
                continue
            words.append({
                "s": rec0 + (ws - a) * scale, "e": rec0 + (we - a) * scale,
                "t": text, "tr": it.track,
                "key": it.media_key, "w": w["pieces"][0], "p": w.get("p", 1.0), "db": w.get("db"),
            })
    words.sort(key=lambda w: (w["s"], w["tr"]))
    return words


def filter_bleed(words, bleed_db=BLEED_DB):
    """Drop words that are the same speech picked up by a second mic, or quiet bleed."""
    if not words:
        return words
    by_track = {}
    for w in words:
        if w["db"] is not None:
            by_track.setdefault(w["tr"], []).append(w["db"])
    # a mic's speaking level: its louder words (most words on a quiet mic can be bleed)
    level = {t: sorted(v)[int(len(v) * 0.8)] for t, v in by_track.items()}
    drop = set()

    def louder(x, y):
        if x["db"] is not None and y["db"] is not None and abs(x["db"] - y["db"]) > 0.5:
            return x["db"] > y["db"]
        if abs(x["p"] - y["p"]) > 1e-3:
            return x["p"] > y["p"]
        return x["tr"] < y["tr"]

    for i, w in enumerate(words):
        j = i + 1
        while j < len(words) and words[j]["s"] < w["e"]:
            v = words[j]
            j += 1
            if v["tr"] == w["tr"]:
                continue
            overlap = min(w["e"], v["e"]) - max(w["s"], v["s"])
            if overlap <= 0:
                continue
            shorter = min(w["e"] - w["s"], v["e"] - v["s"])
            if _norm(w["t"]) == _norm(v["t"]) and overlap >= 0.5 * shorter:
                drop.add(id(v) if louder(w, v) else id(w))
                continue
            for q, r in ((w, v), (v, w)):  # q is quiet, r is loud
                if q["db"] is None or r["db"] is None:
                    continue
                if r["db"] - q["db"] >= bleed_db and q["db"] < level.get(q["tr"], q["db"]) - bleed_db * 0.75:
                    drop.add(id(q))
    return [w for w in words if id(w) not in drop]


DUP_WINDOW = 0.7  # s: the same word on two mics this close together is one sound heard twice
SIDE_MARGIN = 3.0  # dB past the learned dividing line before a word is called bleed
HOP = 0.05


def log(*a):
    import time
    print(time.strftime("%H:%M:%S"), "[speakers]", *a, flush=True)


class _TrackLevels:
    """Raw loudness (dB) of one audio track at any timeline time."""

    def __init__(self, items, levels, tl_fps, tl_start):
        self.segs = []
        self._sources = []
        sample = []
        for it in sorted(items, key=lambda i: i.rec_s):
            lv = levels.get(it.media_key) if not it.locked else None
            if not lv or not lv["db"]:
                continue
            a, b = it.s_f / it.clip_fps, it.e_f / it.clip_fps
            if b <= a:
                continue
            t0 = (it.rec_s - tl_start) / tl_fps
            t1 = t0 + it.dur / tl_fps
            self.segs.append((t0, t1, a, (t1 - t0) / (b - a), lv["hop"], lv["db"]))
            if not any(lv["db"] is seen for seen in self._sources):
                self._sources.append(lv["db"])
                # the whole recording, not just the part on this timeline: a short excerpt
                # where someone talks throughout has no silence to measure room tone from
                sample.extend(lv["db"][::2])
        self.starts = [sg[0] for sg in self.segs]
        sample.sort()
        self.floor = sample[int(len(sample) * 0.2)] if sample else -100  # room tone
        self.span = (self.segs[0][0], max(sg[1] for sg in self.segs)) if self.segs else (0, 0)

    def at(self, t):
        i = bisect.bisect_right(self.starts, t) - 1
        if i < 0:
            return None
        t0, t1, a, scale, hop, db = self.segs[i]
        if t >= t1:
            return None
        k = int((a + (t - t0) / scale) / hop)
        return db[k] if 0 <= k < len(db) else None


def _otsu(values):
    """Split values into two groups; returns (threshold, low mean, high mean)."""
    lo, hi = -80, 80
    hist = [0] * (hi - lo + 1)
    for v in values:
        hist[min(hi, max(lo, int(round(v)))) - lo] += 1
    total = len(values)
    sum_all = sum((i + lo) * c for i, c in enumerate(hist))
    best, best_t, w0, s0 = -1.0, 0, 0, 0.0
    for i, c in enumerate(hist):
        w0 += c
        s0 += (i + lo) * c
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue
        m0, m1 = s0 / w0, (sum_all - s0) / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, best_t, mm = between, i + lo + 0.5, (m0, m1)
    return (best_t, mm[0], mm[1]) if best >= 0 else (0.0, 0.0, 0.0)


class _Pair:
    """How two mics relate: the level difference that separates "X is talking" from "Y is talking"."""

    def __init__(self, x, y):
        self.x, self.y = x, y
        diffs = self._whole_recording_diffs() or self._timeline_diffs()
        self.ok = len(diffs) > 40
        if not self.ok:
            self.theta = 0.0
            return
        theta, m_lo, m_hi = _otsu(diffs)
        self.separation = m_hi - m_lo
        # two clear groups: one per speaker. One group only (one person never speaks, or
        # both tracks carry the same audio): fall back to "louder mic wins".
        # halfway between the two groups (Otsu's own cut can sit at the edge of an empty gap)
        self.theta = (m_lo + m_hi) / 2 if self.separation >= 8 else 0.0
        self.centres = (round(m_lo, 1), round(m_hi, 1))
        self.frames = len(diffs)

    def _timeline_diffs(self):
        x, y = self.x, self.y
        diffs = []
        t, t1 = max(x.span[0], y.span[0]), min(x.span[1], y.span[1])
        while t < t1:
            a, b = x.at(t), y.at(t)
            if a is not None and b is not None and (a > x.floor + 12 or b > y.floor + 12):
                diffs.append(a - b)
            t += HOP
        return diffs

    def _whole_recording_diffs(self):
        """Compare the two mics across their entire recordings.

        Where this timeline uses both, it fixes how they line up (in a multi-mic shoot that's
        constant), so even a few seconds on screen lets the whole interview teach us how the
        mics relate. Uses the longest stretch where both tracks have a clip.
        """
        x, y = self.x, self.y
        best = None
        for sx in x.segs:
            for sy in y.segs:
                lo, hi = max(sx[0], sy[0]), min(sx[1], sy[1])
                if hi - lo > 0 and (best is None or hi - lo > best[0]):
                    best = (hi - lo, sx, sy, lo)
        if best is None:
            return []
        _, sx, sy, t = best
        if abs(sx[3] - 1) > 0.01 or abs(sy[3] - 1) > 0.01 or sx[4] != sy[4]:
            return []  # retimed or mismatched: stick to what's on the timeline
        hop, dbx, dby = sx[4], sx[5], sy[5]
        # source position in y = source position in x + shift
        shift = round(((sy[2] + (t - sy[0])) - (sx[2] + (t - sx[0]))) / hop)
        diffs = []
        for kx in range(max(0, -shift), min(len(dbx), len(dby) - shift)):
            a, b = dbx[kx], dby[kx + shift]
            if a > x.floor + 12 or b > y.floor + 12:
                diffs.append(a - b)
        return diffs

    def dominance(self, s, e, widen=0.5):
        """Median of (X - Y - threshold) over the active frames of [s, e]; None if nobody's audible.

        Positive: X is the mic being spoken into. Negative: Y is.
        """
        for s0, e0 in ((s, e), (s - widen, e + widen)):
            vals = []
            n = max(1, int((e0 - s0) / HOP))
            for j in range(n):
                t = s0 + (j + 0.5) * (e0 - s0) / n
                a, b = self.x.at(t), self.y.at(t)
                if a is None or b is None:
                    continue
                if a > self.x.floor + 12 or b > self.y.floor + 12:
                    vals.append(a - b - self.theta)
            if vals:
                vals.sort()
                return vals[len(vals) // 2]
        return None


def filter_by_levels(words, items, levels, tl_fps, tl_start, margin=SIDE_MARGIN, owner=None):
    """Keep each word only on the mic it was spoken into.

    owner(track, s, e) -> (+1 | -1 | 0, speaking track): what the Mute Bleed analysis says about
    that mic then (+1: its own person speaking, the others' mics muted; -1: muted as bleed while
    `speaking track` is on; 0: can't say, e.g. both talking). With heavy bleed the loudness of
    the whole recording can't tell the speakers apart, but the analysis can (voice recognition,
    each mic against the other): so where it says, it decides; elsewhere the levels do.
    Returns (words, used): used is False when fewer than two tracks have levels to compare.
    """
    tracks = {}
    for t in sorted({i.track for i in items if i.kind == "audio"}):
        tl = _TrackLevels([i for i in items if i.kind == "audio" and i.track == t], levels, tl_fps, tl_start)
        if tl.segs:
            tracks[t] = tl
    if len(tracks) < 2:
        return words, False
    pairs = {}
    for x in tracks:
        for y in tracks:
            if x < y:
                p = _Pair(tracks[x], tracks[y])
                pairs[(x, y)] = p
                if p.ok:
                    log(f"A{x}/A{y}: {p.frames} active frames, groups at {p.centres} dB, "
                        f"separation {p.separation:.1f}, dividing line {p.theta:+.1f} dB")

    def dom(x, y, s, e):
        """How much more x is being spoken into than y (dB past the dividing line)."""
        if (x, y) in pairs:
            d = pairs[(x, y)].dominance(s, e)
            return d
        d = pairs[(y, x)].dominance(s, e)
        return None if d is None else -d

    drop = set()
    # 1. the same word on two mics within a moment of each other: keep the copy from the
    #    mic that was being spoken into
    by_start = sorted(range(len(words)), key=lambda i: words[i]["s"])
    for n, i in enumerate(by_start):
        w = words[i]
        key = _norm(w["t"])
        if not key or i in drop:
            continue
        for j in by_start[n + 1:]:
            v = words[j]
            if v["s"] - w["s"] > DUP_WINDOW:
                break
            if v["tr"] == w["tr"] or j in drop or _norm(v["t"]) != key:
                continue
            ow = owner(w["tr"], w["s"], w["e"])[0] if owner else 0
            ov = owner(v["tr"], v["s"], v["e"])[0] if owner else 0
            d = dom(w["tr"], v["tr"], min(w["s"], v["s"]), max(w["e"], v["e"]))
            if ow != ov:  # (the analysis knows whose mic it was)
                loser = j if ow > ov else i
            elif d is None or abs(d) < margin:
                loser = j if (w["p"], -w["tr"]) >= (v["p"], -v["tr"]) else i
            else:
                loser = j if d > 0 else i
            drop.add(loser)
            if loser == i:
                break
    # 2. any other word that sits on the wrong side of the line for its mic - but only if the other
    #    mic's transcript has words there too. If it has nothing (its transcription missed the
    #    passage), this word is the only record of what was said, so it stays: dropping it lost
    #    whole passages (both mics had the speech, the louder one's transcript didn't).
    spans = {}
    for i, w in enumerate(words):
        if i not in drop:
            spans.setdefault(w["tr"], []).append((w["s"], w["e"]))
    for v in spans.values():
        v.sort()
    starts = {t: [s0 for s0, _ in v] for t, v in spans.items()}

    def heard_on(y, s0, e0, pad=0.3):
        v = spans.get(y)
        if not v:
            return False
        k = bisect.bisect_right(starts[y], e0 + pad)
        for j in range(k - 1, max(-1, k - 40), -1):  # (words end soon after they start)
            if v[j][1] >= s0 - pad:
                return True
        return False
    kept_alone = moved = 0
    for i, w in enumerate(words):
        if i in drop or w["tr"] not in tracks:
            continue
        if owner:
            o, who = owner(w["tr"], w["s"], w["e"])
            if o > 0:
                continue  # (its own person, whatever the levels say)
            if o < 0 and who in tracks and who != w["tr"]:
                if heard_on(who, w["s"], w["e"]):
                    drop.add(i)  # (the speaker's own transcript has it)
                else:  # (only this mic's transcript caught it: the word stays, as the speaker's)
                    words[i] = dict(w, tr=who)
                    moved += 1
                continue
        for y in tracks:
            if y == w["tr"]:
                continue
            d = dom(w["tr"], y, w["s"], w["e"])
            if d is not None and d < -margin:
                if heard_on(y, w["s"], w["e"]):
                    drop.add(i)
                else:
                    kept_alone += 1
                break
    log(f"kept {len(words) - len(drop)} of {len(words)} words; {len(drop)} were the other mic's speech"
        + (f"; {kept_alone} kept although louder on another mic, as nothing was transcribed there" if kept_alone else "")
        + (f"; {moved} given to the speaker the Mute Bleed analysis found" if moved else ""))
    out = [w for i, w in enumerate(words) if i not in drop]
    if moved:
        out.sort(key=lambda w: (w["s"], w["e"]))
    return out, True


def build_tokens(items, transcripts, tl_fps, tl_start, pause_threshold=0.6, levels=None, names=(), owner=None):
    """Tokens tiling the whole managed span of the timeline, in timeline seconds.
    owner(track, s, e): who was speaking then, from the Mute Bleed analysis when there is one
    (see filter_by_levels)."""
    pause_threshold = max(0.25, float(pause_threshold))
    live = [i for i in items if i.dur > 0]
    if not live:
        return []
    a = (min(i.rec_s for i in live) - tl_start) / tl_fps
    b = (max(i.rec_s + i.dur for i in live) - tl_start) / tl_fps
    words = collect_words(items, transcripts, tl_fps, tl_start, names)
    used = False
    if levels:
        words, used = filter_by_levels(words, items, levels, tl_fps, tl_start, owner=owner)
    if not used:
        words = filter_bleed(words)
    tokens = []

    def add(kind, s, e, w=None):
        tok = {"id": len(tokens), "k": kind, "s": round(s, 4), "e": round(e, 4),
               "t": "", "tr": None, "f": False, "p": 1.0, "ref": None}
        if w is not None:
            # s/e is the span the word owns for cutting (including the short silence before it);
            # ws/we is where the word itself is heard, which is what subtitles go by
            tok.update(t=w["t"], tr=w["tr"], p=round(w["p"], 3), ref=[w["key"], w["w"]],
                       f=_norm(w["t"]) in FILLERS, ws=round(max(w["s"], s), 4), we=round(min(w["e"], e), 4))
        tokens.append(tok)

    if not words:
        add("pause", a, b)
        return tokens

    pending = None  # (start, word) waiting for its end
    prev_we = None
    for w in words:
        ws, we = max(w["s"], a), min(w["e"], b)
        if pending is None:
            if ws - a >= pause_threshold:
                add("pause", a, ws - PAD)
                start = ws - PAD
            else:
                start = a
        elif ws - prev_we >= pause_threshold:
            end = prev_we + PAD
            add("word", pending[0], end, pending[1])
            start = ws - PAD
            add("pause", end, start)
        else:
            start = max(prev_we if ws >= prev_we else ws, pending[0] + 0.001)
            add("word", pending[0], start, pending[1])
        pending = (start, w)
        prev_we = max(prev_we or we, we, start + 0.001)
    if b - prev_we >= pause_threshold:
        end = prev_we + PAD
        add("word", pending[0], end, pending[1])
        add("pause", end, b)
    else:
        add("word", pending[0], max(b, pending[0] + 0.001), pending[1])
    return tokens


def removed_intervals(tokens, removed, tl_fps, tl_start):
    """Merge removed tokens into absolute-frame intervals [(c0, c1), ...]."""
    spans = []
    for t in tokens:
        if t["id"] not in removed:
            continue
        c0 = tl_start + int(round(t["s"] * tl_fps))
        c1 = tl_start + int(round(t["e"] * tl_fps))
        if c1 <= c0:
            continue
        if spans and c0 <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], c1)
        else:
            spans.append([c0, c1])
    return [tuple(s) for s in spans]


def _subtract(x0, x1, cuts):
    out, cur = [], x0
    for c0, c1 in cuts:
        if c1 <= cur or c0 >= x1:
            continue
        if c0 > cur:
            out.append((cur, c0))
        cur = max(cur, c1)
    if cur < x1:
        out.append((cur, x1))
    return out


def ripple_cut(items, cuts, tl_fps):
    """Target snapshot after removing `cuts` (absolute frames) from every managed track."""
    target = {}
    for it in sorted(items, key=lambda i: i.rec_s):
        target.setdefault(it.key, [])
        for x0, x1 in _subtract(it.rec_s, it.rec_s + it.dur, cuts):
            shift = sum(c1 - c0 for c0, c1 in cuts if c1 <= x0)
            if it.locked:
                if shift or (x0, x1) != (it.rec_s, it.rec_s + it.dur):
                    raise LockedError(it.name)
                target[it.key].append(it.state)
                continue
            ratio = it.clip_fps / tl_fps
            s = it.s_f + int(round((x0 - it.rec_s) * ratio))
            e = it.s_f + int(round((x1 - it.rec_s) * ratio))
            if e > s:
                target[it.key].append((it.media_id, s, e, x0 - shift, x1 - x0))
    return target


# ---------------------------------------------------------------- subtitles
# Words a line shouldn't end on when it can be helped ("in the | kitchen", not "in | the kitchen").
WEAK_ENDINGS = {"a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "but", "or", "so", "if",
                "my", "your", "his", "her", "its", "our", "their", "i", "with", "from", "by", "as",
                "into", "than", "that", "this", "is", "was", "be", "were", "are", "it's", "i'm"}
# Words that naturally start a phrase: a good place for the next subtitle to begin.
PHRASE_STARTS = {"i", "you", "he", "she", "we", "they", "and", "but", "so", "because", "when", "where",
                 "which", "who", "that", "if", "then", "or", "while", "after", "before", "until", "since"}

# Words that can stand alone at the start of a sentence ("So", "Well,"...).
OPENERS = {"so", "and", "but", "well", "yes", "yeah", "no", "now", "okay", "ok", "oh", "right", "because", "also"}

# Subtitle formats: lines per subtitle and the most characters on a line.
FORMATS = {
    "1x10": {"chars": 10, "lines": 1, "max_dur": 2.0},
    "1x24": {"chars": 24, "lines": 1, "max_dur": 3.0},
    "2x42": {"chars": 42, "lines": 2, "max_dur": 6.0},
}


def subtitle_format(fmt, chars=None, lines=None):
    """The settings for a format name; "custom" is 1 or 2 lines of up to `chars` characters (4 to 80)."""
    if fmt == "custom":
        n = max(4, min(80, int(chars or 16)))
        k = 2 if int(lines or 1) >= 2 else 1
        return {"chars": n, "lines": k, "max_dur": min(6.0, 1.5 + n * k / 16)}
    return dict(FORMATS[fmt])


def _ends_sentence(word):
    return word.rstrip("\"”’)").endswith((".", "?", "!"))


def _ends_clause(word):
    return word.rstrip("\"”’)").endswith((",", ";", ":", "—", "–"))


def _wrap(words, chars, lines):
    """Split a cue's words into at most `lines` lines, balanced, preferring breaks after punctuation."""
    text = " ".join(words)
    if lines < 2 or len(text) <= chars:
        return text
    best, best_score = None, None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) > chars or len(b) > chars:
            continue
        score = abs(len(a) - len(b))
        if _ends_clause(words[i - 1]) or _ends_sentence(words[i - 1]):
            score -= 12
        if _norm(words[i - 1]) in WEAK_ENDINGS:
            score += 15
        if best_score is None or score < best_score:
            best, best_score = (a, b), score
    return "\n".join(best) if best else text


def cut_points(items, tl_fps, tl_start, same_look=None, stats=None):
    """Where the timeline cuts (timeline seconds, sorted).

    Two neighbouring clips on a track are a seam where the recording carries straight on when they
    touch, come from the same file, and the second's in point is the first's out point (to within a
    frame). Everything else is a cut. Such a seam is not a cut on a sound track (it can't be heard);
    on a picture track it's a cut only if the framing changes there (a punch-in or reframe):
    `same_look(a, b)` says whether two clips are framed the same - without it, or if it can't tell,
    the seam counts as a cut. `stats`, if given, collects how many seams were found invisible."""
    by_track = {}
    for it in items:
        if not it.locked:
            by_track.setdefault(it.key, []).append(it)
    cuts = set()
    for clips in by_track.values():
        clips.sort(key=lambda i: i.rec_s)
        for a, b in zip(clips, clips[1:]):
            touching = a.rec_s + a.dur == b.rec_s
            same_take = a.media_key == b.media_key and abs(b.s_f - a.e_f) <= 1
            if touching and same_take:
                if a.kind == "audio":
                    continue
                if same_look is not None and same_look(a, b) is True:
                    if stats is not None:
                        stats["invisible"] = stats.get("invisible", 0) + 1
                    continue
            cuts.add(a.rec_s + a.dur)
            cuts.add(b.rec_s)
    return sorted((c - tl_start) / tl_fps for c in cuts if c > tl_start)


def sentence_case(words):
    """Capitals that follow the words actually kept (copies of the word dicts are returned).

    The transcript's capitals and full stops are Whisper's, for each recording as it was
    recorded; cutting words out leaves some that no longer fit: a capital on a word whose
    sentence start was cut ("I went to the | So we left" -> "...the so we left"), or a full stop
    followed by a lowercase word whose own sentence start went. So, word by word through the
    subtitles, whoever is speaking (each mic was transcribed on its own, so a reply can come out
    lowercase after the other person's full stop): after a full stop, question or exclamation
    mark, a capital; otherwise a common word ("So", "The", "And") in lowercase. Names and "I"
    keep their capitals."""
    out, prev = [], None
    for w in words:
        t = w["t"]
        if prev is not None:
            pre, core, post = _EDGE.match(t).groups()
            if core[:1].isalpha():
                if len(core) > 1 and core.isupper() and core.lower() in COMMON and core.lower() not in ("ok",) \
                        and core.lower() not in _I_FORMS:
                    core = core.lower()  # (Whisper's shouting "HIS" for an emphasised word)
                if _ends_sentence(prev["t"]):
                    if core[0].islower():
                        core = core[0].upper() + core[1:]
                elif core[0].isupper() and core.lower() in COMMON and core.lower() not in _I_FORMS \
                        and (len(core) == 1 or not core[1:].isupper()):
                    core = core[0].lower() + core[1:]
                t = pre + core + post
        out.append(dict(w, t=t) if t != w["t"] else w)
        prev = w
    return out


def build_cues(tokens, fmt="1x10", chars=None, fps=None, lines=None, drop_fillers=True, pause_split=0.6,
               last_hold=0.6, cuts=None, lead_in=1.0):
    """Subtitle cues [{"s", "e", "text"}] (timeline seconds) from transcript tokens.

    A cue never spans a change of speaker or a real pause, keeps to the format's line length
    (a single word longer than that gets a cue of its own) and duration, ends at a sentence end
    where it can, and avoids ending on words like "the" or "and" by carrying them over.

    There are no gaps: each subtitle stays up until the next one starts. With `fps`, every
    boundary is put on a frame, so adjacent subtitles meet exactly on the timeline.
    """
    st = subtitle_format(fmt, chars, lines)
    limit = st["chars"] * st["lines"]

    # 1. phrases: runs of words with no change of speaker, no real pause, no sentence end and no
    # cut inside (a subtitle never has words from both sides of a cut)
    cut_ts = sorted(cuts or [])  # (not `cuts`: that name is the line breaks further down)
    heard = lambda w, k: w.get("w" + k, w[k])

    def cut_between(a, b):
        ma, mb = (heard(a, "s") + heard(a, "e")) / 2, (heard(b, "s") + heard(b, "e")) / 2
        i = bisect.bisect_right(cut_ts, ma)
        return i < len(cut_ts) and cut_ts[i] <= mb

    # the capitals follow the words actually kept (cuts and dropped fillers change sentences)
    kept = [t for t in tokens if t["k"] == "word" and t["t"].strip() and not (drop_fillers and t.get("f"))]
    cased = {id(a): b for a, b in zip(kept, sentence_case(kept))}
    tokens = [cased.get(id(t), t) for t in tokens]

    phrases, cur = [], []
    for t in tokens:
        if t["k"] == "pause":
            if t["e"] - t["s"] >= pause_split and cur:
                phrases.append(cur)
                cur = []
            continue
        if t["k"] != "word" or not t["t"].strip():
            if cur:
                phrases.append(cur)
                cur = []
            continue
        if drop_fillers and t.get("f"):
            continue
        if cur and (t.get("tr") != cur[-1].get("tr") or cut_between(cur[-1], t)):
            phrases.append(cur)
            cur = []
        cur.append(t)
        # a subtitle always ends at a full stop, and at a comma, semicolon, colon or dash too:
        # "so, you know" is "so," then "you know", never "so, you" then "know"
        if _ends_sentence(t["t"]) or _ends_clause(t["t"]):
            phrases.append(cur)
            cur = []
    if cur:
        phrases.append(cur)

    # 2. break each phrase into subtitles, choosing all its breaks together (like typesetting)
    def fits(ws):
        text = " ".join(w["t"] for w in ws)
        if len(ws) == 1:
            return True  # a word longer than the limit still has to go somewhere
        if st["lines"] == 1:
            return len(text) <= st["chars"]
        return len(text) <= limit and all(len(x) <= st["chars"]
                                          for x in _wrap([w["t"] for w in ws], st["chars"], st["lines"]).split("\n"))

    def cost(ws, last, nxt, first):
        text = " ".join(w["t"] for w in ws)
        c = (limit - len(text)) ** 2 / max(1, 2 * limit)  # prefer well-filled, even subtitles
        c += 6                                             # and fewer of them
        if nxt is not None and _norm(nxt["t"]) in PHRASE_STARTS:
            c -= 5                                         # break just before "I", "and", "when"...
        lone = len(ws) == 1 and (_norm(ws[0]["t"]) in OPENERS or _ends_clause(ws[0]["t"]))
        if len(ws) == 1 and not last and not (first and lone) and len(text) < st["chars"] * 0.5:
            c += 25                                     # a stranded single short word (a lone
                                                        # "So" opening a sentence is fine)
        end = ws[-1]["t"]
        if not last:
            lone_opener = first and len(ws) == 1 and (_norm(end) in OPENERS or _ends_clause(end))
            if _norm(end) in WEAK_ENDINGS and not lone_opener:  # a lone "So" opening a sentence is fine
                c += 60                                 # "...in the" | "kitchen"
            if _ends_clause(end):
                c -= 8                                  # a comma is a natural break
        dur = ws[-1]["e"] - ws[0]["s"]
        if dur > st["max_dur"]:
            c += (dur - st["max_dur"]) * 20
        return c

    groups = []
    for ph in phrases:
        n = len(ph)
        best = [0.0] + [float("inf")] * n
        back = [0] * (n + 1)
        for j in range(1, n + 1):
            for i in range(j - 1, -1, -1):
                ws = ph[i:j]
                if not fits(ws):
                    break  # longer runs won't fit either
                c = best[i] + cost(ws, j == n, ph[j] if j < n else None, i == 0)
                if c < best[j]:
                    best[j], back[j] = c, i
        cuts, j = [], n
        while j > 0:
            cuts.append((back[j], j))
            j = back[j]
        for i, j in reversed(cuts):
            groups.append(ph[i:j])

    snap = (lambda x: round(x * fps) / fps) if fps else (lambda x: x)
    # a subtitle comes up on the frame its first word's sound begins in, never a frame late
    snap_start = (lambda x: math.floor(x * fps + 1e-6) / fps) if fps else (lambda x: x)
    # a subtitle comes up when its first word is heard (not during the silence before it); the
    # one before stays up through the pause, filling the gap forwards
    cues = [{"s": snap_start(heard(g[0], "s")), "e": None, "text": _wrap([w["t"] for w in g], st["chars"], st["lines"])}
            for g in groups]
    # ...except at a cut: there the subtitle changes with the picture. If speech starts within
    # `lead_in` after a cut (and nothing is said in between), the subtitle comes up on the cut; if it
    # starts a frame or two *before* a cut, it comes up on the cut too (a 1-2 frame offset beside a
    # picture change looks like a mistake).
    if cut_ts and fps:
        f = 1.0 / fps
        for i, (c, g) in enumerate(zip(cues, groups)):
            prev_end = heard(groups[i - 1][-1], "e") if i else 0.0
            lo, hi = max(prev_end - 1e-6, c["s"] - lead_in), c["s"] + 2 * f + 1e-6
            j = bisect.bisect_right(cut_ts, hi) - 1
            if j >= 0 and cut_ts[j] >= lo and cut_ts[j] < heard(g[-1], "e"):
                c["s"] = round(cut_ts[j] * fps) / fps
    # the words always stay in the transcript's order; a subtitle whose first word's timing comes
    # out before the one before it (overlapping speakers, or a word the alignment mistimed) starts
    # a frame after that one instead, if it can, and otherwise joins it (merged below)
    step = 1.0 / fps if fps else 0.04
    for i in range(1, len(cues)):
        if cues[i]["s"] <= cues[i - 1]["s"]:
            later = cues[i - 1]["s"] + step
            if later < heard(groups[i][-1], "e"):
                cues[i]["s"] = round(later * fps) / fps if fps else later
    for i, c in enumerate(cues):
        if i + 1 < len(cues):
            c["e"] = cues[i + 1]["s"]  # no gap: up until the next subtitle starts
        else:
            c["e"] = snap(max(heard(groups[i][-1], "e") + 0.15, c["s"] + last_hold))
            k = bisect.bisect_right(cut_ts, heard(groups[i][-1], "e"))
            if fps and k < len(cut_ts) and cut_ts[k] < c["e"]:
                c["e"] = round(cut_ts[k] * fps) / fps  # the last one ends at a cut rather than run past it
    # two subtitles starting on the same frame: the first would be empty, so merge it forward
    merged = []
    for c in cues:
        if merged and c["s"] <= merged[-1]["s"]:
            merged[-1]["text"] += " " + c["text"]
            merged[-1]["e"] = max(c["e"], merged[-1]["e"])
        else:
            merged.append(c)
    # every subtitle on screen for at least a frame (the last one, cut short at a cut, could be none)
    for i, c in enumerate(merged):
        if c["e"] <= c["s"] + 1e-6:
            c["e"] = c["s"] + step
            if i + 1 < len(merged) and merged[i + 1]["s"] < c["e"]:
                c["e"] = merged[i + 1]["s"]
    merged = [c for c in merged if c["e"] > c["s"] + 1e-6]
    return merged


def srt(cues):
    def ts(t):
        ms = int(round(max(0.0, t) * 1000))
        h, ms = divmod(ms, 3600000)
        m, ms = divmod(ms, 60000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    out = []
    for n, c in enumerate(cues, 1):
        out.append(f"{n}\n{ts(c['s'])} --> {ts(c['e'])}\n{c['text']}\n")
    return "\n".join(out)


def owner_from_muted(muted, hop=0.05, sure=0.6, clear=0.2):
    """owner(track, s, e) for build_tokens from the Mute Bleed analysis: muted {track: bool array
    on a hop grid in timeline seconds, True where that mic is switched off as bleed}."""
    def owner(x, s, e):
        a, b = int(max(0, s) / hop), int(math.ceil(max(s, e) / hop))
        b = max(b, a + 1)
        fr = {t: float(m[a:b].mean()) if b <= len(m) else None for t, m in muted.items()}
        if fr.get(x) is None:
            return 0, None
        others = {t: f for t, f in fr.items() if t != x and f is not None}
        if not others:
            return 0, None
        if fr[x] >= sure:
            who = min(others, key=others.get)
            return (-1, who) if others[who] <= 1 - sure else (0, None)
        if fr[x] <= clear and all(f >= sure for f in others.values()):
            return 1, x
        return 0, None
    return owner


def owner_from_speaking(speaking, hop=0.05, on=0.5, off=0.2):
    """owner(track, s, e) for build_tokens: speaking {track: bool array on a hop grid in timeline
    seconds, True where that mic has its own person's voice}: from the Mute Bleed analysis (sound
    on the mic that isn't muted as bleed), and/or the timeline itself (a piece switched off isn't
    speaking). A mic that's silent then isn't speaking either (a gate, or nothing said)."""
    def owner(x, s, e):
        a = int(max(0, s) / hop)
        b = max(a + 1, int(math.ceil(max(s, e) / hop)))
        fr = {t: float(m[a:b].mean()) for t, m in speaking.items() if b <= len(m)}
        if x not in fr:
            return 0, None
        others = {t: f for t, f in fr.items() if t != x}
        if not others:
            return 0, None
        best = max(others, key=others.get)
        if fr[x] >= on and others[best] <= off:
            return 1, x
        if fr[x] <= off and others[best] >= on:
            return -1, best
        return 0, None
    return owner
