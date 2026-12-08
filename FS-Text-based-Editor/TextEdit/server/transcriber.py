"""Word-level transcription with faster-whisper, cached per source file."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import re
import time
import threading

HOME = os.path.join(os.path.expanduser("~"), ".resolve-text-edit")
CACHE = os.path.join(HOME, "cache")
os.makedirs(CACHE, exist_ok=True)

CACHE_VERSION = 2
_models = {}
_model_lock = threading.Lock()


_ids = {}  # (path, size, modified) -> content id
_ids_lock = threading.Lock()
SAMPLE = 1 << 20  # bytes read from the start, middle and end of a recording


def content_id(path):
    """What a recording is, whichever drive or computer it's on: its size and a fingerprint of
    its content (the first, middle and last megabyte), not where it lives. So a transcript or an
    analysis is found again after the media is moved, copied to another drive, or opened on
    another computer. Raises OSError when the file can't be read."""
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    with _ids_lock:
        hit = _ids.get(key)
    if hit:
        return hit
    h = hashlib.sha1(f"{st.st_size}|".encode())
    with open(path, "rb") as f:
        for at in sorted({0, max(0, st.st_size // 2 - SAMPLE // 2), max(0, st.st_size - SAMPLE)}):
            f.seek(at)
            h.update(f.read(SAMPLE))
    cid = h.hexdigest()[:24]
    with _ids_lock:
        _ids[key] = cid
    return cid


def _old_cache_path(path):
    """Where versions before 2.37 kept a recording's transcript: by its path and modified time."""
    try:
        st = os.stat(path)
        key = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        key = path
    return os.path.join(CACHE, hashlib.sha1(key.encode("utf-8")).hexdigest() + ".json")


def _cache_path(path):
    """A recording's transcript file, by what the recording is (content_id). One kept the old way
    (by path) is moved over the first time it's looked up."""
    try:
        cid = content_id(path)
    except OSError:
        return _old_cache_path(path)
    new = os.path.join(CACHE, f"c-{cid}.json")
    if not os.path.exists(new):
        old = _old_cache_path(path)
        for ext in (".json", ".lvl.json"):
            src, dst = old[:-5] + ext, new[:-5] + ext
            if os.path.exists(src) and not os.path.exists(dst):
                try:
                    shutil.copy2(src, dst)
                    os.remove(src)
                except OSError:
                    pass
    return new


_memo = {}  # cache file -> (modified time, parsed content): reloads happen several times a minute
_memo_lock = threading.Lock()


def _read_json(p):
    try:
        mtime = os.stat(p).st_mtime_ns
    except OSError:
        return None
    with _memo_lock:
        hit = _memo.get(p)
        if hit and hit[0] == mtime:
            return hit[1]
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    with _memo_lock:
        _memo[p] = (mtime, data)
    return data


def load(path):
    """The cached transcript for a source file. Callers get a copy, so they can't change the cache."""
    import copy
    data = _read_json(_cache_path(path))
    if data is None:
        return None
    data = copy.deepcopy(data)
    # version 1 had no per-word loudness, which multi-mic filtering needs
    return data if data.get("v", 1) >= CACHE_VERSION else None


def save(path, data):
    tmp = _cache_path(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, _cache_path(path))


# ---- mic levels: a loudness envelope per source file, used to tell speech from bleed ----
LEVEL_HOP = 0.05  # seconds per level value


def _level_path(path):
    return _cache_path(path)[:-5] + ".lvl.json"


def levels_from_audio(audio, sr=16000):
    """dB per 50 ms of mono audio, packed as base64 bytes (value = dB + 100, 0..100)."""
    import base64
    import numpy as np
    hop = int(sr * LEVEL_HOP)
    n = len(audio) // hop
    if n == 0:
        return {"v": 1, "hop": LEVEL_HOP, "db": ""}
    frames = np.asarray(audio[: n * hop], dtype=np.float32).reshape(n, hop)
    rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    db = np.clip(20 * np.log10(rms + 1e-9) + 100, 0, 100).astype(np.uint8)
    vox = voicing_from_audio(audio, sr)[:n]
    return {"v": 2, "hop": LEVEL_HOP, "db": base64.b64encode(db.tobytes()).decode("ascii"),
            "vox": base64.b64encode(vox.tobytes()).decode("ascii")}


def voicing_from_audio(audio, sr=16000):
    """How pitched the sound is, every 50 ms (0-100). A voice - speech, a laugh, an "um", a
    reaction - has a pitch: its waveform repeats every 2.5-12.5 ms (80-400 Hz). A breath, rustle
    or room noise doesn't. Measured as the strongest repeat (autocorrelation) at those lags,
    against the sound's own energy."""
    import numpy as np
    hop, win = int(sr * LEVEL_HOP), 1024
    x = np.asarray(audio, dtype=np.float32)
    n = len(x) // hop
    out = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return out
    x = np.concatenate([x, np.zeros(win, dtype=np.float32)])
    lo, hi = sr // 400, sr // 80          # lags for 400 Hz down to 80 Hz
    w = np.hanning(win).astype(np.float32)
    for c0 in range(0, n, 2000):          # in chunks, to keep memory small on long recordings
        idx = np.arange(c0, min(n, c0 + 2000))
        frames = np.stack([x[i * hop:i * hop + win] for i in idx]) * w
        spec = np.fft.rfft(frames, n=2 * win)
        ac = np.fft.irfft(np.abs(spec) ** 2, n=2 * win)[:, :hi + 1]
        energy = ac[:, 0]
        peak = ac[:, lo:hi + 1].max(axis=1)
        score = np.where(energy > 1e-6, peak / np.maximum(energy, 1e-12), 0.0)
        out[idx] = np.clip(score * 100, 0, 100).astype(np.uint8)
    return out


def save_levels(path, data):
    tmp = _level_path(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, _level_path(path))


_levels_memo = {}


def load_levels(path):
    """{"hop": seconds, "db": [dB, ...]} or None. Decoded once per file version."""
    import base64
    p = _level_path(path)
    data = _read_json(p)
    if data is None:
        return None
    with _memo_lock:
        version = _memo.get(p, (None,))[0]
    hit = _levels_memo.get(p)
    if hit and hit[0] == version:
        return hit[1]
    try:
        decoded = {"hop": data["hop"], "db": [b - 100 for b in base64.b64decode(data["db"])]}
        if data.get("vox"):  # how pitched the sound is (recordings analysed before this lack it)
            decoded["vox"] = list(base64.b64decode(data["vox"]))
    except (ValueError, KeyError, TypeError):
        return None
    _levels_memo[p] = (version, decoded)  # one entry per file: replaced, never piles up
    return decoded


def ensure_voicing(path):
    """Add the pitch readings to a recording analysed before they existed (decodes it once)."""
    lv = load_levels(path)
    if lv is not None and lv.get("vox"):
        return True
    if not os.path.exists(path):
        return False
    save_levels(path, levels_from_audio(decode_pcm(path)))
    return True


def analyse_levels(path, progress=lambda f: None):
    """Levels only, for files transcribed before levels existed. Much faster than transcribing."""
    from faster_whisper import decode_audio
    progress(0.1)
    audio = decode_audio(path, sampling_rate=16000)
    progress(0.8)
    save_levels(path, levels_from_audio(audio))
    progress(1.0)


# ---- sharper word timing: Whisper knows *what* was said far better than exactly *when* ----
REFINE_HOP = 0.01      # measure the sound every 10 ms
REFINE_REACH = 0.25    # look up to this far either side of Whisper's boundary
REFINE_VERSION = 1


def decode_pcm(path, rate=16000):
    """Mono float samples of a file's audio, in memory only (nothing is written)."""
    import av
    import numpy as np
    chunks = []
    with av.open(path) as c:
        st = next((s for s in c.streams if s.type == "audio"), None)
        if st is None:
            return np.zeros(0, dtype=np.float32)
        rs = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for frame in c.decode(st):
            for r in rs.resample(frame):
                chunks.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None):
            chunks.append(r.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def refine_words(words, audio, rate=16000):
    """Move each word's start and end to where its sound actually begins and ends.

    For each word: find its loudest moment, set a threshold well below that (soft consonants
    count) but above the room, then grow outwards from inside the word while the sound stays
    above it, up to REFINE_REACH beyond Whisper's boundary. Only sound continuous with the word
    counts, so the other speaker's bleed just before or after isn't taken for it. Words stay in
    order and never overlap. Returns how many words moved.
    """
    import numpy as np
    hop = int(rate * REFINE_HOP)
    n = len(audio) // hop
    if n < 10 or not words:
        return 0
    fr = audio[: n * hop].astype(np.float64).reshape(n, hop)
    db = 10 * np.log10(np.mean(fr * fr, axis=1) + 1e-12)
    reach = int(REFINE_REACH / REFINE_HOP)
    # A quiet stretch can be inside a word (the stop in "matter", a pause between syllables), or be
    # the gap before a separate sound (the other speaker's bleed). In the middle half of Whisper's
    # span for the word, gaps up to 100 ms are bridged; elsewhere only 40 ms. (Measured on test
    # speech with known timings: 88% of word starts land within a frame, against about a third
    # with Whisper's timings alone.)
    def bridge(j, a, b):
        return 10 if a + (b - a) // 4 <= j <= b - (b - a) // 4 else 4

    moved = 0
    starts = [w["s"] for w in words]
    for i, w in enumerate(words):
        a, b = int(w["s"] / REFINE_HOP), int(np.ceil(w["e"] / REFINE_HOP))
        prev_end = int(np.ceil(words[i - 1]["e"] / REFINE_HOP)) if i else 0
        nxt = int(starts[i + 1] / REFINE_HOP) if i + 1 < len(words) else n
        a, b = max(0, min(max(a, prev_end), n - 1)), max(1, min(b, n))
        if b <= a:
            continue
        # anchor on the word's loudest moment: reliably inside the word itself, unlike Whisper's
        # boundaries, which can sit in a pause full of the other speaker's bleed
        # (searched in the middle of Whisper's span: its edges can run into the neighbouring words)
        trim = int((b - a) * 0.2)
        ca, cb = a + trim, min(b - trim, nxt) if min(b - trim, nxt) > a + trim else b
        core = ca + int(np.argmax(db[ca:cb]))
        peak = float(db[core])
        lo, hi = max(0, a - 100), min(n, b + 100)
        floor = float(np.percentile(db[lo:hi], 10))
        if peak - floor < 10:
            continue  # no clear sound to go by: keep Whisper's timing
        thr = max(peak - 22.0, floor + 8.0)
        # grow back from the core while the word's sound continues
        limit = max(prev_end, a - reach, 0)
        k, j = core, core
        while j - 1 >= limit and core - (j - 1) <= (b - a) + reach:
            j -= 1
            if db[j] >= thr:
                k = j
            elif k - j > bridge(j, a, b):
                break
        # and forward
        end_limit = min(nxt, b + reach, n) - 1
        m, j = core, core
        while j + 1 <= end_limit:
            j += 1
            if db[j] >= thr:
                m = j
            elif j - m > bridge(j, a, b):
                break
        s_new, e_new = round(k * REFINE_HOP, 3), round((m + 1) * REFINE_HOP, 3)
        if e_new - s_new < 0.04:
            continue
        # a result that disagrees wildly with Whisper (far shorter, or mostly outside its span) has
        # probably locked onto a neighbouring word: keep Whisper's timing instead
        span = w["e"] - w["s"]
        overlap = min(e_new, w["e"]) - max(s_new, w["s"])
        if (e_new - s_new) < 0.3 * span or overlap <= 0.01 * (e_new - s_new):
            continue
        if abs(s_new - w["s"]) > 1e-3 or abs(e_new - w["e"]) > 1e-3:
            w.setdefault("s0", w["s"])
            w.setdefault("e0", w["e"])
            w["s"], w["e"] = s_new, e_new
            moved += 1
    return moved


def refine_file(path, progress=lambda f: None):
    """Sharpen the word timings of an existing transcript (no re-transcribing, nothing copied)."""
    data = load(path)
    if data is None:
        return 0
    progress(0.1)
    audio = decode_pcm(path)
    progress(0.7)
    t = data.get("timings")
    if t and t.get("sharpen") and len(t["sharpen"]) == len(data["words"]):
        for w, (s0, e0) in zip(data["words"], t["sharpen"]):  # sharpen from the sharpened baseline
            w["s"], w["e"] = s0, e0
    moved = refine_words(data["words"], audio)
    data["refined"] = REFINE_VERSION
    if t is not None:
        t["sharpen"] = [[w["s"], w["e"]] for w in data["words"]]
        active = data.get("active_timing")
        if active in t and active != "sharpen" and len(t[active]) == len(data["words"]):
            for w, (s0, e0) in zip(data["words"], t[active]):  # an alignment in use stays in use
                w["s"], w["e"] = s0, e0
    save(path, data)
    progress(1.0)
    return moved


def _timings(data):
    """The word timings stored per method ("sharpen", "align", "mms"), so switching between
    methods is instant. Older transcripts are given this on first use."""
    t = data.setdefault("timings", {})
    if "sharpen" not in t and not data.get("aligned"):
        t["sharpen"] = [[w["s"], w["e"]] for w in data["words"]]
    elif "align" not in t and data.get("aligned") and data.get("aligned") != -1 and "sharpen" not in t:
        # aligned by an earlier version: its times are the English model's; the sharpened ones are
        # rebuilt when needed (see align_file)
        t["align"] = [[w["s"], w["e"]] for w in data["words"]]
    return t


def use_timing(path, method):
    """Put a recording's stored timings for `method` in place. False if it has none yet."""
    data = load(path)
    if data is None:
        return False
    t = _timings(data)
    times = t.get(method)
    if times is None or len(times) != len(data["words"]):
        return False
    if data.get("active_timing") != method:
        for w, (s0, e0) in zip(data["words"], times):
            w["s"], w["e"] = s0, e0
        data["active_timing"] = method
        save(path, data)
    return True


def align_file(path, progress=lambda f: None, method="align"):
    """Re-time a recording's words with an alignment model ("align": English, "mms": multilingual).
    Every model starts from the same sharpened timings, and each one's result is stored, so they
    can be compared by switching. Returns (words aligned, "GPU"/"CPU", agreement) or (0, None, None)
    when the model doesn't apply (the English one on other languages)."""
    import align
    data = load(path)
    if data is None:
        return 0, None, None
    m = align.MODELS[method]
    t = _timings(data)
    if m["languages"] and (data.get("language") or "en") not in m["languages"]:
        if method == "align":
            data["aligned"] = -1  # not English: the English model can't help; sharpened timing stays
        t[method] = t.get("sharpen") or [[w["s"], w["e"]] for w in data["words"]]
        save(path, data)
        return 0, None, None
    device = align.load(progress=lambda f: progress(0.25 * f), name=method, report=REPORT)
    audio = decode_pcm(path)
    if "sharpen" not in t:  # aligned by an earlier version: rebuild the sharpened starting point
        for w in data["words"]:
            w["s"], w["e"] = w.get("s0", w["s"]), w.get("e0", w["e"])
        refine_words(data["words"], audio)
        t["sharpen"] = [[w["s"], w["e"]] for w in data["words"]]
    for w, (s0, e0) in zip(data["words"], t["sharpen"]):  # every model starts from the same place
        w["s"], w["e"] = s0, e0
        w.pop("al", None)
    n = align.align_words(data["words"], audio, progress=lambda f: progress(0.25 + 0.75 * f), name=method)
    t[method] = [[w["s"], w["e"]] for w in data["words"]]
    data["active_timing"] = method
    if method == "align":
        data["aligned"] = align.ALIGN_VERSION
    # how far apart the two models put word starts, when both have run: a quick comparison
    agreement = None
    other = "mms" if method == "align" else "align"
    if other in t and len(t[other]) == len(t[method]):
        d = sorted(abs(a[0] - b[0]) for a, b in zip(t[method], t[other]))
        if d:
            agreement = {"median_ms": round(1000 * d[len(d) // 2], 1),
                         "within_frame": round(sum(1 for x in d if x <= 1 / 24) / len(d), 3),
                         "over_100ms": round(sum(1 for x in d if x > 0.1) / len(d), 3)}
    save(path, data)
    return n, device, agreement


def correct(path, word_index, text):
    data = load(path)
    if data is None:
        return False
    data.setdefault("overrides", {})[str(word_index)] = text
    save(path, data)
    return True


# Where a running job's "what's happening" note goes (set by the helper; e.g. download progress)
REPORT = lambda text: None  # noqa: E731

WHISPER_MB = {"tiny": 75, "base": 145, "small": 485, "medium": 1530, "large-v3": 3090, "large-v3-turbo": 1620,
              "nyrahealth/faster_CrisperWhisper": 3090}
# CrisperWhisper: Whisper Large v3 retrained to write down exactly what was said (fillers,
# repetitions, false starts), mainly in English. Its publisher's version for faster-whisper, the
# engine used here. Licence: CC-BY-NC 4.0, non-commercial use only.
CRISPER = "nyrahealth/faster_CrisperWhisper"


def _model(name, device="auto"):
    key = (name, device)
    with _model_lock:
        if key not in _models:
            if device != "cpu":  # NVIDIA's complete libraries first, before Whisper's engine loads any
                try:
                    import gpu_libs
                    gpu_libs.prepare(log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
                except Exception:
                    pass
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise RuntimeError("faster-whisper isn't installed. Run the install script first.")
            compute = "int8" if device == "cpu" else "default"
            try:  # on disk already: load it with no check online (a slow connection could hang that)
                _models[key] = WhisperModel(name, device=device, compute_type=compute, local_files_only=True)
            except Exception as e:
                msg = str(e).lower()
                not_downloaded = "EntryNotFound" in type(e).__name__ or isinstance(e, FileNotFoundError) or \
                    any(k in msg for k in ("local_files_only", "local files", "cannot find", "snapshot", "not found in cache"))
                if not not_downloaded:
                    raise  # something other than "not downloaded yet" (a GPU problem, say): handled as before
                import downloads
                from faster_whisper.utils import download_model
                try:
                    from faster_whisper.utils import _MODELS
                    repo = _MODELS.get(name, name)
                except ImportError:
                    repo = name
                where = downloads.fetch(repo, lambda: download_model(name), f"the {name} transcription model",
                                        REPORT, WHISPER_MB.get(name))
                _models[key] = WhisperModel(where or name, device=device, compute_type=compute)
        return _models[key]


# Whisper doesn't follow instructions; it continues text, copying the style of what it's given as
# context. Given none, it sometimes writes everything in lowercase with no punctuation. So each
# stretch of audio gets a short, ordinary sentence in the transcript's language, written properly
# (capitals, punctuation, "I"), plus your names and terms. Kept short and neutral on purpose: Whisper
# can echo its context into silence, and a bland sentence does least harm if it ever does.
STYLE_VERSION = 2  # 2: the example keeps fillers
STYLE = {
    # (with fillers, so Whisper writes them down rather than tidying them away: they're what
    #  Remove filler words looks for)
    "en": "Um, hello, and welcome. I'm glad we could, uh, talk today. Isn't it great? Yes, I think so.",
    "es": "Hola, y bienvenidos. Me alegra que podamos hablar hoy. ¿Verdad? Sí, eso creo.",
    "fr": "Bonjour et bienvenue. Je suis content qu'on puisse parler aujourd'hui. N'est-ce pas ? Oui, je crois.",
    "de": "Hallo und willkommen. Ich freue mich, dass wir heute sprechen können. Nicht wahr? Ja, ich glaube schon.",
    "it": "Ciao e benvenuti. Sono contento che possiamo parlare oggi. Vero? Sì, credo di sì.",
    "pt": "Olá, e bem-vindos. Fico feliz que possamos conversar hoje. Não é? Sim, acho que sim.",
    "nl": "Hallo en welkom. Ik ben blij dat we vandaag kunnen praten. Toch? Ja, dat denk ik wel.",
    "ja": "えー、こんにちは。今日は、えっと、よろしくお願いします。そうですね、とても楽しみです。",
}


def style_prompt(language, names=()):
    """The example text Whisper gets for every stretch of audio, or None."""
    parts = []
    if language in STYLE:
        parts.append(STYLE[language])
    names = [n for n in names if n.strip()][:40]
    if names:
        parts.append(", ".join(names) + ".")
    text = " ".join(parts)
    return text[:600] or None


def _decode(path, model_name, language, progress, device, hotwords=None, names=()):
    from faster_whisper import decode_audio
    import numpy as np

    audio = decode_audio(path, sampling_rate=16000)
    save_levels(path, levels_from_audio(audio))
    model = _model(model_name, device)
    # With Language on Auto, work the language out first, so the example text is in the right one
    # (an English example for Japanese speech would pull it towards English)
    if not language:
        try:
            lang, prob, _ = model.detect_language(audio)
            if prob >= 0.5:
                language = lang
        except Exception:  # an older faster-whisper: leave it to transcribe() to detect
            pass
    opts = dict(language=language or None, word_timestamps=True, vad_filter=True,
                condition_on_previous_text=False)
    # The example text goes in as hint words: faster-whisper puts those in front of *every* stretch
    # of audio (an initial prompt would only reach the first one with this setting)
    prompt = style_prompt(language, names) or hotwords
    if prompt:
        opts["hotwords"] = prompt
    try:
        segments, info = model.transcribe(audio, **opts)
    except TypeError:  # an older faster-whisper without hint words
        opts.pop("hotwords", None)
        segments, info = model.transcribe(audio, **opts)
    words = []
    total = info.duration or 0
    for seg in segments:
        for w in seg.words or []:
            text = w.word.strip()
            if not text:
                continue
            # no space before it: Whisper is carrying on the previous word ("wishy" + "-washy")
            glued = bool(words) and not w.word[:1].isspace()
            chunk = audio[int(w.start * 16000):max(int(w.end * 16000), int(w.start * 16000) + 1)]
            rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))) if len(chunk) else 0.0
            words.append({"w": text, "s": round(w.start, 3), "e": round(w.end, 3),
                          "p": round(w.probability, 3),
                          "db": round(20 * np.log10(rms + 1e-9), 1)})
            if glued:
                words[-1]["g"] = 1
        if total:
            progress(min(1.0, seg.end / total))
    refine_words(words, audio)
    return words, info.language


RAW_EXTS = {".braw", ".r3d", ".ari", ".arx", ".crm", ".nev"}


def _explain(path, err):
    name = os.path.basename(path)
    msg = f"Couldn't transcribe {name}: {err}"
    if "metadata_errors" in str(err):
        return (f"Couldn't transcribe {name}: the installed PyAV is too new for faster-whisper. "
                "Run the install script again to fix it.")
    if os.path.splitext(path)[1].lower() in RAW_EXTS:
        msg += ". Camera-raw files can't be read outside Resolve; transcribe a proxy or an audio export instead."
    return msg


def transcribe(path, model_name="small", language=None, progress=lambda f: None, hotwords=None, names=()):
    if not os.path.exists(path):
        raise RuntimeError(f"Source file not found: {path}")
    try:
        try:
            words, lang = _decode(path, model_name, language, progress, "auto", hotwords, names)
        except Exception as e:
            msg = str(e).lower()
            if not any(k in msg for k in ("cuda", "cublas", "cudnn", "gpu")):
                raise
            # GPU present but its libraries aren't; fall back to CPU.
            progress(0.0)
            words, lang = _decode(path, model_name, language, progress, "cpu", hotwords, names)
    except RuntimeError as e:
        if "faster-whisper" in str(e):
            raise
        raise RuntimeError(_explain(path, e))
    except Exception as e:
        raise RuntimeError(_explain(path, e))
    data = {"v": CACHE_VERSION, "model": model_name, "language": lang, "words": words, "overrides": {},
            "refined": REFINE_VERSION, "styled": STYLE_VERSION}
    save(path, data)
    return data


CASELESS_SCRIPTS = ("ja", "zh", "ko", "th", "ar", "he", "hi", "fa", "ur")


def caseless(data):
    """Did this transcript come out without capitals (Whisper's lowercase, no-punctuation mode)?
    Judged on its words: almost none starting with a capital, out of a fair number."""
    if not data or (data.get("language") or "") in CASELESS_SCRIPTS:
        return False
    words = [w["w"] for w in data.get("words", []) if w.get("w", "")[:1].isalpha()]
    if len(words) < 40:
        return False
    caps = sum(1 for w in words if w[0].isupper())
    return caps / len(words) < 0.02


# ---------- speech Whisper skipped ----------
# Whisper's engine drops stretches its voice detection judges not to be speech, and Whisper itself
# can jump ahead, so a passage someone clearly spoke can be missing from the transcript. These find
# such stretches from each mic's levels (at that mic's own speaking level, not faint bleed from the
# other mic) and transcribe just them again, with the voice detection off.
GAP_MIN = 2.0       # seconds without words before a stretch is looked at
GAP_ACTIVE = 1.5    # seconds of speech-level sound in it before it counts as missed


def speaking_level(data, levels, only=None):
    """A mic's own speaking level and room noise (dB), from its levels inside its confident words;
    None if they can't be told apart. `only`: just these words (by index) - the ones spoken into
    this mic; a mic whose speaker mostly listens otherwise "speaks" at the other person's bleed level."""
    import numpy as np
    if not data or not levels or len(data.get("words", [])) < 20:
        return None
    hop, db = levels["hop"], np.asarray(levels["db"], dtype=np.float32)
    if len(db) < 40:
        return None
    inside = np.zeros(len(db), dtype=bool)
    for i, w in enumerate(data["words"]):
        if w.get("p", 1.0) >= 0.5 and (only is None or i in only):
            inside[int(w["s"] / hop):int(w["e"] / hop) + 1] = True
    if inside.sum() < 20:
        return None
    speak, floor = float(np.median(db[inside])), float(np.percentile(db, 10))
    return None if speak - floor < 10 else (speak, floor)


def level_over(levels, s, e):
    """Mean level (dB) of a recording over a stretch of it (source seconds), or None."""
    import numpy as np
    if not levels:
        return None
    hop = levels["hop"]
    seg = np.asarray(levels["db"][int(s / hop):max(int(e / hop), int(s / hop) + 1)], dtype=np.float32)
    return float(seg.mean()) if len(seg) else None


def missed_speech(data, levels, min_gap=GAP_MIN, min_active=GAP_ACTIVE, only=None):
    """Stretches of a recording (source seconds, [(start, end, how loud vs its usual speaking
    level, dB)]) where its mic shows speech at its usual speaking level but nothing was
    transcribed. Stretches already tried are left out. (The relative loudness lets a stretch heard
    on two mics go to the speaker's: near its usual level, where the other mic is far below its own.)"""
    import numpy as np
    lv = speaking_level(data, levels, only)
    if lv is None:
        return []                                   # can't tell speech from noise on this mic
    speak, floor = lv
    hop, db = levels["hop"], np.asarray(levels["db"], dtype=np.float32)
    words = sorted(data["words"], key=lambda w: w["s"])
    thr = max(floor + 0.5 * (speak - floor), speak - 12.0)   # its own speech, not faint bleed
    active = db >= thr
    tried = [tuple(x) for x in data.get("gaps_tried", [])]
    out = []
    edges = [(0.0, words[0]["s"])] + [(a["e"], b["s"]) for a, b in zip(words, words[1:])] + \
        [(words[-1]["e"], len(db) * hop)]
    for a, b in edges:
        if b - a < min_gap:
            continue
        i0, i1 = int(a / hop) + 1, int(b / hop)
        seg = active[i0:i1]
        if seg.sum() * hop < min_active:
            continue
        on = np.flatnonzero(seg)
        s0, e0 = (i0 + on[0]) * hop - 0.2, (i0 + on[-1] + 1) * hop + 0.2
        s0, e0 = max(a, s0), min(b, e0)
        if any(abs(s0 - x) < 0.5 and abs(e0 - y) < 0.5 for x, y in tried):
            continue
        out.append((round(float(s0), 2), round(float(e0), 2), round(float(db[i0:i1][seg].mean()) - speak, 1)))
    return out


# What Whisper tends to invent over sound that isn't speech (from the subtitled videos it learned
# from). A stretch whose whole text is one of these is taken as invented, and left out.
STOCK_PHRASES = {
    "thank you", "thank you very much", "thanks for watching", "thank you for watching", "thanks",
    "please subscribe", "subscribe", "like and subscribe", "bye", "bye bye", "you", "so", "okay", "oh",
    "subtitles by the amara.org community", "transcription by castingwords", "music", "applause", "laughter",
    "ご視聴ありがとうございました", "ありがとうございました", "おやすみなさい", "チャンネル登録をお願いします",
}
CAREFUL_MIN_P = 0.45  # a stretch whose words Whisper is on average less sure of than this is left out


def _invented(words):
    """Does a stretch's text look invented: a stock phrase, or words Whisper isn't sure of?"""
    if not words:
        return False
    text = re.sub(r"[^\w\s']", "", " ".join(w["w"] for w in words).lower()).strip()
    text = re.sub(r"\s+", " ", text)
    if text in STOCK_PHRASES or text.replace(" ", "") in STOCK_PHRASES:
        return True
    return sum(w.get("p", 1.0) for w in words) / len(words) < CAREFUL_MIN_P


def fill_gaps(path, spans, model_name="large-v3-turbo", language=None, names=(), progress=lambda f: None,
              careful=False):
    """Transcribe the given stretches of a recording again, each on its own and with the voice
    detection off, and merge the words found into its transcript. Corrections stay with their
    words. Returns how many words were added. careful: running by itself after a transcription, a
    stretch whose words look invented (a stock phrase, or words Whisper isn't sure of) is left
    out; done by hand, only a stretch that's nothing but a stock phrase."""
    import numpy as np
    data = load(path)
    if data is None or not spans:
        return 0
    audio = decode_pcm(path)
    dur = len(audio) / 16000
    try:
        model = _model(model_name, "auto")
    except Exception:
        model = _model(model_name, "cpu")
    lang = data.get("language") or language or None
    prompt = style_prompt(lang, names)
    old = data["words"]
    taken = sorted((w["s"], w["e"]) for w in old)
    new, rejected = [], []
    for k, (a, b) in enumerate(spans):
        a0, b0 = max(0.0, a - 0.4), min(dur, b + 0.4)
        chunk = audio[int(a0 * 16000):int(b0 * 16000)]
        opts = dict(language=lang, word_timestamps=True, vad_filter=False, condition_on_previous_text=False)
        if prompt:
            opts["hotwords"] = prompt
        try:
            segs, _ = model.transcribe(chunk, **opts)
        except TypeError:
            opts.pop("hotwords", None)
            segs, _ = model.transcribe(chunk, **opts)
        found = []
        for seg in segs:
            for w in seg.words or []:
                text = w.word.strip()
                if not text:
                    continue
                s, e = a0 + w.start, a0 + w.end
                if e < a - 0.25 or s > b + 0.25:
                    continue
                if any(min(e, y) - max(s, x) > 0.5 * (e - s) for x, y in taken):
                    continue  # already in the transcript
                glued = bool(found) and not w.word[:1].isspace()
                c = audio[int(s * 16000):max(int(e * 16000), int(s * 16000) + 1)]
                rms = float(np.sqrt(np.mean(np.square(c, dtype=np.float64)))) if len(c) else 0.0
                found.append({"w": text, "s": round(s, 3), "e": round(e, 3), "p": round(w.probability, 3),
                              "db": round(20 * np.log10(rms + 1e-9), 1), "filled": 1})
                if glued:
                    found[-1]["g"] = 1
        if found and (_invented(found) if careful else
                      re.sub(r"[^\w\s']", "", " ".join(w["w"] for w in found).lower()).strip() in STOCK_PHRASES):
            print(time.strftime("%H:%M:%S"), f"[missed] {os.path.basename(path)} {a:.1f}-{b:.1f} s: left out "
                  f"“{' '.join(w['w'] for w in found)[:60]}” (looks invented)"
                  + ("; still marked in red, to check by hand" if careful else ""), flush=True)
            if careful:
                rejected.append((a, b))
            found = []
        refine_words(found, audio)
        new += found
        progress((k + 1) / len(spans))
    # done: every stretch, except one careful mode left out - that stays marked in red, so you can
    # listen and decide (by hand, doubtful words are kept). A stretch where Whisper found nothing at
    # all is done too: trying again would find nothing again.
    data.setdefault("gaps_tried", []).extend([list(x) for x in spans if tuple(x) not in rejected])
    # (doubted by the automatic pass: it won't retry these by itself; a request by hand still can)
    data.setdefault("gaps_doubted", []).extend([list(x) for x in rejected])
    if new:
        # merged in time order; each old word's index changes, so corrections are moved with them
        order = sorted([(w["s"], 0, i) for i, w in enumerate(old)] + [(w["s"], 1, j) for j, w in enumerate(new)])
        merged, where = [], {}
        for _, src, i in order:
            if src == 0:
                where[i] = len(merged)
                merged.append(old[i])
            else:
                merged.append(new[i])
        data["overrides"] = {str(where[int(k)]): v for k, v in data.get("overrides", {}).items()
                             if k.isdigit() and int(k) in where}
        t = data.get("timings") or {}
        sharp = t.get("sharpen") if t.get("sharpen") and len(t["sharpen"]) == len(old) else None
        base = [None] * len(merged)
        for i, j in where.items():
            base[j] = sharp[i] if sharp else [old[i]["s"], old[i]["e"]]
        for j, w in enumerate(merged):
            if base[j] is None:
                base[j] = [w["s"], w["e"]]
        # the alignment models' timings no longer fit the word list: they're redone
        for w, (s0, e0) in zip(merged, base):
            w["s"], w["e"] = s0, e0
        data["timings"] = {"sharpen": base}
        data["active_timing"] = "sharpen"
        data.pop("aligned", None)
        data["words"] = merged
    save(path, data)
    return len(new)
