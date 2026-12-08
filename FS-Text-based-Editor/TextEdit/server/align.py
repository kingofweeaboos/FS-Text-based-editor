"""Word timing from a dedicated alignment model (forced alignment).

Whisper decides *what* was said; this decides *when*. A wav2vec2 model, trained to recognise
English speech sounds every 20 ms, scores each letter against the audio, and the known words are
then laid onto those scores along the single best path (CTC forced alignment, as WhisperX does).
Because the words are already known, only their positions are worked out, which is why it's so
much more precise than Whisper's own timings.

Runs with ONNX Runtime (installed with faster-whisper), on an NVIDIA GPU when the GPU build is
installed, otherwise on the CPU. The model is downloaded once (about 380 MB) the first time.
Words it can't align (digits, other languages, low confidence) keep their earlier timing.
"""
from __future__ import annotations

import json
import os
import threading
import unicodedata

import numpy as np

ALIGN_VERSION = 1
RATE = 16000
MIN_SCORE = 0.25      # average letter confidence below this: keep the earlier timing
PAD = 0.4             # seconds of audio either side of each stretch of speech
MAX_WINDOW = 25.0     # longest stretch aligned in one go

# The alignment models, by their Timing setting. Both are wav2vec2-style CTC models (letters every
# 20 ms), so the same code aligns with either; they differ in what they were trained on.
MODELS = {
    # Facebook's English model, trained on 960 hours of read audiobooks. Apache 2.0.
    "align": {"repo": "Xenova/wav2vec2-base-960h", "files": ["onnx/model.onnx"],
              "languages": {"en"}, "romanize": False, "size": "about 380 MB"},
    # Meta's MMS aligner (1,130 languages): better on conversational speech in published tests, and
    # not English-only. Its text is romanised first (uroman). Weights are CC-BY-NC 4.0: NOT for
    # commercial use.
    "mms": {"repo": "onnx-community/mms-300m-1130-forced-aligner-ONNX",
            "files": ["onnx/model_fp16.onnx", "onnx/model.onnx"],   # (CPU-only machines try fp32 first)
            "languages": None, "romanize": True, "size": "about 0.6-1.2 GB"},
}
REPO = MODELS["align"]["repo"]          # (older name, kept for anything that still uses it)
MODEL_FILE = MODELS["align"]["files"][0]

_lock = threading.Lock()
_states = {}
_state = {"session": None, "vocab": None, "normalize": True, "provider": None}  # the English model's (older name)


def _gpu_available():
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except ImportError:
        return False


def _download(local_only, name="align"):
    """The model's files (from Hugging Face, kept in its usual cache). Raises if they can't be had."""
    from huggingface_hub import hf_hub_download
    m = MODELS[name]
    files = list(m["files"])
    if name == "mms" and not _gpu_available():
        files.reverse()  # on the CPU, the full-precision file runs better
    paths, last = {}, None
    for f in files:  # the first model file that exists
        try:
            paths["model"] = hf_hub_download(m["repo"], f, local_files_only=local_only)
            break
        except Exception as e:
            last = e
    if "model" not in paths:
        raise last or RuntimeError("model file not found")
    for f in ("vocab.json", "tokenizer.json", "preprocessor_config.json"):
        try:
            paths[f] = hf_hub_download(m["repo"], f, local_files_only=local_only)
        except Exception:
            pass
    if "vocab.json" not in paths and "tokenizer.json" not in paths:
        raise RuntimeError(f"The {name} model has no list of letters (vocab.json).")
    return paths


def model_ready(name="align"):
    """Is the model on disk? (Just looks in the download cache: this runs on every status check, so
    it must not load ONNX Runtime - loading its GPU build in the helper before Resolve's own
    scripting library stopped the helper connecting to Resolve.)"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return False
    m = MODELS[name]
    for f in m["files"]:
        try:
            hf_hub_download(m["repo"], f, local_files_only=True)
            return True
        except Exception:
            pass
    return False


def _read_vocab(paths):
    if "vocab.json" in paths:
        with open(paths["vocab.json"], encoding="utf-8") as f:
            return json.load(f)
    with open(paths["tokenizer.json"], encoding="utf-8") as f:
        return json.load(f)["model"]["vocab"]


def load(progress=lambda f: None, name="align", report=lambda text: None):
    """Download if needed, then load. Returns the device it runs on ("GPU" or "CPU").
    Already on disk: used from disk with no check online. Not yet: downloaded, with its progress
    given to `report`, stopping if it stalls (see downloads.py)."""
    with _lock:
        st = _states.get(name)
        if st is not None:
            return st["provider"]
        try:  # NVIDIA's complete libraries first, before ONNX Runtime loads any (see gpu_libs.py)
            import gpu_libs
            gpu_libs.prepare(log=lambda m: print(_t_now(), m, flush=True))
        except Exception:
            pass
        try:
            import onnxruntime as ort
        except ImportError:
            raise RuntimeError("ONNX Runtime isn't installed. Run the install script again.")
        progress(0.05)
        try:
            paths = _download(True, name)  # on disk already: nothing to ask the internet
        except Exception:
            import downloads
            m = MODELS[name]
            mb = {"align": 380, "mms": 630 if _gpu_available() else 1260}.get(name)
            label = {"align": "wav2vec 2.0", "mms": "MMS"}.get(name, "the alignment model")
            paths = downloads.fetch(m["repo"], lambda: _download(False, name), label, report, mb)
        progress(0.6)
        vocab = _read_vocab(paths)
        normalize = True
        try:
            with open(paths["preprocessor_config.json"], encoding="utf-8") as f:
                normalize = bool(json.load(f).get("do_normalize", True))
        except (KeyError, OSError, ValueError):
            pass
        available = ort.get_available_providers()
        wanted = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        missing = _missing_gpu_libraries() if "CUDAExecutionProvider" in wanted else []
        if missing:
            # Using the GPU without these doesn't fail politely: cuDNN stops the whole helper
            # ("Could not locate cudnn_graph64_9.dll ... Cannot load symbol cudnnCreate"). So the
            # model runs on the CPU, and the log says what's missing.
            wanted = [p for p in wanted if p != "CUDAExecutionProvider"]
            print(_t_now(), f"[timing] not using the GPU: NVIDIA libraries it needs can't be found: "
                  f"{', '.join(missing)}. Running on the CPU instead.", flush=True)
        session = ort.InferenceSession(paths["model"], providers=wanted or None)
        _log_device(name, available, session.get_providers())
        st = {"session": session, "vocab": vocab, "normalize": normalize,
              "half": "float16" in session.get_inputs()[0].type,
              "provider": "GPU" if session.get_providers()[0] == "CUDAExecutionProvider" else "CPU"}
        _states[name] = st
        if name == "align":
            _state.update(st)
        progress(1.0)
        return st["provider"]


def _t_now():
    import time as _t
    return _t.strftime("%H:%M:%S")


# What ONNX Runtime's GPU build (1.20-1.22) loads from NVIDIA: CUDA 12 and cuDNN 9. cuDNN 9 comes
# in pieces; with the main file present but a piece missing, it stops the whole process.
GPU_LIBRARIES = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "cufft64_11.dll",
                 "cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll")


def _missing_gpu_libraries(load=None):
    """The NVIDIA libraries the GPU needs that can't be loaded (Windows; elsewhere, none)."""
    if os.name != "nt" and load is None:
        return []
    if load is None:
        import ctypes

        def load(name):
            ctypes.WinDLL(name)
    missing = []
    for name in GPU_LIBRARIES:
        try:
            load(name)
        except OSError:
            missing.append(name)
    return missing


def _log_device(name, available, used):
    """Say in the log where the model runs, and if not on the GPU, why (ONNX Runtime falls back to
    the CPU without saying)."""
    import sys
    import time as _t
    try:
        from importlib.metadata import version
    except ImportError:
        version = None
    builds = []
    for dist in ("onnxruntime-gpu", "onnxruntime"):
        try:
            builds.append(f"{dist} {version(dist)}") if version else None
        except Exception:
            pass
    if used and used[0] == "CUDAExecutionProvider":
        why = "on the GPU"
    elif "CUDAExecutionProvider" in available:
        why = ("on the CPU: the GPU build is installed but couldn't start on the GPU (usually NVIDIA's CUDA 12 "
               "or cuDNN 9 libraries not being found; ONNX Runtime's own message about it is just above)")
    elif any(b.startswith("onnxruntime-gpu") for b in builds):
        why = "on the CPU: the GPU build is installed but doesn't offer the GPU (CUDA libraries missing?)"
    else:
        why = "on the CPU: ONNX Runtime's GPU build isn't installed (the installer adds it when it finds an NVIDIA GPU)"
    label = {"align": "wav2vec 2.0", "mms": "MMS"}.get(name, name)
    print(_t.strftime("%H:%M:%S"), f"[timing] {label} runs {why}. "
          f"Installed: {', '.join(builds) or 'unknown'}; ONNX Runtime offers: {', '.join(available)}", file=sys.stdout, flush=True)


def emissions(audio, name="align"):
    """Log-probabilities of each letter, every 20 ms: array [frames, letters]."""
    st = _states.get(name) or _state
    s = st["session"]
    x = audio.astype(np.float32)
    if st["normalize"]:
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    if st.get("half"):
        x = x.astype(np.float16)
    logits = s.run(None, {s.get_inputs()[0].name: x[None, :]})[0][0].astype(np.float32)
    logits = logits - logits.max(axis=1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


_uroman = None


def _romanize(text):
    """Latin letters for other scripts (kana as romaji, and so on), if uroman is installed."""
    global _uroman
    if _uroman is None:
        try:
            import uroman
            _uroman = uroman.Uroman()
        except Exception:
            _uroman = False
    if not _uroman:
        return text
    try:
        return _uroman.romanize_string(text)
    except Exception:
        return text


def letters(word, vocab, romanize=False):
    """The model's letters for a word ("Tobi," -> T O B I in its alphabet, whatever case that uses);
    empty if it has none (digits; other scripts, unless romanised)."""
    w = word
    if romanize and any(ord(c) > 127 and c.isalpha() for c in w):
        w = _romanize(w)
    w = unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode("ascii")
    w = w.replace("’", "'")
    out = []
    for c in w:
        if not (c.isalpha() or c == "'"):
            continue
        for v in (c, c.lower(), c.upper()):
            if v in vocab:
                out.append(vocab[v])
                break
    return out


def _blank(vocab):
    for k in ("<pad>", "<blank>", "-", "<eps>"):
        if k in vocab:
            return vocab[k]
    return 0


def ctc_align(logp, tokens, blank=0):
    """Best path of `tokens` through `logp` [frames, letters]. Returns, per token, the frame where
    it starts and the last frame it's clearly heard, plus its probability there; or None."""
    T, J = logp.shape[0], len(tokens)
    if J == 0 or T < J:
        return None
    emit = logp[:, tokens]                      # [T, J]
    trellis = np.full((T + 1, J + 1), -np.inf)
    trellis[0, 0] = 0.0
    trellis[1:, 0] = np.cumsum(logp[:, blank])
    for t in range(T):
        stay = trellis[t, 1:] + logp[t, blank]  # a blank frame while on letter j
        change = trellis[t, :-1] + emit[t]      # letter j starts at frame t
        trellis[t + 1, 1:] = np.maximum(stay, change)
    if not np.isfinite(trellis[T, J]):
        return None
    starts = [0] * J
    j, t = J, T
    while t > 0 and j > 0:
        if trellis[t - 1, j - 1] + emit[t - 1, j - 1] >= trellis[t - 1, j] + logp[t - 1, blank]:
            starts[j - 1] = t - 1
            j -= 1
        t -= 1
    if j > 0:
        return None
    out = []
    for k in range(J):
        s0 = starts[k]
        nxt = starts[k + 1] if k + 1 < J else T
        # the letter is heard from where it starts until its probability falls away
        heard = s0
        for f in range(s0, nxt):
            if logp[f, tokens[k]] > np.log(0.05):
                heard = f
        out.append((s0, heard, float(np.exp(emit[s0, k]))))
    return out


def _stretches(words, idx):
    """Group word indices into stretches of speech (split at pauses and at MAX_WINDOW)."""
    groups, cur = [], []
    for i in idx:
        w = words[i]
        if cur and (w["s"] - words[cur[-1]]["e"] > 0.6 or w["e"] - words[cur[0]]["s"] > MAX_WINDOW):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def align_words(words, audio, rate=RATE, emit_fn=None, vocab=None, progress=lambda f: None, name="align"):
    """Re-time `words` (dicts with w/s/e, seconds) against `audio`. Returns how many were aligned."""
    st = _states.get(name) or _state
    emit_fn = emit_fn or (lambda chunk: emissions(chunk, name))
    vocab = vocab or st["vocab"]
    romanize = MODELS.get(name, {}).get("romanize", False)
    toks = [letters(w["w"], vocab, romanize) for w in words]
    idx = [i for i, t in enumerate(toks) if t]
    groups = _stretches(words, idx)
    aligned = 0
    sep = vocab.get("|")
    for g_n, g in enumerate(groups):
        a = max(0.0, words[g[0]]["s"] - PAD)
        b = min(len(audio) / rate, words[g[-1]]["e"] + PAD)
        chunk = audio[int(a * rate):int(b * rate)]
        if len(chunk) < rate // 10:
            continue
        logp = emit_fn(chunk)
        frame = (len(chunk) / rate) / logp.shape[0]
        seq, owner = [], []
        for n, i in enumerate(g):
            if n and sep is not None:
                seq.append(sep)
                owner.append(None)
            seq.extend(toks[i])
            owner.extend([i] * len(toks[i]))
        path = ctc_align(logp, seq, blank=_blank(vocab))
        if path is None:
            continue
        spans = {}
        for (s0, heard, p), who in zip(path, owner):
            if who is None:
                continue
            sp = spans.setdefault(who, [s0, heard, []])
            sp[1] = heard
            sp[2].append(p)
        for i, (s0, heard, ps) in spans.items():
            score = float(np.mean(ps))
            if score < MIN_SCORE:
                continue  # unsure: keep the earlier timing
            w = words[i]
            s_new, e_new = round(a + s0 * frame, 3), round(a + (heard + 1) * frame, 3)
            if e_new - s_new < 0.03:
                continue
            w.setdefault("s0", w["s"])
            w.setdefault("e0", w["e"])
            w["s"], w["e"], w["al"] = s_new, e_new, round(score, 2)
            aligned += 1
        progress((g_n + 1) / len(groups))
    # keep words in order and apart
    for x, y in zip(words, words[1:]):
        if x["e"] > y["s"]:
            x["e"] = max(x["s"] + 0.02, y["s"])
    return aligned
