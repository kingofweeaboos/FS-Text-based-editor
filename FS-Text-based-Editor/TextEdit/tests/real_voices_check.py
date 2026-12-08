"""Mute bleed on real voices with the real voice model (a check, not part of test_core: it needs downloads).

Put in tests/real_voices/ (or point FS_REAL_VOICES at a folder with):
  wespeaker.onnx      - WeSpeaker ResNet34-LM: huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM, or the
                        same model from github.com/k2-fsa/sherpa-onnx/releases (speaker-recongition-models)
  198-209-0000.ogg, 5703-47212-0000.ogg - LibriSpeech readings, from github.com/librosa/data (audio/*.hq.ogg)

Two readers made into a podcast: each mic hears the other (bleed), B's recording a frame out of sync,
the listener saying short things during the other's turns; with and without a noise gate on each mic
(as processed podcast audio has). Prints, for the old and the voice-first plan: own speech muted
(should be 0), speech onsets cut off, bleed left on, how many separate pieces are left on during the
other person's turns (the "small cuts around bleed"), and whether each listener sound was heard.
"""
import os
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import bleed  # noqa: E402
import test_core as T  # noqa: E402
import transcriber  # noqa: E402
import voices  # noqa: E402
from model import Item, _Pair, _TrackLevels  # noqa: E402

D = os.environ.get("FS_REAL_VOICES", os.path.join(HERE, "real_voices")) + os.sep
voices._model_path = lambda report=None: D + "wespeaker.onnx"
R = 16000


def build(bleed_amt, gate):
    a = transcriber.decode_pcm(D + "198-209-0000.ogg", R)
    b = transcriber.decode_pcm(D + "5703-47212-0000.ogg", R)
    # both voices at the same level, as two people at their own mics are
    level = lambda x: np.sqrt(np.mean(x[np.abs(x) > 1e-3] ** 2))
    a, b = a * (0.1 / level(a)), b * (0.1 / level(b))

    def spoken(x, near, sec=0.4):  # a short piece of actual speech (not a pause) near a time
        best, at = -1.0, int(near * R)
        for s0 in range(int((near - 1) * R), int((near + 1) * R), int(0.05 * R)):
            e = float(np.mean(x[s0:s0 + int(sec * R)] ** 2))
            if e > best:
                best, at = e, s0
        return x[at:at + int(sec * R)]
    # turns from the two readings (each about 14 s), cut into phrases with short pauses, as a conversation
    A, B = np.zeros(int(60 * R)), np.zeros(int(60 * R))
    truth = np.zeros(int(60 / 0.05), int)
    speaking = {1: np.zeros(int(60 / 0.05), bool), 2: np.zeros(int(60 / 0.05), bool)}
    shorts = []

    def put(arr, x, t, who):
        s = int(t * R)
        arr[s:s + len(x)] += x
        truth[int(t / 0.05):int((t + len(x) / R) / 0.05)] = who
        speaking[who][int(t / 0.05):int((t + len(x) / R) / 0.05)] = True
    t = 0.5
    for k, (who, src) in enumerate([(1, a[:int(6.5 * R)]), (2, b[:int(7 * R)]), (1, a[int(6.5 * R):]),
                                    (2, b[int(7 * R):]), (1, a[:int(5 * R)]), (2, b[:int(6 * R)])]):
        put(A if who == 1 else B, src, t, who)
        if k in (1, 3, 5):  # the listener (A) says something short in the middle of B's turn
            m = spoken(a, 7 + k)
            tm = t + len(src) / R / 2
            put(A, m, tm, 1)
            shorts.append((tm, tm + 0.4))
        t += len(src) / R + 0.6
    d = int(0.003 * R)
    rng = np.random.default_rng(3)
    mA = A + bleed_amt * np.roll(B, d) + rng.normal(0, 0.0005, len(A))
    mB = B + bleed_amt * np.roll(A, d) + rng.normal(0, 0.0005, len(A))
    mB = np.roll(mB, int(0.04 * R))  # (a frame out at 25 fps)
    if gate:  # a noise gate: quieter than this, silence (opens fast, closes after 100 ms)
        for m in (mA, mB):
            env = np.sqrt(np.convolve(m ** 2, np.ones(320) / 320, "same"))
            open_ = env > gate
            hold = np.convolve(open_.astype(float), np.ones(1600), "same") > 0
            m *= hold
    build.speaking = speaking
    return mA, mB, truth, shorts, t


def run(bleed_amt, gate, label):
    mA, mB, truth, shorts, T_ = build(bleed_amt, gate)
    folder = tempfile.mkdtemp()
    paths = []
    for nm, m in (("a", mA), ("b", mB)):
        p = os.path.join(folder, nm + ".wav")
        paths.append(p)
        with wave.open(p, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(R)
            w.writeframes((np.clip(m, -1, 1) * 32767).astype("<i2").tobytes())
    n, fps = len(truth), 24.0
    items = [Item("audio", 1, "ma", paths[0], "a.wav", fps, 0, int(60 * fps), 0, int(60 * fps)),
             Item("audio", 2, "mb", paths[1], "b.wav", fps, 0, int(60 * fps), 0, int(60 * fps))]
    raw = {}
    for tr, p in ((1, paths[0]), (2, paths[1])):
        x = transcriber.decode_pcm(p, R)
        raw[tr] = 20 * np.log10(np.sqrt(np.mean(x[:n * 800].reshape(n, 800) ** 2, axis=1)) + 1e-9)
    floors = {t: float(np.percentile(raw[t], 5)) for t in raw}
    rel = {t: raw[t] - float(np.percentile(raw[t], 90)) for t in raw}
    lv = {p: {"hop": 0.05, "db": list(raw[tr])} for tr, p in ((1, paths[0]), (2, paths[1]))}
    tls = {tr: _TrackLevels([i for i in items if i.track == tr], lv, fps, 0) for tr in (1, 2)}
    pr = _Pair(tls[1], tls[2])
    pairs = {(1, 2): (pr.theta, pr.separation), (2, 1): (-pr.theta, pr.separation)} if pr.ok else {}
    words = {}
    f, cur = 0, None
    while f < n:  # (the transcript's words: each person's speech on their own track)
        w = truth[f]
        if w:
            g = f
            while g < n and truth[g] == w:
                g += 1
            words.setdefault(w, []).append((f * 0.05, g * 0.05))
            f = g
        else:
            f += 1
    app, _ = T.make_app()
    app._raw_levels = raw
    ev = app._bleed_evidence(items, {"fps": fps, "start": 0}, n, rel, pairs, floors, words)
    old = bleed.plan(words, rel, n, raw=raw, floors=floors, pairs=pairs, xsrc=ev["xsrc"], ident=ev.get("ident"))
    print(f"\n{label}: {ev['summary'].get('voice recognition')}; short sounds: {ev['summary'].get('short sounds')}")
    plans = [("before (levels + comparison)", old)]
    if ev.get("voice"):
        fb = {tr: ~bleed._mask(old.get(tr, []), n) for tr in (1, 2)}
        plans.append(("voice first", bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n, fb,
                                                       own_sound=ev["voice"].get("own_sound"))))
        if os.environ.get("FS_DIAG"):
            none = {tr: np.zeros(n, bool) for tr in (1, 2)}
            plans.append(("  - without unclear->fallback", bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n, none,
                                                                       own_sound=ev["voice"].get("own_sound"))))
            plans.append(("  - without short sounds", bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n, fb)))
            plans.append(("  - without both", bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n, none)))
    t = np.arange(n) * 0.05
    if os.environ.get("FS_DIAG2") and ev.get("voice"):
        ex = bleed.level_excess([1, 2], raw, floors, ev["voice"]["margin"], n)
        print("   learned bleed level:", bleed.level_excess.bleed_level)
        for tr in (1, 2):
            heard_tr = raw[tr] > floors[tr] + bleed.ACTIVE
            oo = build.speaking[3 - tr] & ~build.speaking[tr] & heard_tr
            own = build.speaking[tr] & heard_tr
            pc = lambda a: np.percentile(a, [50, 90, 95, 99]).round(1) if len(a) else "-"
            print(f"   A{tr}: pure bleed: excess median/90/95/99% {pc(ex[tr][oo])} | own speech: {pc(ex[tr][own])} (10% {np.percentile(ex[tr][own], 10):.1f})")
        for a0, b0 in shorts:
            print(f"   short sound at {a0:.1f}: excess on A1 {ex[1][int(a0/0.05):int(b0/0.05)].round(0)}")
    for name, plan in plans:
        muted = {tr: bleed._mask(plan[tr], n) for tr in (1, 2)}
        heard = {tr: raw[tr] > floors[tr] + bleed.ACTIVE for tr in (1, 2)}
        own_cut = sum(np.sum(muted[tr] & build.speaking[tr] & heard[tr]) for tr in (1, 2)) * 0.05
        onsets = 0
        for tr in (1, 2):
            own_heard = (truth == tr) & heard[tr]
            starts = np.flatnonzero(own_heard[1:] & ~own_heard[:-1]) + 1  # (where the sound itself starts)
            onsets += sum(1 for s in starts if muted[tr][s:s + 4].any())
        sp = build.speaking
        only_other = {tr: sp[3 - tr] & ~sp[tr] for tr in (1, 2)}  # (the other speaking, this one not)
        bleed_on = sum(np.sum(~muted[tr] & heard[tr] & only_other[tr]) for tr in (1, 2)) * 0.05
        pieces = 0
        for tr in (1, 2):
            on = ~muted[tr] & only_other[tr] & heard[tr]
            pieces += int(np.sum(on[1:] & ~on[:-1]))
        heard_shorts = sum(1 for a, b in shorts if not muted[1][int((a + 0.15) / 0.05)])
        if os.environ.get("FS_DIAG") and name == "voice first":
            for tr in (1, 2):
                on = ~muted[tr] & (truth > 0) & (truth != tr)
                k = 0
                while k < n:
                    if not on[k]:
                        k += 1; continue
                    j = k
                    while j < n and on[j]: j += 1
                    near_short = any(a0 - 0.3 <= k * 0.05 <= b0 + 0.3 for a0, b0 in shorts)
                    edge = truth[max(0, k - 4)] == tr or truth[min(n - 1, j + 3)] == tr
                    print(f"      A{tr} on {k*0.05:5.2f}-{j*0.05:5.2f} s ({(j-k)*0.05:.2f} s){' [its short sound]' if near_short and tr == 1 else ''}{' [at a turn edge]' if edge else ''}"
                          f"  voice margin {np.nanmean(ev['voice']['margin'][tr][k:j]) if np.isfinite(ev['voice']['margin'][tr][k:j]).any() else float('nan'):+.2f}")
                    k = j
        print(f"  {name:30s} own speech muted {own_cut:4.1f} s | onsets cut {onsets} | bleed left on {bleed_on:4.1f} s | "
              f"pieces left on in the other's turns {pieces:2d} | listener's short sounds heard {heard_shorts}/{len(shorts)}")


if __name__ == "__main__":
    run(0.6, None, "loud bleed, no gate")
    run(0.25, 0.02, "moderate bleed, noise gate (like processed audio)")
