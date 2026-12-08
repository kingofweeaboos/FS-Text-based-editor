"""Score Mute bleed against a timeline corrected by hand.

    python score_against_otio.py CORRECTED.otio MIC1.wav MIC2.wav --model wespeaker.onnx [--out plan.png]

The .otio's first two audio tracks are the two mics, with each piece switched on or off as it
should be; the WAVs are those mics' recordings from the timeline's start (nothing muted). Mute
bleed's analysis is run on the WAVs and compared, 50 ms at a time, over the audible sound on each
mic (a silent stretch left on or off doesn't matter):
  own speech muted  - the plugin mutes what you kept on
  bleed left on     - the plugin keeps on what you switched off
and each misjudged stretch is listed, so the patterns show.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import bleed  # noqa: E402
import test_core as T  # noqa: E402
import transcriber  # noqa: E402
import voices  # noqa: E402
from model import Item, _Pair, _TrackLevels  # noqa: E402

H = bleed.HOP


def truth_from_otio(path, n):
    """{mic: bool array on the 50 ms grid}: switched on in the corrected timeline."""
    d = json.load(open(path, encoding="utf-8"))
    audio = [t for t in d["tracks"]["children"] if t.get("kind") == "Audio"][:2]
    out = {}
    for k, tr in enumerate(audio, 1):
        on = np.zeros(n, bool)
        pos, ref = 0.0, None
        for c in tr["children"]:
            if c["OTIO_SCHEMA"].startswith("Transition"):
                continue
            r = c["source_range"]["duration"]["rate"]
            dur = c["source_range"]["duration"]["value"] / r
            if c["OTIO_SCHEMA"].startswith("Clip"):
                st = c["source_range"]["start_time"]
                src = st["value"] / st["rate"]
                if ref is None:
                    ref = src - pos  # (the recording's position at the timeline's start)
                at = src - ref       # (from the source time: Resolve's export rounds lengths to frames)
                if c.get("enabled", True):
                    on[int(round(at / H)):int(round((at + dur) / H))] = True
            pos += dur
        out[k] = on[:n]
    return out


def analyse(mic1, mic2, model):
    voices._model_path = lambda report=None: model
    R, fps = 16000, 24.0
    x1, x2 = transcriber.decode_pcm(mic1, R), transcriber.decode_pcm(mic2, R)
    dur = min(len(x1), len(x2)) / R
    n = int(dur / H)
    items = [Item("audio", 1, "m1", mic1, "mic1", fps, 0, int(dur * fps), 0, int(dur * fps)),
             Item("audio", 2, "m2", mic2, "mic2", fps, 0, int(dur * fps), 0, int(dur * fps))]
    raw = {tr: 20 * np.log10(np.sqrt(np.mean(x[:n * 800].reshape(n, 800) ** 2, axis=1)) + 1e-9)
           for tr, x in ((1, x1), (2, x2))}
    floors = bleed.audible_floors(raw, {t: float(np.percentile(raw[t], 5)) for t in raw})
    rel = {t: raw[t] - float(np.percentile(raw[t], 90)) for t in raw}
    lv = {it.media_key: {"hop": H, "db": list(raw[it.track])} for it in items}
    tls = {tr: _TrackLevels([i for i in items if i.track == tr], lv, fps, 0) for tr in (1, 2)}
    pr = _Pair(tls[1], tls[2])
    pairs = {(1, 2): (pr.theta, pr.separation), (2, 1): (-pr.theta, pr.separation)} if pr.ok else {}
    app, _ = T.make_app()
    app._raw_levels = raw
    ev = app._bleed_evidence(items, {"fps": fps, "start": 0}, n, rel, pairs, floors, {})
    old = bleed.plan({1: [], 2: []}, rel, n, raw=raw, floors=floors, pairs=pairs, xsrc=ev["xsrc"])
    if ev.get("voice"):
        plan = bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n,
                                {t: ~bleed._mask(old[t], n) for t in (1, 2)}, own_sound=ev["voice"].get("own_sound"),
                                match=ev.get("coh"))
    else:
        plan = old
    return dict(n=n, raw=raw, floors=floors, rel=rel, pairs=pairs, ev=ev, plan=plan, dur=dur)


def runs(mask):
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


def score(a, truth, label="", verbose=True):
    n, raw, floors, plan, ev = a["n"], a["raw"], a["floors"], a["plan"], a["ev"]
    total = {"own_muted": 0.0, "bleed_on": 0.0}
    for tr in (1, 2):
        heard = raw[tr] > floors[tr] + bleed.ACTIVE
        muted = bleed._mask(plan[tr], n)
        own_muted = heard & truth[tr] & muted
        bleed_on = heard & ~truth[tr] & ~muted
        total["own_muted"] += own_muted.sum() * H
        total["bleed_on"] += bleed_on.sum() * H
        if verbose:
            print(f"  mic {tr}: you kept on {(heard & truth[tr]).sum() * H:6.1f} s of sound, switched off {(heard & ~truth[tr]).sum() * H:6.1f} s | "
                  f"plugin mutes {own_muted.sum() * H:5.1f} s you kept on, keeps on {bleed_on.sum() * H:5.1f} s you switched off")
    if verbose:
        print(f"{label} TOTAL: own sound muted {total['own_muted']:.1f} s | bleed left on {total['bleed_on']:.1f} s")
    return total


def details(a, truth, tr, kind, limit=25):
    n, raw, floors, plan, ev = a["n"], a["raw"], a["floors"], a["plan"], a["ev"]
    heard = raw[tr] > floors[tr] + bleed.ACTIVE
    muted = bleed._mask(plan[tr], n)
    bad = (heard & truth[tr] & muted) if kind == "own" else (heard & ~truth[tr] & ~muted)
    m = ev["voice"]["margin"][tr] if ev.get("voice") else np.full(n, np.nan)
    o = 3 - tr
    rs = sorted(runs(bad), key=lambda r: r[0] - r[1])[:limit]
    for i, j in sorted(rs):
        mm = m[i:j]
        print(f"    {i * H / 60:2.0f}:{i * H % 60:05.2f} {(j - i) * H:5.2f} s | this mic {np.mean(raw[tr][i:j]):6.1f} dB, other {np.mean(raw[o][i:j]):6.1f} dB | "
              f"voice margin {np.nanmean(mm) if np.isfinite(mm).any() else float('nan'):+.2f} | other mic kept on by you: {truth[o][i:j].mean():.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("otio"); ap.add_argument("mic1"); ap.add_argument("mic2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--details", action="store_true")
    a = ap.parse_args()
    res = analyse(a.mic1, a.mic2, a.model)
    if os.environ.get("FS_SAVE"):
        import pickle
        pickle.dump({k: v for k, v in res.items()}, open(os.environ["FS_SAVE"], "wb"))
    truth = truth_from_otio(a.otio, res["n"])
    print("evidence:", res["ev"]["summary"])
    score(res, truth, "voice first")
    if a.details:
        for tr in (1, 2):
            print(f"  mic {tr}, its own sound muted (longest):"); details(res, truth, tr, "own")
            print(f"  mic {tr}, bleed left on (longest):"); details(res, truth, tr, "bleed")
