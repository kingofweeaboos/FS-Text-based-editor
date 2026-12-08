"""Run Mute bleed's analysis on two mic recordings and draw what it would mute.

    python check_two_mics.py MIC1.wav MIC2.wav [--model wespeaker.onnx] [--out plan.png] [--offset2 SECONDS]

Both files are taken as starting together (--offset2 shifts the second one, if it starts later).
Prints the evidence summary and each mic's muted stretches; draws both waveforms with the muted
stretches shaded and what voice recognition judged each moment (green: the mic's own person,
red: the other person) - so every decision can be checked against the waveform.
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mic1"); ap.add_argument("mic2")
    ap.add_argument("--model"); ap.add_argument("--out", default="mute_plan.png")
    ap.add_argument("--offset2", type=float, default=0.0)
    a = ap.parse_args()
    if a.model:
        voices._model_path = lambda report=None: a.model
    R, fps = 16000, 24.0
    x1, x2 = transcriber.decode_pcm(a.mic1, R), transcriber.decode_pcm(a.mic2, R)
    dur = min(len(x1) / R, len(x2) / R + a.offset2)
    n = int(dur / bleed.HOP)
    items = [Item("audio", 1, "m1", a.mic1, os.path.basename(a.mic1), fps, 0, int(dur * fps), 0, int(dur * fps)),
             Item("audio", 2, "m2", a.mic2, os.path.basename(a.mic2), fps, 0, int((dur - a.offset2) * fps),
                  int(a.offset2 * fps), int((dur - a.offset2) * fps))]
    raw = {}
    for tr, x, off in ((1, x1, 0.0), (2, x2, a.offset2)):
        y = np.zeros(n * 800, np.float32)
        s = int(off * R)
        y[s:s + len(x)] = x[:max(0, n * 800 - s)]
        raw[tr] = 20 * np.log10(np.sqrt(np.mean(y.reshape(n, 800) ** 2, axis=1)) + 1e-9)
    floors = {t: float(np.percentile(raw[t], 5)) for t in raw}
    rel = {t: raw[t] - float(np.percentile(raw[t], 90)) for t in raw}
    lv = {it.media_key: {"hop": bleed.HOP, "db": list(raw[it.track])} for it in items}
    tls = {tr: _TrackLevels([i for i in items if i.track == tr], lv, fps, 0) for tr in (1, 2)}
    pr = _Pair(tls[1], tls[2])
    pairs = {(1, 2): (pr.theta, pr.separation), (2, 1): (-pr.theta, pr.separation)} if pr.ok else {}
    app, _ = T.make_app()
    app._raw_levels = raw
    ev = app._bleed_evidence(items, {"fps": fps, "start": 0}, n, rel, pairs, floors, {})
    old = bleed.plan({1: [], 2: []}, rel, n, raw=raw, floors=floors, pairs=pairs, xsrc=ev["xsrc"])
    if ev.get("voice"):
        plan = bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n,
                                {t: ~bleed._mask(old[t], n) for t in (1, 2)}, own_sound=ev["voice"].get("own_sound"))
    else:
        plan = old
    print("evidence:", ev["summary"])
    for tr in (1, 2):
        print(f"mic {tr}: {len(plan[tr])} muted stretches, {sum(b - a for a, b in plan[tr]):.1f} s")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib isn't installed: no picture)")
        return
    rows = int(np.ceil(dur / 60))
    fig, axes = plt.subplots(rows * 2, 1, figsize=(18, 2.2 * rows * 2), squeeze=False)
    t = np.arange(n) * bleed.HOP
    for r in range(rows):
        lo, hi = r * 60, min(dur, (r + 1) * 60)
        sel = (t >= lo) & (t < hi)
        for k, tr in enumerate((1, 2)):
            ax = axes[r * 2 + k][0]
            ax.fill_between(t[sel], -np.clip(raw[tr][sel] + 60, 0, None), np.clip(raw[tr][sel] + 60, 0, None), color="#444")
            for a0, b0 in plan[tr]:
                if b0 > lo and a0 < hi:
                    ax.axvspan(max(a0, lo), min(b0, hi), color="#e1005f", alpha=0.25, lw=0)
            if ev.get("voice"):
                m = ev["voice"]["margin"][tr]
                ax.scatter(t[sel], np.full(sel.sum(), 55), c=np.where(np.nan_to_num(m[sel]) > 0, "#2a2", "#c22"),
                           s=np.where(np.isfinite(m[sel]), 6, 0), marker="s")
            ax.set_xlim(lo, lo + 60); ax.set_ylim(-60, 62); ax.set_yticks([])
            ax.set_ylabel(f"mic {tr}", rotation=0, labelpad=25)
    fig.tight_layout(); fig.savefig(a.out, dpi=70)
    print("picture:", a.out)


if __name__ == "__main__":
    main()
