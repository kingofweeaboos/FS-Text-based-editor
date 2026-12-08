"""Signal comparison between two mics: is this moment one person's voice, and whose mic is it from?

Bleed is a copy: when B speaks, mic A hears B too, a little later (the sound travels further) and
quieter. So two mics' sound matches closely whenever one person speaks alone - and WHICH mic is
the source shows in the timing: the speaker's own mic hears it first.

Every 50 ms, a 100 ms window of each mic is compared at every small time shift (cross-
correlation). The best match gives:

  coherence  how much of one mic's sound the other explains (0-1): high = one voice on both mics;
             low = two different things at once (both talking), or nothing much
  lag        the time shift of the best match

The lag isn't used as it stands, because the mics' recordings were synced by hand (to about a
frame) and separate recorders drift apart slowly. Instead, the two lags that show up - one when A
is the source, one when B is - are learned from the recording itself, in stretches of a few
minutes (following any drift), and each coherent moment is judged by which side of the midpoint
between them its lag falls on.
"""
from __future__ import annotations

import numpy as np

RATE = 8000          # samples per second (plenty for speech timing at this scale)
HOP = 0.05           # seconds between readings (as the levels)
WIN = 0.10           # seconds compared at each reading
MAX_LAG = 0.08       # seconds either way: covers a hand sync of about a frame, plus the travel time
COHERENT = 0.5       # this much of a window explained by the other mic: one voice on both
SPAN = 300.0         # seconds: the stretch the two lags are learned over (following any drift)
MIN_SEP = 0.0004     # seconds: the two lags must be at least this far apart to tell them apart


def compare(x, y, n):
    """Coherence and lag (seconds; positive = x hears it later than y) every HOP, over n readings.
    x and y: the two mics' sound on the timeline, RATE samples per second, same start."""
    hop, win, L = int(RATE * HOP), int(RATE * WIN), int(RATE * MAX_LAG)
    size = 1 << int(np.ceil(np.log2(win + 2 * L)))
    pad_x = np.concatenate([np.zeros(win // 2, np.float32), np.asarray(x, np.float32), np.zeros(win + 2 * L, np.float32)])
    pad_y = np.concatenate([np.zeros(win // 2 + L, np.float32), np.asarray(y, np.float32), np.zeros(win + 3 * L, np.float32)])
    coh, lag = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for c0 in range(0, n, 1500):  # in chunks, to keep memory small
        idx = np.arange(c0, min(n, c0 + 1500))
        starts = idx * hop
        xs = np.stack([pad_x[s:s + win] for s in starts])
        ys = np.stack([pad_y[s:s + win + 2 * L] for s in starts])
        xs = xs - xs.mean(axis=1, keepdims=True)
        ys = ys - ys.mean(axis=1, keepdims=True)
        # correlation of x's window with y at every shift k = 0..2L (k = L: no shift)
        cc = np.fft.irfft(np.fft.rfft(ys, size) * np.conj(np.fft.rfft(xs, size)), size)[:, :2 * L + 1]
        ex = np.sum(xs * xs, axis=1)
        csum = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(ys * ys, axis=1)], axis=1)
        ey = csum[:, win:win + 2 * L + 1] - csum[:, :2 * L + 1]       # y's energy at each shift
        score = np.where(ey > 1e-9, cc * cc / np.maximum(ey, 1e-12), 0.0)
        k = np.argmax(score, axis=1)
        best = score[np.arange(len(idx)), k]
        coh[idx] = np.where(ex > 1e-9, np.clip(best / np.maximum(ex, 1e-12), 0, 1), 0)
        lag[idx] = (L - k) / RATE  # x's window matched y's at (k - L) samples later: x lags by (L - k)
    return coh, lag


def _two_lags(lags):
    """The two lag clusters in a set of lags (1-D two-means): (low, high) or None if only one."""
    if len(lags) < 20:
        return None
    lo, hi = np.percentile(lags, 15), np.percentile(lags, 85)
    if hi - lo < MIN_SEP:
        return None
    for _ in range(20):
        mid = (lo + hi) / 2
        a, b = lags[lags < mid], lags[lags >= mid]
        if len(a) < 5 or len(b) < 5:
            return None
        lo2, hi2 = float(np.median(a)), float(np.median(b))
        if abs(lo2 - lo) < 1e-6 and abs(hi2 - hi) < 1e-6:
            break
        lo, hi = lo2, hi2
    return (lo, hi) if hi - lo >= MIN_SEP else None


def source(coh, lag, level_x, level_y):
    """Who each coherent moment comes from, for the pair (x, y): +1 x (x is the speaker's own mic,
    y hears it as bleed), -1 y (x only carries y's bleed), 0 can't tell (not one voice on both, or
    the timing couldn't be learned). The two lags are learned per stretch of SPAN seconds; which
    one is x's is settled by which side is louder on x when it shows up."""
    n = len(coh)
    out = np.zeros(n, np.int8)
    good = coh >= COHERENT
    step = int(SPAN / HOP)
    prev, prev_side = None, True
    for s0 in range(0, n, step):
        sl = slice(max(0, s0 - step // 2), min(n, s0 + step + step // 2))  # (overlapping: smooth over drift)
        here = np.flatnonzero(good[sl]) + sl.start
        pair = _two_lags(lag[here]) if len(here) else None
        if pair is None:
            pair = prev
        if pair is None:
            continue
        lo, hi = pair
        mid = (lo + hi) / 2
        a = here[lag[here] < mid]
        b = here[lag[here] >= mid]
        if len(a) and len(b):
            # x hears its own speaker first (smaller lag) - and louder; level decides which side is x's
            x_side_low = np.mean(level_x[a] - level_y[a]) > np.mean(level_x[b] - level_y[b])
        elif prev is not None:
            x_side_low = prev_side
        else:
            continue
        prev, prev_side = pair, x_side_low
        seg = np.arange(s0, min(n, s0 + step))
        g = seg[good[seg]]
        low = lag[g] < mid
        out[g] = np.where(low == x_side_low, 1, -1)
    return out
