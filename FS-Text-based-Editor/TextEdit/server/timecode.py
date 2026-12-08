"""Frame <-> timecode conversion, including 29.97/59.94 drop-frame."""
import re


def parse_fps(value):
    """Resolve returns frame rates as strings like '23.976' or '29.97 DF'."""
    if value is None:
        return None
    try:
        f = float(str(value).strip().split()[0])
        return f if f > 0 else None
    except (ValueError, IndexError):
        return None


def nominal(fps):
    return int(round(fps))


def _drop_frames(fps):
    nf = nominal(fps)
    return {30: 2, 60: 4}.get(nf, 0)


def frames_to_tc(frames, fps, drop=False):
    frames = int(frames)
    nf = nominal(fps)
    d = _drop_frames(fps) if drop else 0
    sep = ":"
    if d:
        sep = ";"
        per_min = nf * 60 - d
        per_10 = nf * 600 - d * 9
        tens, rem = divmod(frames, per_10)
        if rem > d:
            frames += d * 9 * tens + d * ((rem - d) // per_min)
        else:
            frames += d * 9 * tens
    ff = frames % nf
    ss = (frames // nf) % 60
    mm = (frames // (nf * 60)) % 60
    hh = frames // (nf * 3600)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{sep}{ff:02d}"


def tc_to_frames(tc, fps, drop=None):
    tc = str(tc).strip()
    parts = [int(p) for p in re.split(r"[:;.,]", tc)]
    if len(parts) != 4:
        raise ValueError(f"Bad timecode: {tc!r}")
    hh, mm, ss, ff = parts
    nf = nominal(fps)
    is_drop = (";" in tc) if drop is None else (drop or ";" in tc)
    total = (hh * 3600 + mm * 60 + ss) * nf + ff
    d = _drop_frames(fps) if is_drop else 0
    if d:
        minutes = hh * 60 + mm
        total -= d * (minutes - minutes // 10)
    return total
