"""Cutting a timeline's dialogue tracks through an OTIO round trip (the method Buddy's Switch uses).

Resolve's scripting can't split a clip, and cutting with the razor is one round trip per cut. So:
the timeline is exported as OTIO (plain JSON: every track's clips and gaps, each clip's source in
point and length), the dialogue tracks' clips are split into pieces in the document - a piece is
the same media, its in point moved on by however far into the clip it starts - and Resolve
imports the result as a NEW timeline in one go. The original timeline isn't touched.

Pure functions on the document; no Resolve here.
"""
from __future__ import annotations

import copy


class OtioError(RuntimeError):
    pass


def _schema(child):
    return child.get("OTIO_SCHEMA", "")


def is_clip(child):
    return _schema(child).startswith("Clip")


def is_gap(child):
    return _schema(child).startswith("Gap")


def is_transition(child):
    return _schema(child).startswith("Transition")


def length(child):
    """Track time a child takes up, in frames (a transition takes none; a nested track or stack
    without its own range is as long as what it holds)."""
    if is_transition(child):
        return 0.0
    src = child.get("source_range")
    if src and src.get("duration"):
        return float(src["duration"]["value"])
    kids = child.get("children")
    if kids is not None and _schema(child).startswith("Track"):
        return sum(length(c) for c in kids)
    if kids is not None and _schema(child).startswith("Stack"):
        return max((length(c) for c in kids), default=0.0)
    raise OtioError(f"Couldn't tell how long “{child.get('name', '')}” is on the timeline.")


def unsupported(doc):
    """(kind, name) of anything that's neither a clip, a gap nor a transition (a compound clip or
    nested timeline, exported as a Stack): a rebuild would leave it out."""
    out = []
    for track in doc["tracks"]["children"]:
        for child in track.get("children", []):
            if not (is_clip(child) or is_gap(child) or is_transition(child)):
                out.append((_schema(child).split(".")[0] or "item", child.get("name") or "(unnamed)"))
    return out


def _gap(frames, rate):
    rt = lambda v: {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": float(v)}
    return {"OTIO_SCHEMA": "Gap.1", "name": "", "metadata": {}, "effects": [], "markers": [], "enabled": True,
            "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": rt(0), "duration": rt(frames)}}


def _rate(child):
    return child["source_range"]["duration"]["rate"]


def correct_positions(doc, positions):
    """Put each track's items where Resolve actually has them: {("Video"|"Audio", n): [starts, in
    frames from the timeline's start]}. OTIO stores lengths, not positions, and Resolve's export
    rounds a clip's length DOWN to a whole frame while its timeline rounds a last part-frame UP, so
    a recording that isn't a whole number of frames long pulls everything after it on its track a
    frame early. The gap before each item is made up to match. Returns how many items moved."""
    moved, numbering = 0, {}
    for track in doc["tracks"]["children"]:
        kind = track.get("kind")
        numbering[kind] = numbering.get(kind, 0) + 1
        starts = positions.get((kind, numbering[kind]))
        items = [c for c in track["children"] if not is_gap(c) and not is_transition(c)]
        if starts is None or len(starts) != len(items):
            continue
        kids, pos, k = [], 0.0, 0
        for child in track["children"]:
            if not is_gap(child) and not is_transition(child):
                shift = starts[k] - pos
                k += 1
                if abs(shift) > 1e-6:
                    gap = kids[-1] if kids and is_gap(kids[-1]) else None
                    if shift > 0 and gap is None:
                        kids.append(_gap(shift, _rate(child)))
                    elif gap is not None and length(gap) + shift >= 0:
                        kids[-1] = copy.deepcopy(gap)
                        kids[-1]["source_range"]["duration"]["value"] = length(gap) + shift
                        if length(kids[-1]) == 0:
                            kids.pop()
                    else:
                        shift = 0.0
                    if shift:
                        moved += 1
                        pos += shift
            kids.append(child)
            pos += length(child)
        track["children"] = kids
    return moved


def _piece(clip, offset, frames):
    out = copy.deepcopy(clip)
    src = out["source_range"]
    dur = src["duration"]
    start = src.get("start_time") or {"OTIO_SCHEMA": "RationalTime.1", "rate": dur["rate"], "value": 0.0}
    scale = (start.get("rate") or dur["rate"]) / dur["rate"]
    src["start_time"] = dict(start, value=start["value"] + offset * scale)
    src["duration"] = dict(dur, value=float(frames))
    meta = out.get("metadata", {}).get("Resolve_OTIO")
    if isinstance(meta, dict):  # (one clip cut in twenty can't stay linked to the one it came with)
        meta.pop("Link Group ID", None)
    return out


def muted(piece, spans):
    """Is a piece (start, end) a bleed piece: at least 80% inside the muted stretches (the cuts
    can land a frame either side)."""
    a, b = piece
    inside = sum(max(0.0, min(b, y) - max(a, x)) for x, y in spans)
    return b > a and inside >= 0.8 * (b - a)


def split_audio(doc, cuts, mute=None):
    """A copy of the document with each audio track n's clips cut at cuts[n] (frames from the
    timeline's start), and the pieces inside mute[n] (frames) written switched off, so Resolve
    builds the timeline already muted. Returns (document, {n: [(start, end)] every piece})."""
    out = copy.deepcopy(doc)
    pieces, n = {}, 0
    for track in out["tracks"]["children"]:
        if track.get("kind") != "Audio":
            continue
        n += 1
        at = sorted(cuts.get(n, []))
        kids, pos, mine = [], 0.0, []
        for child in track["children"]:
            ln = length(child)
            if not is_clip(child):
                kids.append(child)
                pos += ln
                continue
            a, b = pos, pos + ln
            bounds = [a] + [c for c in at if a < c < b] + [b]
            for lo, hi in zip(bounds, bounds[1:]):
                p = child if len(bounds) == 2 else _piece(child, lo - a, hi - lo)
                if mute and muted((lo, hi), mute.get(n, [])):
                    p = dict(p, enabled=False) if p is not child else dict(copy.deepcopy(child), enabled=False)
                kids.append(p)
                mine.append((lo, hi))
            pos = b
        track["children"] = kids
        pieces[n] = mine
    return out, pieces


def volume_fade(db, fade_frames):
    """Resolve's clip volume and fade-out, as its own export writes them ("Fairlight Clip Volume and
    Fades"): the volume in dB and the fade-out length in frames."""
    return {"OTIO_SCHEMA": "Effect.1", "name": "", "effect_name": "Resolve Effect", "metadata": {"Resolve_OTIO": {
        "Display Type": 1, "Effect Name": "Fairlight Clip Volume and Fades", "Enabled": True, "Name": "Volume", "Type": 62,
        "Parameters": [
            {"Default Parameter Value": 0.0, "Key Frames": {}, "Parameter ID": "volume", "Parameter Value": float(db),
             "Variant Type": "Double", "maxValue": 30.0, "minValue": -100.0},
            {"Default Parameter Value": 0.0, "Parameter ID": "faderOut", "Parameter Value": float(fade_frames),
             "Variant Type": "Double", "maxValue": 2147483647.0, "minValue": 0.0}]}}}


def set_volume_fade(clip, db, fade_frames):
    """A copy of a clip with its volume and fade-out set (replacing what its volume effect had)."""
    out = copy.deepcopy(clip)
    eff = [e for e in out.get("effects", [])
           if (e.get("metadata", {}).get("Resolve_OTIO", {}) or {}).get("Effect Name") != "Fairlight Clip Volume and Fades"]
    out["effects"] = [volume_fade(db, fade_frames)] + eff
    return out


def split_tracks(doc, cuts, decide):
    """A copy of the document with tracks cut into pieces and each piece set as decide says.

    cuts: {(kind, n): [frames]} ("Video"/"Audio", track number from 1); decide(kind, n, lo, hi,
    clip) -> {"enabled": bool, "volume": (dB, fade frames)} or None to leave the piece as it is.
    Returns (document, {(kind, n): [(lo, hi, enabled)]})."""
    out = copy.deepcopy(doc)
    pieces, count = {}, {}
    for track in out["tracks"]["children"]:
        kind = track.get("kind")
        count[kind] = count.get(kind, 0) + 1
        key = (kind, count[kind])
        if key not in cuts:
            continue
        at = sorted(cuts[key])
        kids, pos, mine = [], 0.0, []
        for child in track["children"]:
            ln = length(child)
            if not is_clip(child):
                kids.append(child)
                pos += ln
                continue
            a, b = pos, pos + ln
            bounds = [a] + [c for c in at if a < c < b] + [b]
            for lo, hi in zip(bounds, bounds[1:]):
                p = child if len(bounds) == 2 else _piece(child, lo - a, hi - lo)
                d = decide(kind, count[kind], lo, hi, p)
                if d:
                    p = copy.deepcopy(p) if p is child else p
                    if "enabled" in d:
                        p["enabled"] = bool(d["enabled"])
                    if d.get("volume"):
                        p = set_volume_fade(p, *d["volume"])
                kids.append(p)
                mine.append((lo, hi, p.get("enabled", True)))
            pos = b
        track["children"] = kids
        pieces[key] = mine
    return out, pieces


def add_volume(clip, db):
    """A copy of a clip turned up or down by db (on top of any volume it already has)."""
    out = copy.deepcopy(clip)
    for e in out.get("effects", []):
        meta = (e.get("metadata", {}) or {}).get("Resolve_OTIO", {}) or {}
        if meta.get("Effect Name") == "Fairlight Clip Volume and Fades":
            for prm in meta.get("Parameters", []):
                if prm.get("Parameter ID") == "volume":
                    prm["Parameter Value"] = float(prm.get("Parameter Value") or 0.0) + float(db)
                    return out
            meta.setdefault("Parameters", []).insert(0, volume_fade(db, 0)["metadata"]["Resolve_OTIO"]["Parameters"][0])
            return out
    out["effects"] = [volume_fade(db, 0)] + list(out.get("effects", []))
    return out


def lower_pieces(doc, spans, db=None):
    """In place: each audio track n's pieces at least 80% inside one of spans[n] (frames) turned
    down: spans are (start, end, dB change) each, or (start, end) all changed by db. Returns how many."""
    k, count = 0, 0
    for track in doc["tracks"]["children"]:
        if track.get("kind") != "Audio":
            continue
        k += 1
        want = spans.get(k)
        if not want:
            continue
        pos, kids = 0.0, []
        for child in track["children"]:
            ln = length(child)
            if is_clip(child) and child.get("enabled", True):
                for sp in want:
                    if muted((pos, pos + ln), [sp[:2]]):
                        child = add_volume(child, sp[2] if len(sp) > 2 else db)
                        count += 1
                        break
            kids.append(child)
            pos += ln
        track["children"] = kids
    return count
