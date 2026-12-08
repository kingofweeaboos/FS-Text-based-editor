"""The shared analysis (Mute Bleed and the multi-camera editor) kept on disk, so it survives the
helper restarting or a new version being installed.

  analysis/index.json          which timelines have one: {uid: {"name", "saved", "moments"}}
  analysis/<uid>.json, .npz    the analysis itself (the levels as arrays, the rest as JSON)
  analysis/fp-c-<id>.npz       voice fingerprints for one recording, by where in it they come from
                               (so analyzing again after a restart only redoes what changed)

Recordings are named by path in an analysis (that's what the timeline gives), with what each one
is (transcriber.content_id) kept beside it, so an analysis carried to another computer or drive is
pointed at the same recordings there (relocate).

An analysis is picked up again for any timeline that plays the same recordings at the same moments
(the same check the helper uses while it's running). Plain JSON and arrays only: nothing here is
loaded as code.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

import transcriber

DIR = os.path.join(transcriber.HOME, "analysis")
KEEP = 30  # analyses kept (the most recent)
_purged = False


def _name(uid):
    return hashlib.sha1(str(uid).encode("utf-8")).hexdigest()[:20]


def _index():
    try:
        with open(os.path.join(DIR, "index.json"), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_index(idx):
    os.makedirs(DIR, exist_ok=True)
    tmp = os.path.join(DIR, "index.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f)
    os.replace(tmp, os.path.join(DIR, "index.json"))


def _ids_of(medias):
    """{recording path: content id} for the recordings that can be read here."""
    out = {}
    for m in medias:
        try:
            if m:
                out[m] = transcriber.content_id(m)
        except OSError:
            pass
    return out


def _swap(obj, swap):
    """obj with every string that's a key of swap replaced (paths, wherever they appear)."""
    if isinstance(obj, str):
        return swap.get(obj, obj)
    if isinstance(obj, list):
        return [_swap(x, swap) for x in obj]
    if isinstance(obj, dict):
        return {k: _swap(v, swap) for k, v in obj.items()}
    return obj


def relocate(medias):
    """Point saved analyses at the recordings as they're named here: one made on another computer
    or drive names them by its paths, so where a recording here is the same recording (the same
    content id) as one an analysis names, the analysis is rewritten to name it the way this
    computer does. Analyses from before 2.37 get their content ids filled in while the recordings
    are where they say. Returns how many were changed."""
    medias = {m for m in medias if m}
    idx = _index()
    if not idx or not medias:
        return 0
    here = None
    changed = 0
    for uid in list(idx):
        e = idx[uid]
        named = {s[0] for ss in (e.get("moments") or {}).values() for s in ss}
        ids = dict(e.get("ids") or {})
        missing_ids = [m for m in named if m not in ids]
        if missing_ids:
            ids.update(_ids_of(missing_ids))
        away = [m for m in named if m not in medias and m in ids]
        swap = {}
        if away:
            if here is None:
                here = {}
                for m in medias:
                    try:
                        here.setdefault(transcriber.content_id(m), m)
                    except OSError:
                        pass
            swap = {m: here[ids[m]] for m in away if ids[m] in here and here[ids[m]] != m}
        if not swap and ids == (e.get("ids") or {}):
            continue
        base = os.path.join(DIR, _name(uid))
        try:
            with open(base + ".json", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        d = _swap(d, swap)
        d["ids"] = {swap.get(m, m): c for m, c in ids.items()}
        with open(base + ".json.tmp", "w", encoding="utf-8") as f:
            json.dump(d, f)
        os.replace(base + ".json.tmp", base + ".json")
        e["moments"] = _swap(e.get("moments") or {}, swap)
        e["ids"] = d["ids"]
        changed += 1
    if changed:
        _write_index(idx)
    return changed


def _moments_in(m):
    return {int(t): [list(x) for x in segs] for t, segs in m.items()}


def save(bp):
    """Keep an analysis (the helper's _bleed_plan) on disk. A carried-over one isn't kept: a clip
    made from an episode always looks its analysis up from the episode's."""
    if bp.get("carried") or (bp.get("summary") or {}).get("carried_from"):
        return
    uid = str(bp["timeline"])
    os.makedirs(DIR, exist_ok=True)
    base = os.path.join(DIR, _name(uid))
    arrays = {f"raw_{t}": np.asarray(v, np.float32) for t, v in bp["raw"].items()}
    np.savez_compressed(base + ".npz", **arrays)
    rest = {
        "version": 1, "timeline": uid, "timeline_name": bp.get("timeline_name"), "n": int(bp["n"]),
        "plan": {str(t): [[float(a), float(b)] for a, b in spans] for t, spans in bp["plan"].items()},
        "floors": {str(t): float(v) for t, v in bp["floors"].items()},
        "tokens": bp.get("tokens") or [], "info": bp.get("info") or {}, "summary": bp.get("summary") or {},
        "moments": {str(t): segs for t, segs in bp["moments"].items()},
        "ids": _ids_of({s[0] for segs in bp["moments"].values() for s in segs}),
    }
    with open(base + ".json.tmp", "w", encoding="utf-8") as f:
        json.dump(rest, f, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(base + ".json.tmp", base + ".json")
    idx = _index()
    idx[uid] = {"name": bp.get("timeline_name"), "saved": time.time(), "moments": rest["moments"], "ids": rest["ids"]}
    for old in sorted(idx, key=lambda u: idx[u].get("saved", 0))[:-KEEP]:
        forget(old, idx)
    _write_index(idx)


def load(uid):
    """An analysis as the helper keeps it, or None."""
    base = os.path.join(DIR, _name(uid))
    try:
        with open(base + ".json", encoding="utf-8") as f:
            d = json.load(f)
        with np.load(base + ".npz", allow_pickle=False) as z:
            raw = {int(k[4:]): z[k].astype(np.float64) for k in z.files if k.startswith("raw_")}
    except (OSError, ValueError, KeyError):
        return None
    summary = d.get("summary") or {}
    return {"version": None, "timeline": d["timeline"], "timeline_name": d.get("timeline_name"), "n": int(d["n"]),
            "plan": {int(t): [tuple(x) for x in spans] for t, spans in d["plan"].items()},
            "floors": {int(t): v for t, v in d["floors"].items()}, "raw": raw,
            "tokens": d.get("tokens") or [], "info": d.get("info") or {}, "summary": summary,
            "moments": _moments_in(d["moments"]), "clips": ()}


def purge_carried():
    """Remove carried-over analyses an earlier version kept (each clip got its own copy, and they
    crowded out the episode's)."""
    idx, gone = _index(), []
    for uid in list(idx):
        bp = load(uid)
        if bp is None or (bp.get("summary") or {}).get("carried_from"):
            gone.append(uid)
            forget(uid, idx)
    if gone:
        _write_index(idx)
    return gone


def find(moments_of, same):
    """The saved analysis that fits the open timeline: moments_of(tracks) gives what it plays on
    those tracks, same(a, b) compares. The most recent that fits, or None."""
    global _purged
    if not _purged:
        _purged = True
        try:
            purge_carried()
        except Exception:
            pass
    idx = _index()
    for uid in sorted(idx, key=lambda u: -idx[u].get("saved", 0)):
        m = _moments_in(idx[uid].get("moments") or {})
        if m and same(moments_of(set(m)), m):
            return load(uid)
    return None


def forget(uid, idx=None):
    """Drop a saved analysis (its timeline changed)."""
    own = idx is None
    idx = _index() if own else idx
    idx.pop(str(uid), None)
    base = os.path.join(DIR, _name(uid))
    for ext in (".json", ".npz"):
        try:
            os.remove(base + ext)
        except OSError:
            pass
    if own:
        _write_index(idx)


# ----- voice fingerprints, per recording -----
def _fp_path(media):
    """By what the recording is (so they travel with it); kept by path before 2.37, moved over."""
    old = os.path.join(DIR, "fp-" + hashlib.sha1(str(media).encode("utf-8")).hexdigest()[:20] + ".npz")
    try:
        new = os.path.join(DIR, f"fp-c-{transcriber.content_id(media)}.npz")
    except (OSError, TypeError):
        return old
    if not os.path.exists(new) and os.path.exists(old):
        try:
            os.replace(old, new)
        except OSError:
            return old
    return new


def load_fingerprints(cache, media):
    """Add a recording's saved fingerprints to the helper's cache {(media, kind, length): ([starts], [embeddings])}."""
    try:
        with np.load(_fp_path(media), allow_pickle=False) as z:
            kinds, lengths, starts, embs = z["kinds"], z["lengths"], z["starts"], z["embs"]
    except (OSError, ValueError, KeyError):
        return 0
    got = 0
    for kind in set(kinds.tolist()):
        for ln in set(lengths[kinds == kind].tolist()):
            sel = (kinds == kind) & (lengths == ln)
            key = (media, str(kind), int(ln))
            if key in cache:
                continue
            order = np.argsort(starts[sel])
            cache[key] = ([int(x) for x in starts[sel][order]], [e for e in embs[sel][order].astype(np.float32)])
            got += int(sel.sum())
    return got


def save_fingerprints(cache, media):
    kinds, lengths, starts, embs = [], [], [], []
    for (m, kind, ln), (st, es) in cache.items():
        if m != media:
            continue
        for a, e in zip(st, es):
            kinds.append(kind); lengths.append(ln); starts.append(a); embs.append(np.asarray(e, np.float16))
    if not embs:
        return
    os.makedirs(DIR, exist_ok=True)
    path = _fp_path(media)
    np.savez_compressed(path + ".tmp.npz", kinds=np.array(kinds), lengths=np.array(lengths, np.int64),
                        starts=np.array(starts, np.int64), embs=np.stack(embs))
    os.replace(path + ".tmp.npz", path)


def candidates(medias):
    """Saved analyses that cover any of these recordings, to carry over to a timeline that uses the
    same audio (a clip made from an episode, say): analyses made by Analyze first (they cover the
    most), then carried-over ones; the most recent first within each."""
    idx = _index()
    hits = []
    for uid in idx:
        segs = [s for ss in (idx[uid].get("moments") or {}).values() for s in ss]
        if any(s[0] in medias for s in segs):
            hits.append(uid)
    out = [bp for bp in (load(u) for u in hits) if bp]
    out.sort(key=lambda bp: (bool((bp.get("summary") or {}).get("carried_from")), -idx.get(str(bp["timeline"]), {}).get("saved", 0)))
    return out
