"""Everything that talks to DaVinci Resolve lives here."""
from __future__ import annotations

import math
import os
import platform
import sys
import threading
import time

from model import Item
from timecode import frames_to_tc, parse_fps, tc_to_frames


class ResolveError(Exception):
    pass


class NoTimeline(ResolveError):
    """Connected to Resolve, but no timeline is open in the project."""


class _TimedLock:
    """A re-entrant lock that gives up instead of waiting forever on a busy Resolve."""

    def __init__(self, timeout=8.0):
        self._lock = threading.RLock()
        self.timeout = timeout

    def __enter__(self):
        if not self._lock.acquire(timeout=self.timeout):
            raise ResolveError("Resolve is busy (loading a timeline?). Trying again…")
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False


def log(*a):
    import time
    print(time.strftime("%H:%M:%S"), "[resolve]", *a, flush=True)


def load_dvr():
    try:
        import DaVinciResolveScript as dvr  # noqa: F401
        return dvr
    except ImportError:
        pass
    system = platform.system()
    if system == "Darwin":
        api = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
        lib = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
    elif system == "Windows":
        api = os.path.join(os.environ.get("PROGRAMDATA", r"C:\ProgramData"),
                           "Blackmagic Design", "DaVinci Resolve", "Support", "Developer", "Scripting")
        lib = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll"
    else:
        api = "/opt/resolve/Developer/Scripting"
        lib = "/opt/resolve/libs/Fusion/fusionscript.so"
    api = os.environ.setdefault("RESOLVE_SCRIPT_API", api)
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", lib)
    sys.path.append(os.path.join(api, "Modules"))
    try:
        import DaVinciResolveScript as dvr
    except ImportError as e:
        raise ResolveError(f"Couldn't load Resolve's scripting module from {api}: {e}")
    return dvr


def _call(obj, name, *args, default=None):
    """Call an API method that may not exist in older Resolve versions."""
    try:
        fn = getattr(obj, name)
        res = fn(*args)
        return default if res is None else res
    except Exception:
        return default


class ResolveBridge:
    def __init__(self):
        self.lock = _TimedLock()
        self._resolve = None
        self.mpi_by_id = {}
        self.fps_by_id = {}
        # Whether AppendToTimeline treats endFrame as inclusive. Auto-checked on first rebuild.
        self.end_inclusive = True
        self.calibrated = False

    # ---------- connection ----------
    def _connect_raw(self):
        return load_dvr().scriptapp("Resolve")

    def reset(self):
        """Forget the connection and per-session guesses; the next call reconnects."""
        with self.lock:
            self._resolve = None
            self._info_cache = None

    _last_reason = (None, 0.0)

    def _why_not(self, reason):
        """Say in the log why Resolve couldn't be reached (once a minute, not on every check)."""
        import time as _t
        last, at = self._last_reason
        if reason != last or _t.time() - at > 60:
            self._last_reason = (reason, _t.time())
            api, lib = os.environ.get("RESOLVE_SCRIPT_API", ""), os.environ.get("RESOLVE_SCRIPT_LIB", "")
            log(f"couldn't connect ({'worker' if os.environ.get('TEXTEDIT_WORKER') else 'helper'} process): {reason}. "
                f"Scripting folder {'found' if api and os.path.isdir(api) else 'MISSING'}: {api or '(not set)'}; "
                f"library {'found' if lib and os.path.exists(lib) else 'MISSING'}: {lib or '(not set)'}")

    def resolve(self):
        if self._resolve is not None and _call(self._resolve, "GetProductName"):
            return self._resolve
        try:
            r = self._connect_raw()
        except ResolveError as e:
            self._why_not(f"Resolve's scripting module wouldn't load ({e})")
            raise
        except Exception as e:  # the library itself failing to load, for one
            self._why_not(f"{type(e).__name__}: {e}")
            raise ResolveError(f"Couldn't use Resolve's scripting library: {e}")
        if not r:
            self._why_not("Resolve didn't answer (it may still be starting, or be busy, or scripting may be off)")
            raise ResolveError(
                "Can't reach DaVinci Resolve. Check it's open, and set Preferences > System > "
                "General > External scripting using to Local, then restart Resolve.")
        self._resolve = r
        return r

    def project(self):
        p = self.resolve().GetProjectManager().GetCurrentProject()
        if not p:
            raise ResolveError("Open a project in Resolve.")
        return p

    def timeline(self):
        tl = self.project().GetCurrentTimeline()
        if not tl:
            raise NoTimeline("Open a timeline in Resolve.")
        return tl

    def tl_info(self, tl):
        fps = parse_fps(_call(tl, "GetSetting", "timelineFrameRate")) \
            or parse_fps(_call(self.project(), "GetSetting", "timelineFrameRate")) or 24.0
        drop = str(_call(tl, "GetSetting", "timelineDropFrameTimecode", default="0")) in ("1", "True", "true")
        return {
            "name": _call(tl, "GetName", default="Timeline"),
            "id": _call(tl, "GetUniqueId", default=_call(tl, "GetName", default="")),
            "fps": fps, "drop": drop,
            "start": int(_call(tl, "GetStartFrame", default=0)),
            "audio_tracks": int(_call(tl, "GetTrackCount", "audio", default=1)),
        }

    # ---------- reading ----------
    def track_names(self, tl, kind, n):
        label = "Audio" if kind == "audio" else "Video"
        return [_call(tl, "GetTrackName", kind, i, default="") or f"{label} {i}" for i in range(1, n + 1)]

    # Names of Resolve's transitions (for telling a transition on a picture track from a title)
    TRANSITION_NAMES = ("dissolve", "cross fade", "crossfade", "dip to", "smooth cut", "wipe", "iris",
                        "push", "slide", "split", "flip", "fade to", "transition")

    def _is_transition(self, kind, it, rec_s, dur, neighbours):
        """Is this item a transition rather than a clip? Resolve can list transitions among a
        track's items. They have no media behind them. On a sound track, anything with no media is
        a transition (titles and generators can't go there; compound clips do have media). On a
        picture track, a transition overlaps the clips either side (clips never overlap) or is
        named like one; titles and generators sit between clips."""
        if kind == "audio":
            return True
        for s0, d0 in neighbours:
            if s0 != rec_s and s0 < rec_s + dur and rec_s < s0 + d0:
                return True
        name = str(_call(it, "GetName", default="") or "").lower()
        return any(t in name for t in self.TRANSITION_NAMES)

    def _read_track(self, tl, kind, track, fps):
        out = []
        raw = list(_call(tl, "GetItemListInTrack", kind, track, default=[]) or [])
        spans = [(int(i.GetStart()), int(i.GetDuration())) for i in raw]
        for it in raw:
            rec_s = int(it.GetStart())
            dur = int(it.GetDuration())
            mpi = _call(it, "GetMediaPoolItem")
            if not mpi and self._is_transition(kind, it, rec_s, dur, spans):
                continue  # a transition: part of the cut, not a clip (Resolve moves it with the cut)
            name = _call(it, "GetName", default="Clip")
            path = _call(mpi, "GetClipProperty", "File Path", default="") if mpi else ""
            if not mpi or not path:
                out.append(Item(kind, track, None, None, name, fps, 0, 0, rec_s, dur, locked=True, obj=it))
                continue
            mid = mpi.GetUniqueId()
            cfps = parse_fps(_call(mpi, "GetClipProperty", "FPS")) or fps
            self.mpi_by_id[mid] = mpi
            self.fps_by_id[mid] = cfps
            s_f = int(_call(it, "GetLeftOffset", default=0) or 0)
            e_f = s_f + int(round(dur * cfps / fps))
            on = bool(_call(it, "GetClipEnabled", default=True)) if kind == "audio" else True
            out.append(Item(kind, track, mid, path, name, cfps, s_f, e_f, rec_s, dur, obj=it, enabled=on))
        return out

    def read_all(self, tl, fps):
        """{("audio"|"video", n): [Item, ...]} for every track on the timeline."""
        out = {}
        for kind in ("audio", "video"):
            for t in range(1, int(_call(tl, "GetTrackCount", kind, default=0)) + 1):
                out[(kind, t)] = self._read_track(tl, kind, t, fps)
        return out

    def signature(self):
        with self.lock:
            tl = self.timeline()
            spans = []
            for kind in ("audio", "video", "subtitle"):
                n = int(_call(tl, "GetTrackCount", kind, default=0))
                for t in range(1, n + 1):
                    for i in _call(tl, "GetItemListInTrack", kind, t, default=[]) or []:
                        # left offset catches slips, which don't move or resize the clip; for a
                        # subtitle, its words count too (text edited in Resolve is a change)
                        extra = str(_call(i, "GetName", default="") or "") if kind == "subtitle" else \
                            int(_call(i, "GetLeftOffset", default=0) or 0)
                        spans.append((kind, t, int(i.GetStart()), int(i.GetDuration()), extra))
            # hashlib, not hash(): Python's hash() of text differs from one process to the next, and
            # this is compared between the helper and its worker process
            import hashlib
            digest = hashlib.md5(repr(sorted(spans)).encode("utf-8")).hexdigest()[:16]
            return f"{_call(tl, 'GetUniqueId', default='')}|{digest}"

    # ---------- playhead ----------
    def _info_cached(self, tl):
        """Timeline settings, re-read at most every 2 s: the playhead is asked for ~8 times a second."""
        import time as _t
        tid = _call(tl, "GetUniqueId", default=None) or _call(tl, "GetName", default=None)
        c = getattr(self, "_info_cache", None)
        if c and c[0] == tid and _t.time() - c[1] < 2.0:
            return c[2]
        info = self.tl_info(tl)
        self._info_cache = (tid, _t.time(), info)
        return info

    def playhead(self):
        with self.lock:
            tl = self.timeline()
            info = self._info_cached(tl)
            tc = _call(tl, "GetCurrentTimecode")
            if not tc:
                return None
            f = tc_to_frames(tc, info["fps"], info["drop"])
            return (f - info["start"]) / info["fps"]

    def playhead_frame(self):
        with self.lock:
            tl = self.timeline()
            info = self._info_cached(tl)
            tc = _call(tl, "GetCurrentTimecode")
            if not tc:
                raise ResolveError("Couldn't read the playhead position from Resolve.")
            return tc_to_frames(tc, info["fps"], info["drop"])

    def seek_frame(self, frame):
        with self.lock:
            tl = self.timeline()
            info = self._info_cached(tl)
            return bool(_call(tl, "SetCurrentTimecode", frames_to_tc(frame, info["fps"], info["drop"]), default=False))

    def seek(self, seconds):
        with self.lock:
            tl = self.timeline()
            info = self._info_cached(tl)
            # ceil so the playhead lands inside the clicked word, not on the frame before it
            f = info["start"] + int(math.ceil(seconds * info["fps"] - 1e-6))
            return bool(_call(tl, "SetCurrentTimecode", frames_to_tc(f, info["fps"], info["drop"]), default=False))

    # Timeline In/Out through the API (Resolve 19.1+). Resolve's docs show these frames counted
    # from the start of the timeline, like markers; "abs" is kept as a fallback in case a
    # version counts them like clip positions instead.
    mark_basis = "rel"

    def set_marks(self, f_in, f_out, basis=None):
        """Set timeline In/Out to absolute frames f_in..f_out (inclusive). True if Resolve accepted it."""
        with self.lock:
            tl = self.timeline()
            start = self._info_cached(tl)["start"]
            off = start if (basis or self.mark_basis) == "rel" else 0
            return bool(_call(tl, "SetMarkInOut", int(f_in - off), int(f_out - off), default=False))

    def clear_marks(self):
        with self.lock:
            return bool(_call(self.timeline(), "ClearMarkInOut", default=False))

    def set_in_out(self, s, e):
        with self.lock:
            info = self._info_cached(self.timeline())
            fi = info["start"] + int(round(s * info["fps"]))
            fo = info["start"] + int(round(e * info["fps"])) - 1
            return self.set_marks(fi, max(fi, fo))

    # ---------- editing ----------
    def apply_state(self, target, items):
        """Rebuild tracks to match `target`, check the result, and put the timeline back on failure."""
        from model import snapshot
        with self.lock:
            before = snapshot(items)
            try:
                self._apply_raw(target, items)
                problem = self._check(target)
                if problem:
                    raise ResolveError(problem)
            except Exception as e:
                log("rebuild failed:", e)
                restored = False
                try:
                    tl = self.timeline()
                    fps = self.tl_info(tl)["fps"]
                    fresh = []
                    for kind, t in before:
                        fresh += self._read_track(tl, kind, t, fps)
                    self._apply_raw(before, fresh)
                    restored = not self._check(before)
                except Exception as e2:
                    log("restore failed:", e2)
                raise ResolveError(
                    f"Resolve didn't make that edit correctly ({e}). " +
                    ("The timeline has been put back as it was." if restored else
                     "Some clips may be missing: press Ctrl+Z in Resolve to get them back."))

    def _check(self, target):
        tl = self.timeline()
        fps = self.tl_info(tl)["fps"]
        for (kind, t), want in target.items():
            # compare what's placed where; source offsets are read back differently by some versions
            got = sorted((i.state[0], i.state[3], i.state[4]) for i in self._read_track(tl, kind, t, fps))
            want = sorted((x[0], x[3], x[4]) for x in want)
            if got != want:
                missing = [w for w in want if w not in got]
                name = f"{kind[0].upper()}{t}"
                if missing:
                    return f"{len(missing)} clip(s) didn't land on {name}"
                return f"{name} has unexpected clips"
        return None

    def _apply_raw(self, target, items):
        """Make each track in `target` match its list of (media_id, s_f, e_f, rec_s, dur).

        Clips before the first difference on a track are left alone; everything after it is
        removed and laid back down at explicit record positions, so gaps are preserved.
        """
        with self.lock:
            tl = self.timeline()
            fps = self.tl_info(tl)["fps"]
            by_key = {}
            for it in sorted(items, key=lambda i: i.rec_s):
                by_key.setdefault(it.key, []).append(it)
            dels, plan = [], []
            for key, tgt in target.items():
                cur_items = by_key.get(key, [])
                cur = [i.state for i in cur_items]
                k = 0
                while k < min(len(cur), len(tgt)) and cur[k] == tuple(tgt[k]):
                    k += 1
                if k == len(cur) == len(tgt):
                    continue
                stuck = [i for i in cur_items[k:] if i.locked] or [1 for s in tgt[k:] if s[0] is None]
                if stuck:
                    name = stuck[0].name if hasattr(stuck[0], "name") else "a title"
                    raise ResolveError(
                        f"“{name}” on {key[0][0].upper()}{key[1]} is a title, generator or compound clip, "
                        f"which can't be moved from here. Move it to a track without dialogue and try again.")
                dels += [i.obj for i in cur_items[k:]]
                plan.append((key, [tuple(s) for s in tgt[k:]]))
            if not plan:
                return
            if dels and not _call(tl, "DeleteClips", dels, False, default=False):
                raise ResolveError("Resolve refused to remove clips. Is one of the tracks locked?")
            # audio first, lowest track first: Resolve may spread a multichannel clip over
            # several tracks on its own, and those pieces are then skipped below
            plan.sort(key=lambda p: (p[0][0] != "audio", p[0][1]))
            for (kind, track), segs in plan:
                self._append(tl, kind, track, segs, fps)

    # ---------- new timeline from a range ----------
    def timeline_from_range(self, f0, f1, name, vertical=False):
        """Make a new timeline holding everything between absolute frames f0 and f1 of the current one.

        Every track is copied (dialogue, picture, B-roll, music), keeping track numbers, names and
        relative positions. Titles, generators and compound clips can't be copied by script and
        are reported back. With vertical, the new timeline is 1080 x 1920. Returns
        (new timeline name, [names of clips that couldn't be copied], vertical accepted or None).
        """
        with self.lock:
            src = self.timeline()
            info = self.tl_info(src)
            fps = info["fps"]
            all_tracks = self.read_all(src, fps)
            plan, skipped = {}, []
            for (kind, t), items in all_tracks.items():
                for it in items:
                    x0, x1 = max(it.rec_s, f0), min(it.rec_s + it.dur, f1)
                    if x1 <= x0:
                        continue
                    if it.locked:
                        skipped.append(it.name)
                        continue
                    ratio = it.clip_fps / fps
                    s = it.s_f + int(round((x0 - it.rec_s) * ratio))
                    e = it.s_f + int(round((x1 - it.rec_s) * ratio))
                    if e > s:
                        plan.setdefault((kind, t), []).append((it.media_id, s, e, x0 - f0, x1 - x0))
            if not plan:
                raise ResolveError("There are no clips in that part of the timeline to copy.")
            subtypes = {t: _call(src, "GetTrackSubType", "audio", t, default="") or "stereo"
                        for (kind, t) in plan if kind == "audio"}
            names = {(kind, t): _call(src, "GetTrackName", kind, t, default="") for (kind, t) in plan}

            mp = self.project().GetMediaPool()
            new = None
            for n in range(1, 30):  # Resolve won't reuse a name: try "name", "name (2)", ...
                new = _call(mp, "CreateEmptyTimeline", name if n == 1 else f"{name} ({n})")
                if new:
                    break
            if not new:
                raise ResolveError(f"Resolve couldn't create a new timeline called “{name}”.")
            self.project().SetCurrentTimeline(new)
            vertical_ok = self.make_vertical(new) if vertical else None
            start = int(_call(new, "GetStartFrame", default=0))
            for kind in ("video", "audio"):
                need = max((t for (k, t) in plan if k == kind), default=0)
                while int(_call(new, "GetTrackCount", kind, default=0)) < need:
                    args = (kind, subtypes.get(int(_call(new, "GetTrackCount", kind, default=0)) + 1, "stereo")) \
                        if kind == "audio" else (kind,)
                    if not _call(new, "AddTrack", *args, default=False):
                        raise ResolveError(f"Resolve couldn't add a {kind} track to the new timeline "
                                           f"(this needs Resolve 18.5 or later).")
            for (kind, t), nm in names.items():
                if nm:
                    _call(new, "SetTrackName", kind, t, nm)
            # audio first, lowest track first, as when rebuilding (multichannel clips can spread)
            for (kind, t) in sorted(plan, key=lambda k: (k[0] != "audio", k[1])):
                segs = [(mid, s, e, start + rec, dur) for mid, s, e, rec, dur in plan[(kind, t)]]
                self._append(new, kind, t, segs, fps)
            placed = sum(len(self._items_on(new, kind, t)) for (kind, t) in plan)
            wanted = sum(len(v) for v in plan.values())
            if placed < wanted:
                log(f"new timeline: {placed} of {wanted} clips placed")
                raise ResolveError(f"The new timeline was made, but only {placed} of {wanted} clips landed on it.")
            return _call(new, "GetName", default=name), sorted(set(skipped)), vertical_ok

    # ---------- compound clips ----------
    # How Resolve names a compound clip's type, in the languages it can run in. Resolve reports the
    # type in its own interface language (in Japanese, 複合クリップ), so matching only "Compound"
    # found nothing on a Japanese Resolve. Ctrl+G also learns the wording from the clip it makes.
    COMPOUND_WORDS = ["compound", "複合", "コンパウンド", "复合", "複合", "복합", "compuest", "compost", "compos",
                      "verschachtelt", "zusammengesetzt", "составн", "złożon", "bileşik", "phức hợp", "คอมพาวด์", "ผสม"]
    learned_compound_types = set()

    @classmethod
    def is_compound(cls, mpi):
        kind = str(_call(mpi, "GetClipProperty", "Type", default="") or "")
        k = kind.lower()
        if kind in cls.learned_compound_types:
            return True
        if not any(w in k for w in cls.COMPOUND_WORDS):
            return False
        # (a compound clip has no file of its own: that rules out a file merely named like one)
        return not _call(mpi, "GetClipProperty", "File Path", default="")

    def compound_clips(self):
        """Every compound clip in the project's Media Pool, all bins, in Media Pool order:
        [(name, unique id, MediaPoolItem)]."""
        with self.lock:
            out, queue, seen = [], [self.project().GetMediaPool().GetRootFolder()], set()
            while queue:
                folder = queue.pop(0)
                for mpi in _call(folder, "GetClipList", default=[]) or []:
                    uid = str(_call(mpi, "GetUniqueId", default=id(mpi)))
                    if uid not in seen and self.is_compound(mpi):
                        seen.add(uid)
                        out.append((_call(mpi, "GetName", default="Compound Clip"), uid, mpi))
                queue.extend(_call(folder, "GetSubFolderList", default=[]) or [])
            if not out:
                self._log_clip_types()
            return out

    def _log_clip_types(self):
        """None found: say in the log which types of clips without files of their own Resolve
        reported, so a compound clip's wording in another language can be recognised."""
        kinds, queue = {}, [self.project().GetMediaPool().GetRootFolder()]
        while queue:
            folder = queue.pop(0)
            for mpi in _call(folder, "GetClipList", default=[]) or []:
                if not _call(mpi, "GetClipProperty", "File Path", default=""):
                    k = str(_call(mpi, "GetClipProperty", "Type", default="") or "?")
                    kinds[k] = kinds.get(k, 0) + 1
            queue.extend(_call(folder, "GetSubFolderList", default=[]) or [])
        log(f"no compound clips recognised; clips without a file of their own, by the type Resolve gives: {kinds}")

    # ---------- muting bleed ----------
    def track_locks(self):
        """{(kind, n): locked} for every track of the current timeline."""
        with self.lock:
            tl = self.timeline()
            out = {}
            for kind in ("video", "audio", "subtitle"):
                for n in range(1, int(_call(tl, "GetTrackCount", kind, default=0) or 0) + 1):
                    out[(kind, n)] = bool(_call(tl, "GetIsTrackLocked", kind, n, default=False))
            return out

    def set_track_lock(self, kind, n, locked):
        with self.lock:
            return bool(_call(self.timeline(), "SetTrackLock", kind, n, bool(locked), default=False))

    def track_items(self, kind, n):
        with self.lock:
            return list(_call(self.timeline(), "GetItemListInTrack", kind, n, default=[]) or [])

    @staticmethod
    def set_clip_enabled(item, on):
        return bool(_call(item, "SetClipEnabled", bool(on), default=False))

    @staticmethod
    def clip_enabled(item):
        return bool(_call(item, "GetClipEnabled", default=True))

    # ---------- the OTIO round trip (Mute bleed) ----------
    def export_otio(self, path):
        """The current timeline as an OTIO file (plain JSON; Resolve writes it in a moment)."""
        with self.lock:
            r = self.resolve()
            ok = _call(self.timeline(), "Export", path, getattr(r, "EXPORT_OTIO", None),
                       getattr(r, "EXPORT_NONE", None), default=False)
            return bool(ok) and os.path.isfile(path)

    def all_folders(self):
        """Every bin in the Media Pool (the import must search them all: a project's clips are
        usually in bins, and searching only the top level gives clips scripts can't reach)."""
        out, queue = [], [self.project().GetMediaPool().GetRootFolder()]
        while queue:
            f = queue.pop(0)
            out.append(f)
            queue.extend(_call(f, "GetSubFolderList", default=[]) or [])
        return out

    def import_timeline(self, path, name, like=None):
        """An OTIO file imported as a NEW timeline, reusing the Media Pool's clips (no duplicates);
        with `like`, given that timeline's settings (resolution and so on: Resolve gives an
        imported timeline the project's, so a vertical timeline would come back landscape)."""
        with self.lock:
            mp = self.project().GetMediaPool()
            made = _call(mp, "ImportTimelineFromFile", path, {
                "timelineName": name, "importSourceClips": False, "sourceClipsFolders": self.all_folders()})
        if made and like is not None:
            self.copy_settings(like, made)
        return made

    # a timeline's own settings, copied to a timeline made from it (frame rate comes with the import)
    TIMELINE_SETTINGS = ("timelineResolutionWidth", "timelineResolutionHeight",
                         "timelineOutputResolutionWidth", "timelineOutputResolutionHeight",
                         "timelinePixelAspectRatio", "timelineInputResMismatchBehavior",
                         "timelineOutputResMismatchBehavior", "timelineInputResMismatchUseCustomPreset",
                         "timelineOutputResMatchTimelineRes", "timelineDropFrameTimecode",
                         "timelineInterlaceProcessing", "videoMonitorFormat", "colorScienceMode",
                         "colorSpaceTimeline", "colorSpaceOutput", "superScale")

    def copy_settings(self, src, dst):
        """Give dst the settings src has where they differ (src's own, if it has custom settings).
        Returns the names copied."""
        with self.lock:
            done = []
            want = {}
            for key in self.TIMELINE_SETTINGS:
                v = _call(src, "GetSetting", key, default=None)
                if v not in (None, "") and str(_call(dst, "GetSetting", key, default="")) != str(v):
                    want[key] = v
            if not want:
                return done
            _call(dst, "SetSetting", "useCustomSettings", "1")  # (a timeline can only differ from the project with this on)
            for key in ("timelineResolutionWidth", "timelineResolutionHeight"):  # (the size first)
                if key in want:
                    _call(dst, "SetSetting", key, str(want.pop(key)))
                    done.append(key)
            for key, v in want.items():
                if _call(dst, "SetSetting", key, str(v), default=False):
                    done.append(key)
            if done:
                log(f"settings copied from “{_call(src, 'GetName', default='')}” to the new timeline: {done}")
            return done

    def positions(self, tl=None):
        """{("Video"|"Audio", n): [(start, duration)]} in frames from the timeline's start."""
        with self.lock:
            tl = tl or self.timeline()
            origin = int(_call(tl, "GetStartFrame", default=0) or 0)
            out = {}
            for kind in ("video", "audio"):
                for n in range(1, int(_call(tl, "GetTrackCount", kind, default=0) or 0) + 1):
                    out[(kind.capitalize(), n)] = [(int(i.GetStart()) - origin, int(i.GetDuration()))
                                                   for i in _call(tl, "GetItemListInTrack", kind, n, default=[]) or []]
            return out

    def delete_timeline(self, tl):
        with self.lock:
            return bool(_call(self.project().GetMediaPool(), "DeleteTimelines", [tl], default=False))

    def rename_timeline(self, tl, name):
        """True if Resolve took the new name."""
        with self.lock:
            return bool(_call(tl, "SetName", name, default=False)) and _call(tl, "GetName", default="") == name

    def timeline_by_uid(self, uid):
        for name, u, tl in self.timelines():
            if u == uid:
                return tl
        return None

    def rebuild_as_pieces(self, track, items, cuts, fps):
        """Cut a dialogue track's clips at the given frames without the razor: each clip that needs
        cutting is removed and put back as its pieces, all at once (scripts can't split a clip,
        but they can place one with exact in and out points). Every piece is checked; if any isn't
        where it should be, what was placed is removed and the original clips are put back as they
        were, and ResolveError says why. Returns the number of pieces placed."""
        with self.lock:
            tl = self.timeline()
            segs, originals, gone = [], [], []
            for it in items:
                inside = sorted(c for c in cuts if it.rec_s < c < it.rec_s + it.dur)
                if not inside:
                    continue
                if it.e_f - it.s_f != it.dur or not it.media_id:
                    raise ResolveError(f"“{it.name}” is retimed or not a plain clip, so it's cut with the razor instead.")
                edges = [it.rec_s] + inside + [it.rec_s + it.dur]
                segs += [(it.media_id, it.s_f + (a - it.rec_s), it.s_f + (b - it.rec_s), a, b - a)
                         for a, b in zip(edges, edges[1:])]
                originals.append((it.media_id, it.s_f, it.e_f, it.rec_s, it.dur))
                gone.append(it.obj)
            if not segs:
                return 0

            def placed_ok():
                have = {}
                for x in self._items_on(tl, "audio", track):
                    m = _call(x, "GetMediaPoolItem")
                    have[(str(_call(m, "GetUniqueId", default="")), int(x.GetStart()))] = int(x.GetDuration())
                return [sg for sg in segs if abs(have.get((sg[0], sg[3]), -99) - sg[4]) > 1]

            if not _call(tl, "DeleteClips", gone, False, default=False):
                raise ResolveError("Resolve wouldn't remove the clips to put them back as pieces (is the track locked?).")
            try:
                self._append(tl, "audio", track, segs, fps)
                wrong = placed_ok()
                if wrong:
                    raise ResolveError(f"{len(wrong)} of {len(segs)} pieces weren't placed where they should be.")
            except Exception:
                # put it back exactly as it was: remove what was placed in these clips' places, re-place the originals
                spans = [(o[3], o[3] + o[4]) for o in originals]
                stray = [x for x in self._items_on(tl, "audio", track)
                         if any(a <= int(x.GetStart()) < b for a, b in spans)]
                if stray:
                    _call(tl, "DeleteClips", stray, False)
                self._append(tl, "audio", track, originals, fps)
                raise
            log(f"bleed: A{track} rebuilt as {len(segs)} pieces from {len(originals)} clip(s)")
            return len(segs)

    def items_of_clip(self, tl, uid):
        """The timeline items that use the Media Pool clip with this unique id, on any track, whatever
        its type is called (so it works for a compound clip in a language not recognised yet)."""
        with self.lock:
            out = []
            for kind in ("video", "audio"):
                n = int(_call(tl, "GetTrackCount", kind, default=0) or 0)
                for t in range(1, n + 1):
                    for it in _call(tl, "GetItemListInTrack", kind, t, default=[]) or []:
                        m = _call(it, "GetMediaPoolItem")
                        if m is not None and str(_call(m, "GetUniqueId", default="")) == uid:
                            out.append(it)
            return out

    def learn_compound_type(self, mpi):
        """Remember how this Resolve words a compound clip's type (from one Ctrl+G just made)."""
        kind = str(_call(mpi, "GetClipProperty", "Type", default="") or "")
        if kind:
            self.learned_compound_types.add(kind)
        return kind

    def new_pool_items(self, before_ids):
        """Media Pool items that weren't there before (by unique id): [(name, id, item)]."""
        with self.lock:
            out, queue = [], [self.project().GetMediaPool().GetRootFolder()]
            while queue:
                folder = queue.pop(0)
                for mpi in _call(folder, "GetClipList", default=[]) or []:
                    uid = str(_call(mpi, "GetUniqueId", default=id(mpi)))
                    if uid not in before_ids:
                        out.append((_call(mpi, "GetName", default="Compound Clip"), uid, mpi))
                queue.extend(_call(folder, "GetSubFolderList", default=[]) or [])
            return out

    def each_project(self, visit, progress=lambda i, n, name: None):
        """Open every project in Resolve's current database in turn (all its project folders) and
        call visit(name) with each one open; then open the one that was open before again, in
        its folder. visit returning True stops early. The open project is saved first (Resolve
        closes it to open another). Returns how many were visited."""
        with self.lock:
            pm = self.resolve().GetProjectManager()
            cur = pm.GetCurrentProject()
            start = _call(cur, "GetName", default="") if cur else ""
            path = []  # (the folders down to the one the open project is in)
            while True:
                here = str(_call(pm, "GetCurrentFolder", default="") or "")
                if not _call(pm, "GotoParentFolder", default=False):
                    break
                path.insert(0, here)
            _call(pm, "SaveProject")
            found = []

            def walk(folders):
                for name in _call(pm, "GetProjectListInCurrentFolder", default=[]) or []:
                    found.append((list(folders), str(name)))
                for sub in list(_call(pm, "GetFolderListInCurrentFolder", default=[]) or []):
                    if _call(pm, "OpenFolder", sub, default=False):
                        walk(folders + [str(sub)])
                        _call(pm, "GotoParentFolder")
            _call(pm, "GotoRootFolder")
            walk([])
        done = 0
        try:
            for i, (folders, name) in enumerate(found):
                progress(i, len(found), name)
                with self.lock:
                    _call(pm, "GotoRootFolder")
                    if not all(_call(pm, "OpenFolder", f, default=False) for f in folders):
                        continue
                    if not _call(pm, "LoadProject", name, default=None):
                        continue
                done += 1
                if visit(name):
                    break
        finally:
            with self.lock:
                _call(pm, "GotoRootFolder")
                for f in path:
                    _call(pm, "OpenFolder", f)
                if start:
                    now = pm.GetCurrentProject()
                    if not now or _call(now, "GetName", default="") != start:
                        _call(pm, "LoadProject", start)
        return done

    def pool_paths(self):
        """The file of every clip in the project's Media Pool, all bins."""
        with self.lock:
            out, queue = set(), [self.project().GetMediaPool().GetRootFolder()]
            while queue:
                folder = queue.pop(0)
                for mpi in _call(folder, "GetClipList", default=[]) or []:
                    p = _call(mpi, "GetClipProperty", "File Path", default="")
                    if p:
                        out.add(str(p))
                queue.extend(_call(folder, "GetSubFolderList", default=[]) or [])
            return out

    def pool_ids(self):
        with self.lock:
            ids, queue = set(), [self.project().GetMediaPool().GetRootFolder()]
            while queue:
                folder = queue.pop(0)
                for mpi in _call(folder, "GetClipList", default=[]) or []:
                    ids.add(str(_call(mpi, "GetUniqueId", default=id(mpi))))
                queue.extend(_call(folder, "GetSubFolderList", default=[]) or [])
            return ids

    def project_key(self):
        with self.lock:
            p = self.project()
            return str(_call(p, "GetUniqueId", default=None) or _call(p, "GetName", default="project"))

    def timelines(self):
        """[(name, unique id, Timeline)] for every timeline in the project."""
        with self.lock:
            p = self.project()
            out = []
            for i in range(1, int(_call(p, "GetTimelineCount", default=0)) + 1):
                tl = _call(p, "GetTimelineByIndex", i)
                if tl:
                    name = _call(tl, "GetName", default="")
                    out.append((name, str(_call(tl, "GetUniqueId", default=name)), tl))
            return out

    def find_timeline(self, name):
        with self.lock:
            p = self.project()
            for i in range(1, int(_call(p, "GetTimelineCount", default=0)) + 1):
                tl = _call(p, "GetTimelineByIndex", i)
                if tl and _call(tl, "GetName", default="") == name:
                    return tl
            return None

    def timeline_names(self):
        with self.lock:
            p = self.project()
            n = int(_call(p, "GetTimelineCount", default=0))
            return {_call(_call(p, "GetTimelineByIndex", i), "GetName", default="") for i in range(1, n + 1)}

    def timeline_with_clip(self, name, mpi):
        """A new timeline holding just this clip at its start; it becomes the current timeline."""
        with self.lock:
            p = self.project()
            mp = p.GetMediaPool()
            tl = _call(mp, "CreateTimelineFromClips", name, [mpi])
            if not tl:
                tl = _call(mp, "CreateEmptyTimeline", name)
                if not tl:
                    raise ResolveError(f"Resolve couldn't create a timeline called “{name}”.")
                p.SetCurrentTimeline(tl)
                if not _call(mp, "AppendToTimeline", [mpi]):
                    raise ResolveError(f"Resolve couldn't put “{name}” on its new timeline.")
            p.SetCurrentTimeline(tl)
            self._info_cache = None
            return tl

    # ---------- subtitles ----------
    def timeline_size(self):
        with self.lock:
            tl = self.timeline()
            try:
                return (int(_call(tl, "GetSetting", "timelineResolutionWidth", default=0) or 0),
                        int(_call(tl, "GetSetting", "timelineResolutionHeight", default=0) or 0))
            except ValueError:
                return (0, 0)

    # ---------- comparing alignment models (Compare button) ----------
    def subtitle_items(self):
        """{track number: [items]} for every subtitle track of the current timeline."""
        with self.lock:
            tl = self.timeline()
            n = int(_call(tl, "GetTrackCount", "subtitle", default=0) or 0)
            return {t: list(_call(tl, "GetItemListInTrack", "subtitle", t, default=[]) or []) for t in range(1, n + 1)}

    def ensure_subtitle_tracks(self, count):
        with self.lock:
            tl = self.timeline()
            while int(_call(tl, "GetTrackCount", "subtitle", default=0) or 0) < count:
                if not _call(tl, "AddTrack", "subtitle", default=False):
                    return False
            return True

    def lock_subtitle_track(self, track, locked):
        with self.lock:
            return bool(_call(self.timeline(), "SetTrackLock", "subtitle", track, bool(locked), default=False))

    def subtitle_track_locked(self, track):
        with self.lock:
            return bool(_call(self.timeline(), "GetIsTrackLocked", "subtitle", track, default=False))

    def name_subtitle_track(self, track, name):
        with self.lock:
            return bool(_call(self.timeline(), "SetTrackName", "subtitle", track, name, default=False))

    def delete_items(self, items):
        with self.lock:
            return not items or bool(_call(self.timeline(), "DeleteClips", items, False, default=False))

    def append_subtitles(self, path, bin_name="Subtitles"):
        """Import an .srt and append it with the plain (safe) form; where it goes is up to Resolve.
        In/Out marks and the current bin are put back. Returns True if Resolve accepted it."""
        with self.lock:
            mp = self.project().GetMediaPool()
            tl = self.timeline()
            marks = _call(tl, "GetMarkInOut", default={}) or {}
            home = _call(mp, "GetCurrentFolder") or mp.GetRootFolder()
            root = mp.GetRootFolder()
            sub_bin = next((f for f in _call(root, "GetSubFolderList", default=[]) or []
                            if _call(f, "GetName", default="") == bin_name), None) \
                or _call(mp, "AddSubFolder", root, bin_name)
            try:
                if sub_bin:
                    _call(mp, "SetCurrentFolder", sub_bin)
                items = _call(mp, "ImportMedia", [path], default=None)
                if not items:
                    return False
                _call(mp, "AppendToTimeline", [items[0]])  # plain form only: the clipInfo form can crash Resolve
                return True
            finally:
                _call(mp, "SetCurrentFolder", home)
                v = marks.get("video") or marks.get("audio") or {}
                if "in" in v and "out" in v:
                    _call(tl, "SetMarkInOut", v["in"], v["out"])

    COMPARE_TAG = "textedit-compare"

    def add_compare_marker(self, t, color, name, note):
        """A marker at t (timeline seconds), tagged so Clear comparison removes only these."""
        with self.lock:
            tl = self.timeline()
            info = self.tl_info(tl)
            frame = int(round(t * info["fps"]))
            return bool(_call(tl, "AddMarker", frame, color, name, note, 1, self.COMPARE_TAG, default=False))

    def clear_compare_markers(self):
        with self.lock:
            tl = self.timeline()
            n = 0
            while n < 20000 and _call(tl, "DeleteMarkerByCustomData", self.COMPARE_TAG, default=False):
                n += 1
            return n

    def read_subtitles(self, track=1):
        """Subtitles on a subtitle track: [{"s", "e", "text"}] in timeline seconds."""
        with self.lock:
            tl = self.timeline()
            info = self.tl_info(tl)
            if int(_call(tl, "GetTrackCount", "subtitle", default=0)) < track:
                return []
            out = []
            for it in _call(tl, "GetItemListInTrack", "subtitle", track, default=[]) or []:
                start, dur = int(it.GetStart()), int(it.GetDuration())
                text = str(_call(it, "GetName", default="") or "")
                out.append({"s": (start - info["start"]) / info["fps"],
                            "e": (start + dur - info["start"]) / info["fps"],
                            "text": text.replace("\u2028", "\n").replace("\r\n", "\n")})
            out.sort(key=lambda c: c["s"])
            return out

    def clear_subtitles(self, track=1):
        with self.lock:
            tl = self.timeline()
            items = _call(tl, "GetItemListInTrack", "subtitle", track, default=[]) or []
            return not items or bool(_call(tl, "DeleteClips", items, False, default=False))

    def resolve_version(self):
        with self.lock:
            return str(_call(self.resolve(), "GetVersionString", default="unknown"))

    def probe_subtitle_placement(self, path):
        """Can this Resolve place an .srt by script? Tried on a throwaway timeline, never yours."""
        with self.lock:
            p = self.project()
            mp = p.GetMediaPool()
            original = p.GetCurrentTimeline()
            probe = _call(mp, "CreateEmptyTimeline", f"FS Text-based Editor subtitle check {int(time.time())}")
            if not probe:
                return False
            try:
                p.SetCurrentTimeline(probe)
                placed, _ = self.place_subtitles(path, 0.0)
                return placed
            finally:
                if original:
                    p.SetCurrentTimeline(original)
                _call(mp, "DeleteTimelines", [probe])
                self._info_cache = None

    def place_subtitles(self, path, first_cue_s, bin_name="Subtitles"):
        """Try to put an .srt on Subtitle 1 of the current timeline. Returns (placed, reason).

        Only the plain AppendToTimeline([item]) form is used: the clipInfo form has been reported
        to crash Resolve 21.1.2 with subtitle clips. Resolve only lines subtitles up on an empty
        Subtitle 1, and appending clears the In/Out marks, so those are checked and put back.
        Anything that lands in the wrong place is removed again.
        """
        with self.lock:
            p = self.project()
            mp = p.GetMediaPool()
            tl = self.timeline()
            info = self.tl_info(tl)
            if int(_call(tl, "GetTrackCount", "subtitle", default=0)) == 0:
                if not _call(tl, "AddTrack", "subtitle", default=False):
                    return False, "Resolve couldn't add a subtitle track."
            if _call(tl, "GetItemListInTrack", "subtitle", 1, default=[]):
                return False, ("Subtitle 1 already has subtitles, and Resolve can only line new ones up "
                               "on an empty track.")
            marks = _call(tl, "GetMarkInOut", default={}) or {}
            home = _call(mp, "GetCurrentFolder") or mp.GetRootFolder()
            root = mp.GetRootFolder()
            sub_bin = next((f for f in _call(root, "GetSubFolderList", default=[]) or []
                            if _call(f, "GetName", default="") == bin_name), None) \
                or _call(mp, "AddSubFolder", root, bin_name)
            try:
                if sub_bin:
                    _call(mp, "SetCurrentFolder", sub_bin)
                items = _call(mp, "ImportMedia", [path], default=None)
                if not items:
                    return False, "Resolve didn't import the subtitle file."
                _call(mp, "AppendToTimeline", [items[0]])  # plain form only (see above)
            finally:
                _call(mp, "SetCurrentFolder", home)
                v = marks.get("video") or marks.get("audio") or {}
                if "in" in v and "out" in v:
                    _call(tl, "SetMarkInOut", v["in"], v["out"])
            subs = _call(tl, "GetItemListInTrack", "subtitle", 1, default=[]) or []
            if not subs:
                return False, "Resolve didn't put them on the timeline (a known problem in some Resolve versions)."
            want = info["start"] + int(round(first_cue_s * info["fps"]))
            first = min(int(i.GetStart()) for i in subs)
            if abs(first - want) > 2:
                _call(tl, "DeleteClips", subs, False)
                log(f"subtitles landed at frame {first}, wanted {want}: removed")
                return False, "Resolve put them in the wrong place, so they were taken off again."
            return True, None

    # ---------- Media Pool bins ----------
    def current_folder(self):
        with self.lock:
            mp = self.project().GetMediaPool()
            return _call(mp, "GetCurrentFolder") or mp.GetRootFolder()

    def root_folder(self):
        with self.lock:
            return self.project().GetMediaPool().GetRootFolder()

    def set_folder(self, folder):
        with self.lock:
            return bool(_call(self.project().GetMediaPool(), "SetCurrentFolder", folder, default=False))

    def same_folder(self, a, b):
        ida = _call(a, "GetUniqueId", default=None)
        return a is b or (ida is not None and ida == _call(b, "GetUniqueId", default=None))

    def is_current_timeline(self, tl):
        with self.lock:
            cur = self.project().GetCurrentTimeline()
            if cur is None:
                return False
            a, b = _call(cur, "GetUniqueId", default=None), _call(tl, "GetUniqueId", default=None)
            return cur is tl or (a is not None and a == b)

    def file_clips(self, clips, folder_name="Compound Clips"):
        """Move Media Pool clips into a top-level bin called folder_name (made if missing).

        Clips already in that bin are left alone. Returns how many were moved.
        """
        with self.lock:
            mp = self.project().GetMediaPool()
            root = mp.GetRootFolder()
            folder = next((f for f in _call(root, "GetSubFolderList", default=[]) or []
                           if _call(f, "GetName", default="") == folder_name), None)
            if folder is None:
                folder = _call(mp, "AddSubFolder", root, folder_name)
                if not folder:
                    raise ResolveError(f"Resolve couldn't create a “{folder_name}” bin.")
            already = {_call(c, "GetUniqueId") for c in _call(folder, "GetClipList", default=[]) or []}
            todo = [c for c in clips if _call(c, "GetUniqueId") not in already]
            if not todo:
                return 0
            if not _call(mp, "MoveClips", todo, folder, default=False):
                raise ResolveError(f"Resolve couldn't move the compound clips into “{folder_name}”.")
            return len(todo)

    # The settings that decide what part of the picture is on screen (Inspector > Transform, Cropping,
    # Lens Correction, and Retime and Scaling's Scaling).
    FRAMING = ("ZoomX", "ZoomY", "Pan", "Tilt", "RotationAngle", "AnchorPointX", "AnchorPointY",
               "Pitch", "Yaw", "FlipX", "FlipY", "CropLeft", "CropRight", "CropTop", "CropBottom",
               "Distortion", "Scaling")

    def framing(self, item, memo=None):
        """A clip's framing settings, in one request (GetProperty with no key returns them all).
        None if Resolve doesn't say. `memo` (a dict) saves asking twice for the same clip."""
        if memo is not None and id(item) in memo:
            return memo[id(item)]
        with self.lock:
            props = _call(item, "GetProperty", default=None)
        out = {k: props.get(k) for k in self.FRAMING} if isinstance(props, dict) else None
        if memo is not None:
            memo[id(item)] = out
        return out

    def same_framing(self, a, b, memo=None):
        """True if two timeline clips are framed the same (so a seam between them is invisible);
        False if any framing setting differs, or if Resolve doesn't say (then it counts as a cut)."""
        fa, fb = self.framing(a, memo), self.framing(b, memo)
        if fa is None or fb is None:
            return False
        for key in self.FRAMING:
            va, vb = fa.get(key), fb.get(key)
            if va is None and vb is None:
                continue  # a setting this version of Resolve doesn't have
            try:
                if va is None or vb is None or abs(float(va) - float(vb)) > 1e-4:
                    return False
            except (TypeError, ValueError):
                if str(va) != str(vb):
                    return False
        return True

    def zoom_video(self, tl, zoom):
        """Set Zoom X and Y on every video clip on the timeline. Returns (clips set, clips refused)."""
        with self.lock:
            done = refused = 0
            for t in range(1, int(_call(tl, "GetTrackCount", "video", default=0)) + 1):
                for it in self._items_on(tl, "video", t):
                    mpi = _call(it, "GetMediaPoolItem")
                    if not mpi or not _call(mpi, "GetClipProperty", "File Path", default=""):
                        continue  # titles, generators: leave them be
                    _call(it, "SetProperty", "ZoomX", float(zoom))
                    _call(it, "SetProperty", "ZoomY", float(zoom))
                    try:
                        ok = abs(float(_call(it, "GetProperty", "ZoomX", default=0)) - zoom) < 1e-3
                    except (TypeError, ValueError):
                        ok = False
                    done, refused = (done + 1, refused) if ok else (done, refused + 1)
            return done, refused

    def make_vertical(self, tl, width=1080, height=1920):
        """Give this timeline its own resolution (portrait by default). True if Resolve kept it.

        A timeline can only differ from the project once "useCustomSettings" is on. Frame rate
        and everything else stay as they were.
        """
        with self.lock:
            _call(tl, "SetSetting", "useCustomSettings", "1")
            for key, val in (("timelineResolutionWidth", width), ("timelineResolutionHeight", height),
                             ("timelineOutputResolutionWidth", width), ("timelineOutputResolutionHeight", height)):
                _call(tl, "SetSetting", key, str(val))
            got = (str(_call(tl, "GetSetting", "timelineResolutionWidth", default="")),
                   str(_call(tl, "GetSetting", "timelineResolutionHeight", default="")))
            ok = got == (str(width), str(height))
            if not ok:
                log(f"vertical: asked for {width}x{height}, timeline reports {got[0]}x{got[1]}")
            return ok

    def compound_items(self, tl):
        """Clips on this timeline that are still compound clips."""
        with self.lock:
            out = []
            for kind in ("video", "audio"):
                for t in range(1, int(_call(tl, "GetTrackCount", kind, default=0)) + 1):
                    for it in self._items_on(tl, kind, t):
                        if self.is_compound(_call(it, "GetMediaPoolItem")):
                            out.append(it)
            return out

    def item_track_label(self, tl, item):
        """'V1', 'A2'... for a timeline item, or None."""
        with self.lock:
            for kind in ("video", "audio"):
                for t in range(1, int(_call(tl, "GetTrackCount", kind, default=0)) + 1):
                    if any(it is item or (_call(it, "GetUniqueId") and _call(it, "GetUniqueId") ==
                                          _call(item, "GetUniqueId")) for it in self._items_on(tl, kind, t)):
                        return f"{kind[0].upper()}{t}"
            return None

    def plain_item_count(self, tl):
        with self.lock:
            n = 0
            for kind in ("video", "audio"):
                for t in range(1, int(_call(tl, "GetTrackCount", kind, default=0)) + 1):
                    for it in self._items_on(tl, kind, t):
                        mpi = _call(it, "GetMediaPoolItem")
                        if mpi and _call(mpi, "GetClipProperty", "File Path", default=""):
                            n += 1
            return n

    def set_current_timeline(self, tl):
        with self.lock:
            self.project().SetCurrentTimeline(tl)
            self._info_cache = None

    def _items_on(self, tl, kind, track):
        return _call(tl, "GetItemListInTrack", kind, track, default=[]) or []

    def _append(self, tl, kind, track, segs, fps):
        present = set()
        for it in self._items_on(tl, kind, track):
            mpi = _call(it, "GetMediaPoolItem")
            present.add((_call(mpi, "GetUniqueId"), int(it.GetStart())))
        segs = [s for s in segs if (s[0], s[3]) not in present]
        if not segs:
            return
        mp = self.project().GetMediaPool()
        media_type = 2 if kind == "audio" else 1

        def info(seg):
            mid, s, e, rec, _ = seg
            mpi = self.mpi_by_id.get(mid)
            if mpi is None:
                raise ResolveError("A source clip is no longer in the Media Pool.")
            return {"mediaPoolItem": mpi, "startFrame": int(s),
                    "endFrame": int(e - 1 if self.end_inclusive else e),
                    "recordFrame": int(rec), "trackIndex": int(track), "mediaType": media_type}

        rest = segs
        first = segs[0]
        if not self.calibrated and abs(self.fps_by_id.get(first[0], fps) - fps) < 0.01:
            mp.AppendToTimeline([info(first)])
            placed = next((i for i in self._items_on(tl, kind, track) if int(i.GetStart()) == first[3]), None)
            if placed is None:
                raise ResolveError("Resolve didn't place the clip where expected. This needs Resolve 18.5 or later.")
            if int(placed.GetDuration()) == first[4] - 1:  # endFrame is exclusive in this version
                tl.DeleteClips([placed], False)
                self.end_inclusive = False
                mp.AppendToTimeline([info(first)])
            self.calibrated = True
            rest = segs[1:]
        if rest:
            res = mp.AppendToTimeline([info(s) for s in rest])
            log(f"append {kind}{track}: {len(rest)} clip(s) -> {len(res) if res else 0} placed")
            if not res:
                raise ResolveError("Resolve couldn't add the rebuilt clips to the timeline.")
