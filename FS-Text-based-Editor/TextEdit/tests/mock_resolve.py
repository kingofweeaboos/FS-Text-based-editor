"""A small fake of the Resolve scripting API, enough to exercise the plugin without Resolve."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))

from resolve_bridge import ResolveBridge  # noqa: E402
from timecode import frames_to_tc, tc_to_frames  # noqa: E402
import transcriber  # noqa: E402


class MPI:
    def __init__(self, uid, path, fps, frames):
        self.uid, self.path, self.fps, self.frames = uid, path, fps, frames

    def GetUniqueId(self): return self.uid
    def GetName(self): return os.path.basename(self.path)

    def GetClipProperty(self, key):
        fps = "" if self.path.lower().endswith(".wav") else str(self.fps)
        return {"File Path": self.path, "FPS": fps}.get(key)


class CompoundMPI:
    """A compound clip in the Media Pool: its contents as (kind, track, mpi, offset, dur, left)."""
    def __init__(self, uid, name, children, length):
        self.uid, self.name, self.children, self.length = uid, name, children, length
        self.fps = 24.0

    def GetUniqueId(self): return self.uid
    def GetName(self): return self.name

    type_name = "Compound"  # what Resolve calls the type: in Japanese Resolve, 複合クリップ

    def GetClipProperty(self, key):
        return {"Type": self.type_name, "File Path": "", "FPS": "24"}.get(key)


class SubtitleMPI:
    """An imported .srt in the Media Pool."""
    def __init__(self, path):
        import re
        self.path = path
        text = open(path, encoding="utf-8-sig").read()
        self.cues = []
        for block in text.strip().split("\n\n"):
            lines = block.splitlines()
            m = re.match(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)", lines[1])
            g = [int(x) for x in m.groups()]
            s = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
            e = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
            self.cues.append((s, e, "\n".join(lines[2:])))

    def GetUniqueId(self): return "srt-" + self.path
    def GetName(self): return os.path.basename(self.path)
    def GetClipProperty(self, key): return {"Type": "Subtitle", "File Path": self.path}.get(key)


class Folder:
    def __init__(self, clips=(), subs=(), name="Master"):
        self.clips, self.subs, self.name = list(clips), list(subs), name
    def GetName(self): return self.name
    def GetClipList(self): return self.clips
    def GetSubFolderList(self): return self.subs

    def walk(self):
        yield self
        for f in self.subs:
            yield from f.walk()


class TItem:
    def __init__(self, mpi, start, dur, left):
        self.mpi, self.start, self.dur, self.left = mpi, start, dur, left

    def GetStart(self): return self.start
    def GetDuration(self): return self.dur
    def GetEnd(self): return self.start + self.dur
    def GetLeftOffset(self): return self.left

    enabled = True

    def SetClipEnabled(self, on):
        self.enabled = bool(on)
        return True

    def GetClipEnabled(self):
        return self.enabled

    def SetProperty(self, key, value):
        if not hasattr(self, "props"):
            self.props = {}
        self.props[key] = value
        return True

    def GetProperty(self, key=None):
        props = getattr(self, "props", {})
        return props.get(key, 1.0) if key else dict(props)
    def GetMediaPoolItem(self): return self.mpi
    def GetName(self):
        if hasattr(self, "text"):
            return self.text.replace("\n", "\u2028")  # like Resolve: lines joined by U+2028
        if hasattr(self, "name"):
            return self.name  # a transition, title or generator with its own name
        return self.mpi.GetName() if self.mpi else "Title"


class Timeline:
    def __init__(self, fps=24.0, start=86400):
        self.fps, self.start = fps, start
        self.tracks = {"audio": {1: [], 2: [], 3: []}, "video": {1: [], 2: []}, "subtitle": {}}
        self.names = {"audio": {1: "Tobi", 2: "Interviewer"}, "video": {}}
        self.frame = start
        self.marks = None

    name, uid = "Interview Edit", "tl-1"
    def GetName(self): return self.name
    def SetName(self, name): self.name = name; return True
    def GetUniqueId(self): return self.uid
    def GetStartFrame(self): return self.start
    def GetTrackCount(self, t): return len(self.tracks[t])
    def GetTrackName(self, t, i): return self.names[t].get(i, "")
    def GetTrackSubType(self, t, i): return "mono" if t == "audio" else ""

    otio_round_down = ()  # (clip indexes whose length the export rounds down a frame, as Resolve can)

    def Export(self, path, kind, sub=None):
        import json
        if kind != "otio":
            return False
        rt = lambda v: {"OTIO_SCHEMA": "RationalTime.1", "rate": self.fps, "value": float(v)}
        tracks, k = [], 0
        for kind_name, key in (("Video", "video"), ("Audio", "audio")):
            for n in sorted(self.tracks[key]):
                kids, pos = [], self.start
                for it in sorted(self.tracks[key][n], key=lambda i: i.start):
                    if it.start > pos:
                        kids.append({"OTIO_SCHEMA": "Gap.1", "name": "", "metadata": {}, "effects": [], "markers": [],
                                     "enabled": True, "source_range": {"OTIO_SCHEMA": "TimeRange.1",
                                     "start_time": rt(0), "duration": rt(it.start - pos)}})
                    dur = it.dur - (1 if k in self.otio_round_down else 0)
                    k += 1
                    if isinstance(it.mpi, CompoundMPI):
                        kids.append({"OTIO_SCHEMA": "Stack.1", "name": it.mpi.name, "children": [],
                                     "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": rt(0), "duration": rt(dur)}})
                    else:
                        kids.append({"OTIO_SCHEMA": "Clip.2", "name": it.mpi.GetName() if it.mpi else "Title", "enabled": it.enabled,
                                     "effects": [], "markers": [],
                                     "metadata": {"Resolve_OTIO": {"Link Group ID": None}},
                                     "source_range": {"OTIO_SCHEMA": "TimeRange.1", "start_time": rt(it.left), "duration": rt(dur)},
                                     "media_references": {"DEFAULT_MEDIA": {"OTIO_SCHEMA": "ExternalReference.1",
                                                          "target_url": getattr(it.mpi, "path", "")}},
                                     "active_media_reference_key": "DEFAULT_MEDIA"})
                    pos = it.start + dur
                tracks.append({"OTIO_SCHEMA": "Track.1", "kind": kind_name, "name": f"{kind_name} {n}", "metadata": {},
                               "source_range": None, "effects": [], "markers": [], "enabled": True, "children": kids})
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"OTIO_SCHEMA": "Timeline.1", "name": self.name, "metadata": {},
                       "global_start_time": rt(self.start),
                       "tracks": {"OTIO_SCHEMA": "Stack.1", "name": "", "children": tracks}}, f)
        return True

    def AddTrack(self, kind, sub=None):
        self.tracks[kind][len(self.tracks[kind]) + 1] = []
        return True

    def SetTrackName(self, kind, i, name):
        self.names.setdefault(kind, {})[i] = name
        return True

    def SetTrackLock(self, kind, i, locked):
        if not hasattr(self, "locked"):
            self.locked = set()
        (self.locked.add if locked else self.locked.discard)((kind, i))
        return True

    def GetIsTrackLocked(self, kind, i):
        return (kind, i) in getattr(self, "locked", set())

    def AddMarker(self, frame, color, name, note, duration, custom=""):
        if not hasattr(self, "markers"):
            self.markers = {}
        if frame in self.markers:
            return False  # one marker per frame, as in Resolve
        self.markers[frame] = {"color": color, "name": name, "note": note, "duration": duration, "customData": custom}
        return True

    def GetMarkers(self):
        return dict(getattr(self, "markers", {}))

    def DeleteMarkerByCustomData(self, custom):
        for f, m in sorted(getattr(self, "markers", {}).items()):
            if m["customData"] == custom:
                del self.markers[f]
                return True
        return False

    def GetSetting(self, k):
        custom = getattr(self, "custom", {})
        if k in custom and custom.get("useCustomSettings") == "1":
            return custom[k]
        return {"timelineFrameRate": str(self.fps), "timelineDropFrameTimecode": "0",
                "timelineResolutionWidth": "1920", "timelineResolutionHeight": "1080"}.get(k)

    def SetSetting(self, k, v):
        # like Resolve: a timeline's own resolution only sticks once custom settings are on
        if not hasattr(self, "custom"):
            self.custom = {}
        if k != "useCustomSettings" and self.custom.get("useCustomSettings") != "1":
            return False
        self.custom[k] = str(v)
        return True

    def GetItemListInTrack(self, t, i):
        return sorted(self.tracks[t].get(i, []), key=lambda x: x.start)

    def DeleteClips(self, items, ripple=False):
        ids = {id(x) for x in items}
        for t in self.tracks.values():
            for k in t:
                t[k] = [x for x in t[k] if id(x) not in ids]
        return True

    playing_since = None  # wall-clock time playback started, or None when stopped

    def _now_frame(self):
        import time
        if self.playing_since is None:
            return self.frame
        return self.frame + int((time.time() - self.playing_since) * self.fps)

    def toggle_play(self):
        import time
        if self.playing_since is None:
            self.playing_since = time.time()
        else:
            self.frame = self._now_frame()
            self.playing_since = None

    live_readings = False  # real Resolve (Edit page) reports the start frame while playing

    block_while_playing = False  # worst case: Resolve doesn't answer scripts until playback stops

    def GetCurrentTimecode(self):
        import time
        while self.block_while_playing and self.playing_since is not None:
            time.sleep(0.02)
        return frames_to_tc(self._now_frame() if self.live_readings else self.frame, self.fps)

    ignores_seek_while_playing = False  # as Resolve does (set by the tests that need it)

    def SetCurrentTimecode(self, tc):
        import time
        if self.ignores_seek_while_playing and self.playing_since is not None:
            return True  # Resolve says yes, and carries on playing from where it was
        self.frame = tc_to_frames(tc, self.fps)
        if self.playing_since is not None:
            self.playing_since = time.time()
        return True

    mark_basis = "rel"  # how this fake Resolve reads SetMarkInOut frames

    def GetMarkInOut(self):
        if not self.marks:
            return {}
        off = self.start if self.mark_basis == "rel" else 0
        return {"video": {"in": self.marks[0] - off, "out": self.marks[1] - off},
                "audio": {"in": self.marks[0] - off, "out": self.marks[1] - off}}

    def SetMarkInOut(self, i, o, *a):
        off = self.start if self.mark_basis == "rel" else 0
        self.marks = (i + off, o + off)  # stored as absolute frames
        return True

    def ClearMarkInOut(self, *a):
        self.marks = None
        return True


class MediaPool:
    def __init__(self, tl, end_inclusive):
        self.tl, self.end_inclusive = tl, end_inclusive
        self.project = None
        self.timelines = [tl]

    root = None

    def GetRootFolder(self):
        if self.root is None:
            self.root = Folder()
        return self.root

    current = None
    locked_subtitle_1 = "next"  # what Resolve does with subtitles when Subtitle 1 is locked (see above)
    subtitle_append = "works"  # or "nothing" (21.1.2 reports) or "end" (lands after the last clip)
    imported = ()

    def ImportMedia(self, paths):
        out = []
        for p in paths:
            if p in self.imported:
                return None  # like Resolve: a path already imported gives nothing
            self.imported = tuple(self.imported) + (p,)
            if p.lower().endswith(".srt"):
                m = SubtitleMPI(p)
                self.GetCurrentFolder().clips.append(m)
                out.append(m)
        return out or None

    def GetCurrentFolder(self):
        return self.current or self.GetRootFolder()

    def SetCurrentFolder(self, folder):
        self.current = folder
        return True

    def AddSubFolder(self, parent, name):
        f = Folder(name=name)
        parent.subs.append(f)
        self.current = f  # like Resolve: the new bin becomes the current one
        return f

    def MoveClips(self, clips, target):
        for f in self.GetRootFolder().walk():
            f.clips = [c for c in f.clips if c not in clips]
        target.clips.extend(clips)
        self.current = target  # like Resolve: you end up looking at where the clips went
        return True

    def DeleteTimelines(self, timelines):
        self.timelines = [t for t in self.timelines if t not in timelines]
        return True

    def CreateTimelineFromClips(self, name, clips):
        tl = self.CreateEmptyTimeline(name)
        if tl is None:
            return None
        rec = tl.start
        for mpi in clips:
            n = getattr(mpi, "length", None) or getattr(mpi, "frames", 240)
            tl.tracks["video"][1].append(TItem(mpi, rec, n, 0))
            tl.tracks["audio"][1].append(TItem(mpi, rec, n, 0))
            rec += n
        return tl

    import_offset = 0  # (frames an import puts clips off by, to test the check)
    import_ignores_enabled = False  # (an import that brings every clip in switched on)

    def ImportTimelineFromFile(self, path, opts=None):
        import json
        opts = opts or {}
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        name = opts.get("timelineName") or doc.get("name", "Imported")
        if any(t.GetName() == name for t in self.timelines):
            return None
        by_path = {}
        for t in self.timelines:  # (the demo's clips are used on its timeline rather than kept in a bin)
            for kind in ("video", "audio"):
                for its in t.tracks.get(kind, {}).values():
                    for it in its:
                        if getattr(it.mpi, "path", None):
                            by_path[it.mpi.path] = it.mpi
        for folder in opts.get("sourceClipsFolders") or [self.GetRootFolder()]:
            for c in getattr(folder, "clips", []):
                by_path[getattr(c, "path", None)] = c
        like = self.tl or self.timelines[0]
        tl = Timeline(like.fps, int(doc["global_start_time"]["value"]))
        tl.tracks = {"audio": {}, "video": {}, "subtitle": {}}
        tl.names = {"audio": dict(like.names.get("audio", {})), "video": {}}
        tl.name, tl.uid = name, f"tl-{len(self.timelines) + 1}"
        count = {"Video": 0, "Audio": 0}
        for tr in doc["tracks"]["children"]:
            count[tr["kind"]] += 1
            key = tr["kind"].lower()
            items = tl.tracks[key].setdefault(count[tr["kind"]], [])
            pos = tl.start
            for c in tr["children"]:
                d = int(round(c["source_range"]["duration"]["value"]))
                if c["OTIO_SCHEMA"].startswith("Clip"):
                    mpi = by_path.get(c["media_references"]["DEFAULT_MEDIA"]["target_url"])
                    if mpi is not None:
                        ti = TItem(mpi, pos + self.import_offset, d, int(round(c["source_range"]["start_time"]["value"])))
                        if not self.import_ignores_enabled:
                            ti.enabled = c.get("enabled", True)
                        items.append(ti)
                pos += d
        self.timelines.append(tl)
        return tl

    def CreateEmptyTimeline(self, name):
        if any(t.GetName() == name for t in self.timelines):
            return None  # Resolve refuses duplicate names
        like = self.tl or self.timelines[0]  # (no timeline open: the project's settings)
        tl = Timeline(like.fps, like.start)
        tl.tracks = {"audio": {1: []}, "video": {1: []}, "subtitle": {}}
        tl.names = {"audio": {}, "video": {}}
        tl.name, tl.uid = name, f"tl-{len(self.timelines) + 1}"
        tl.folder = self.GetCurrentFolder()
        self.timelines.append(tl)
        if self.project:
            self.project.SetCurrentTimeline(tl)
        return tl

    def AppendToTimeline(self, infos):
        if infos and isinstance(infos[0], dict) and isinstance(infos[0].get("mediaPoolItem"), SubtitleMPI):
            raise AssertionError("clipInfo form with a subtitle clip: this crashes Resolve 21.1.2")
        if infos and isinstance(infos[0], SubtitleMPI):
            m, tl = infos[0], self.tl
            tl.marks = None  # side effect reported for real Resolve
            if self.subtitle_append == "nothing":
                return [None]
            # Where does it go? Subtitle 1, and only if it's empty. Nobody knows what Resolve does when
            # Subtitle 1 is locked, so that's a switch: "next" (the next unlocked, empty track),
            # "nothing" (places nothing), "end" (goes on Subtitle 1 anyway, at the end of the timeline).
            locked = getattr(tl, "locked", set())
            target = 1
            if ("subtitle", 1) in locked:
                how = self.locked_subtitle_1
                if how == "nothing":
                    return [None]
                if how == "next":
                    free = [n for n in sorted(tl.tracks["subtitle"]) if n > 1 and ("subtitle", n) not in locked
                            and not tl.tracks["subtitle"][n]]
                    if not free:
                        return [None]
                    target = free[0]
            if tl.tracks["subtitle"].get(target) and not (target == 1 and ("subtitle", 1) in locked):
                return [None]  # only onto an empty track
            track = tl.tracks["subtitle"].setdefault(target, [])
            if ("subtitle", 1) in locked and target == 1 and self.locked_subtitle_1 == "end":
                self_end = True
            else:
                self_end = False
            shift = 0
            if self.subtitle_append == "end" or self_end:
                shift = max((i.start + i.dur for tr in ("video", "audio") for its in tl.tracks[tr].values()
                             for i in its), default=tl.start) - tl.start
            for s, e, text in m.cues:
                it = TItem(None, tl.start + shift + int(round(s * tl.fps)), max(1, int(round((e - s) * tl.fps))), 0)
                it.text = text
                track.append(it)
            return track
        out = []
        for ci in infos:
            s, e = ci["startFrame"], ci["endFrame"]
            src = (e - s + 1) if self.end_inclusive else (e - s)
            mpi = ci["mediaPoolItem"]
            dur = int(round(src * self.tl.fps / mpi.fps))
            rec, tr = ci["recordFrame"], ci["trackIndex"]
            kinds = {1: ["video"], 2: ["audio"]}.get(ci.get("mediaType"), ["video", "audio"])
            for kind in kinds:
                for other in self.tl.tracks[kind][tr]:
                    if other.start < rec + dur and rec < other.start + other.dur:
                        raise AssertionError(f"overlap on {kind}{tr} at {rec}")
                it = TItem(mpi, rec, dur, s)
                self.tl.tracks[kind][tr].append(it)
                out.append(it)
        return out


class Project:
    name = "Demo"

    def __init__(self, tl, pool):
        self.tl, self.pool = tl, pool
        pool.project = self

    def GetName(self): return self.name

    def GetUniqueId(self): return f"proj-{id(self)}"
    def GetName(self): return "Demo project"
    def GetTimelineCount(self): return len(self.pool.timelines)
    def GetTimelineByIndex(self, i): return self.pool.timelines[i - 1]
    def GetCurrentTimeline(self): return self.tl

    resolve = None

    def SetCurrentTimeline(self, tl):
        if tl is not self.tl and self.resolve is not None:
            self.resolve.focus = None  # like Resolve 20.1+: the timeline panel loses keyboard focus
        self.tl = tl
        self.pool.tl = tl
        return True
    def GetMediaPool(self): return self.pool
    def GetSetting(self, k): return None


class Resolve:
    EXPORT_OTIO, EXPORT_NONE, EXPORT_DRT = "otio", "none", "drt"
    page_switch_time = 0.0  # seconds Resolve needs to switch pages; keys sent meanwhile are lost

    def __init__(self, project):
        self.project = project
        self.page, self.ready_at = "edit", 0.0
        self.focus = "timeline"  # which panel has the keyboard: "timeline", "media pool", None

    def OpenPage(self, name):
        import time
        if name != self.page:
            self.page = name
            self.ready_at = time.time() + self.page_switch_time
        return True

    def GetCurrentPage(self):
        import time
        return self.page if time.time() >= self.ready_at else ""

    def busy(self):
        import time
        return time.time() < self.ready_at
    def GetProductName(self): return "DaVinci Resolve Studio"
    version = "21.1.2.mock"
    def GetVersionString(self): return self.version
    def GetProjectManager(self): return self
    def GetCurrentProject(self): return self.project

    # projects in folders (for going through every project): {folder path tuple: {name: project}}
    library = None
    folder = ()
    saved = 0

    def _lib(self):
        if self.library is None:
            self.library = {(): {self.project.GetName(): self.project}}
        return self.library
    def GetCurrentFolder(self): return self.folder[-1] if self.folder else "Root"
    def GotoRootFolder(self):
        self.folder = (); return True
    def GotoParentFolder(self):
        if not self.folder:
            return False
        self.folder = self.folder[:-1]; return True
    def OpenFolder(self, name):
        if self.folder + (name,) in self._lib():
            self.folder = self.folder + (name,); return True
        return False
    def GetFolderListInCurrentFolder(self):
        n = len(self.folder)
        return sorted({k[n] for k in self._lib() if len(k) > n and k[:n] == self.folder})
    def GetProjectListInCurrentFolder(self): return sorted(self._lib().get(self.folder, {}))
    def SaveProject(self):
        self.saved += 1; return True
    def LoadProject(self, name):
        p = self._lib().get(self.folder, {}).get(name)
        if p is None:
            return None
        self.project = p
        return p


class MockBridge(ResolveBridge):
    def __init__(self, resolve):
        super().__init__()
        self._mock = resolve

    def _connect_raw(self):
        return self._mock


FPS = 24.0
START = 86400

CONVERSATION = [
    (2, "So Tobi, when did you first get into filmmaking?"),
    (1, "So um the first time I picked up a camera I was maybe eleven years old. "
        "My dad had this old camcorder and uh I just started filming everything. "
        "The dog, the neighbours, the weather. Nothing interesting really."),
    (2, "And what kept you going?"),
    (1, "I think what hooked me was the editing. You know, cutting it together after. "
        "Finding the moment where it all clicks. Um and honestly that's still the part I love most."),
]


def conversation_words(bleed=True, shift_scale=1.0, every=False):
    """Per-track word lists. Each mic also hears the other person faintly (bleed).

    Like real Whisper output, the bleed copies don't line up with the original: timings are
    off by a few hundred ms, some words are misheard and some are missed.
    """
    out = {1: [], 2: []}
    spans = {1: [], 2: []}
    t = 0.6
    for spk, text in CONVERSATION:
        other = 2 if spk == 1 else 1
        for n, w in enumerate(text.split()):
            d = 0.18 + 0.035 * len(w)
            word = {"w": w, "s": round(t, 3), "e": round(t + d, 3), "db": -20.0,
                    "p": 0.42 if w in ("camcorder", "neighbours,") else 0.95}
            out[spk].append(word)
            spans[spk].append((t, t + d))
            if bleed and (every or n % 3 != 2):
                heard = w if n % 2 == 0 else (w[0].upper() + w[1:][::-1])  # some misheard
                shift = (0.35 if n % 4 else -0.25) * shift_scale
                out[other].append(dict(word, w=heard, s=round(t + shift, 3), e=round(t + d + shift, 3),
                                       db=-30.0, p=0.6))
            t += d + 0.06
            if w.endswith((".", "?")):
                t += 1.1
        t += 0.3
    for v in out.values():
        v.sort(key=lambda w: w["s"])
    return out, spans


def conversation_levels(spans, track, length=120.0, hop=0.05, own=None, bleed=None):
    """Envelope for one mic: its speaker loud, the other speaker as quieter bleed, room tone between."""
    import base64
    other = 2 if track == 1 else 1
    db = []
    for k in range(int(length / hop)):
        t = (k + 0.5) * hop
        v = -62
        if any(a <= t < b for a, b in spans[other]):
            v = bleed if bleed is not None else (-34 if track == 1 else -38)  # bleed
        if any(a <= t < b for a, b in spans[track]):
            v = own if own is not None else (-18 if track == 1 else -24)
        db.append(v + 100)
    return {"v": 1, "hop": hop, "db": base64.b64encode(bytes(db)).decode()}


def make_timeline(end_inclusive=True, gap_on_a2=False):
    tl = Timeline(FPS, START)
    pool = MediaPool(tl, end_inclusive)
    cam = MPI("cam", "/demo/A001_cam.mov", FPS, int(FPS * 120))
    tobi = MPI("tobi", "/demo/tobi audio.WAV", FPS, int(FPS * 120))
    host = MPI("host", "/demo/host audio.WAV", FPS, int(FPS * 120))
    n = int(FPS * 75)
    tl.tracks["video"][1].append(TItem(cam, START, n, 0))
    tl.tracks["audio"][1].append(TItem(tobi, START, n, 0))
    if gap_on_a2:
        a = int(FPS * 30)
        tl.tracks["audio"][2].append(TItem(host, START, a, 0))
        tl.tracks["audio"][2].append(TItem(host, START + a + 48, n - a - 48, a + 48))
    else:
        tl.tracks["audio"][2].append(TItem(host, START, n, 0))
    return tl, pool, {"cam": cam, "tobi": tobi, "host": host}


def seed_cache(media, bleed=True, levels=True):
    words, spans = conversation_words(bleed)
    transcriber.save(media["tobi"].path, {"v": 2, "words": words[1], "overrides": {}})
    transcriber.save(media["host"].path, {"v": 2, "words": words[2], "overrides": {}})
    if levels:
        transcriber.save_levels(media["tobi"].path, conversation_levels(spans, 1))
        transcriber.save_levels(media["host"].path, conversation_levels(spans, 2))


def make_demo_bridge():
    tl, pool, media = make_timeline()
    pool.root = Folder([media["cam"], CompoundMPI("cc1", "Tobi answer", [
        ("video", 1, media["cam"], 0, 240, 120), ("audio", 1, media["tobi"], 0, 240, 120),
        ("audio", 2, media["host"], 0, 240, 120)], 240)])
    tl.block_while_playing = bool(os.environ.get("MOCK_BLOCKING"))
    pool.subtitle_append = os.environ.get("MOCK_SUBS", "works")
    if os.environ.get("MOCK_AUDIO"):  # real mic recordings, so detailed waveforms can be built
        import tempfile
        make_real_audio(media, tempfile.mkdtemp(prefix="te-demo-audio-"))
    seed_cache(media)
    return MockBridge(Resolve(Project(tl, pool)))


def make_real_audio(media, folder, seconds=80):
    """Write a real file for each mic and point its clip at it: sound where that person talks
    (with a burst per syllable, so a detailed waveform shows shape), faint bleed of the other."""
    import wave
    import numpy as np
    os.makedirs(folder, exist_ok=True)
    words, spans = conversation_words(True)
    rng = np.random.default_rng(3)
    rate = 16000
    for track, key in ((1, "tobi"), (2, "host")):
        sig = rng.normal(0, 0.002, rate * seconds)
        for w in words[track]:
            n0, n1 = int(w["s"] * rate), int(w["e"] * rate)
            if n1 <= n0:
                continue
            syll = max(1, len(w["w"]) // 3)              # roughly a burst per syllable
            env = np.zeros(n1 - n0)
            for k in range(syll):
                a, b = int((n1 - n0) * k / syll), int((n1 - n0) * (k + 1) / syll)
                env[a:b] = np.hanning(b - a) * rng.uniform(0.4, 1.0)
            sig[n0:n1] += rng.normal(0, 1, n1 - n0) * env * 0.3
        other = 2 if track == 1 else 1
        for w in words[other]:
            n0, n1 = int(w["s"] * rate), int(w["e"] * rate)
            sig[n0:n1] += rng.normal(0, 0.02, max(0, n1 - n0))
        path = os.path.join(folder, os.path.basename(media[key].path))
        with wave.open(path, "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate)
            f.writeframes((np.clip(sig, -1, 1) * 32000).astype("<i2").tobytes())
        media[key].path = path


class FakeDriver:
    """Plays the part of Resolve's keyboard: In/Out marks, ripple delete, undo and redo."""
    available = True

    def __init__(self, tl, out_inclusive=True, unselected=()):
        import keys
        self._tl = tl
        self.project = None  # when set, keys act on the project's current timeline, like Resolve
        self.out_inclusive = out_inclusive
        self.unselected = set(unselected)  # tracks with Auto Track Selector off, e.g. {("audio", 2)}
        self.mark_in = self.mark_out = None
        self.history, self.future = [], []
        self.cmds = {v: k for k, v in keys.PRESETS["resolve"]["keys"].items() if v}
        self.decompose_key = "Alt+D"
        self.pressed = []

    @property
    def tl(self):
        return self.project.tl if self.project else self._tl

    def focus_resolve(self): pass
    def focus_panel(self): pass

    resolve = None  # when set, keys sent while Resolve is busy switching pages are lost

    # Resolve's New Compound Clip: a naming dialog, then a compound clip of the selection
    new_compound_key = "Alt+N"
    razor_key = "Ctrl+B"
    dialog = None
    selected_after_compound = True  # is the new compound clip left selected? (Resolve: assumed so)

    def resolve_window_titled(self, words):
        return bool(self.dialog) and words.lower() in self.dialog["title"].lower()

    dialog_title = "New Compound Clip"

    def resolve_windows(self):
        out = [(1, "DaVinci Resolve Studio - Interview")]
        if self.dialog:
            out.append((2, self.dialog["title"]))
        return out

    def resolve_in_front(self):
        return True

    def type_text(self, text):
        self.pressed.append(f"type:{text}")
        if self.dialog is not None:
            self.dialog["name"] = text
        return True

    def _make_compound(self, name):
        sel = [i for i in getattr(self, "selected", []) or []]
        if not sel:
            return
        tl = self.tl
        where = {}
        for kind, tracks in tl.tracks.items():
            for n, items in tracks.items():
                for i in items:
                    if i in sel:
                        where[id(i)] = (kind, n)
        c0 = min(i.start for i in sel)
        c1 = max(i.start + i.dur for i in sel)
        children = [(where[id(i)][0], where[id(i)][1], i.mpi, i.start - c0, i.dur, i.left) for i in sel if id(i) in where]
        pool = self.project.pool if self.project else None
        n_made = getattr(self, "_compounds_made", 0) + 1
        self._compounds_made = n_made
        comp = CompoundMPI(f"cc-new{n_made}", name, children, c1 - c0)
        self.history.append(self._snap()); self.future.clear()
        new_items = []
        for kind in ("video", "audio"):
            tracks_used = sorted({where[id(i)][1] for i in sel if where.get(id(i), ("",))[0] == kind})
            if not tracks_used:
                continue
            for n in tracks_used:
                tl.tracks[kind][n] = [i for i in tl.tracks[kind][n] if i not in sel]
            it = TItem(comp, c0, c1 - c0, 0)
            tl.tracks[kind][tracks_used[0]].append(it)
            tl.tracks[kind][tracks_used[0]].sort(key=lambda x: x.start)
            new_items.append(it)
        if pool is not None:
            pool.GetRootFolder().clips.append(comp)
        self.selected = new_items if self.selected_after_compound else []

    min_hold = 0.0  # like Resolve: a key released quicker than this is ignored (tests set it)

    def send(self, combo, wait=0, hold=0.0):
        if self.min_hold and hold < self.min_hold:
            self.pressed.append(f"ignored:{combo}")
            return
        if self.dialog is not None:  # a dialog has the keyboard
            self.pressed.append(f"dialog:{combo}")
            if combo in ("Enter", "Return"):
                name = self.dialog["name"]
                self.dialog = None
                self._make_compound(name)
            elif combo == "Escape":
                self.dialog = None
            return
        if combo == self.razor_key:  # Resolve's razor: every unlocked track, at the playhead
            self.pressed.append("razor")
            tl = self.tl
            locked = getattr(tl, "locked", set())
            f = tl.frame
            for kind in ("video", "audio"):
                for n, items in tl.tracks[kind].items():
                    if (kind, n) in locked:
                        continue
                    for i, it in enumerate(list(items)):
                        if it.start < f < it.start + it.dur:
                            k = f - it.start
                            a = TItem(it.mpi, it.start, k, it.left)
                            b = TItem(it.mpi, f, it.dur - k, it.left + k)
                            items[i:i + 1] = [a, b]
                            break
            return
        if combo == self.new_compound_key:
            self.pressed.append("new_compound")
            if getattr(self, "selected", None):
                self.dialog = {"title": self.dialog_title, "name": f"Compound Clip {getattr(self, '_compounds_made', 0) + 1}"}
            return
        cmd = self.cmds.get(combo, combo)
        self.pressed.append(cmd)
        if self.resolve is not None and self.resolve.busy():
            self.dropped = getattr(self, "dropped", 0) + 1
            return
        if cmd == "focus_timeline" and self.resolve is not None:
            self.resolve.focus = "timeline"
            return
        timeline_key = cmd in ("select_all", "ripple_delete", "deselect") or combo in ("Shift+V", self.decompose_key)
        if timeline_key and self.resolve is not None and self.resolve.focus != "timeline":
            self.ignored = getattr(self, "ignored", 0) + 1  # went to another panel
            return
        getattr(self, "_" + cmd, lambda: None)()
        if cmd == "Space":
            self.tl.toggle_play()
        if cmd in ("K", "stop") and self.tl.playing_since is not None:
            self.tl.toggle_play()          # Stop: always stops
        if cmd in ("L", "play_forward") and self.tl.playing_since is None:
            self.tl.toggle_play()          # Play forward: plays if stopped
        if combo == "Shift+V":  # Select Nearest Clip/Gap: like Resolve, one track only
            p = self.tl.frame
            under = [i for kind in ("video", "audio") for n in sorted(self.tl.tracks[kind])
                     for i in self.tl.tracks[kind][n] if i.start <= p < i.start + i.dur]
            self.selected = under[:1]
        if cmd == "select_all":
            self.selected = [i for tr in self.tl.tracks.values() for its in tr.values() for i in its]
        if combo == self.decompose_key and getattr(self, "selected", None):
            comps = [i for i in self.selected if isinstance(i.mpi, CompoundMPI)]
            if comps:
                self.history.append(self._snap()); self.future.clear()
            for kind, tracks in self.tl.tracks.items():
                for n in list(tracks):
                    for comp in [i for i in tracks[n] if i in comps]:
                        # like Resolve: a selected picture piece becomes the picture clips inside,
                        # a selected sound piece becomes the sound clips
                        tracks[n] = [i for i in tracks[n] if i is not comp]
                        for k, track, mpi, off, dur, left in comp.mpi.children:
                            if k == kind:
                                self.tl.tracks[k].setdefault(track, []).append(
                                    TItem(mpi, comp.start + off, dur, left))
            self.selected = []
        if cmd == "C":  # razor at the playhead on every track, like Resolve's split
            self.history.append(self._snap()); self.future.clear()
            for tracks in self.tl.tracks.values():
                for n, items in tracks.items():
                    new = []
                    for it in items:
                        p = self.tl.frame
                        if it.start < p < it.start + it.dur:
                            new += [TItem(it.mpi, it.start, p - it.start, it.left),
                                    TItem(it.mpi, p, it.start + it.dur - p, it.left + p - it.start)]
                        else:
                            new.append(it)
                    tracks[n] = new

    def _snap(self):
        return {k: {n: [(i.mpi, i.start, i.dur, i.left, getattr(i, "text", None)) for i in v] for n, v in t.items()}
                for k, t in self.tl.tracks.items()}

    def _restore(self, snap):
        for k, t in snap.items():
            for n, v in t.items():
                items = []
                for mpi, start, dur, left, text in v:
                    it = TItem(mpi, start, dur, left)
                    if text is not None:
                        it.text = text
                    items.append(it)
                self.tl.tracks[k][n] = items

    def _mark_in(self): self.mark_in = self.tl.frame
    def _mark_out(self): self.mark_out = self.tl.frame
    def _clear_marks(self):
        self.mark_in = self.mark_out = None
        self.tl.marks = None

    def _ripple_delete(self):
        if self.mark_in is not None and self.mark_out is not None:
            m_in, m_out = self.mark_in, self.mark_out
        elif self.tl.marks:
            m_in, m_out = self.tl.marks
        else:
            return
        if not (self.tl.start <= m_in <= m_out):
            return  # marks off the timeline: Resolve does nothing
        c0, c1 = m_in, m_out + (1 if self.out_inclusive else 0)
        self.history.append(self._snap())
        self.future.clear()
        for kind, tracks in self.tl.tracks.items():
            for n, items in tracks.items():
                if (kind, n) in self.unselected:
                    continue
                new = []
                for it in items:
                    s, e = it.start, it.start + it.dur
                    for x0, x1 in ((s, min(e, c0)), (max(s, c1), e)):
                        if x1 > x0:
                            shift = (c1 - c0) if x0 >= c1 else 0
                            piece = TItem(it.mpi, x0 - shift, x1 - x0, it.left + (x0 - s))
                            if hasattr(it, "text"):
                                piece.text = it.text  # a caption keeps its words, as in Resolve
                            new.append(piece)
                tracks[n] = new

    def _undo(self):
        if self.history:
            self.future.append(self._snap())
            self._restore(self.history.pop())

    def _redo(self):
        if self.future:
            self.history.append(self._snap())
            self._restore(self.future.pop())


