"""FS Text-based Editor for DaVinci Resolve - local server.

Run:  python server.py            (connects to the running Resolve Studio)
      python server.py --mock     (demo data, no Resolve needed)
Then the plugin window (or a browser) opens http://127.0.0.1:47615
"""
from __future__ import annotations

import bisect
import json
import os
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import keys as keymod  # noqa: E402
import transcriber  # noqa: E402
from native import NativeEditor  # noqa: E402
from transport import KeyWatcher, Transport  # noqa: E402
from model import LockedError, build_cues, build_tokens, cut_points, glossary_hints, source_on_timeline, removed_intervals, ripple_cut, snapshot, srt  # noqa: E402
from resolve_bridge import NoTimeline, ResolveBridge, ResolveError, _call  # noqa: E402

PORT = int(os.environ.get("TEXTEDIT_PORT", "47615"))
try:
    with open(os.path.join(os.path.dirname(HERE), "VERSION"), encoding="utf-8") as _f:
        BUILD = _f.read().strip()
except OSError:
    BUILD = "dev"
WEB = os.path.join(os.path.dirname(HERE), "web")


class _BuddyController:
    """What Buddy's sync (buddy_sync) asks of Resolve, through this plugin's own connection."""

    def __init__(self, bridge):
        self.b = bridge
        self.resolve = bridge.resolve()

    def get_project(self):
        return self.b.project()

    def get_current_timeline(self):
        """The open timeline, or None (as Buddy's controller does: syncing from the Media Pool
        needs none)."""
        return self.b.project().GetCurrentTimeline() or None

    def get_current_bin(self):
        pool = self.b.project().GetMediaPool()
        return _call(pool, "GetCurrentFolder") or pool.GetRootFolder()

    def get_bin_clips(self, folder, recursive=False):
        # real media only: a clip with a file of its own (by its path, not its type name, which
        # Resolve gives in its own language)
        out = [c for c in (_call(folder, "GetClipList", default=[]) or [])
               if str(_call(c, "GetClipProperty", "File Path", default="") or "")]
        if recursive:
            for sub in _call(folder, "GetSubFolderList", default=[]) or []:
                out += self.get_bin_clips(sub, True)
        return out

    def export_timeline_otio(self, timeline, path):
        r = self.resolve
        return bool(_call(timeline, "Export", path, getattr(r, "EXPORT_OTIO", None), getattr(r, "EXPORT_NONE", None),
                          default=False)) and os.path.isfile(path)

    def import_timeline_file(self, path, name):
        pool = self.b.project().GetMediaPool()
        return _call(pool, "ImportTimelineFromFile", path, {
            "timelineName": name, "importSourceClips": False, "sourceClipsFolders": self.b.all_folders()})


class Stopped(BaseException):
    """Stop pressed: unwinds the running action at a safe point. A BaseException, so code that
    catches every error (transcription's retry on the CPU, say) doesn't mistake it for a failure."""


def _unexpected(what, e, changed=None):
    """An error nobody planned for, said so (with the technical text kept for reporting it) rather
    than shown bare, which reads as nonsense ("'<' not supported between ...")."""
    after = " Nothing on your timeline was changed." if changed is False else \
        " Check the timeline in Resolve (Undo works) before trying again." if changed else ""
    return (f"{what} ran into an unexpected problem and stopped.{after} If it happens again, send the "
            f"helper's log (or this message) so it can be fixed. Details: {type(e).__name__}: {e}")


def _moments(items, tracks, fps):
    """What each analyzed audio track plays, moment by moment: {track: [[recording, start, end,
    offset]]} in timeline frames, with neighbouring clips that continue the same recording joined
    (so a copy cut into pieces, on or off, reads the same as the original)."""
    out = {t: [] for t in tracks}
    for it in sorted((i for i in items if i.kind == "audio" and i.track in out), key=lambda i: i.rec_s):
        off = int(round(it.s_f / (it.clip_fps or fps) * fps)) - it.rec_s
        segs = out[it.track]
        if segs and segs[-1][0] == it.media_key and abs(segs[-1][2] - it.rec_s) <= 1 and abs(segs[-1][3] - off) <= 1:
            segs[-1][2] = it.rec_s + it.dur
        else:
            segs.append([it.media_key, it.rec_s, it.rec_s + it.dur, off])
    return out


def _same_moments(a, b):
    if set(a) != set(b):
        return False
    for t in a:
        if len(a[t]) != len(b[t]):
            return False
        for x, y in zip(a[t], b[t]):
            if x[0] != y[0] or any(abs(x[k] - y[k]) > 1 for k in (1, 2, 3)):
                return False
    return True


class _Changed(Exception):
    """The analyzed timeline has changed since: the analysis is brought up to date."""


class Stale(Exception):
    pass


class App:
    def __init__(self, bridge, driver=None):
        self.b = bridge
        self.driver = driver or keymod.Driver()
        self.keycfg = keymod.load_config()
        # (edits are made by Resolve itself; rebuilding by the plugin is only a fallback where the
        #  shortcuts can't be pressed - the choice is no longer offered in the panel)
        self.keycfg["mode"] = "native" if self.driver.available else "rebuild"
        self.native = NativeEditor(bridge, self.driver, lambda: self.keycfg["keys"])
        self.play_lock = threading.Lock()
        self.media_keys = {}  # a clip's short key -> its source file, for detailed waveforms
        self.last_action = {"seq": 0}  # the result of a shortcut pressed in Resolve (Ctrl+G), for the panel
        self._stop = threading.Event()  # Stop pressed: long actions check this and stop at a safe point
        self._missed = {}  # speech Whisper skipped, by recording (for "Transcribe them")
        self._missed_items = []  # the same, one per stretch shown (clicking one transcribes just it)
        self._missed_panel = []  # the same, as the panel last got them
        type(self.b).learned_compound_types.update(self.keycfg.get("compound_types", []))
        # set when the plugin window had to start this helper again after it stopped unexpectedly
        self.restarted = os.environ.get("TEXTEDIT_RESTARTED") or None
        threading.Thread(target=self._watchdog, daemon=True).start()
        # The regular questions to Resolve go through a separate process (set in main(); None in the
        # demo and tests): Resolve's scripting freezes this whole process while it waits on a busy Resolve.
        self.worker = None
        self._last_sig = None
        self._last_status = None
        self._worker_doubted = False
        # Resolve's start delay is learned from each stop and remembered between sessions
        self.transport = Transport(lag=float(self.keycfg.get("start_lag", 0.1)), on_lag=self._remember_lag)
        self._probe = threading.Lock()  # one Resolve playhead request at a time
        self._probe_at = 0.0
        self.watcher = None
        self.hotkey = None
        if keymod.SYSTEM == "Windows" and isinstance(self.driver, keymod.Driver) and self.driver.available:
            self.watcher = KeyWatcher(self.driver, self.transport)
            # Ctrl+G (changeable): a new timeline from what's selected, while Resolve is in front
            self.hotkey = keymod.Hotkey(self.driver, self.keycfg.get("selection_hotkey", "Ctrl+G"),
                                        lambda: self._selection_hotkey())
        self.tracks = None  # audio tracks to transcribe; None = every track with clips
        self.vtracks = None  # video tracks cut along with them; None = automatic
        self.pause = 0.6
        # Transcription settings: remembered between sessions. New installs start on Large turbo with
        # the alignment model, which then runs straight after each transcription.
        self.model = self.keycfg.get("model", "large-v3-turbo")
        self.timing = self.keycfg.get("timing", "mms")  # MMS by default; or "align" (wav2vec 2.0), "sharpen" (built in)
        self.language = self.keycfg.get("language", "")
        self.version = 0
        self.items, self.tokens = [], []
        self.info = None
        self.undo, self.redo = [], []
        self.tl_id = None
        self.own_sig = None
        self.op_lock = threading.Lock()  # one edit at a time
        self.doc_lock = threading.RLock()  # tokens, items and version always change together
        self.job_lock = threading.Lock()
        self._mc_lock = threading.Lock()  # (the shot chooser keeps its last counts on itself)
        self.job = {"running": False, "error": None}

    def _choose(self, all_tracks):
        """Pick the audio tracks to transcribe and the video tracks that get cut with them."""
        def has_media(key):
            return any(not i.locked for i in all_tracks.get(key, []))
        n_a = sum(1 for k in all_tracks if k[0] == "audio")
        n_v = sum(1 for k in all_tracks if k[0] == "video")
        with_clips = [t for t in range(1, n_a + 1) if has_media(("audio", t))]
        audio = [t for t in (self.tracks or []) if 1 <= t <= n_a] or with_clips or [1]
        if self.vtracks is not None:
            video = [t for t in self.vtracks if 1 <= t <= n_v]
        else:
            media = {i.media_id for t in audio for i in all_tracks.get(("audio", t), []) if not i.locked}
            video = [t for t in range(1, n_v + 1)
                     if any(i.media_id in media for i in all_tracks[("video", t)])
                     or (t == 1 and has_media(("video", 1)))]
        return audio, video, n_a, n_v

    def _read(self):
        b = self.b
        with b.lock:
            tl = b.timeline()
            info = b.tl_info(tl)
            all_tracks = b.read_all(tl, info["fps"])
            audio, video, n_a, n_v = self._choose(all_tracks)
            items = [i for t in audio for i in all_tracks.get(("audio", t), [])]
            items += [i for t in video for i in all_tracks.get(("video", t), [])]
            items.sort(key=lambda i: (i.rec_s, i.kind, i.track))
            tracks = {"audio": audio, "video": video,
                      "audio_names": b.track_names(tl, "audio", n_a),
                      "video_names": b.track_names(tl, "video", n_v)}
            sig = self.sig()
        return info, tracks, items, sig

    def sig(self):
        return f"{self.b.signature()}|{self.tracks}|{self.vtracks}"

    # ----- document -----
    def build_doc(self):
        with self.doc_lock:
            return self._build_doc()

    def _snapshot_doc(self, version):
        """Tokens and items for `version`, or Stale if the panel's copy is out of date."""
        with self.doc_lock:
            if version != self.version:
                raise Stale()
            return self.tokens, self.items, self.info

    def _build_doc(self):
        info, tracks, items, sig = self._read()
        if info["id"] != self.tl_id:
            if self.tl_id is not None:
                self.tracks = self.vtracks = None  # new timeline: back to automatic
            self.tl_id = info["id"]
            self.undo.clear()
            self.redo.clear()
        elif self.own_sig and sig != self.own_sig:
            # Timeline was changed in Resolve itself; old undo steps no longer apply cleanly.
            self.undo.clear()
            self.redo.clear()
        self.own_sig = sig
        trs = {}
        for it in items:
            if it.kind == "audio" and it.media_key and it.media_key not in trs:
                d = transcriber.load(it.media_key)
                if d is not None:
                    trs[it.media_key] = d
        levels = {}
        n_audio_tracks = len({it.track for it in items if it.kind == "audio" and not it.locked})
        if n_audio_tracks > 1:
            for key in trs:
                lv = transcriber.load_levels(key)
                if lv is not None:
                    levels[key] = lv
        self.items, self.info = items, info
        self.tokens = build_tokens(items, trs, info["fps"], info["start"], self.pause, levels,
                                   names=self.keycfg.get("names", []), owner=self._speaker_owner(items, info))
        self.version += 1
        audio = [it for it in items if it.kind == "audio"]
        # edit points: where a dialogue clip starts, marked on the token that begins there
        starts = [info["start"] + int(round(t["s"] * info["fps"])) for t in self.tokens]
        first = min((it.rec_s for it in audio), default=0)
        cuts = set()
        for rec in {it.rec_s for it in audio if it.rec_s > first}:
            i = bisect.bisect_left(starts, rec - 1)
            if i < len(self.tokens):
                cuts.add(self.tokens[i]["id"])
        missing = sorted({it.name for it in audio if not it.locked and it.media_key not in trs})
        needs_refine = sorted({it.name for it in audio if it.media_key in trs and (
            trs[it.media_key].get("refined") != transcriber.REFINE_VERSION if self.timing == "sharpen"
            else _needs_timing(trs[it.media_key], self.timing))})
        caseless = sorted({it.name for it in audio if it.media_key in trs and transcriber.caseless(trs[it.media_key])})
        missed, self._missed = self._missed_speech(items, trs, info)
        needs_levels = sorted({it.name for it in audio if it.media_key in trs and it.media_key not in levels}) \
            if n_audio_tracks > 1 else []
        locked = sorted({f"{it.name} ({it.kind[0].upper()}{it.track})" for it in items if it.locked})
        self._last_sig = sig  # what the panel has: "no answer from Resolve" must not look like a change
        return {
            "version": self.version,
            "timeline": {"name": info["name"], "id": info["id"], "fps": info["fps"], "audio_tracks": info["audio_tracks"]},
            "tracks": tracks,
            "sig": sig, "missing": missing, "needs_levels": needs_levels, "needs_refine": needs_refine,
            "timing": self.timing, "caseless": caseless, "locked": locked, "cuts": sorted(cuts),
            "missed": missed,
            "clips": len(audio),
            "can_undo": bool(self.undo), "can_redo": bool(self.redo),
            "analysis": self._analysis_state(items, info),
            "tokens": [{k: t[k] for k in ("id", "k", "t", "s", "e", "f", "p", "tr")} for t in self.tokens],
            "speakers_from": getattr(self, "_speakers_from", None),
        }

    def _missed_speech(self, items, trs, info):
        """Speech Whisper skipped: stretches where a mic shows speech at its own speaking level but
        nothing was transcribed (on any mic: if another mic's words fill it, that's just the other
        person talking). Returns (for the panel: [{t0, t1, file}], for a job: {recording: [spans]})."""
        words = sorted((t["s"], t["e"]) for t in self.tokens if t["k"] == "word")
        starts = [w[0] for w in words]
        # the words the transcript gives each mic (after the bleed filter): its own speech
        own = {}
        for t in self.tokens:
            if t["k"] == "word" and t.get("ref"):
                own.setdefault(t["ref"][0], set()).add(t["ref"][1])
        cands = []
        for key, data in trs.items():
            lv = transcriber.load_levels(key)
            for s0, e0, loud in transcriber.missed_speech(data, lv, only=own.get(key, set())):
                for t0, t1 in source_on_timeline(items, key, s0, e0, info["fps"], info["start"]):
                    i = bisect.bisect_left(starts, t0 - 5)
                    covered = 0.0
                    while i < len(words) and words[i][0] < t1:
                        covered += max(0.0, min(t1, words[i][1]) - max(t0, words[i][0]))
                        i += 1
                    if covered <= 0.25 * (t1 - t0):
                        cands.append((t0, t1, key, s0, e0, loud))
        # each mic's own speaking level, to judge the others against it (whatever their gains)
        speak = {k: transcriber.speaking_level(d, transcriber.load_levels(k), own.get(k, set())) for k, d in trs.items()}

        def relative(key, t0, t1):
            """How loud a recording is over a stretch of the timeline, against its usual speaking level."""
            lv, sp = transcriber.load_levels(key), speak.get(key)
            if lv is None or sp is None:
                return None
            vals = []
            for it in items:
                if it.kind != "audio" or it.media_key != key or it.locked:
                    continue
                r0, r1 = (it.rec_s - info["start"]) / info["fps"], (it.rec_s + it.dur - info["start"]) / info["fps"]
                lo, hi = max(t0, r0), min(t1, r1)
                if hi - lo > 0.1:
                    a = it.s_f / it.clip_fps
                    scale = (it.e_f - it.s_f) / it.clip_fps / (it.dur / info["fps"])
                    v = transcriber.level_over(lv, a + (lo - r0) * scale, a + (hi - r0) * scale)
                    if v is not None:
                        vals.append(v)
            return max(vals) - sp[0] if vals else None
        panel, plan, self._missed_items = [], {}, []
        for c in cands:
            # another mic nearer its own speaking level here is the speaker's: this one hears bleed
            t0, t1, key, s0, e0, rel = c
            others = [relative(k, t0, t1) for k in trs if k != key]
            if any(o is not None and o > rel + 3 for o in others):
                continue
            panel.append({"t0": round(float(t0), 2), "t1": round(float(t1), 2), "file": os.path.basename(key),
                          "id": len(self._missed_items), "key": key, "s": s0, "e": e0})
            self._missed_items.append((key, s0, e0))
            plan.setdefault(key, []).append((s0, e0))
        panel.sort(key=lambda m: m["t0"])
        self._missed_panel = panel
        for key in plan:
            plan[key] = sorted(set(plan[key]))
        return panel, plan

    # ----- Remove Silence -----
    def silence_preview(self, gap=None, breaths=None, first=None, last=None, version=None):
        """What Remove Silence would cut: for each pause between words, the dead air in it (no
        words, and every dialogue mic quiet), less the gap to leave; and what's kept, and why.
        Changes nothing in Resolve. gap and breaths are remembered."""
        import numpy as np
        import silence as sil
        gap = float(gap if gap is not None else self.keycfg.get("silence_gap", 0.3))
        gap = max(0.0, min(2.0, gap))
        breaths = breaths if breaths in sil.BREATH_MODES else self.keycfg.get("silence_breaths", "keep_before")
        self.keycfg["silence_gap"], self.keycfg["silence_breaths"] = gap, breaths
        keymod.save_config(self.keycfg)
        # the transcript the panel is showing, if it's still current (rebuilding it would give it a
        # new version, and the preview would no longer match the panel's copy); otherwise the latest
        try:
            tokens, items, info = self._snapshot_doc(version)
            doc = {"version": version, "missed": list(self._missed_panel)}
        except Stale:
            doc = self.build_doc()
            tokens, items, info = self._snapshot_doc(doc["version"])
        fps, start = info["fps"], info["start"]
        self._ensure_levels(items)  # (a recording without levels would read as dead air)
        audio = [it for it in items if it.kind == "audio" and not it.locked and it.media_key]
        keys = sorted({it.media_key for it in audio})
        for k in keys:  # (recordings analysed before the pitch readings existed get them now)
            transcriber.ensure_voicing(k)
        end = max([t["e"] for t in tokens] + [((it.rec_s + it.dur) - start) / fps for it in items] + [0.0])
        n = int(np.ceil(end / sil.HOP)) + 1
        own = {}
        for t in tokens:
            if t["k"] == "word" and t.get("ref"):
                own.setdefault(t["ref"][0], set()).add(t["ref"][1])
        labels, per_track = [], {}
        for tr in sorted({it.track for it in audio}):  # one set of readings per dialogue track
            db, vox = np.full(n, np.nan), np.zeros(n)
            speak = floor = None
            for it in (i for i in audio if i.track == tr):
                lv = transcriber.load_levels(it.media_key)
                if lv is None:
                    continue
                sp = transcriber.speaking_level(transcriber.load(it.media_key), lv, own.get(it.media_key, set()))
                if sp is not None:
                    speak, floor = sp
                ldb, lvox = np.asarray(lv["db"], float), np.asarray(lv.get("vox") or [0] * len(lv["db"]), float)
                r0 = (it.rec_s - start) / fps
                a = it.s_f / it.clip_fps
                scale = ((it.e_f - it.s_f) / it.clip_fps) / (it.dur / fps)
                f0, f1 = max(0, int(r0 / sil.HOP)), min(n, int((r0 + it.dur / fps) / sil.HOP))
                src = ((a + (np.arange(f0, f1) * sil.HOP - r0) * scale) / lv["hop"]).astype(int)
                ok = (src >= 0) & (src < len(ldb))
                db[f0:f1][ok], vox[f0:f1][ok] = ldb[src[ok]], lvox[src[ok]]
            if speak is None:  # (can't tell this mic's speech from its noise: its sound counts, to be safe)
                speak, floor = -20.0, float(np.nanpercentile(db, 10)) if np.isfinite(db).any() else -60.0
            labels.append(sil.mic_labels(db, vox, speak, floor))
            per_track[tr] = np.nan_to_num(db - speak, nan=-200.0)  # (how loud, against its speaker's level)
        lab = sil.combine(labels) if labels else np.zeros(n, dtype=np.int8)
        detail = np.zeros(n, dtype=np.int8)
        ids = [t["id"] for t in tokens]
        lo = ids.index(first) if first in ids else 0
        hi = ids.index(last) if last in ids else len(tokens) - 1
        # only pauses between words: silence before the first word or after the last is often
        # deliberate (room for B-roll, an intro or outro, music on another track)
        wi = [i for i, t in enumerate(tokens) if t["k"] == "word"]
        w0, w1 = (wi[0], wi[-1]) if wi else (0, -1)
        pauses = [(t["id"], t["s"], t["e"]) for i, t in enumerate(tokens)
                  if lo <= i <= hi and w0 < i < w1 and t["k"] == "pause"]
        missed = [(m["t0"], m["t1"]) for m in doc.get("missed", [])]
        classifier = self._name_sounds(pauses, lab, detail, per_track, audio, fps, start)
        plan = sil.plan(pauses, lab, gap, breaths, missed, detail=detail)
        cuts = [c for p in plan for c in p["cuts"]]
        kept = {}
        for p in plan:
            for why in p["kept"]:
                kept[why] = kept.get(why, 0) + 1
        # tracks that aren't selected but have clips where cuts would go: they won't be cut, and drift
        cut_frames = [(start + int(round(a * fps)), start + int(round(b * fps))) for a, b in cuts]
        try:
            with self.b.lock:
                every = self.b.read_all(self.b.timeline(), fps)
            all_items = [i for its in every.values() for i in its]
        except Exception:
            all_items = []
        chosen = {(it.kind, it.track) for it in items}
        drift = sorted({f"{'A' if it.kind == 'audio' else 'V'}{it.track}" for it in all_items
                        if (it.kind, it.track) not in chosen and
                        any(it.rec_s < c1 and c0 < it.rec_s + it.dur for c0, c1 in cut_frames)})
        print(time.strftime("%H:%M:%S"), f"[silence] {len(cuts)} cuts, {sum(b - a for a, b in cuts):.1f} s "
              f"(gap {gap} s, breaths: {breaths}); kept: {kept}", flush=True)
        return {"version": doc["version"], "gap": gap, "breaths": breaths, "pauses": plan,
                "count": len(cuts), "total": round(sum(b - a for a, b in cuts), 2), "kept": kept,
                "drift": drift, "classifier": classifier}

    def _name_sounds(self, pauses, lab, detail, per_track, audio, fps, start):
        """Name the sounds in the pauses with the sound classifier (laughter, breath, cough...),
        refining lab (and filling detail) where it's reasonably sure. Each sound is classified on
        the mic it's loudest on, with at least a second around it; results are kept, so a second
        preview doesn't redo them. Returns "on", or why it's off (then the pitch check stands)."""
        import silence as sil
        import tagger
        try:
            tagger.load(report=lambda text: self.job.update(note=text or None) if self.job.get("running") else None)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"[silence] the sound classifier isn't available ({e}); "
                  "using the pitch check alone", flush=True)
            return f"off: {e}"
        tracks = sorted(per_track)
        jobs = {}  # recording -> [(window source span, cache key, (timeline run), code)]
        for _, s0, e0 in pauses:
            i0, i1 = int(s0 / sil.HOP), min(len(lab), int(e0 / sil.HOP) + 1)
            for a, b in sil.runs(lab, i0, i1):
                loud = max(tracks, key=lambda tr: float(per_track[tr][a:b].max())) if tracks else None
                t0, t1 = a * sil.HOP, b * sil.HOP
                w0, w1 = tagger.window(t0, t1, s0, e0)
                it = next((i for i in audio if i.track == loud and (i.rec_s - start) / fps <= (w0 + w1) / 2
                           < (i.rec_s + i.dur - start) / fps), None)
                if it is None:
                    continue
                r0, src0 = (it.rec_s - start) / fps, it.s_f / it.clip_fps
                scale = ((it.e_f - it.s_f) / it.clip_fps) / (it.dur / fps)
                sa, sb = src0 + (w0 - r0) * scale, src0 + (w1 - r0) * scale
                jobs.setdefault(it.media_key, []).append(((sa, sb), tagger.key(sa, sb), (a, b), int(lab[a:b].max())))
        named = 0
        for path, todo in jobs.items():
            have = tagger.cached(path)
            new = [(span, k) for span, k, _, _ in todo if k not in have]
            if new and os.path.exists(path):
                try:
                    for (span, k), tags in zip(new, tagger.classify(tagger.extract(path, [sp for sp, _ in new]))):
                        have[k] = tags
                    tagger.remember(path, have)
                except Exception as e:
                    print(time.strftime("%H:%M:%S"), f"[silence] couldn't classify sounds in "
                          f"{os.path.basename(path)}: {e}", flush=True)
            for span, k, (a, b), code in todo:
                if k in have:
                    c, d = sil.decide(have[k], code)
                    mask = lab[a:b] != sil.SILENT
                    lab[a:b][mask] = c
                    detail[a:b][mask] = d
                    named += 1
        print(time.strftime("%H:%M:%S"), f"[silence] the sound classifier looked at {named} sound{'' if named == 1 else 's'}", flush=True)
        return "on"

    # ----- Mute bleed -----
    def _ensure_levels(self, items, progress=lambda note, f: None):
        """Measure the loudness of any dialogue recording that hasn't been (it's measured when a
        recording is transcribed: one added to the timeline afterwards - "tobi audio2.wav" after
        "tobi audio.wav" - had none, so it read as silence, and Mute Bleed and Remove Silence stopped
        where it started). Returns the recordings measured."""
        done = []
        for media in dict.fromkeys(it.media_key for it in items if it.kind == "audio" and not it.locked and it.media_key):
            if transcriber.load_levels(media) is not None or not os.path.exists(media):
                continue
            progress(f"Analyzing: measuring {os.path.basename(media)} (not transcribed)", 0.02)
            transcriber.save_levels(media, transcriber.levels_from_audio(transcriber.decode_pcm(media)))
            done.append(os.path.basename(media))
        if done:
            self._evidence_cache = None  # (anything worked out while they read as silence is redone)
            print(time.strftime("%H:%M:%S"), f"[levels] measured (they had no transcription): {done}", flush=True)
        return done

    def _track_levels(self, tokens, items, info):
        """Each dialogue track's level against its speaker's usual level, on the 50 ms timeline
        grid (very low where the track has no clip): (frames, {track: array}, audio items)."""
        import numpy as np
        import silence as sil
        fps, start = info["fps"], info["start"]
        audio = [it for it in items if it.kind == "audio" and not it.locked and it.media_key]
        end = max([t["e"] for t in tokens] + [((it.rec_s + it.dur) - start) / fps for it in items] + [0.0])
        n = int(np.ceil(end / sil.HOP)) + 1
        own = {}
        for t in tokens:
            if t["k"] == "word" and t.get("ref"):
                own.setdefault(t["ref"][0], set()).add(t["ref"][1])
        rel, raw_db = {}, {}
        self._raw_levels = raw_db
        memo = {}  # (each recording's levels and speaking level read once, however many pieces of it)

        def levels_of(key):
            if key not in memo:
                lv = transcriber.load_levels(key)
                memo[key] = (lv, transcriber.speaking_level(transcriber.load(key), lv, own.get(key, set()))
                             if lv is not None else None)
            return memo[key]
        for tr in sorted({it.track for it in audio}):
            db, speak = np.full(n, np.nan), None
            for it in (i for i in audio if i.track == tr):
                lv, sp = levels_of(it.media_key)
                if lv is None:
                    continue
                if sp is not None:
                    speak = sp[0]
                ldb = np.asarray(lv["db"], float)
                r0 = (it.rec_s - start) / fps
                a = it.s_f / it.clip_fps
                scale = ((it.e_f - it.s_f) / it.clip_fps) / (it.dur / fps)
                f0, f1 = max(0, int(r0 / sil.HOP)), min(n, int((r0 + it.dur / fps) / sil.HOP))
                src = ((a + (np.arange(f0, f1) * sil.HOP - r0) * scale) / lv["hop"]).astype(int)
                ok = (src >= 0) & (src < len(ldb))
                db[f0:f1][ok] = ldb[src[ok]]
            rel[tr] = np.nan_to_num(db - (speak if speak is not None else -20.0), nan=-200.0)
            raw_db[tr] = np.nan_to_num(db, nan=-200.0)
        return n, rel, audio

    def _mic_pairs(self, audio, info):
        """Each pair of dialogue mics' learned dividing line: the level difference between them
        that separates "this one is talking" from "that one is" (as the bleed filter learns it).
        {(x, y): (line, separation)} for pairs where it's clear; floors: {track: room noise}."""
        from model import _TrackLevels, _Pair
        levels = {it.media_key: transcriber.load_levels(it.media_key) for it in audio}
        levels = {k: v for k, v in levels.items() if v}
        tracks = {tr: _TrackLevels([i for i in audio if i.track == tr], levels, info["fps"], info["start"])
                  for tr in sorted({i.track for i in audio})}
        pairs, floors = {}, {tr: tl.floor for tr, tl in tracks.items()}
        for x in tracks:
            for y in tracks:
                if x < y:
                    p = _Pair(tracks[x], tracks[y])
                    if p.ok and getattr(p, "separation", 0) >= 8 and p.theta != 0.0:
                        pairs[(x, y)] = (p.theta, p.separation)
                        pairs[(y, x)] = (-p.theta, p.separation)
        return pairs, floors

    # ----- Organize and sync (Buddy's sync) -----
    def sync_job(self, source="timeline", method="timecode+sound", fine=False):
        """Line up every camera and recorder, as a background job, into a NEW timeline "… (synced)":
        source "timeline" (the clips of the open timeline) or "pool" (every clip in the Media Pool);
        method "timecode", "timecode+sound" (timecode, then anything without it placed by sound) or
        "waveform" (by sound alone). fine: then check each clip against the main recorder to the
        millisecond and measure drift (slower: it reads stretches of every clip's sound)."""
        if method not in ("timecode", "timecode+sound", "waveform"):
            raise ResolveError("Choose timecode, timecode then sound, or sound.")
        with self.job_lock:
            if self.job.get("running"):
                raise ResolveError("Something else is running: wait for it to finish.")
            self.job = {"running": True, "error": None, "what": "sync", "file": "", "done": 0, "total": 1,
                        "progress": 0.0, "note": "Organizing: reading the clips"}
        self._stop.clear()
        job = self.job

        def run():
            try:
                with self.op_lock:
                    job["sync"] = self._sync(source, method, job, fine=fine)
            except Stopped:
                job["stopped"] = True
            except Exception as e:  # (Buddy's OtioError says what's wrong in plain words)
                traceback.print_exc()
                job["error"] = str(e)
            finally:
                job["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    def _sync(self, source, method, job, fine=False):
        import json
        from buddy_sync import otio_engine as oe, podcast_sync
        ctl = _BuddyController(self.b)
        t0 = time.time()

        def report(stage, done=0, total=1):
            self._check_stop()
            job.update(note=f"Organizing: {stage[:1].lower() + stage[1:]}", progress=(done / total) if total else 0.0)
        with self.b.lock:
            project = ctl.get_project()
            pool = project.GetMediaPool()
            like = None
            if source == "timeline":
                tl = like = ctl.get_current_timeline()
                if not tl:
                    raise ResolveError("No timeline is open in Resolve.")
                document, _clips, workdir = oe.read_current_timeline(ctl)
                base = str(_call(tl, "GetName", default="Timeline"))
            else:
                clips = ctl.get_bin_clips(pool.GetRootFolder(), recursive=True)
                if not clips:
                    raise ResolveError("The Media Pool has no video or audio clips in it.")
                before, folder = ctl.get_current_timeline(), _call(pool, "GetCurrentFolder")
                temp = pool.CreateTimelineFromClips(oe.unique_timeline_name(project, "FS sync (temporary)"), clips)
                if not temp:
                    raise ResolveError("Resolve wouldn't put the Media Pool's clips on a timeline to read them.")
                workdir = oe._fresh_workdir()
                try:
                    path = os.path.join(workdir, "source.otio")
                    if not ctl.export_timeline_otio(temp, path):
                        raise ResolveError("Resolve couldn't export the clips to read them.")
                    with open(path, encoding="utf-8") as f:
                        document = json.load(f)
                    oe._correct_from(temp, document)
                finally:
                    _call(pool, "DeleteTimelines", [temp])
                    if before:
                        _call(project, "SetCurrentTimeline", before)
                    if folder is not None:
                        _call(pool, "SetCurrentFolder", folder)
                base = "Media Pool"
        out, result = podcast_sync.sync(document, method, ffmpeg_path="pyav", report=report, fine=fine,
                                        camera_audio="tracks")
        self._check_stop()
        job.update(note="Organizing: building the new timeline", progress=0.95)
        with self.b.lock:
            made = oe.import_rebuilt(ctl, out, workdir, base, "(synced)", "synced.otio")
            if not made:
                raise ResolveError("Resolve wouldn't import the synced timeline.")
            if source == "timeline" and like is not None:  # (the open timeline's settings: a vertical one stays vertical)
                self.b.copy_settings(like, made)
            for t in result.get("tracks", []):
                kind = t["kind"].lower()
                _call(made, "SetTrackName", kind, t["number"], t["name"])
                if not t.get("enabled", True):
                    _call(made, "SetTrackEnable", kind, t["number"], False)
            _call(project, "SetCurrentTimeline", made)
            name = str(_call(made, "GetName", default=f"{base} (synced)"))
        print(time.strftime("%H:%M:%S"), f"[sync] {method}: {result['placed']} of {result['total']} clips placed, "
              f"new timeline “{name}” in {time.time() - t0:.1f} s; {result['warnings']}", flush=True)
        return {"timeline": name, "placed": result["placed"], "total": result["total"],
                "unplaced": result["unplaced"], "warnings": result["warnings"], "drift": [d for d in result["drift"] if d["warn"]]}

    def bleed_preview_job(self, version=None, fresh=False):
        """Start the analysis Mute Bleed and the multi-camera editor share, in the background
        (reading the recordings, comparing the mics and voice recognition can take a few minutes
        on a long recording): progress and Stop as for transcription; the result arrives in the job
        as bleed_preview. Analyzing again only redoes what changed: the same clips reuse the whole
        result, and otherwise each voice fingerprint still taken from the same moment of the same
        recording is reused (fresh is accepted for older panels and ignored)."""
        with self.job_lock:
            if self.job.get("running"):
                raise ResolveError("Something else is running: wait for it to finish.")
            self.job = {"running": True, "error": None, "what": "bleed_scan", "file": "", "done": 0, "total": 1,
                        "progress": 0.0, "note": "Analyzing: reading the timeline"}
        self._stop.clear()
        job = self.job

        def run():
            try:
                job["bleed_preview"] = self.bleed_preview(version, progress=lambda note, f: (
                    self._check_stop(), job.update(note=note, progress=max(0.0, min(1.0, f)))))
            except Stopped:
                job["stopped"] = True
                print(time.strftime("%H:%M:%S"), "[stop] Mute bleed preview stopped", flush=True)
            except ResolveError as e:
                job["error"] = str(e)
            except Exception as e:
                traceback.print_exc()
                job["error"] = _unexpected("Analyze", e, changed=False)
            finally:
                job["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    def bleed_preview(self, version=None, progress=lambda note, f: None):
        """What Mute bleed would switch off on each dialogue track (nothing changes yet)."""
        import bleed
        a = self._bleed_analysis(version, progress)
        version, plan, info, items, ev = a["version"], a["plan"], a["info"], a["items"], a["ev"]
        fps = info["fps"]
        bounds = {int(round(t * fps)) for spans in plan.values() for a, b in spans for t in (a, b)}
        clips = tuple(sorted((it.kind, it.track, str(it.media_key or ""), it.s_f, it.e_f, it.rec_s, it.dur) for it in items))
        out = {"version": version, "cuts": len(bounds), "evidence": ev.get("summary", {}),
               "timeline_id": info["id"], "timeline": info["name"], "tracks": [
            {"track": tr, "count": len(spans), "total": round(sum(b - a for a, b in spans), 1)}
            for tr, spans in sorted(plan.items())]}
        self._analysis_n = getattr(self, "_analysis_n", 0) + 1
        out["id"] = self._analysis_n
        # (kept for Mute Bleed and the multi-camera editor: they use it on any timeline that plays
        #  the same recordings at the same moments, such as the "(bleed muted)" copy)
        self._bleed_plan = {"version": version, "plan": plan, "clips": clips, "timeline": info["id"],
                            "timeline_name": info["name"], "n": a["n"], "raw": a["raw"], "floors": a["floors"],
                            "tokens": a["tokens"], "info": info, "summary": out,
                            "moments": _moments(items, set(plan), info["fps"])}
        try:  # the transcript's speakers again, now from this analysis (its words are kept with
            #   it for Create Edit and Soften backchannels: with the speakers right)
            with self.doc_lock:
                if self.version == version:
                    self._build_doc()
                    self._bleed_plan["tokens"] = list(self.tokens)
                    self._bleed_plan["version"] = out["version"] = self.version
        except Exception:
            traceback.print_exc()
        try:  # (kept on disk too: it survives a restart or a new version)
            import analysis_store
            analysis_store.save(self._bleed_plan)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"[bleed] couldn't keep the analysis on disk ({e})", flush=True)
        print(time.strftime("%H:%M:%S"), f"[bleed] preview: {out['tracks']}, {out['cuts']} cuts; "
              f"words treated as the other person's bleed: {getattr(bleed.plan, 'last_why', {})}; "
              f"mic pairs with a learned dividing line: {[(k, round(v[0], 1), round(v[1], 1)) for k, v in a['pairs'].items() if k[0] < k[1]]}",
              flush=True)
        return out

    def _bleed_analysis(self, version=None, progress=lambda note, f: None):
        """Mute bleed's analysis of the dialogue tracks: {"plan": {track: [(a, b)] to mute}, "n",
        "raw", "floors", "tokens", "items", "info", "version", "ev", "pairs"} (timeline seconds)."""
        import bleed
        try:
            tokens, items, info = self._snapshot_doc(version)
        except Stale:
            version = self.build_doc()["version"]
            tokens, items, info = self._snapshot_doc(version)
        self._ensure_levels(items, progress)
        n, rel, audio = self._track_levels(tokens, items, info)
        words = {}
        for t in tokens:
            if t["k"] == "word":
                words.setdefault(t["tr"], []).append((t["s"], t["e"]))
        for tr in rel:
            words.setdefault(tr, [])
        if len(rel) < 2:
            raise ResolveError("Mute bleed needs two or more dialogue tracks selected above (one mic each).")
        self._check_mics(words, info)
        pairs, floors = self._mic_pairs(audio, info)
        floors = bleed.audible_floors(self._raw_levels, floors)  # (gated audio: silence isn't sound)
        ev = self._bleed_evidence(audio, info, n, rel, pairs, floors, words, progress)
        plan = bleed.plan(words, rel, n, pairs=pairs, raw=self._raw_levels, floors=floors,
                          xsrc=ev.get("xsrc"), ident=ev.get("ident"))
        if ev.get("voice"):  # voice recognition leads; the levels and comparison settle what it can't
            fallback = {tr: ~bleed._mask(plan.get(tr, []), n) for tr in rel}
            plan = bleed.plan_voice(sorted(rel), self._raw_levels, floors, ev["voice"]["margin"],
                                    ev["voice"]["own"], n, fallback, own_sound=ev["voice"].get("own_sound"),
                                    match=ev.get("coh"))
        return {"plan": plan, "n": n, "raw": self._raw_levels, "floors": floors, "tokens": tokens, "items": items,
                "info": info, "version": version, "ev": ev, "pairs": pairs}

    MIC_WORDS = 5  # a dialogue track with fewer words than this (and next to none against the others) isn't a mic

    def _check_mics(self, words, info):
        """The analysis compares the mics with each other, so every dialogue track must be one: a
        track where next to nothing is said (music, sound effects, a camera's scratch track left
        quiet) is refused, with what to do about it."""
        most = max((len(w) for w in words.values()), default=0)
        odd = sorted(tr for tr, w in words.items() if len(w) < self.MIC_WORDS and len(w) < 0.02 * most)
        if not odd:
            return
        try:
            names = self.b.track_names(self.b.timeline(), "audio", max(odd))
        except Exception:
            names = []
        label = lambda tr: f"A{tr}" + (f" (“{names[tr - 1]}”)" if tr - 1 < len(names) and names[tr - 1]
                                        and names[tr - 1] != f"Audio {tr}" else "")
        which = ", ".join(label(tr) for tr in odd)
        one = len(odd) == 1
        raise ResolveError(
            f"{which} {'doesn' if one else 'don'}'t sound like {'a mic' if one else 'mics'}: next to nothing is said on "
            f"{'it' if one else 'them'} (music or sound effects?). Mute Bleed, Soften backchannels and the multi-camera "
            f"editor compare the mics with each other, so only mic tracks can be included. Deselect "
            f"{'it' if one else 'them'} under Dialogue at the top of the panel, then press Analyze again.")

    def _bleed_evidence(self, audio, info, n, rel, pairs, floors, words=None, progress=lambda note, f: None):
        """The evidence for Mute bleed beyond the levels. Each recording is read once (16 kHz).
        1. The two mics' signals compared (whose voice it is when one person is heard on both).
        2. Voice recognition, first: each person's voice learned from their clearest stretches, then
           every audible stretch of every mic fingerprinted in overlapping 1 s windows FROM THAT MIC
           ALONE and compared with each voice: is it this mic's own person? Learned again from the
           windows it's surest of, and checked again.
        Either is left out (and the log says so) if it can't be done. Kept for the same clips, so a
        second preview is instant. {"xsrc", "voice": {"margin", "own"} or None, "summary"}."""
        import numpy as np
        import bleed
        import crossmic
        import voices
        fps, start = info["fps"], info["start"]
        tracks = sorted(rel)
        key = tuple(sorted((it.track, it.media_key, it.s_f, it.e_f, it.rec_s, it.dur) for it in audio))
        hit = getattr(self, "_evidence_cache", None)
        if hit and hit[0] == key:
            return hit[1]
        t0 = time.time()
        summary, ev = {}, {"xsrc": {}, "voice": None, "ident": None}
        raw = self._raw_levels
        R = voices.RATE
        # each dialogue track's sound on the timeline (16 kHz, half precision to keep memory down)
        sound, where = {}, {}
        try:
            for k, tr in enumerate(tracks):
                arr = np.zeros(int(n * bleed.HOP * R) + R, np.float16)
                mine = [i for i in audio if i.track == tr and i.media_key]
                # each recording read ONCE, however many pieces of it the track has (a "(bleed
                # muted)" copy has dozens: reading the whole file for each took forever)
                for media in dict.fromkeys(i.media_key for i in mine):
                    if not os.path.exists(media):
                        raise FileNotFoundError(media)
                    progress(f"Analyzing: reading {os.path.basename(media)}", 0.05 + 0.2 * k / len(tracks))
                    src = transcriber.decode_pcm(media, R)
                    for it in (i for i in mine if i.media_key == media):
                        a = int(round(it.s_f / it.clip_fps * R))
                        ln = int(round(it.dur / fps * R))
                        r = int(round((it.rec_s - start) / fps * R))
                        piece = src[a:a + ln]
                        arr[r:r + len(piece)] = piece[:max(0, len(arr) - r)]
                        where.setdefault(tr, []).append((r, r + len(piece), it.media_key, a))
                    del src
                # (pieces that continue the same recording are one stretch: a fingerprint across
                #  a cut that changes nothing is still the same moment of the same recording)
                segs = sorted(where.get(tr, []))
                joined = []
                for r0, r1, m, s0 in segs:
                    if joined and joined[-1][2] == m and abs(joined[-1][1] - r0) <= 2 and \
                            abs((joined[-1][3] + r0 - joined[-1][0]) - s0) <= 2:
                        joined[-1] = (joined[-1][0], r1, m, joined[-1][3])
                    else:
                        joined.append((r0, r1, m, s0))
                where[tr] = joined
                sound[tr] = arr
        except Stopped:
            raise
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"[bleed] couldn't read the recordings ({e}); "
                  "using the levels alone", flush=True)
            sound = {}
        # 1. the signals compared, pair by pair (at 8 kHz)
        if sound:
            for i, x in enumerate(tracks):
                for y in tracks[i + 1:]:
                    progress(f"Analyzing: comparing A{x} and A{y}", 0.3)
                    half = lambda a: ((a[0::2].astype(np.float32) + a[1::2].astype(np.float32)) / 2)
                    coh, lag = crossmic.compare(half(sound[x]), half(sound[y]), n)
                    src = crossmic.source(coh, lag, raw[x], raw[y])
                    ev["xsrc"][(x, y)], ev["xsrc"][(y, x)] = src, -src
                    ev.setdefault("coh", {})[(x, y)] = ev["coh"][(y, x)] = coh
                    heard = (raw[x] > floors.get(x, -100) + bleed.ACTIVE) | (raw[y] > floors.get(y, -100) + bleed.ACTIVE)
                    summary[f"A{x}/A{y} compared"] = f"{100 * float(np.mean(src[heard] != 0)) if heard.any() else 0:.0f}% of sound attributed"
        t1 = time.time()
        # 2. voice recognition, on every mic
        session = None
        if sound:
            try:
                progress("Analyzing: loading the voice recognition model", 0.4)
                session = voices.load(report=lambda text: text and progress(text, 0.4))
            except Stopped:
                raise
            except Exception as e:
                summary["voice recognition"] = "off"
                print(time.strftime("%H:%M:%S"), f"[bleed] voice recognition isn't available ({e}); "
                      "using the levels and the signal comparison", flush=True)
        if session is not None:
            try:
                ev["voice"] = self._voice_scan(sound, tracks, raw, floors, rel, pairs, words, ev["xsrc"], n,
                                               session, progress, summary, where)
            except Stopped:
                raise
            except Exception as e:
                traceback.print_exc()
                summary["voice recognition"] = "failed"
                print(time.strftime("%H:%M:%S"), f"[bleed] voice recognition failed ({e}); using the rest", flush=True)
        summary["seconds"] = f"reading and comparing {t1 - t0:.1f}, voices {time.time() - t1:.1f}"
        ev["summary"] = summary
        print(time.strftime("%H:%M:%S"), f"[bleed] evidence: {summary}", flush=True)
        self._evidence_cache = (key, ev)
        return ev

    def _voice_scan(self, sound, tracks, raw, floors, rel, pairs, words, xsrc, n, session, progress, summary,
                    where=None):
        """Voice recognition on every audible stretch of every mic, each mic's own audio alone.
        Returns {"margin": {track: array}, "own": {track: array}} on the 50 ms grid (NaN = unchecked).

        Each fingerprint is kept by where its sound comes from (which recording, which moment of
        it), so analyzing again after an edit only fingerprints what's new or has moved next to
        something else; the rest is reused (within 25 ms: a 1 s window that far off is the same
        voice)."""
        import numpy as np
        import bleed
        import voices
        R, H = voices.RATE, bleed.HOP
        clip_at = lambda tr, f0, f1: sound[tr][int(f0 * H * R):int(f1 * H * R)].astype(np.float32)
        cache = self.__dict__.setdefault("_fingerprints", {})  # (recording, kind, length) -> ([starts], [embeddings])
        reuse = [0, 0]
        medias = {m for segs in (where or {}).values() for _, _, m, _ in segs}
        try:  # (fingerprints kept on disk from before a restart or a new version)
            import analysis_store
            loaded = self.__dict__.setdefault("_fingerprints_loaded", set())
            for m in medias - loaded:
                analysis_store.load_fingerprints(cache, m)
                loaded.add(m)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"[bleed] couldn't read the kept fingerprints ({e})", flush=True)

        def source(tr, f0, f1):  # (recording, sample) where this stretch of the track comes from, or None
            a, b = int(f0 * H * R), int(f1 * H * R)
            for r0, r1, media, s0 in (where or {}).get(tr, []):
                if r0 <= a and b <= r1:
                    return media, s0 + a - r0
            return None

        def embed(tr, spans, make, kind):
            """Fingerprints of make(f0, f1) for each span, reusing those already made from the same
            moments of the same recordings."""
            out, todo, keys = [None] * len(spans), [], []
            tol = int(0.025 * R)
            for i, (f0, f1) in enumerate(spans):
                src = source(tr, f0, f1)
                key = (src[0], kind, f1 - f0) if src else None
                keys.append((key, src[1] if src else None))
                if key in cache:
                    starts, es = cache[key]
                    j = bisect.bisect_left(starts, src[1])
                    for k in (j - 1, j):
                        if 0 <= k < len(starts) and abs(starts[k] - src[1]) <= tol:
                            out[i] = es[k]
                            break
                if out[i] is None:
                    todo.append(i)
            reuse[0] += len(spans) - len(todo)
            reuse[1] += len(spans)
            if todo:
                got = voices.embed_batch([make(*spans[i]) for i in todo], session)
                for i, e in zip(todo, got):
                    out[i] = e
                    key, at = keys[i]
                    if key is not None and e is not None:
                        starts, es = cache.setdefault(key, ([], []))
                        j = bisect.bisect_left(starts, at)
                        starts.insert(j, at)
                        es.insert(j, e)
            return out

        def one_second(x):  # (a short sound repeated to fill the window the model needs)
            need = int(bleed.VOICE_WIN * R)
            if len(x) == 0:
                return np.zeros(need, np.float32)
            return np.tile(x, int(np.ceil(need / len(x))))[:need] if len(x) < need else x[:need]
        # each person's voice, from their clearest stretches on their own mic
        dom, _ = bleed.speakers(tracks, raw, floors, rel, pairs, n, xsrc)
        turns = bleed.clear_turns(tracks, dom, n, least=2.0, most=20)
        for tr in tracks:
            if len(turns.get(tr, [])) < 2 and words:
                turns[tr] = (turns.get(tr) or []) + bleed.word_turns(tr, words.get(tr, []), rel, n, least=2.0, most=20)
        refs = {}
        for tr in tracks:
            spans = []
            for f0, f1 in turns.get(tr, []):
                for c in range(f0, f1 - 20, 40):  # 2 s clips through each turn
                    spans.append((c, min(c + 40, n)))
                    if len(spans) >= 40:
                        break
            if spans:
                short = min(f1 - f0 for f0, f1 in spans)
                spans = [(f0, f0 + short) for f0, _ in spans]
                es = embed(tr, spans, lambda a, b, tr=tr: clip_at(tr, a, b), "clip")
                refs[tr] = voices.voiceprint(es)
        prints = {t: p for t, p in refs.items() if p is not None}
        # every audible stretch of every mic, in windows
        wins = {tr: bleed.windows(raw[tr] > floors.get(tr, -100.0) + bleed.ACTIVE, n) for tr in tracks}
        total = sum(len(w) for w in wins.values())
        embs, done = {}, 0
        for tr in tracks:
            out = []
            for i in range(0, len(wins[tr]), 64):
                chunk = wins[tr][i:i + 64]
                out += embed(tr, chunk, lambda a, b, tr=tr: one_second(clip_at(tr, a, b)), "window")
                done += len(chunk)
                progress(f"Analyzing: recognising voices ({done} of {total})", 0.45 + 0.5 * done / max(1, total))
            embs[tr] = out

        if len(prints) < 2:
            # no clear turns to learn from: a mic's loudest stretches are its own person (bleed is
            # always quieter than the voice on its own mic), so the voices come from those
            for tr in tracks:
                if tr in prints or not wins[tr]:
                    continue
                loud = sorted(((float(np.mean(raw[tr][a:b])), e) for (a, b), e in zip(wins[tr], embs[tr]) if e is not None),
                              key=lambda z: -z[0])
                p = voices.voiceprint([e for _, e in loud[:max(5, len(loud) // 4)]])
                if p is not None:
                    prints[tr] = p
            summary["voices learned from"] = "each mic's loudest stretches"
        if len(prints) < 2:
            summary["voice recognition"] = "not enough clear speech to learn the voices"
            return None

        def label(prints):
            margin, own = {}, {}
            for tr in tracks:
                acc_m, acc_o, cnt = np.zeros(n), np.zeros(n), np.zeros(n)
                for (a, b), e in zip(wins[tr], embs[tr]):
                    if e is None or tr not in prints:
                        continue
                    so = float(e @ prints[tr])
                    sx = max(float(e @ p) for t, p in prints.items() if t != tr)
                    acc_m[a:b] += so - sx
                    acc_o[a:b] += so
                    cnt[a:b] += 1
                with np.errstate(invalid="ignore"):
                    margin[tr] = np.where(cnt > 0, acc_m / np.maximum(cnt, 1), np.nan)
                    own[tr] = np.where(cnt > 0, acc_o / np.maximum(cnt, 1), np.nan)
            return margin, own
        margin, own = label(prints)
        # learned again from the windows it's surest of, on each mic (its own person's voice through
        # that mic's own sound), then checked again
        better = {}
        for tr in tracks:
            sure = sorted(((float(e @ prints[tr]) - max(float(e @ p) for t, p in prints.items() if t != tr), e)
                           for e in embs[tr] if e is not None), key=lambda z: -z[0])
            sure = [e for m, e in sure[:60] if m >= 0.15]
            better[tr] = voices.voiceprint(sure) if len(sure) >= 5 else prints[tr]
        margin, own = label(better)
        # Short sounds well above a mic's own bleed level (an "oh" or "mhm", perhaps over the other
        # person), where the 1 s windows didn't call them its own: checked on just that sound, and
        # kept unless voice recognition is sure it's the other person.
        excess = bleed.level_excess(tracks, raw, floors, margin, n)
        verified, cand_n, kept_n = {}, 0, 0
        for tr in tracks:
            heard = raw[tr] > floors.get(tr, -100.0) + bleed.ACTIVE
            m = np.nan_to_num(margin[tr], nan=0.0)
            # (from 4 dB above where this mic's bleed tops out: an "mhm" over the other person never
            #  reaches normal speech level; tuned against a hand-corrected podcast)
            thr = getattr(bleed.level_excess, "bleed_tops", {}).get(tr, bleed.SHORT_EXCESS - 4) + 4
            cand = bleed.lasting(heard & (m < bleed.VOICE_MARGIN) & (excess[tr] >= thr))
            runs, i = [], 0
            while i < n:
                if not cand[i]:
                    i += 1
                    continue
                j = i
                while j < n and cand[j]:
                    j += 1
                runs.append((i, j))
                i = j
            ok = np.zeros(n, bool)
            if runs:
                es = embed(tr, [(a, min(b, a + 20)) for a, b in runs], lambda a, b, tr=tr: one_second(clip_at(tr, a, b)), "window")
                for (a, b), e in zip(runs, es):
                    cand_n += 1
                    so = float(e @ better[tr]) if e is not None else 0.0
                    sx = max(float(e @ p) for t, p in better.items() if t != tr) if e is not None else 0.0
                    if e is None or so - sx > -0.1:  # (not clearly the other person)
                        ok[a:b] = True
                        kept_n += 1
            verified[tr] = ok
        summary["bleed level"] = {f"A{t}": f"{v:+.1f} dB, own above +{getattr(bleed.level_excess, 'thresholds', {}).get(t, 0):.0f}"
                                  for t, v in getattr(bleed.level_excess, "bleed_level", {}).items()}
        sure = {tr: (np.nan_to_num(margin[tr]) >= bleed.VOICE_MARGIN).sum() * H for tr in tracks}
        other = {tr: (np.nan_to_num(margin[tr]) <= -bleed.VOICE_MARGIN).sum() * H for tr in tracks}
        summary["voice recognition"] = ", ".join(f"A{tr}: {sure[tr]:.0f} s its own person, {other[tr]:.0f} s someone else"
                                                 for tr in tracks) + f" ({total} windows)"
        summary["short sounds"] = f"{kept_n} of {cand_n} kept as the mic's own person"
        summary["fingerprints reused"] = f"{reuse[0]} of {reuse[1]}"
        if reuse[0] < reuse[1]:
            try:
                import analysis_store
                for m in medias:
                    analysis_store.save_fingerprints(cache, m)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), f"[bleed] couldn't keep the fingerprints on disk ({e})", flush=True)
        return {"margin": margin, "own": own, "own_sound": verified, "prints": better}

    def lower_backchannels(self):
        """Turn the loud isolated backchannels down (each to a little under its speaker's average) on their own (no bleed muted), as a job, on
        a NEW timeline "… (backchannels softened)"."""
        return self.bleed_apply(lower=True, mute=False)

    def _loud_backchannels(self, bp):
        import backchannel
        return backchannel.loud(bp.get("tokens") or [], bp["raw"], bp["floors"], bp["plan"], bp["n"])

    def bleed_apply(self, version=None, lower=False, mute=True):
        """Mute the analyzed bleed, as a job, on the timeline the analysis is for (switched back to
        if another one is open now). If that timeline has changed since, it asks for Re-analyze."""
        with self.job_lock:
            if self.job.get("running"):
                raise ResolveError("Something else is running: wait for it to finish.")
        self._current_analysis(None)  # (said at once if the open timeline isn't covered)
        with self.job_lock:
            if self.job.get("running"):
                raise ResolveError("Something else is running: wait for it to finish.")
            self.job = {"running": True, "error": None, "what": "bleed", "file": "", "done": 0, "total": 1, "progress": 0.0}
        self._stop.clear()
        job = self.job

        def run():
            try:
                bp = self._current_analysis(job)
            except (Stopped, ResolveError, Exception) as e:
                if isinstance(e, Stopped):
                    job["stopped"] = True
                else:
                    if not isinstance(e, ResolveError):
                        traceback.print_exc()
                    job["error"] = str(e)
                job["running"] = False
                return
            job.update(what="bleed", progress=0.0, note="")
            lo = self._loud_backchannels(bp) if lower else None
            if lower and not mute and not any(lo.values()):
                job["error"] = "No backchannels to turn down on this timeline."
                job["running"] = False
                return
            self._bleed_job(bp["plan"] if mute else {}, lower=lo)
        threading.Thread(target=run, daemon=True).start()
        return self.state()

    def _current_analysis(self, job):
        """The analysis for the timeline it's for, open in Resolve. If that timeline has changed
        (a trim, a move, a ripple delete), the analysis is kept but nothing is redone by itself:
        Re-analyze brings it up to date, reusing every voice fingerprint from the same moments of
        the same recordings, so only what changed is redone."""
        try:
            return self._analysis_target()
        except _Changed:
            raise ResolveError("The timeline has changed since it was analyzed: press Re-analyze "
                               "(only what changed is redone).")

    def _analysis_target(self):
        """The analysis for the OPEN timeline (Mute Bleed and Create Edit never act on another):
        its own, one it fits (a copy cut into pieces like "… (bleed muted)"), or one carried over
        from the same recordings. _Changed if it's the analyzed timeline but can't be carried
        over (Re-analyze reuses what it can); otherwise it asks for Analyze."""
        info, _, now, _ = self._read()
        bp = self._adopt_saved(now, info)
        if not bp:
            raise ResolveError("Press Analyze first.")
        if bp.get("moments") is None or _same_moments(_moments(now, set(bp["moments"]), info["fps"]), bp["moments"]):
            return bp
        if info["id"] == bp["timeline"]:
            raise _Changed()
        # (never another timeline than the open one)
        raise ResolveError(f"“{info['name']}” hasn't been analyzed (and its audio isn't all covered by an "
                           "analysis to carry over): press Analyze.")

    def _speaker_owner(self, items, info):
        """Who was speaking when, for the transcript's speakers. With heavy bleed both mics
        transcribe everyone, and the loudness of the whole recording can't tell whose words they
        are, so the speakers get mixed up. What does know, each moment, whose voice a mic has:
          - the Mute Bleed analysis of this timeline as it is: sound on a mic that isn't muted as
            bleed is its own person's (a silent mic isn't speaking);
          - the timeline itself: a piece switched off (muted as bleed, by Mute Bleed or by hand)
            isn't speaking.
        Either or both; where neither says, the levels decide as before. (On the Jiri test, words
        with the wrong speaker: 23% by the levels alone, under 1% with either.)"""
        import numpy as np
        import bleed
        from model import owner_from_speaking
        self._speakers_from = None
        dia = [it for it in items if it.kind == "audio" and it.media_key]
        tracks = sorted({it.track for it in dia})
        if len(tracks) < 2:
            return None
        hop = bleed.HOP
        end = max((it.rec_s + it.dur - info["start"]) / info["fps"] for it in dia)
        n = int(np.ceil(end / hop)) + 1
        on = {t: np.zeros(n, bool) for t in tracks}
        off_any = False
        for it in dia:
            a = max(0, int(round((it.rec_s - info["start"]) / info["fps"] / hop)))
            b = min(n, int(round((it.rec_s + it.dur - info["start"]) / info["fps"] / hop)))
            if it.enabled:
                on[it.track][a:b] = True
            else:
                off_any = True
        speaking, used = None, []
        try:
            bp = self._adopt_saved(items, info)
            if bp and bp.get("plan") and bp.get("moments") is not None and \
                    _same_moments(_moments(items, set(bp["moments"]), info["fps"]), bp["moments"]):
                m = int(bp["n"])
                speaking = {}
                for t in tracks:
                    r = np.asarray((bp.get("raw") or {}).get(t, []), float)
                    if t not in bp["plan"] or len(r) < m:
                        continue
                    heard = r[:m] > float(bp["floors"].get(t, -100.0)) + bleed.ACTIVE
                    sp = np.zeros(n, bool)
                    k = min(n, m)
                    sp[:k] = (heard & ~bleed._mask(bp["plan"][t], m))[:k]
                    speaking[t] = sp
                if len(speaking) >= 2:
                    used.append("the Mute Bleed analysis")
                else:
                    speaking = None
        except Exception:
            traceback.print_exc()
            speaking = None
        if off_any:
            used.append("the pieces switched off")
            speaking = {t: (speaking[t] if speaking and t in speaking else np.ones(n, bool)) & on[t] for t in tracks}
        if not speaking:
            return None
        self._speakers_from = " and ".join(used)
        return owner_from_speaking(speaking, hop=hop)

    def _adopt_saved(self, items, info):
        """The analysis to use: the one in memory if it fits the open timeline, otherwise one kept
        on disk that does (from before a restart or a new version), otherwise the one in memory."""
        bp = getattr(self, "_bleed_plan", None)
        if bp and bp.get("moments") is not None and \
                _same_moments(_moments(items, set(bp["moments"]), info["fps"]), bp["moments"]):
            return bp
        carried = getattr(self, "_carried", {}).get((info["id"], self._items_sig(items)))
        if carried:
            return carried
        if getattr(self, "_saved_checked", None) == (info["id"], self._items_sig(items)):
            return bp  # (already looked for this timeline as it is)
        self._saved_checked = (info["id"], self._items_sig(items))
        try:
            import analysis_store
            # (one made on another computer or drive names the recordings its way: renamed to ours)
            analysis_store.relocate({it.media_key for it in items if it.kind == "audio" and it.media_key})
            saved = analysis_store.find(lambda tracks: _moments(items, tracks, info["fps"]), _same_moments)
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"[bleed] couldn't read the kept analyses ({e})", flush=True)
            saved = None
        if saved:
            self._analysis_n = getattr(self, "_analysis_n", 0) + 1
            saved["summary"] = dict(saved.get("summary") or {}, id=self._analysis_n)
            self._bleed_plan = saved
            print(time.strftime("%H:%M:%S"), f"[bleed] using the analysis kept for “{saved.get('timeline_name')}”", flush=True)
            return saved
        carried = self._carry_over(items, info, bp)
        return carried or bp

    def _carry_over(self, items, info, bp):
        """An analysis for this timeline carried over from one of the same recordings (the one in
        memory, or one kept on disk): each moment takes what was found at that moment of the same
        recording - a clip made from an episode, or the episode after a trim. None if its dialogue
        isn't all covered."""
        import carry
        medias = {it.media_key for it in items if it.kind == "audio" and it.media_key}
        if not medias:
            return None
        key = (info["id"], self._items_sig(items))
        self.__dict__.setdefault("_carried", {})
        if key in self._carried:
            return self._carried[key]
        if len(self._carried) > 50:
            self._carried.clear()
        sources = [bp] if bp and bp.get("moments") else []
        try:
            import analysis_store
            sources += [x for x in analysis_store.candidates(medias)
                        if not bp or x.get("timeline") != bp.get("timeline")]
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"[bleed] couldn't read the kept analyses ({e})", flush=True)
        # (analyses made by Analyze first: a carried-over one covers only its own timeline's part)
        sources.sort(key=lambda x: bool((x.get("summary") or {}).get("carried_from")))
        for src in sources:
            if not any(seg[0] in medias for segs in src["moments"].values() for seg in segs):
                continue
            try:
                d = carry.derive(src, items, info)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), f"[bleed] couldn't carry the analysis over ({e})", flush=True)
                d = None
            if not d:
                continue
            fps = info["fps"]
            self._analysis_n = getattr(self, "_analysis_n", 0) + 1
            bounds = {int(round(t * fps)) for spans in d["plan"].values() for a, b in spans for t in (a, b)}
            summary = {"version": None, "cuts": len(bounds), "evidence": (src.get("summary") or {}).get("evidence", {}),
                       "timeline_id": info["id"], "timeline": info["name"], "id": self._analysis_n,
                       "carried_from": src.get("timeline_name"),
                       "tracks": [{"track": t, "count": len(sp), "total": round(sum(b - a for a, b in sp), 1)}
                                  for t, sp in sorted(d["plan"].items())]}
            new = {"version": None, "plan": d["plan"], "clips": (), "timeline": info["id"], "timeline_name": info["name"],
                   "n": d["n"], "raw": d["raw"], "floors": d["floors"], "tokens": list(self.tokens or []), "info": dict(info),
                   "summary": summary, "moments": _moments(items, set(d["tracks"]), fps), "carried": True}
            # (not kept as this timeline's own analysis, in memory or on disk: it's looked up from
            #  the main audio's analysis each time, which stays the one in memory)
            self._carried[(info["id"], self._items_sig(items))] = new
            print(time.strftime("%H:%M:%S"), f"[bleed] analysis carried over from “{src.get('timeline_name')}” to "
                  f"“{info['name']}” (same recordings): {summary['tracks']}", flush=True)
            return new
        return None

    @staticmethod
    def _items_sig(items):
        return hash(tuple(sorted((it.kind, it.track, str(it.media_key), it.s_f, it.rec_s, it.dur) for it in items)))

    def _analysis_state(self, items, info):
        """For the panel: the analysis, whether the open timeline is one it fits, and "changed" if
        this is the analyzed timeline and it has changed since (Mute Bleed and Create Edit then
        bring it up to date first). None if there isn't one."""
        bp = self._adopt_saved(items, info)
        if not bp or bp.get("moments") is None:
            return None
        matches = _same_moments(_moments(items, set(bp["moments"]), info["fps"]), bp["moments"])
        return dict(bp["summary"], matches=matches, changed=not matches and info["id"] == bp["timeline"])

    def _bleed_job(self, plan, lower=None):
        job = self.job
        self._stop.clear()
        try:
            with self.op_lock:
                try:  # the quick way: the timeline rebuilt as a new one, cut, in one import
                    result = self._mute_bleed_otio(plan, lambda f: job.update(progress=f), lower=lower)
                except ResolveError as e:
                    if lower and not any(plan.values()):
                        raise  # (turning backchannels down needs the rebuild: there's no in-place way)
                    print(time.strftime("%H:%M:%S"), f"[bleed] the OTIO round trip didn't work ({e}); "
                          "cutting this timeline in place instead", flush=True)
                    if not self.keycfg["keys"].get("razor") or not self.driver.available:
                        raise ResolveError(f"{e} Cutting this timeline in place instead needs Resolve's Razor "
                                           "shortcut entered in Shortcuts… (Windows or macOS).")
                    result = self._mute_bleed(plan, lambda f: job.update(progress=f))
            job["bleed"] = result
        except Stopped:  # (the locks are back as they were; any cuts made so far are silent)
            job["stopped"] = True
            print(time.strftime("%H:%M:%S"), "[stop] Mute bleed stopped; the locks are back as they were", flush=True)
        except ResolveError as e:  # (an explained problem: one line in the log is enough)
            print(time.strftime("%H:%M:%S"), f"[bleed] {e}", flush=True)
            job["error"] = str(e)
        except Exception as e:
            traceback.print_exc()
            job["error"] = _unexpected("Mute Bleed", e)
        finally:
            job["running"] = False
            try:
                self.build_doc()
            except Exception:
                pass

    def _mute_bleed_otio(self, plan, progress, lower=None):
        """Mute bleed through an OTIO round trip (as Buddy's Switch does): the timeline exported,
        its dialogue tracks split into pieces in the file, and the result imported as a NEW
        timeline in one go; then the bleed pieces switched off there. The original timeline isn't
        touched. Every piece is checked; if anything is off, the new timeline is deleted, the
        original is back, and ResolveError says why (the caller then cuts in place)."""
        import json
        import tempfile
        import otio_cut
        original = self.b.timeline()
        info = self.b.tl_info(original)
        fps = info["fps"]
        orig_name, orig_uid = str(_call(original, "GetName", default="Timeline")), info["id"]
        work = tempfile.mkdtemp(prefix="fs-bleed-")
        src = os.path.join(work, "source.otio")
        t0 = time.time()
        if not self.b.export_otio(src):
            raise ResolveError("Resolve couldn't export the timeline as OTIO (needs Resolve 18.5 or later).")
        with open(src, encoding="utf-8") as f:
            doc = json.load(f)
        bad = otio_cut.unsupported(doc)
        if bad:
            raise ResolveError(f"the timeline holds {len(bad)} item(s) a rebuild would leave out (compound clips "
                               f"or nested timelines: {', '.join(n for _, n in bad[:3])})")
        before = self.b.positions(original)
        otio_cut.correct_positions(doc, {k: [a for a, _ in v] for k, v in before.items()})
        progress(0.2)
        lower = {tr: sp for tr, sp in (lower or {}).items() if sp}
        cuts = {tr: sorted({int(round(t * fps)) for a, b in spans for t in (a, b)}) for tr, spans in plan.items()}
        for tr, spans in lower.items():  # (the loud backchannels become pieces of their own too)
            cuts[tr] = sorted(set(cuts.get(tr, [])) | {int(round(t * fps)) for a, b, _ in spans for t in (a, b)})
        mute = {tr: [(a * fps, b * fps) for a, b in spans] for tr, spans in plan.items()}
        new_doc, pieces = otio_cut.split_audio(doc, cuts, mute)  # (bleed pieces written switched off)
        lowered = otio_cut.lower_pieces(new_doc, {tr: [(a * fps, b * fps, db) for a, b, db in sp]
                                                  for tr, sp in lower.items()}) if lower else 0
        out = os.path.join(work, "bleed muted.otio")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(new_doc, f)
        names = {n for n, _, _ in self.b.timelines()}
        what = "bleed muted" if any(plan.values()) else "backchannels softened"
        name, k = f"{orig_name} ({what})", 2
        while name in names:
            name, k = f"{orig_name} ({what} {k})", k + 1
        made = self.b.import_timeline(out, name, like=original)
        if not made:
            raise ResolveError("Resolve wouldn't import the rebuilt timeline.")
        progress(0.6)
        # every piece where it should be, and every other track exactly as it was
        after = self.b.positions(made)
        wrong = []
        for (kind, n), was in before.items():
            now = after.get((kind, n), [])
            want = [(int(round(a)), int(round(b - a))) for a, b in pieces.get(n, [])] if kind == "Audio" and n in cuts else was
            if len(now) != len(want) or any(abs(a - c) > 1 or abs(b - d) > 1 for (a, b), (c, d) in zip(now, want)):
                wrong.append(f"{kind[0]}{n}")
        if wrong:
            self.b.delete_timeline(made)
            self.b.set_current_timeline(original)
            raise ResolveError(f"the rebuilt timeline didn't match on {', '.join(wrong)}, so it was deleted")
        self.b.set_current_timeline(made)
        origin = int(_call(made, "GetStartFrame", default=0) or 0)
        # the bleed pieces arrive switched off from the file; any Resolve brought in on are
        # switched off here (checked piece by piece, so it's right whichever Resolve does)
        off, secs, fixed = 0, 0.0, 0
        for tr, spans in plan.items():
            fr = [(origin + a * fps, origin + b * fps) for a, b in spans]
            for it in self.b.track_items("audio", tr):
                s0, e0 = int(it.GetStart()), int(it.GetStart()) + int(it.GetDuration())
                if otio_cut.muted((s0, e0), fr):
                    if self.b.clip_enabled(it):
                        if not self.b.set_clip_enabled(it, False):
                            continue
                        fixed += 1
                    off += 1
                    secs += (e0 - s0) / fps
        if fixed:
            print(time.strftime("%H:%M:%S"), f"[bleed] {fixed} pieces came in switched on and were switched off here", flush=True)
        progress(1.0)
        self._bleed_off = []
        self._bleed_undo = {"method": "otio", "original": orig_uid, "original_name": orig_name, "new": made, "new_name": name}
        print(time.strftime("%H:%M:%S"), f"[bleed] OTIO round trip: new timeline “{name}” in {time.time() - t0:.1f} s, "
              f"{sum(len(c) for c in cuts.values())} cuts, {off} pieces muted, {lowered} backchannels turned down", flush=True)
        return {"cuts": sum(len(c) for c in cuts.values()), "missed": 0, "muted": off, "seconds": round(secs, 1),
                "timeline": name, "original": orig_name, "method": "otio", "lowered": lowered}

    def _mute_bleed(self, plan, progress):
        self._bleed_undo = None  # (undone by switching the pieces back on, not by going back a timeline)
        info = self.b.tl_info(self.b.timeline())
        fps, start = info["fps"], info["start"]
        keys = self.keycfg["keys"]
        dialogue = {("audio", tr) for tr in plan}
        bounds = sorted({start + int(round(t * fps)) for spans in plan.values() for a, b in spans for t in (a, b)})
        locks = self.b.track_locks()
        relock = {kt: was for kt, was in locks.items() if (kt in dialogue) == was}  # (what to put back)
        for kt, was in locks.items():  # everything but the dialogue tracks locked, so the razor
            want = kt not in dialogue    # cuts only those (the video is never cut)
            if was != want:
                self.b.set_track_lock(kt[0], kt[1], want)

        failed = {}

        def split_everywhere(frames):
            for i, f in enumerate(frames):
                if self._stop.is_set():
                    failed["stopped"] = True
                    return "stopped"
                self.b.seek_frame(f)
                # Resolve's razor cuts where ITS playhead is: wait until it's there
                until = time.time() + 0.6
                while time.time() < until:
                    try:
                        if self.b.playhead_frame() == f:
                            break
                    except ResolveError:
                        pass
                    time.sleep(0.02)
                # held, as every key here is: Resolve ignores a key released too quickly
                self.driver.send(keys["razor"], wait=0, hold=0.08)
                time.sleep(0.04)
                if i == 0:  # the first cut: if it didn't land, none will - say why, rather than go on
                    time.sleep(0.15)
                    if unsplit([f]):
                        failed["first"] = f
                        return "the first cut didn't land"
                progress(0.85 * (i + 1) / max(1, len(frames)))
            return f"{len(frames)} cuts"

        def unsplit(frames):  # boundaries where a dialogue clip still runs straight across
            spans = []
            for kind, tr in dialogue:
                spans += [(int(it.GetStart()), int(it.GetStart()) + int(it.GetDuration())) for it in self.b.track_items(kind, tr)]
            return [f for f in frames if any(s0 < f < e0 for s0, e0 in spans)]
        # First the quick way: each dialogue track's clips put back as their pieces, cut at that
        # track's own muted stretches (no playhead, no keys: seconds). If Resolve doesn't place the
        # pieces exactly, that track is put back as it was and the razor does it instead.
        _, _, live, _ = self._read()
        rebuilt = set()
        for i, (kind, tr) in enumerate(sorted(dialogue)):
            self._check_stop()
            cuts = sorted({start + int(round(t * fps)) for a, b in plan.get(tr, []) for t in (a, b)})
            try:
                self.b.rebuild_as_pieces(tr, [it for it in live if it.kind == "audio" and it.track == tr and not it.locked],
                                         cuts, fps)
                rebuilt.add(tr)
            except ResolveError as e:
                print(time.strftime("%H:%M:%S"), f"[bleed] A{tr}: {e} Using the razor for it.", flush=True)
            progress(0.6 * (i + 1) / max(1, len(dialogue)))
        if rebuilt == {tr for _, tr in dialogue}:
            missing = []
            todo = []
        else:
            todo = None
        try:
            first = [keys.get("focus_timeline"), keys.get("deselect")]
            # only where a dialogue clip actually runs across (a boundary that's already an edit
            # needs no cut), so the first press is a real cut, and checking it means something
            todo = unsplit(bounds) if todo is None else todo
            if todo:
                self._press([x for x in first if x], come_back=False, after=lambda: split_everywhere(todo))
            if "first" in failed:
                print(time.strftime("%H:%M:%S"), f"[bleed] the first cut didn't land (razor key {keys['razor']}, "
                      f"playhead {self.b.playhead_frame()}, wanted {failed['first']}): stopped", flush=True)
                raise ResolveError(f"Resolve didn't cut at the first change of speaker, so nothing was changed. Check that "
                                   f"{keys['razor']} is Resolve's Razor (Timeline > Razor) and matches Shortcuts… here, and "
                                   "that Auto Track Selector is on for the dialogue tracks.")
            if "stopped" in failed:
                raise Stopped()
            missing = unsplit(todo)
            if len(missing) > max(3, len(todo) // 4):  # (that many failing isn't stragglers: something's wrong)
                raise ResolveError(f"{len(missing)} of {len(todo)} cuts didn't land, so the bleed wasn't muted. "
                                   "Check Auto Track Selector is on for the dialogue tracks, then try again.")
            if missing:  # (once more, for the few the razor didn't land)
                self._press([x for x in first if x], come_back=False, after=lambda: split_everywhere(missing))
                missing = unsplit(missing)
        finally:
            for kt, was in relock.items():
                self.b.set_track_lock(kt[0], kt[1], was)
        # the bleed pieces: switched off (and remembered by recording and in-point, for undoing)
        off = []
        for kind, tr in dialogue:
            spans = [(start + int(round(a * fps)), start + int(round(b * fps))) for a, b in plan.get(tr, [])]
            for it in self.b.track_items(kind, tr):
                s0, e0 = int(it.GetStart()), int(it.GetStart()) + int(it.GetDuration())
                inside = sum(max(0, min(e0, b) - max(s0, a)) for a, b in spans)
                if e0 > s0 and inside >= 0.8 * (e0 - s0) and self.b.clip_enabled(it):
                    if self.b.set_clip_enabled(it, False):
                        mpi = _call(it, "GetMediaPoolItem")
                        off.append({"track": tr, "media": str(_call(mpi, "GetUniqueId", default="")),
                                    "left": int(_call(it, "GetLeftOffset", default=0) or 0), "dur": e0 - s0})
        progress(1.0)
        self._bleed_off = off
        print(time.strftime("%H:%M:%S"), f"[bleed] {len(bounds)} cuts ({len(missing)} didn't land), "
              f"{len(off)} pieces muted", flush=True)
        return {"cuts": len(bounds), "missed": len(missing), "muted": len(off),
                "seconds": round(sum(o["dur"] for o in off) / fps, 1)}

    def bleed_undo(self):
        """Undo Mute bleed: back to the original timeline, with the muted copy deleted (after the
        OTIO round trip); or, after cutting in place, the muted pieces switched back on (the cuts
        stay: nothing was removed, so they're silent)."""
        u = getattr(self, "_bleed_undo", None)
        if u and u.get("method") == "otio":
            with self.op_lock:
                orig = self.b.timeline_by_uid(u["original"])
                if orig is None:
                    raise ResolveError(f"The original timeline “{u['original_name']}” isn't in the project any more.")
                self.b.set_current_timeline(orig)
                self.b.delete_timeline(u["new"])
            self._bleed_undo = None
            print(time.strftime("%H:%M:%S"), f"[bleed] undone: back on “{u['original_name']}”, "
                  f"“{u['new_name']}” deleted", flush=True)
            return {"restored": 0, "timeline": u["original_name"]}
        off = getattr(self, "_bleed_off", [])
        if not off:
            raise ResolveError("There's no bleed muting to undo in this session.")
        back = 0
        with self.op_lock:
            for tr in sorted({o["track"] for o in off}):
                want = {(o["media"], o["left"], o["dur"]) for o in off if o["track"] == tr}
                for it in self.b.track_items("audio", tr):
                    mpi = _call(it, "GetMediaPoolItem")
                    me = (str(_call(mpi, "GetUniqueId", default="")), int(_call(it, "GetLeftOffset", default=0) or 0),
                          int(it.GetDuration()))
                    if me in want and not self.b.clip_enabled(it) and self.b.set_clip_enabled(it, True):
                        back += 1
        self._bleed_off = []
        print(time.strftime("%H:%M:%S"), f"[bleed] undone: {back} pieces switched back on", flush=True)
        return {"restored": back}

    # ----- Clean up names -----
    SUFFIX = re.compile(r"\s+\((?:bleed muted|backchannels softened|multicam|synced)(?: \d+)?\)(?: \(\d+\))?$")

    def cleanup_names(self):
        """Take the text this plugin adds ("(bleed muted)", "(backchannels softened)", "(multicam)", "(synced)", with any
        number) off timeline names, where the original timeline has been deleted: "Ep 12 (bleed
        muted) (multicam)" becomes "Ep 12" if there's no "Ep 12" any more. Where several timelines
        came from the same deleted one, they're left as they are (it can't tell which you want)."""
        with self.op_lock:
            tls = self.b.timelines()
            names = {nm for nm, _, _ in tls}
            want = {}
            for nm, uid, tl in tls:
                base = nm
                while self.SUFFIX.search(base):
                    base = self.SUFFIX.sub("", base)
                if base != nm and base.strip():
                    want.setdefault(base, []).append((nm, tl))
            renamed, skipped = [], []
            for base, got in sorted(want.items()):
                if base in names:
                    continue  # (the original is still there)
                if len(got) > 1:
                    skipped.append({"original": base, "timelines": sorted(nm for nm, _ in got)})
                    continue
                nm, tl = got[0]
                if self.b.rename_timeline(tl, base):
                    renamed.append({"from": nm, "to": base})
                    names.add(base)
        print(time.strftime("%H:%M:%S"), f"[names] renamed {renamed}; left (several from one original) {skipped}", flush=True)
        try:
            self.build_doc()
        except Exception:
            pass
        return {"renamed": renamed, "skipped": skipped}

    # ----- Multi-camera editor -----
    def multicam_job(self, settings):
        """Build a multi-camera edit as a NEW timeline "… (multicam)", as a background job.

        settings: {"speakers": [{"audio": n, "cameras": [video track, ...]}, ...], "wide": [video
        track, ...], "extra": [{"video": n, "audio": n or None}], "wide_level", "filler_level",
        "shortest" (s), "rules" (the intro and outro rules)}."""
        speakers, cams = self._mc_cameras(settings)
        self._current_analysis(None)  # (said at once if the open timeline isn't covered)
        with self.job_lock:
            if self.job.get("running"):
                raise ResolveError("Something else is running: wait for it to finish.")
            self.job = {"running": True, "error": None, "what": "multicam", "file": "", "done": 0, "total": 1,
                        "progress": 0.0, "note": "Multi-camera edit: choosing the shots"}
        self._stop.clear()
        job = self.job

        def run():
            try:
                job["multicam"] = self._multicam(settings, speakers, cams, job)
            except Stopped:
                job["stopped"] = True
                print(time.strftime("%H:%M:%S"), "[stop] multi-camera edit stopped", flush=True)
            except ResolveError as e:
                print(time.strftime("%H:%M:%S"), f"[multicam] {e}", flush=True)
                job["error"] = str(e)
            except Exception as e:
                traceback.print_exc()
                job["error"] = _unexpected("Create Edit", e)
            finally:
                job["running"] = False
                try:
                    self.build_doc()
                except Exception:
                    pass
        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    def _mc_cameras(self, settings):
        """(speakers' mic tracks, cameras [{"track", "speaker"}]) from the panel's settings."""
        cams, speakers = [], []
        for sp in settings.get("speakers") or []:
            a = int(sp.get("audio") or 0)
            vs = [int(v) for v in sp.get("cameras") or [] if v]
            if a and vs:
                speakers.append(a)
                cams += [{"track": v, "speaker": a} for v in vs]
        cams += [{"track": int(v), "speaker": None} for v in settings.get("wide") or [] if v]
        for ex in settings.get("extra") or []:
            if ex.get("video"):
                a = int(ex["audio"]) if ex.get("audio") else None
                cams.append({"track": int(ex["video"]), "speaker": a if a in speakers else None})
        if len(speakers) < 2:
            raise ResolveError("Choose each speaker's mic and camera (two speakers or more).")
        if len({c["track"] for c in cams}) != len(cams):
            raise ResolveError("Each camera track can only be chosen once.")
        if len(set(speakers)) != len(speakers):
            raise ResolveError("Each speaker needs their own mic track.")
        return speakers, cams

    def _mc_shots(self, a, settings, speakers, cams):
        """The shots from an analysis: (shots, rules, reactions, live shares)."""
        import numpy as np
        import bleed
        import multicam
        plan, n, raw, floors, tokens = a["plan"], a["n"], a["raw"], a["floors"], a["tokens"]
        missing = [s for s in speakers if s not in plan]
        if missing:
            raise ResolveError("The analysis covers the dialogue tracks chosen at the top: "
                               + ", ".join(f"A{s}" for s in missing) + " wasn't one of them. Choose it there, then Re-analyze.")
        speaking = {s: (raw[s] > floors.get(s, -100.0) + bleed.ACTIVE) & ~bleed._mask(plan.get(s, []), n)
                    for s in speakers}
        words = [(t["t"], t.get("ws", t["s"]), t.get("we", t["e"])) for t in tokens if t["k"] == "word"]
        said = {}  # (each speaker's words: what a reaction was, "oh" or "mhm")
        for t in tokens:
            if t["k"] == "word" and t.get("tr") in speakers:
                said.setdefault(t["tr"], []).append((t["t"], t.get("ws", t["s"]), t.get("we", t["e"])))
        end = n * multicam.HOP
        rules = multicam.intro_outro(words, end)  # (always: each part only if its words are heard)
        levels = {s: np.asarray(raw[s], float) - floors.get(s, -100.0) for s in speakers}  # (each mic against its own quiet)
        with self._mc_lock:  # (shots() keeps its last counts on itself)
            shots = multicam.shots(speaking, n, cams, settings.get("wide_level") or "low",
                                   settings.get("filler_level") or "low",
                                   words=said, rules=rules, levels=levels)
            rx = dict(getattr(multicam.shots, "reactions", {}))
        live = {}
        for s0, e0, tr in shots:
            live[tr] = live.get(tr, 0.0) + (e0 - s0)
        label = {c["track"]: (f"A{c['speaker']}" if c["speaker"] else "wide") for c in cams}
        shares = [{"track": t, "who": label.get(t, ""), "seconds": round(v, 1),
                   "share": round(v / max(1e-9, sum(live.values())), 3)} for t, v in sorted(live.items())]
        return shots, rules, rx, shares

    def multicam_preview(self, settings):
        """What Create Edit would make with these settings, from the analysis (instant): shots and
        each camera's share, or {"ready": False} before an analysis."""
        with self.doc_lock:
            bp = self._adopt_saved(self.items, self.info) if self.info else None
        if not bp or bp.get("n") is None:
            return {"ready": False}
        with self.doc_lock:
            fits = bool(self.info) and _same_moments(_moments(self.items, set(bp["moments"]), self.info["fps"]), bp["moments"])
            here = bool(self.info) and self.info.get("id") == bp.get("timeline")
        if not fits:  # (only for the open timeline: Re-analyze, or Analyze it)
            return {"ready": False, "changed": here}
        speakers, cams = self._mc_cameras(settings)
        shots, rules, rx, shares = self._mc_shots(bp, settings, speakers, cams)
        return {"ready": True, "shots": len(shots), "live": shares, "reactions": rx,
                "notes": (rules or {}).get("notes", []), "timeline": bp.get("timeline_name")}

    def _multicam(self, settings, speakers, cams, job):
        t0 = time.time()

        def step(note, f):
            self._check_stop()
            job.update(note=note, progress=max(0.0, min(1.0, f)))
        a = self._current_analysis(job)
        job.update(what="multicam")
        step("Multi-camera edit: choosing the shots", 0.05)
        shots, rules, rx, shares = self._mc_shots(a, settings, speakers, cams)
        made = self._multicam_apply(shots, cams, speakers, rules, lambda f: step("Multi-camera edit: building the new timeline", 0.1 + 0.9 * f))
        print(time.strftime("%H:%M:%S"), f"[multicam] {len(shots)} shots on {sorted({c['track'] for c in cams})} in {time.time() - t0:.1f} s; "
              f"live: {[('V%d' % x['track'], x['who'], round(x['seconds'])) for x in shares]}; reactions {rx}; {(rules or {}).get('notes')}", flush=True)
        return dict(made, shots=len(shots), notes=(rules or {}).get("notes", []), reactions=rx, live=shares)

    def _multicam_apply(self, shots, cams, speakers, rules, progress):
        """The shots written into a copy of the timeline through an OTIO round trip: each camera
        track cut at every shot change, a camera piece switched off where a camera BELOW it is
        live (Resolve shows the topmost clip that's on, so the ones under the live camera can stay
        on); the mics switched off before the intro and after the outro's tail, and the tail
        itself turned down and faded out. Imported as a NEW timeline; the original isn't touched."""
        import json
        import tempfile
        import multicam
        import otio_cut
        with self.op_lock:
            original = self.b.timeline()
            info = self.b.tl_info(original)
            fps = info["fps"]
            orig_name, orig_uid = str(_call(original, "GetName", default="Timeline")), info["id"]
            work = tempfile.mkdtemp(prefix="fs-multicam-")
            src = os.path.join(work, "source.otio")
            if not self.b.export_otio(src):
                raise ResolveError("Resolve couldn't export the timeline as OTIO (needs Resolve 18.5 or later).")
            with open(src, encoding="utf-8") as f:
                doc = json.load(f)
            bad = otio_cut.unsupported(doc)
            if bad:
                raise ResolveError(f"The timeline holds {len(bad)} item(s) a rebuild would leave out (compound clips "
                                   f"or nested timelines: {', '.join(nm for _, nm in bad[:3])}).")
            before = self.b.positions(original)
            otio_cut.correct_positions(doc, {k: [a for a, _ in v] for k, v in before.items()})
            progress(0.2)
            cam_tracks = sorted({c["track"] for c in cams})
            fr = [(int(round(a * fps)), int(round(b * fps)), t) for a, b, t in shots]
            bounds = sorted({a for a, _, _ in fr[1:]})
            cuts = {("Video", t): bounds for t in cam_tracks}
            off = [(a * fps, b * fps) for a, b in (rules or {}).get("audio_off", [])]
            tail = (rules or {}).get("tail")
            tail_f = (tail[0] * fps, tail[1] * fps) if tail else None
            at = sorted({int(round(x)) for a, b in off + ([tail_f] if tail_f else []) for x in (a, b)})
            for s in speakers:
                if at:
                    cuts[("Audio", s)] = at
            starts = [a for a, _, _ in fr]

            def live_at(frame):
                i = max(0, bisect.bisect_right(starts, frame) - 1)
                return fr[i][2] if fr else None

            def decide(kind, n, lo, hi, clip):
                mid = (lo + hi) / 2
                if kind == "Video":
                    want = multicam.enabled_tracks(live_at(mid), cam_tracks).get(n, True)
                    return {"enabled": want}
                if any(a <= mid < b for a, b in off):
                    return {"enabled": False}
                if tail_f and tail_f[0] <= mid < tail_f[1]:
                    # (turned down throughout; the fade-out on the piece that ends it - the whole tail
                    #  unless Mute Bleed cut it into pieces)
                    return {"volume": (multicam.TAIL_DB, hi - lo if hi >= tail_f[1] - 1 else 0)}
                return None
            new_doc, pieces = otio_cut.split_tracks(doc, cuts, decide)
            out = os.path.join(work, "multicam.otio")
            with open(out, "w", encoding="utf-8") as f:
                json.dump(new_doc, f)
            names = {nm for nm, _, _ in self.b.timelines()}
            name, k = f"{orig_name} (multicam)", 2
            while name in names:
                name, k = f"{orig_name} (multicam {k})", k + 1
            made = self.b.import_timeline(out, name, like=original)
            if not made:
                raise ResolveError("Resolve wouldn't import the multi-camera timeline.")
            progress(0.7)
            after = self.b.positions(made)
            wrong = []
            for key, was in before.items():
                now = after.get(key, [])
                want = [(int(round(a)), int(round(b - a))) for a, b, _ in pieces[key]] if key in pieces else was
                if len(now) != len(want) or any(abs(a - c) > 1 or abs(b - d) > 1 for (a, b), (c, d) in zip(now, want)):
                    wrong.append(f"{key[0][0]}{key[1]}")
            if wrong:
                self.b.delete_timeline(made)
                self.b.set_current_timeline(original)
                raise ResolveError(f"The rebuilt timeline didn't match on {', '.join(wrong)}, so it was deleted; "
                                   "the original is untouched.")
            self.b.set_current_timeline(made)
            fixed = 0  # (pieces Resolve brought in on that should be off, or the other way round)
            for (kind, n), ps in pieces.items():
                items = self.b.track_items(kind.lower(), n)
                for it, (_, _, want) in zip(items, ps):
                    if self.b.clip_enabled(it) != bool(want) and self.b.set_clip_enabled(it, bool(want)):
                        fixed += 1
            if fixed:
                print(time.strftime("%H:%M:%S"), f"[multicam] {fixed} pieces came in on/off wrongly and were set here", flush=True)
            progress(1.0)
        self._multicam_undo = {"method": "otio", "original": orig_uid, "original_name": orig_name, "new": made, "new_name": name}
        return {"timeline": name, "original": orig_name, "tail": bool(tail)}

    def multicam_undo(self):
        """Undo the multi-camera edit: back to the original timeline, the new one deleted."""
        u = getattr(self, "_multicam_undo", None)
        if not u:
            raise ResolveError("There's no multi-camera edit to undo in this session.")
        with self.op_lock:
            orig = self.b.timeline_by_uid(u["original"])
            if orig is None:
                raise ResolveError(f"The original timeline “{u['original_name']}” isn't in the project any more.")
            self.b.set_current_timeline(orig)
            self.b.delete_timeline(u["new"])
        self._multicam_undo = None
        print(time.strftime("%H:%M:%S"), f"[multicam] undone: back on “{u['original_name']}”, “{u['new_name']}” deleted", flush=True)
        return {"timeline": u["original_name"]}

    def silence_apply(self, version, cuts):
        """Make the previewed cuts (timeline seconds) in Resolve: one undo step."""
        with self.op_lock:
            tokens, items, info = self._snapshot_doc(version)
            fps, start = info["fps"], info["start"]
            frames = sorted((start + int(round(float(a) * fps)), start + int(round(float(b) * fps)))
                            for a, b in cuts if float(b) > float(a))
            frames = [(a, b) for a, b in frames if b - a >= 1]
            if not frames:
                return self.build_doc()
            merged = [list(frames[0])]
            for a, b in frames[1:]:
                if a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            self._edit([tuple(x) for x in merged], items, info)
            print(time.strftime("%H:%M:%S"), f"[silence] applied {len(merged)} cuts", flush=True)
            return self.build_doc()

    def _apply(self, target, items):
        try:
            self.b.apply_state(target, items)
        finally:
            self.own_sig = self.sig()

    def delete(self, ids, version):
        with self.op_lock:
            tokens, items, info = self._snapshot_doc(version)
            cuts = removed_intervals(tokens, set(ids), info["fps"], info["start"])
            if not cuts:
                return self.build_doc()
            self._edit(cuts, items, info)
            return self.build_doc()

    def delete_range(self, s, e):
        """Ripple-delete a stretch of the timeline given in seconds (a range dragged out on the
        panel's timeline), the same way cuts from the transcript are made."""
        with self.op_lock:
            doc = self.build_doc()  # make sure we're working on the timeline as it is now
            _, items, info = self._snapshot_doc(doc["version"])
            a, b = sorted((float(s), float(e)))
            c0 = info["start"] + int(round(max(0.0, a) * info["fps"]))
            c1 = info["start"] + int(round(b * info["fps"]))
            if c1 <= c0:
                return doc
            self._edit([(c0, c1)], items, info)
            self.b.seek_frame(c0)  # the playhead ends up on the join
            return self.build_doc()

    @property
    def native_mode(self):
        return self.keycfg["mode"] == "native"

    def _edit(self, cuts, items, info):
        """Remove absolute-frame ranges from every managed track, natively or by rebuilding."""
        if self.native_mode:
            keys = sorted({i.key for i in items})
            record = None
            try:
                record = self.native.cut(cuts, keys)
            except ResolveError as e:
                record = getattr(e, "partial", None)  # cuts made before the failure stay undoable
                raise
            finally:
                self.own_sig = self.sig()
                if record and record["count"]:
                    self.undo.append(record)
                    self.undo[:] = self.undo[-200:]
                    self.redo.clear()
        else:
            self._commit(self._ripple(cuts, items, info), items)

    def _ripple(self, cuts, items, info):
        try:
            return ripple_cut(items, cuts, info["fps"])
        except LockedError as e:
            raise ResolveError(
                f"“{e}” is a title, generator or compound clip on a dialogue track, and can't be "
                "moved from here. Move it to a track of its own and try again.")

    def _commit(self, target, items):
        before = snapshot(items)
        self._apply(target, items)
        self.undo.append(before)
        self.undo[:] = self.undo[-200:]
        self.redo.clear()

    def trim(self, side):
        """Premiere-style Q / W: ripple-trim to the playhead from the previous / next edit point."""
        with self.op_lock:
            doc = self.build_doc()  # make sure we're working on the timeline as it is now
            _, items, info = self._snapshot_doc(doc["version"])
            ph = self.b.playhead_frame()
            bounds = sorted({i.rec_s for i in items} | {i.rec_s + i.dur for i in items})
            if side == "q":
                prev = [x for x in bounds if x < ph]
                if not prev:
                    raise ResolveError("There's no edit point before the playhead.")
                cut = (prev[-1], ph)
            else:
                nxt = [x for x in bounds if x > ph]
                if not nxt:
                    raise ResolveError("There's no edit point after the playhead.")
                cut = (ph, nxt[0])
            self._edit([cut], items, info)
            if side == "q":
                self.b.seek_frame(cut[0])
            return self.build_doc()

    def step(self, direction):
        with self.op_lock:
            if self.own_sig and self.sig() != self.own_sig:
                # something changed in Resolve since our last cut: undo belongs to Resolve now
                self.undo.clear()
                self.redo.clear()
            src, dst = (self.undo, self.redo) if direction == "undo" else (self.redo, self.undo)
            if not src:
                return self.build_doc()
            with self.doc_lock:
                items = self.items
            entry = src.pop()
            try:
                if isinstance(entry, dict) and entry.get("native"):
                    try:
                        self.native.step(entry, direction)
                    finally:
                        self.own_sig = self.sig()
                    dst.append(entry)
                else:
                    current = snapshot(items)
                    self._apply(entry, items)
                    dst.append(current)
            except Exception:
                src.append(entry)  # didn't happen: keep it so it can be tried again
                raise
            return self.build_doc()

    def correct(self, tid, text, version):
        tokens, _, _ = self._snapshot_doc(version)
        if not 0 <= tid < len(tokens):
            raise Stale()
        t = tokens[tid]
        if t["k"] != "word" or not t["ref"]:
            raise ResolveError("Only words can be corrected.")
        key, widx = t["ref"]
        new = text.strip() or t["t"]
        transcriber.correct(key, widx, new)
        # a fix that only changes capitals ("tobi" -> "Tobi") is a name: every other occurrence follows
        core = lambda x: x.strip(".,!?;:\"“”'’()")
        old_c, new_c = core(t["t"]), core(new)
        if new_c and old_c.lower() == new_c.lower() and old_c != new_c and new_c[0].isupper() \
                and " " not in new_c and new_c.lower() not in ("i",):
            self.set_names(self.keycfg.get("names", []) + [new_c], rebuild=False)
        return self.build_doc()

    def set_names(self, names, rebuild=True):
        """The names and terms list: spelled your way everywhere, and hints for transcription."""
        seen, out = set(), []
        for n in names:
            n = " ".join(str(n).split())[:60]
            if n and n.lower() not in seen:
                seen.add(n.lower())
                out.append(n)
        self.keycfg["names"] = out[:500]
        keymod.save_config(self.keycfg)
        return self.build_doc() if rebuild else {"names": out}

    def focus_resolve(self):
        if not self.driver.available:
            return {"ok": False}
        self.native.focus_resolve()
        return {"ok": True}

    def play(self, want=None, come_back=False, force=False):
        """Play or stop Resolve from the panel.

        From the Timeline and Captions views (come_back) this uses Resolve's dedicated keys rather
        than the Space toggle: Stop (K) always stops and Play forward (L) always plays, whatever
        Resolve is doing, so a wrong guess about its state corrects itself instead of turning every
        later press upside down. Stop = K; play = K then L. The panel gets the keyboard back after.
        Without come_back (the Transcript view) it presses Space and leaves you in Resolve.
        `want` is "play"/"stop", or None to toggle; `force` presses even if we think it's already so."""
        if not self.play_lock.acquire(blocking=False):
            # a press is still being delivered: a second one now would just get in its way
            return {"ok": True, "playing": bool(self.transport.rate), "busy": True}
        try:
            playing = bool(self.transport.rate)
            if not force and ((want == "play" and playing) or (want == "stop" and not playing)):
                return {"ok": True, "playing": playing}
            target = want or ("stop" if playing else "play")
            if self.keycfg.get("play_via") == "api":
                # Resolve's own (undocumented) play/stop, confirmed working on this machine
                with self.b.lock:
                    _call(self.b.resolve(), "Stop" if target == "stop" else "Play")
                self.transport.key("k", own=True)
                if target == "play":
                    self.transport.key("l", own=True)
                return {"ok": True, "playing": bool(self.transport.rate)}
            if not self.driver.available:
                return {"ok": False}
            k_stop, k_play = self.keycfg["keys"].get("stop"), self.keycfg["keys"].get("play_forward")
            # A plain toggle that leaves you in Resolve is one Space, exactly as in the Transcript view.
            # A definite "play" or "stop" (or any press that comes back to the panel) uses the Stop
            # and Play forward keys, which mean the same thing whatever Resolve is doing.
            if (come_back or want) and k_stop and k_play:
                if target == "stop":
                    # the clock stops the moment you ask, not after the key has been delivered and
                    # confirmed; Resolve's real stopping position corrects it afterwards
                    self.transport.key("k", own=True)
                    before = self._read_playhead(0.15)
                    self._press([k_stop], come_back, after=lambda: self._wait_stopped(before, k_stop, playing))
                    if self._stop_reading is not None:
                        self.transport.reading(self._stop_reading)  # where Resolve really stopped
                else:
                    # stop first, so this plays from a known state whatever Resolve was doing;
                    # the clock starts as soon as the keys are sent
                    def started():
                        self.transport.key("k", own=True)
                        self.transport.key("l", own=True)
                        if not come_back:
                            return "left you in Resolve"
                        time.sleep(0.12)  # before the panel takes the keyboard back
                        return "gave Resolve a moment to start"
                    self._press([k_stop, k_play], come_back, after=started)
            else:
                self._press("Space", come_back)
                self.transport.key("space", own=True)
            return {"ok": True, "playing": bool(self.transport.rate)}
        finally:
            self.play_lock.release()

    def _remember_lag(self, lag):
        self.keycfg["start_lag"] = round(lag, 3)
        keymod.save_config(self.keycfg)

    def _press(self, combo, come_back, hold=0.08, after=None):
        if self.watcher:
            with self.watcher.quiet():  # our own keys mustn't count as yours
                self.native.press_in_resolve(combo, come_back=come_back, hold=hold, after=after)
        else:
            self.native.press_in_resolve(combo, come_back=come_back, hold=hold, after=after)

    def _read_playhead(self, timeout=0.4):
        """Resolve's own playhead reading (seconds), or None if it doesn't answer in time: a busy,
        playing Resolve can be slow with scripts, and nothing here may wait on it."""
        if self.worker:
            return self.worker.call("playhead", timeout=timeout)
        if not self._probe.acquire(timeout=0.3):
            return None
        try:
            box = {}
            th = threading.Thread(target=lambda: box.update(t=self.b.playhead()), daemon=True)
            th.start()
            th.join(timeout)
            return box.get("t")
        finally:
            self._probe.release()

    _stop_reading = None

    def _wait_stopped(self, before, k_stop, thought_playing):
        """Runs with Resolve still in front, after Stop was pressed: wait until Resolve shows it
        stopped. While playing, Resolve reports a frozen playhead to scripts; when it stops, the
        reading jumps to where it really is. Returns a note for the log."""
        self._stop_reading = None
        if before is None:
            time.sleep(0.15)
            return "couldn't read Resolve's playhead beforehand, so gave it a moment"

        def moved(within):
            deadline, seen = time.time() + within, False
            while time.time() < deadline:
                raw = self._read_playhead()
                if raw is not None:
                    seen = True
                    if abs(raw - before) > 1e-3:
                        self._stop_reading = raw
                        return True
                time.sleep(0.1)
            return False if seen else None

        got = moved(1.0 if thought_playing else 0.3)  # nothing to wait for if it was already stopped
        if got:
            return f"Resolve's playhead moved {before:.2f}s -> {self._stop_reading:.2f}s: it stopped"
        if got is None:
            return "Resolve didn't answer about its playhead"
        if not thought_playing:
            return f"playhead stayed at {before:.2f}s: it was already stopped"
        # we thought it was playing and nothing moved: press Stop once more (harmless if stopped)
        try:
            self.driver.send(k_stop, wait=0, hold=0.18)
        except TypeError:
            self.driver.send(k_stop, wait=0)
        if moved(0.8):
            return f"no change at first; pressed {k_stop} again and the playhead moved to {self._stop_reading:.2f}s: it stopped"
        return f"playhead stayed at {before:.2f}s even after a second {k_stop}: already stopped, or Resolve isn't taking the key"

    def play_test(self, action):
        """Try Resolve's undocumented Play()/Stop(): the person watching says whether it worked."""
        with self.b.lock:
            r = self.b.resolve()
            res = _call(r, "Play" if action == "play" else "Stop", default="no answer")
        return {"ok": True, "answer": str(res)}

    def playhead(self):
        """Resolve's playhead, corrected by our clock while playing.

        While playing, Resolve can be slow to answer scripts, so it's asked at most twice a
        second and never more than once at a time; in between, the clock answers on its own.
        """
        tr = self.transport
        playing = bool(tr.rate)
        w = self.watcher is not None
        if playing and time.time() - self._probe_at < 0.5:
            return {"t": tr.position(), "rate": tr.rate, "watching": w, **tr.line()}
        if not self._probe.acquire(timeout=0 if playing else 3):
            return {"t": tr.position(), "rate": tr.rate, "watching": w, **tr.line()}
        try:
            self._probe_at = time.time()
            raw = self.worker.call("playhead", timeout=0.4) if self.worker else self.b.playhead()
        finally:
            self._probe.release()
        t = tr.reading(raw)
        return {"t": t, "rate": tr.rate, "watching": w, **tr.line()}

    def use_stored_timings(self):
        """Switching Timing: recordings that already have timings by the chosen method get them back
        at once (no re-running), so methods can be compared by flicking between them."""
        try:
            _, _, items, _ = self._read()
        except ResolveError:
            return
        done = set()
        for it in items:
            if it.kind == "audio" and it.media_key and it.media_key not in done:
                done.add(it.media_key)
                transcriber.use_timing(it.media_key, self.timing)

    def wave(self, key, level, index):
        """A piece of a clip's detailed waveform; built in the background the first time."""
        import waveform
        path = self.media_keys.get(key)
        if not path:
            raise ResolveError("Unknown clip.")
        if not waveform.ready(path):
            if not os.path.exists(path):
                return {"missing": True}
            waveform.build_soon(path, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
            return {"pending": True}
        return waveform.chunk(path, level, index)

    def transport_state(self):
        out = self.transport.state()
        out["watching"] = self.watcher is not None
        return out

    def _seek_now(self, t, timeout=0.6):
        if self.worker:
            # queued behind anything Resolve is still answering, and not waited on for long
            return self.worker.call("seek", t, timeout=timeout, skip_if_busy=False) is not False
        return self.b.seek(t)

    def seek(self, t, come_back=False):
        """Move Resolve's playhead to t (timeline seconds).

        Resolve ignores a scripted playhead move while it's playing (the panel's highlight jumped,
        Resolve carried on). So if it's playing: press Stop in Resolve, move the playhead, and press
        Play forward again, in one visit. `come_back`: the panel takes the keyboard back after."""
        k_stop, k_play = self.keycfg["keys"].get("stop"), self.keycfg["keys"].get("play_forward")
        if self.transport.rate and self.driver.available and k_stop and k_play \
                and self.keycfg.get("play_via") != "api" and self.play_lock.acquire(timeout=1.0):
            try:
                done = {}

                def move():
                    time.sleep(0.05)  # a moment for Resolve to have stopped
                    done["ok"] = self._seek_now(t, timeout=1.0)
                    try:
                        self.driver.send(k_play, wait=0, hold=0.08)
                    except TypeError:
                        self.driver.send(k_play, wait=0)
                    return f"moved the playhead to {t:.2f}s and played on"
                self.transport.key("k", own=True)  # (the clock stops at once; it picks up at t)
                self._press([k_stop], come_back, after=move)
                self.transport.seek(t)
                self.transport.key("l", own=True)
                return {"ok": done.get("ok", False), "played_on": True}
            finally:
                self.play_lock.release()
        ok = self._seek_now(t)
        self.transport.seek(t)
        return {"ok": ok}

    def sig_poll(self):
        """Has the timeline changed in Resolve? Asked by the panel every few seconds. Never while
        Resolve is playing (it reads every clip, and nothing is being edited then anyway), and
        never waiting long: if Resolve doesn't answer, the last known answer stands."""
        if not self.worker:
            return {"sig": self.sig()}
        if not self.transport.rate and not self.play_lock.locked():
            v = self.worker.call("signature", timeout=4.0)
            if v is not None:
                self._last_sig = f"{v}|{self.tracks}|{self.vtracks}"
        return {"sig": self._last_sig}

    def refresh(self):
        """Start over: reconnect to Resolve and rebuild the transcript for whatever timeline is open."""
        self.b.reset()
        self.tl_id = None
        self.own_sig = None
        self.undo.clear()
        self.redo.clear()
        return self.build_doc()

    def new_timeline(self, first, last, version, name=None, vertical=False):
        """A new timeline from the words first..last (token ids) of the transcript."""
        tokens, _, info = self._snapshot_doc(version)
        if not (0 <= first <= last < len(tokens)):
            raise Stale()
        fps, start = info["fps"], info["start"]
        f0 = start + int(round(tokens[first]["s"] * fps))
        f1 = start + int(round(tokens[last]["e"] * fps))
        if not name:
            words = [t["t"] for t in tokens[first:last + 1] if t["k"] == "word"][:6]
            name = f"{info['name']} – {' '.join(words).strip(' ,.?!')}" if words else f"{info['name']} – excerpt"
            name = name[:80]
        with self.op_lock:
            made, skipped, vertical_ok = self.b.timeline_from_range(f0, f1, name, vertical)
        doc = self.build_doc()
        doc["made"] = {"name": made, "skipped": skipped, "vertical": bool(vertical), "vertical_ok": vertical_ok}
        return doc

    CONVERTED = os.path.join(transcriber.HOME, "converted.json")
    # 16:9 footage fitted into 1080 x 1920 is 1080 wide; 3.16x zoom fills the portrait frame
    VERTICAL_ZOOM = 3.16

    def _converted_map(self):
        try:
            with open(self.CONVERTED, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save_converted(self, data):
        tmp = self.CONVERTED + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, self.CONVERTED)

    @staticmethod
    def _next_name(prefix, taken):
        """prefix1, prefix2... the first one not already used. A '#' in the prefix marks where the
        number goes (e.g. 'Ep2 short #' -> 'Ep2 short 1')."""
        n = 1
        while True:
            name = prefix.replace("#", str(n)) if "#" in prefix else f"{prefix}{n}"
            if name not in taken:
                return name
            n += 1

    def convert_compounds(self, prefix="short", vertical=True, only=None):
        """Give every compound clip its own timeline, decomposed into ordinary clips.

        New timelines are named prefix1, prefix2... (the next free numbers). Originals are
        untouched. Which compound clip became which timeline is remembered by Resolve's
        timeline IDs, so renaming timelines later is fine: a re-run skips finished clips and
        completes one that stopped part-way.
        """
        if not self.driver.available:
            raise ResolveError("Converting compound clips needs Windows or macOS.")
        prefix = " ".join(str(prefix or "").split())[:60] or "short"
        with self.op_lock:
            original = self.b.timeline()
            # where you were in the Media Pool: new timelines are made there, and we come back to
            # it afterwards. Never the Compound Clips bin itself; then the main (Master) bin.
            home = self.b.current_folder()
            if _folder_name(home) == "Compound Clips":
                home = self.b.root_folder()
            self.b.set_folder(home)
            clips = self.b.compound_clips()
            if only is not None:  # just these (Ctrl+G: the one made from your selection)
                clips = [c for c in clips if c[1] in only]
            if not clips:
                raise ResolveError("There are no compound clips in this project.")
            timelines = self.b.timelines()
            by_uid = {uid: (name, tl) for name, uid, tl in timelines}
            by_name = {name: tl for name, uid, tl in timelines}
            taken = set(by_name)
            store = self._converted_map()
            done = store.setdefault(self.b.project_key(), {})
            made, skipped, failed, not_vertical = [], [], None, []
            zoomed, zoom_refused = 0, []
            finished = []  # compound clips that now have a decomposed timeline
            try:
                self._stop.clear()
                for clip_name, clip_uid, mpi in clips:
                    if self._stop.is_set():  # Stop: the clips done so far stay done
                        print(time.strftime("%H:%M:%S"), "[stop] converting stopped", flush=True)
                        break
                    tl, name = None, None
                    if done.get(clip_uid) in by_uid:
                        name, tl = by_uid[done[clip_uid]]
                    elif f"{clip_name} (decomposed)" in by_name:  # made by version 1.7.0/1.7.1
                        name = f"{clip_name} (decomposed)"
                        tl = by_name[name]
                    if tl is not None:
                        if not self.b.compound_items(tl):
                            skipped.append(clip_name)  # finished on an earlier run
                            finished.append(mpi)
                            continue
                        self.b.set_current_timeline(tl)  # an earlier run stopped part-way: finish it
                    else:
                        name = self._next_name(prefix, taken)
                        tl = self.b.timeline_with_clip(name, mpi)
                        taken.add(name)
                        uid = next((u for n, u, t in self.b.timelines() if n == name), name)
                        done[clip_uid] = uid
                        self._save_converted(store)  # before decomposing, so a failure can resume
                    if vertical and not self.b.make_vertical(tl):
                        not_vertical.append(name)
                    try:
                        self.native.decompose(tl)
                    except ResolveError as e:
                        failed = (clip_name, str(e))
                        break
                    if vertical:
                        n, bad = self.b.zoom_video(tl, self.VERTICAL_ZOOM)
                        zoomed += n
                        if bad:
                            zoom_refused.append(name)
                    made.append(name)
                    finished.append(mpi)
            finally:
                # the converted originals go into their own bin, out of the way...
                filed, file_error = 0, None
                if finished:
                    try:
                        filed = self.b.file_clips(finished, "Compound Clips")
                    except ResolveError as e:
                        file_error = str(e)
                # ...then back to where you were: your bin, and last of all your timeline
                self.b.set_folder(home)
                for _ in range(3):
                    self.b.set_current_timeline(original)
                    if self.b.is_current_timeline(original):
                        break
                    time.sleep(0.2)
        doc = self.build_doc()
        doc["converted"] = {"made": made, "skipped": skipped, "failed": failed,
                            "vertical": bool(vertical), "not_vertical": not_vertical,
                            "filed": filed, "file_error": file_error,
                            "zoom": self.VERTICAL_ZOOM if vertical else None, "zoomed": zoomed,
                            "zoom_refused": zoom_refused}
        return doc

    # ----- Ctrl+G: a new timeline from what's selected on Resolve's timeline -----
    def _wait_for(self, test, within):
        end = time.time() + within
        while time.time() < end:
            v = test()
            if v:
                return v
            time.sleep(0.1)
        return None

    def compound_from_selection(self):
        """Ctrl+G: a compound clip of what's selected on Resolve's timeline, left in the Media Pool,
        with the timeline itself as it was (New Compound Clip, then Decompose in Place). Convert
        compound clips makes timelines from it later."""
        return self.timeline_from_selection(convert=False)

    def timeline_from_selection(self, prefix=None, vertical=None, convert=True):
        """A new timeline from the clips selected on Resolve's timeline (with convert=False, just
        the compound clip: what Ctrl+G does).

        Scripts can't see Resolve's selection, so Resolve's own New Compound Clip command makes a
        compound clip of it (named as the new timeline will be); that's decomposed in place again,
        so your timeline is as it was; and the compound clip, now in the Media Pool, gets its own
        timeline exactly as Convert compound clips does it (vertical size and zoom if ticked)."""
        prefix = prefix or self.keycfg.get("convert_prefix") or "short"
        vertical = self.keycfg.get("convert_vertical", True) if vertical is None else bool(vertical)
        keys = self.keycfg["keys"]
        k_new, k_dec = keys.get("new_compound"), keys.get("decompose")
        if not self.driver.available:
            raise ResolveError("A timeline from the selection needs Windows or macOS.")
        for k, what in ((k_new, "New Compound Clip"), (k_dec, "Decompose in Place")):
            if not k:
                raise ResolveError(f"This needs a shortcut for {what}: assign one in Resolve (DaVinci Resolve > "
                                   f"Keyboard Customization), then enter the same key in Shortcuts… here.")
        steps = []
        with self.op_lock:
            original = self.b.timeline()
            before = self.b.pool_ids()  # (anything new afterwards is the compound clip, whatever Resolve calls it)
            # (making the timeline too: the compound clip gets its name; otherwise Resolve's own)
            name = self._next_name(" ".join(str(prefix).split())[:60] or "short",
                                   {n for n, _, _ in self.b.timelines()}) if convert else None

            # 1. Resolve's New Compound Clip, on whatever is selected; its dialog gets the name.
            # The dialog is recognised as a new Resolve window (whatever its title), and nothing is
            # typed unless it's definitely open: typed into the timeline, the name's letters (and
            # Ctrl+A) would be shortcuts.
            k_focus = keys.get("focus_timeline")
            windows_before = self.driver.resolve_windows() if hasattr(self.driver, "resolve_windows") else None
            log = lambda m: steps.append(m)  # noqa: E731

            def dialog():
                now = self.driver.resolve_windows()
                if now is None or windows_before is None:
                    return None
                old = {h for h, _ in windows_before}
                new_ones = [t for h, t in now if h not in old]
                return new_ones[0] if new_ones else False

            def name_it():
                if windows_before is None:  # windows can't be seen here (a Mac): leave Resolve's own name
                    time.sleep(0.8)
                    self.driver.send("Enter", wait=0)
                    return "pressed Enter for Resolve's dialog (its own name kept)"
                title = self._wait_for(dialog, 3.0)
                if not title:
                    self.driver.send("Escape", wait=0)  # (harmless: at most it closes a dialog we couldn't see)
                    return "no dialog appeared (nothing typed)"
                time.sleep(0.15)  # the dialog takes the keyboard
                if name:
                    self.driver.send("Ctrl+A", wait=0)  # the name field's text, in the dialog
                    self.driver.type_text(name)
                    time.sleep(0.1)
                self.driver.send("Enter", wait=0)
                self._wait_for(lambda: dialog() is False, 3.0)
                return f"dialog “{title}” appeared; " + (f"named it {name}" if name else "kept Resolve's name")
            note = {}

            def run():
                note["text"] = name_it()
                return note["text"]
            self._press(([k_focus] if k_focus else []) + [k_new], come_back=False, after=run)
            log(f"pressed {k_new}: {note.get('text')}")

            # 2. it's in the Media Pool?
            made = self._wait_for(lambda: [(n, u, m) for n, u, m in self.b.new_pool_items(before)
                                           if not _call(m, "GetClipProperty", "File Path", default="")], 4.0)
            if not made:
                print(time.strftime("%H:%M:%S"), f"[selection] stopped: {'; '.join(steps)}; no new compound clip. "
                      f"Resolve's windows: {[t for _, t in (self.driver.resolve_windows() or [])]}", flush=True)
                raise ResolveError("Resolve didn't make a compound clip" +
                                   (" (its New Compound Clip dialog didn't appear)" if "no dialog" in (note.get("text") or "") else "") +
                                   f". Check {k_new} is Resolve's New Compound Clip shortcut, select the clips on the timeline "
                                   "in Resolve (picture and sound), and press Ctrl+G again.")
            # (if more than one thing appeared, the compound clip is the one now on your timeline)
            on_tl = [m for m in made if self.b.items_of_clip(original, m[1])]
            clip_name, clip_uid, mpi = (on_tl or made)[0]
            steps.append(f"made compound clip “{clip_name}”")

            def still_there():  # (found by its id, so whatever this Resolve calls the type)
                return self.b.items_of_clip(original, clip_uid)
            # Only now, with the new item confirmed to be what replaced your selection on the
            # timeline, is its type remembered as "compound clip" (how this Resolve words it: in
            # Japanese, say). Something else new in the Media Pool could otherwise be learned.
            if self._wait_for(still_there, 2.0):
                kind = self.b.learn_compound_type(mpi)
                if kind and kind not in self.keycfg.setdefault("compound_types", []):
                    self.keycfg["compound_types"].append(kind)
                    keymod.save_config(self.keycfg)
            else:
                steps.append("(couldn't confirm it on the timeline, so its type wasn't learned)")

            # 3. your timeline as it was: the new compound clip (still selected) decomposed in place
            # (the timeline panel gets the keyboard first: after Resolve's dialog, or an earlier
            # conversion, it may be elsewhere, and Decompose would go nowhere; this keeps the selection)
            k_focus = keys.get("focus_timeline")
            self._press([k_focus, k_dec] if k_focus else [k_dec], come_back=False)
            restored = self._wait_for(lambda: not still_there(), 3.0)
            if restored:
                steps.append("decomposed it again on your timeline")
            else:
                steps.append("couldn't decompose it again on your timeline")
        if not convert:  # Ctrl+G: the compound clip is in the Media Pool; that's all
            print(time.strftime("%H:%M:%S"), f"[selection] {'; '.join(steps)}", flush=True)
            doc = self.build_doc()
            doc["from_selection"] = {"timeline": None, "clip": clip_name, "restored": bool(restored),
                                     "compound_only": True}
            return doc
        # 4. its own timeline, as Convert compound clips makes them (it takes the lock itself)
        doc = self.convert_compounds(prefix, vertical, only={clip_uid})
        conv = doc.get("converted", {})
        made_names = conv.get("made") or []
        print(time.strftime("%H:%M:%S"), f"[selection] {'; '.join(steps)}; new timeline: "
              f"{made_names[0] if made_names else 'none'}", flush=True)
        doc["from_selection"] = {"timeline": made_names[0] if made_names else None, "clip": clip_name,
                                 "restored": bool(restored), "vertical": vertical, "converted": conv}
        return doc

    def _selection_hotkey(self):
        """Ctrl+G pressed in Resolve: do it, and leave the result for the panel to show."""
        self.last_action = {"seq": self.last_action.get("seq", 0) + 1, "running": True, "what": "selection"}
        try:
            out = self.compound_from_selection()
            self.last_action.update(running=False, result=out.get("from_selection"))
        except ResolveError as e:
            self.last_action.update(running=False, error=str(e))
        except Exception as e:  # shown, not swallowed
            traceback.print_exc()
            self.last_action.update(running=False, error=f"Something went wrong: {e}")

    SUBS_DIR = os.path.join(transcriber.HOME, "subtitles")

    def subtitles(self, version, fmt="1x10", chars=None, place=True, lines=None):
        """Subtitles for the current timeline from its transcript: an .srt file, and if Resolve
        allows it, a Subtitle track on the timeline."""
        tokens, items, info = self._snapshot_doc(version)
        if fmt not in ("1x10", "1x24", "2x42", "custom"):
            raise ResolveError(f"Unknown subtitle format “{fmt}”.")
        seams, memo, t0 = {}, {}, time.time()
        cuts = cut_points(items, info["fps"], info["start"], stats=seams,
                          same_look=lambda a, b: self.b.same_framing(a.obj, b.obj, memo))
        print(time.strftime("%H:%M:%S"), f"[subtitles] {len(cuts)} cuts"
              + (f" ({seams['invisible']} picture seam{'s' if seams['invisible'] != 1 else ''} with nothing changed ignored)"
                 if seams.get("invisible") else "")
              + (f"; framing read from {len(memo)} clips in {int((time.time() - t0) * 1000)} ms" if memo else ""), flush=True)
        cues = build_cues(tokens, fmt, chars, fps=info["fps"], lines=lines, cuts=cuts)
        if not cues:
            raise ResolveError("There are no transcribed words on this timeline to make subtitles from.")
        os.makedirs(self.SUBS_DIR, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in " -_()" else "_" for c in info["name"]).strip() or "timeline"
        path = os.path.join(self.SUBS_DIR, f"{safe}.srt")
        with open(path, "w", encoding="utf-8-sig") as f:  # BOM: Resolve reads accents and Japanese right
            f.write(srt(cues))
        placed, reason = False, None
        if place:
            # Resolve won't import the same path twice, so it gets a fresh copy every time
            fresh = os.path.join(self.SUBS_DIR, "import", time.strftime("%Y%m%d-%H%M%S-") + str(os.getpid()))
            os.makedirs(fresh, exist_ok=True)
            fresh_path = os.path.join(fresh, f"{safe}.srt")
            with open(fresh_path, "w", encoding="utf-8-sig") as f:
                f.write(srt(cues))
            with self.op_lock:
                placed, reason = self.b.place_subtitles(fresh_path, cues[0]["s"])
            if placed or (reason and "known problem" in reason):
                self._remember_placement(placed)
            self.own_sig = self.sig()
        return {"path": path, "cues": len(cues), "format": fmt, "chars": cues and max(
            len(line) for c in cues for line in c["text"].split("\n")), "placed": placed, "reason": reason}

    # ----- caption editor -----
    CAPS = os.path.join(transcriber.HOME, "resolve-capabilities.json")

    def _can_place_subtitles(self, probe=True):
        """Whether this version of Resolve places subtitles by script: remembered per version, and
        found out on a throwaway timeline the first time (never on yours)."""
        try:
            with open(self.CAPS, encoding="utf-8") as f:
                caps = json.load(f)
        except (OSError, ValueError):
            caps = {}
        version = self.b.resolve_version()
        if version in caps:
            return caps[version]
        if not probe:
            return None
        os.makedirs(os.path.join(self.SUBS_DIR, "import"), exist_ok=True)
        path = os.path.join(self.SUBS_DIR, "import", f"check-{int(time.time() * 1000)}.srt")
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(srt([{"s": 0.0, "e": 1.0, "text": "FS Text-based Editor check"}]))
        with self.op_lock:
            ok = bool(self.b.probe_subtitle_placement(path))
        self._remember_placement(ok)
        return ok

    def _remember_placement(self, ok):
        try:
            with open(self.CAPS, encoding="utf-8") as f:
                caps = json.load(f)
        except (OSError, ValueError):
            caps = {}
        caps[self.b.resolve_version()] = bool(ok)
        with open(self.CAPS, "w", encoding="utf-8") as f:
            json.dump(caps, f, indent=1)

    def captions(self):
        """The subtitles on Subtitle 1 of the open timeline, for the caption editor."""
        with self.b.lock:
            info = self.b.tl_info(self.b.timeline())
        return {"timeline": info["name"], "fps": info["fps"], "cues": self.b.read_subtitles(1),
                "can_place": self._can_place_subtitles(probe=False)}

    def update_captions(self, cues):
        """Put edited captions on Subtitle 1. Resolve can't change a subtitle's text by script, so the
        track's subtitles are replaced, but only if this Resolve can place subtitles; otherwise
        the timeline is left alone and the edited .srt is saved to import by hand."""
        clean = []
        for c in cues or []:
            text = "\n".join(line.strip() for line in str(c.get("text", "")).replace("\r", "").split("\n")).strip()
            s0, e0 = float(c["s"]), float(c["e"])
            if text and e0 > s0:
                clean.append({"s": s0, "e": e0, "text": text})
        clean.sort(key=lambda c: c["s"])
        if not clean:
            raise ResolveError("There are no captions to put on the timeline.")
        with self.b.lock:
            info = self.b.tl_info(self.b.timeline())
        fps = info["fps"]
        for c in clean:  # on frames, and no overlaps
            c["s"], c["e"] = round(c["s"] * fps) / fps, round(c["e"] * fps) / fps
        for a, b in zip(clean, clean[1:]):
            a["e"] = min(a["e"], b["s"])
        safe = "".join(ch if ch.isalnum() or ch in " -_()" else "_" for ch in info["name"]).strip() or "timeline"
        os.makedirs(self.SUBS_DIR, exist_ok=True)
        path = os.path.join(self.SUBS_DIR, f"{safe}.srt")
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(srt(clean))
        out = {"path": path, "cues": len(clean), "placed": False, "reason": None}
        if not self._can_place_subtitles():
            out["reason"] = ("This version of Resolve can't place subtitles by script, so the subtitles on "
                             "your timeline were left as they are.")
            return out
        backup = self.b.read_subtitles(1)
        stamp = time.strftime("%Y%m%d-%H%M%S-") + str(int(time.time() * 1000) % 1000)
        fresh_dir = os.path.join(self.SUBS_DIR, "import", stamp)
        os.makedirs(fresh_dir, exist_ok=True)
        fresh = os.path.join(fresh_dir, f"{safe}.srt")
        with open(fresh, "w", encoding="utf-8-sig") as f:
            f.write(srt(clean))
        if backup:
            with open(os.path.join(self.SUBS_DIR, f"{safe} (before edit).srt"), "w", encoding="utf-8-sig") as f:
                f.write(srt(backup))
        with self.op_lock:
            if not self.b.clear_subtitles(1):
                raise ResolveError("Resolve wouldn't remove the old subtitles. Is the subtitle track locked?")
            placed, reason = self.b.place_subtitles(fresh, clean[0]["s"])
            if not placed and backup:
                # put the old ones back rather than leave the track empty
                restore = os.path.join(fresh_dir, f"{safe} (restore).srt")
                with open(restore, "w", encoding="utf-8-sig") as f:
                    f.write(srt(backup))
                self.b.place_subtitles(restore, backup[0]["s"])
        if not placed:
            self._remember_placement(False)
            if backup and not self.b.read_subtitles(1):
                reason = (reason or "") + (f" Your subtitles from before the edit are saved as "
                                           f"“{safe} (before edit).srt” next to the new file.")
        self.own_sig = self.sig()
        out.update(placed=placed, reason=reason)
        return out

    # ----- Compare: both alignment models' subtitles on the timeline -----
    def _tokens_with(self, method, items, info):
        """The transcript's tokens with every recording's words timed by `method` (from the stored
        timings; nothing on disk changes). None if a recording hasn't been aligned by it."""
        import copy
        trs = {}
        for it in items:
            if it.kind == "audio" and it.media_key and it.media_key not in trs:
                d = transcriber.load(it.media_key)
                if d is None:
                    continue
                times = (d.get("timings") or {}).get(method)
                if not times or len(times) != len(d["words"]):
                    return None
                d = copy.deepcopy(d)
                for w, (s0, e0) in zip(d["words"], times):
                    w["s"], w["e"] = s0, e0
                trs[it.media_key] = d
        levels = {}
        if len({it.track for it in items if it.kind == "audio" and not it.locked}) > 1:
            for key in trs:
                lv = transcriber.load_levels(key)
                if lv is not None:
                    levels[key] = lv
        return build_tokens(items, trs, info["fps"], info["start"], self.pause, levels,
                            names=self.keycfg.get("names", []), owner=self._speaker_owner(items, info))

    def compare_timings(self, fmt="1x10", chars=None, lines=None):
        """Put the English model's subtitles on Subtitle 1 and MMS's on Subtitle 2, to compare them
        in Resolve. Scripts can only place subtitles on Subtitle 1, so for the second set Subtitle 1
        is locked first, in the hope Resolve then uses the next track; where they actually land is
        checked, Subtitle 1 is always unlocked again, and if they didn't land on Subtitle 2, anything
        stray is removed and markers show where the two models disagree instead."""
        if fmt not in ("1x10", "1x24", "2x42", "custom"):
            raise ResolveError(f"Unknown subtitle format “{fmt}”.")
        doc = self.build_doc()
        tokens, items, info = self._snapshot_doc(doc["version"])
        sets = {}
        for method in ("align", "mms"):
            toks = self._tokens_with(method, items, info)
            if toks is None:
                missing = "wav2vec 2.0" if method == "align" else "MMS"
                raise ResolveError(f"Not every recording here has been aligned by {missing} yet. Set Alignment Model to it, "
                                   "press Align timing, then Compare again.")
            cuts = cut_points(items, info["fps"], info["start"])
            sets[method] = build_cues(toks, fmt, chars, fps=info["fps"], lines=lines, cuts=cuts)
        if not sets["align"]:
            raise ResolveError("There are no transcribed words on this timeline to compare.")
        before = self.b.subtitle_items()
        if before.get(1):
            raise ResolveError("Subtitle 1 already has subtitles, and the comparison needs it empty (it won't touch "
                               "yours). Duplicate the timeline in Resolve, delete the subtitles on the copy, and "
                               "compare there.")
        safe = "".join(c if c.isalnum() or c in " -_()" else "_" for c in info["name"]).strip() or "timeline"
        folder = os.path.join(self.SUBS_DIR, "import", time.strftime("%Y%m%d-%H%M%S-compare"))
        os.makedirs(folder, exist_ok=True)
        paths = {}
        for method, label in (("align", "wav2vec 2.0"), ("mms", "MMS")):
            paths[method] = os.path.join(folder, f"{safe} ({label}).srt")
            with open(paths[method], "w", encoding="utf-8-sig") as f:
                f.write(srt(sets[method]))
        out = {"english": len(sets["align"]), "mms": len(sets["mms"]), "both_tracks": False, "markers": 0}
        with self.op_lock:
            placed, reason = self.b.place_subtitles(paths["align"], sets["align"][0]["s"])
            if not placed:
                raise ResolveError(f"Couldn't put wav2vec 2.0's subtitles on Subtitle 1: {reason}")
            on_1 = len(self.b.subtitle_items().get(1, []))
            self.b.ensure_subtitle_tracks(2)
            locked = self.b.lock_subtitle_track(1, True)
            snapshot = {t: [id(i) for i in its] for t, its in self.b.subtitle_items().items()}
            try:
                self.b.append_subtitles(paths["mms"])
            finally:
                self.b.lock_subtitle_track(1, False)  # always unlocked again, whatever happened
            after = self.b.subtitle_items()
            new = {t: [i for i in its if id(i) not in snapshot.get(t, [])] for t, its in after.items()}
            on_2 = new.get(2, [])
            first_ok = False
            if on_2:
                want = info["start"] + int(round(sets["mms"][0]["s"] * info["fps"]))
                first_ok = abs(min(int(i.GetStart()) for i in on_2) - want) <= 2
            stray = [i for t, its in new.items() for i in its if t != 2 or not first_ok]
            if on_2 and first_ok and len(after.get(1, [])) == on_1 and not stray:
                out["both_tracks"] = True
                self.b.name_subtitle_track(1, "wav2vec 2.0")
                self.b.name_subtitle_track(2, "MMS")
                print(time.strftime("%H:%M:%S"), f"[compare] both on the timeline: wav2vec 2.0 on Subtitle 1 "
                      f"({len(sets['align'])}), MMS on Subtitle 2 ({len(on_2)})", flush=True)
            else:
                if stray or on_2:
                    self.b.delete_items(stray or on_2)
                where = ("Resolve placed nothing" if not any(new.values()) else
                         "they landed somewhere else, so they were removed")
                print(time.strftime("%H:%M:%S"), f"[compare] MMS subtitles didn't land on Subtitle 2 "
                      f"(locking Subtitle 1 {'worked' if locked else 'failed'}; {where}): markers instead", flush=True)
                out["markers"] = self._compare_markers(items, info)
                out["reason"] = where
        self.own_sig = self.sig()
        return out

    def _compare_markers(self, items, info, apart=None):
        """Markers where the two models put a word's start more than a frame apart: blue where the
        English model has it, green where MMS has it."""
        self.b.clear_compare_markers()
        a = self._tokens_with("align", items, info)
        m = self._tokens_with("mms", items, info)
        apart = apart if apart is not None else 1.0 / info["fps"]
        n = 0
        aw = [t for t in a if t["k"] == "word"]
        mw = {(t["ref"][0], t["ref"][1]): t for t in m if t["k"] == "word"}
        for t in aw:
            o = mw.get((t["ref"][0], t["ref"][1]))
            if not o:
                continue
            ta, tm = t.get("ws", t["s"]), o.get("ws", o["s"])
            if abs(ta - tm) <= apart:
                continue
            note = f"wav2vec 2.0 {ta:.2f}s / MMS {tm:.2f}s ({(tm - ta) * 1000:+.0f} ms)"
            n += self.b.add_compare_marker(ta, "Blue", f"{t['t']} · wav2vec 2.0", note)
            n += self.b.add_compare_marker(tm, "Green", f"{t['t']} · MMS", note)
        print(time.strftime("%H:%M:%S"), f"[compare] {n} markers where the models disagree by more than a frame", flush=True)
        return n

    def clear_comparison(self):
        n = self.b.clear_compare_markers()
        return {"cleared": n}

    def _show_file(self, real):
        import subprocess
        try:
            if os.name == "nt":
                subprocess.Popen(["explorer", "/select,", real])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R", real])
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(real)])
        except OSError:
            pass

    def export_all_job(self, models=False, dest=None):
        """Export data with every project's transcripts: transcripts made before 2.37 were kept by
        file path, so a project not opened since is opened (each project in Resolve's current
        database, in turn) to read which recordings it uses; then the one that was open is opened
        again. Only while old-style transcripts are left: none left, no project is opened. In the
        background; the result arrives in the job as export."""
        import data_transfer
        with self.job_lock:
            if self.job.get("running"):
                raise ResolveError("Something else is running: wait for it to finish.")
            self.job = {"running": True, "error": None, "what": "export", "file": "", "done": 0, "total": 1,
                        "progress": 0.0, "note": "Exporting: gathering every project's transcripts"}
        self._stop.clear()
        job = self.job

        def run():
            try:
                with self.op_lock:
                    if data_transfer.left_behind():
                        def visit(name):
                            self._check_stop()
                            try:
                                data_transfer.prepare_old(self.b.pool_paths())
                            except Exception:
                                traceback.print_exc()
                            return data_transfer.left_behind() == 0  # (all found: stop opening projects)
                        n = self.b.each_project(visit, progress=lambda i, total, name: job.update(
                            note=f"Exporting: reading project “{name}” ({i + 1} of {total})", progress=0.8 * i / max(1, total)))
                        print(time.strftime("%H:%M:%S"), f"[export] went through {n} projects", flush=True)
                    job.update(note="Exporting: writing the export", progress=0.85)
                    job["export"] = self.export_data(models, dest)
            except Stopped:
                job["stopped"] = True
            except Exception as e:
                traceback.print_exc()
                job["error"] = str(e)
            finally:
                job["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return {"started": True}

    def export_data(self, models=False, dest=None):
        """Everything the helper has worked out, for another computer: transcripts (with your
        edits), analyses, voice fingerprints, the names & terms list in one file, and with models
        the downloaded models next to it. In the folder "FS Text-based Editor export" on the
        Desktop (or in Documents, or your home folder), shown there."""
        import data_transfer
        medias = set()
        try:
            medias |= self.b.pool_paths()
        except Exception:
            pass
        medias |= {it.media_key for it in (self.items or []) if it.media_key}
        data_transfer.prepare(medias)
        if dest:  # (the folder chosen in the folder picker)
            if not os.path.isdir(dest):
                raise ResolveError("That folder can't be found: choose another.")
        else:
            home = os.path.expanduser("~")
            dest = next((d for d in (os.path.join(home, "Desktop"), os.path.join(home, "Documents")) if os.path.isdir(d)), home)
        r = data_transfer.export_folder(data_transfer.export_dir(dest), self.keycfg.get("names") or [], BUILD, models=models)
        self._show_file(r["path"])
        return r

    def import_folder(self, folder):
        """Import data from an export folder on this computer (chosen in the folder picker)."""
        import data_transfer
        if not folder or not os.path.isdir(folder):
            raise ResolveError("That folder can't be found: choose another.")
        try:
            r = data_transfer.import_folder(folder, self.keycfg.get("names") or [])
        except ValueError as e:
            raise ResolveError(str(e))
        return self._imported(r)

    def _imported(self, r):
        if r.get("names_added"):
            self.set_names(r["names"], rebuild=False)
        r.pop("names", None)
        self._saved_checked = None  # (look for the analyses again)
        self.__dict__.get("_carried", {}).clear()
        return r

    def import_data(self, data):
        """A file made by Export data on another computer, taken in next to what's here."""
        import data_transfer
        if not data:
            raise ResolveError("No file was received.")
        try:
            r = data_transfer.import_zip(data, self.keycfg.get("names") or [])
        except ValueError as e:
            raise ResolveError(str(e))
        return self._imported(r)

    def reveal(self, path):
        """Show a subtitle file in Explorer / Finder (only files FS Text-based Editor wrote)."""
        import subprocess
        real = os.path.realpath(path)
        if not real.startswith(os.path.realpath(self.SUBS_DIR) + os.sep) or not os.path.exists(real):
            raise ResolveError("That file isn't one FS Text-based Editor made.")
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", real])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", real])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(real)])
        return {"ok": True}

    def set_in_out(self, s, e):
        ok = self.b.set_in_out(s, e)
        return {"ok": ok}

    def key_settings(self, body=None):
        if body:
            if body.get("preset") in keymod.PRESETS:
                mine = {k: self.keycfg["keys"].get(k, "") for k in ("decompose", "new_compound")}
                self.keycfg["preset"] = body["preset"]
                self.keycfg["keys"] = dict(keymod.PRESETS[body["preset"]]["keys"])
                for k, v in mine.items():
                    if v and not self.keycfg["keys"].get(k):
                        self.keycfg["keys"][k] = v  # Resolve has no default for these: keep yours
            for k, v in (body.get("keys") or {}).items():
                if k in keymod.LABELS and str(v).strip():
                    keymod.parse(str(v))  # raises on nonsense
                    self.keycfg["keys"][k] = str(v).strip()
                    self.keycfg["preset"] = "custom"
            if body.get("play_via") in ("keys", "api"):
                self.keycfg["play_via"] = body["play_via"]
            if body.get("mode") in ("native", "rebuild"):
                self.keycfg["mode"] = body["mode"]
                self.undo.clear()
                self.redo.clear()
            keymod.save_config(self.keycfg)
        return {"mode": self.keycfg["mode"], "preset": self.keycfg["preset"], "keys": self.keycfg["keys"],
                "play_via": self.keycfg.get("play_via", "keys"),
                "labels": keymod.LABELS, "available": self.driver.available,
                "presets": {k: v["label"] for k, v in keymod.PRESETS.items()},
                "preset_keys": {k: v["keys"] for k, v in keymod.PRESETS.items()}}

    # ----- transcription -----
    def start_job(self, force, caseless_only=False, gaps_only=False, gap_spans=None):
        with self.job_lock:
            if self.job.get("running"):
                return
            self.job = {"running": True, "error": None, "done": 0, "total": 0, "file": "", "progress": 0.0}
        try:
            self._queue_job(force, caseless_only, gaps_only, gap_spans)
        except Exception:
            self.job = {"running": False, "error": None}
            raise

    def _queue_job(self, force, caseless_only=False, gaps_only=False, gap_spans=None):
        info, _, items, _ = self._read()
        self._job_tl = info["id"]  # (the timeline this job is for)
        paths = []
        if gaps_only:  # speech Whisper skipped: just those stretches, then aligned like the rest
            if gap_spans is not None:  # (clicked: just this one, named by its recording and times)
                plan = {}
                for g in gap_spans:
                    key = str(g.get("key", ""))
                    if key and key in self._missed:
                        plan.setdefault(key, []).append((float(g["s"]), float(g["e"])))
                self._fill_plan = plan
            else:
                self._fill_plan = dict(self._missed)
            self._fill_careful = False  # (asked for by hand)
            for key in self._fill_plan:
                paths.append((key, "fill"))
                if self.timing in ("align", "mms"):
                    paths.append((key, "align"))
            if paths:
                threading.Thread(target=self._run_job, args=(paths,), daemon=True).start()
            else:
                self.job = {"running": False, "error": None}
            return
        for it in items:
            if it.kind == "audio" and it.media_key and it.media_key not in {p for p, _ in paths}:
                if caseless_only:
                    # just the transcripts that came out without capitals: transcribe them again
                    if transcriber.caseless(transcriber.load(it.media_key)):
                        paths.append((it.media_key, "transcribe"))
                        if self.timing in ("align", "mms"):
                            paths.append((it.media_key, "align"))
                    continue
                data = None if force else transcriber.load(it.media_key)
                if data is None:
                    paths.append((it.media_key, "transcribe"))  # includes levels and sharp timing
                    if self.timing in ("align", "mms"):
                        paths.append((it.media_key, "align"))
                    continue
                if transcriber.load_levels(it.media_key) is None:
                    paths.append((it.media_key, "levels"))
                # sharpening first: it's the starting point every alignment model works from
                if data.get("refined") != transcriber.REFINE_VERSION:
                    paths.append((it.media_key, "refine"))
                if self.timing in ("align", "mms") and _needs_timing(data, self.timing):
                    paths.append((it.media_key, "align"))
        if any(w == "transcribe" for _, w in paths):
            # after transcribing: speech it skipped is found and transcribed again straight away
            # (it needs every mic transcribed, to tell a real gap from the other person speaking),
            # and only then aligned, so the new words are aligned in the same pass
            paths = [x for x in paths if x[1] != "align"] + [("", "gaps")] + [x for x in paths if x[1] == "align"]
        self.job = {"running": True, "error": None, "done": 0, "total": len(paths),
                    "file": "", "progress": 0.0}
        threading.Thread(target=self._run_job, args=(paths,), daemon=True).start()

    # ----- mock timeline (the panel's own player) -----
    def mock_layout(self):
        """Everything the panel needs to draw and play the open timeline itself."""
        import hashlib
        b = self.b
        with b.lock:
            tl = b.timeline()
            info = b.tl_info(tl)
            fps, start = info["fps"], info["start"]
            all_tracks = b.read_all(tl, fps)
            w, h = b.timeline_size()
            names = {k: b.track_names(tl, k, sum(1 for t in all_tracks if t[0] == k)) for k in ("video", "audio")}
            tracks = []
            for kind in ("video", "audio"):
                for (k, n), items in sorted(all_tracks.items(), key=lambda kv: kv[0][1], reverse=kind == "video"):
                    if k != kind:
                        continue
                    out = []
                    for it in items:
                        key = None
                        if it.media_key:
                            key = hashlib.sha1(it.media_key.encode("utf-8")).hexdigest()[:12]
                            self.media_keys[key] = it.media_key  # for the detailed waveform
                        a = (it.rec_s - start) / fps
                        entry = {"a": round(a, 4), "b": round(a + it.dur / fps, 4), "name": it.name, "key": key,
                                 "ss": round(it.s_f / it.clip_fps, 4) if not it.locked else 0}
                        if kind == "video":
                            try:
                                entry["zoom"] = float(_call(it.obj, "GetProperty", "ZoomX", default=1.0) or 1.0)
                            except (TypeError, ValueError):
                                entry["zoom"] = 1.0
                            entry["on"] = _call(it.obj, "GetClipEnabled", default=True) is not False
                        else:
                            lv = transcriber.load_levels(it.media_key) if it.media_key else None
                            if lv:
                                # for the timeline's waveform: full detail (20 a second) so zooming in
                                # shows real shapes; very long clips are thinned to keep this light
                                i0 = int(entry["ss"] / lv["hop"])
                                i1 = i0 + int((entry["b"] - entry["a"]) / lv["hop"]) + 1
                                step = 1 if (entry["b"] - entry["a"]) <= 1800 else max(1, int(round(0.25 / lv["hop"])))
                                raw = lv["db"][i0:i1]
                                entry["lv"] = [max(raw[q:q + step]) for q in range(0, len(raw), step)]
                                entry["hop"] = step * lv["hop"]
                        out.append(entry)
                    tracks.append({"kind": kind, "n": n, "name": names[kind][n - 1] if n - 1 < len(names[kind]) else "",
                                   "items": out})
            subs = b.read_subtitles(1)
        duration = max([it["b"] for t in tracks for it in t["items"]] + [c["e"] for c in subs] + [0])
        # where each word is heard, for snapping caption edges to the speech
        with self.doc_lock:
            word_starts = sorted({round(t.get("ws", t["s"]), 3) for t in self.tokens if t["k"] == "word"})
        return {"name": info["name"], "fps": fps, "size": [w or 1920, h or 1080], "duration": duration,
                "tracks": tracks, "subs": subs, "word_starts": word_starts}

    STALL_AFTER = 180  # seconds a job may go without progress before the watchdog speaks up

    def _watchdog(self):
        """If a job stops making progress for STALL_AFTER seconds (and isn't downloading, which has
        its own check), write where every part of the helper is waiting into the log, once, and
        flag the job so the panel can offer a restart. A job that moves again is unflagged."""
        st = {"last": None, "since": time.time(), "dumped": False}
        while True:
            time.sleep(10)
            self._watch_step(st, time.time())

    def _watch_step(self, st, now):
        import faulthandler
        job = self.job
        if not job.get("running"):
            st.update(last=None, since=now, dumped=False)
            return
        mark = (job.get("done"), round(job.get("progress") or 0, 3), job.get("note"), job.get("what"), job.get("file"))
        if mark != st["last"]:
            st.update(last=mark, since=now, dumped=False)
            job.pop("stalled", None)
            return
        if (job.get("note") or "").startswith("Downloading"):
            return
        idle = now - st["since"]
        if idle >= self.STALL_AFTER:
            job["stalled"] = int(idle)
            if not st["dumped"]:
                st["dumped"] = True
                print(time.strftime("%H:%M:%S"), f"[watchdog] no progress for {int(idle)} s on "
                      f"{job.get('what')} of {job.get('file')}: where each part of the helper is:", flush=True)
                try:
                    faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
                except Exception as e:  # (no real file behind stdout, as in some tests)
                    print("  (couldn't list them:", e, ")", flush=True)
                sys.stdout.flush()

    def stop(self):
        """The panel's Stop button: the running action stops at its next safe point."""
        self._stop.set()
        print(time.strftime("%H:%M:%S"), "[stop] asked to stop", flush=True)
        return {"stopping": True}

    def _check_stop(self):
        if self._stop.is_set():
            raise Stopped()

    def _run_job(self, paths):
        job = self.job
        self._stop.clear()

        def prog(f):  # progress, and the place a Stop is noticed
            self._check_stop()
            job.update(progress=f)
        job_tl = getattr(self, "_job_tl", None) or self.tl_id  # (the timeline this job is for)
        transcriber.REPORT = lambda text: job.update(note=text or None)  # e.g. download progress
        try:
            for n, (p, what) in enumerate(paths):
                self._check_stop()
                job.update(done=n, file=os.path.basename(p), progress=0.0, what=what, note=None)
                if what == "gaps":  # the timeline as transcribed: any speech skipped?
                    try:
                        self.build_doc()
                    except Exception as e:  # (the transcription itself is done: don't fail on this)
                        print(time.strftime("%H:%M:%S"), f"[missed] couldn't check for skipped speech: {e}", flush=True)
                        continue
                    if self.tl_id != job_tl:  # another timeline was opened meanwhile: not that one's job
                        print(time.strftime("%H:%M:%S"), "[missed] the timeline changed during transcription; "
                              "skipped speech on it is marked for you instead", flush=True)
                        continue
                    plan = {}
                    for key, spans in self._missed.items():
                        doubted = (transcriber.load(key) or {}).get("gaps_doubted", [])
                        keep = [sp for sp in spans if not any(abs(sp[0] - a) < 0.5 and abs(sp[1] - b) < 0.5
                                                              for a, b in doubted)]  # (already doubted: by hand only)
                        if keep:
                            plan[key] = keep
                    self._fill_plan, self._fill_careful = plan, True  # (nobody's watching it: careful)
                    queued = {q for q, w in paths if w == "align"}
                    for key in self._fill_plan:
                        paths.insert(n + 1, (key, "fill"))
                        if self.timing in ("align", "mms") and key not in queued:
                            paths.append((key, "align"))  # (its alignment no longer fits)
                    job.update(total=len(paths))
                    if not self._fill_plan:
                        print(time.strftime("%H:%M:%S"), "[missed] no skipped speech found", flush=True)
                    continue
                if what == "fill":
                    spans = (getattr(self, "_fill_plan", None) or self._missed).get(p, [])
                    names = glossary_hints(self.keycfg.get("names", []))
                    added = transcriber.fill_gaps(p, spans, self.model, self.language, names,
                                                  progress=prog,
                                                  careful=getattr(self, "_fill_careful", False))
                    print(time.strftime("%H:%M:%S"), f"[missed] {os.path.basename(p)}: {len(spans)} stretch"
                          f"{'es' if len(spans) != 1 else ''} transcribed again, {added} words found", flush=True)
                    job.setdefault("filled", 0)
                    job["filled"] += added
                    continue
                if what == "levels":
                    transcriber.analyse_levels(p, progress=prog)
                elif what == "align":
                    if os.path.exists(p):
                        method = self.timing if self.timing in ("align", "mms") else "align"
                        job.update(device=None, model=method)
                        n, device, agree = transcriber.align_file(p, progress=prog,
                                                                  method=method)
                        job.update(device=device)
                        if agree:
                            job.setdefault("agreement", {})[os.path.basename(p)] = agree
                        label = {"align": "wav2vec 2.0", "mms": "MMS"}[method]
                        print(time.strftime("%H:%M:%S"), f"[timing] {os.path.basename(p)}: {n} words aligned by {label}"
                              + (f" on the {device}" if device else " (not English: skipped)")
                              + (f"; against the other model: word starts {agree['median_ms']} ms apart typically, "
                                 f"{agree['within_frame'] * 100:.0f}% within a frame, {agree['over_100ms'] * 100:.0f}% over 100 ms"
                                 if agree else ""), flush=True)
                elif what == "refine":
                    if os.path.exists(p):
                        moved = transcriber.refine_file(p, progress=prog)
                        print(time.strftime("%H:%M:%S"), f"[timing] {os.path.basename(p)}: {moved} words sharpened", flush=True)
                else:
                    names = glossary_hints(self.keycfg.get("names", []))  # (names, and right sides of replacements)
                    transcriber.transcribe(p, self.model, self.language,
                                           progress=prog,
                                           hotwords=" ".join(names)[:400] or None, names=names)
            job.update(done=len(paths), progress=1.0)
        except Stopped:  # (what was half done isn't saved: a transcript is only written when complete)
            job["stopped"] = True
            print(time.strftime("%H:%M:%S"), "[stop] stopped", flush=True)
        except Exception as e:  # surfaced in the UI
            traceback.print_exc()
            job["error"] = str(e)
        finally:
            job["running"] = False

    def state(self):
        out = {"settings": {"pause": self.pause, "model": self.model, "language": self.language,
                            "timing": self.timing, "align_ready": _align_ready(self.timing),
                            "names": self.keycfg.get("names", []),
                            "silence_gap": self.keycfg.get("silence_gap", 0.3),
                            "silence_breaths": self.keycfg.get("silence_breaths", "keep_before"),
                            "mode": self.keycfg["mode"], "native_available": self.driver.available},
               "job": self.job, "last_action": self.last_action, "restarted": self.restarted}
        if self.worker:
            st = None
            if not self.transport.rate and not self.play_lock.locked():
                st = self.worker.call("status", timeout=1.5)
                if st is not None:
                    self._last_status = st
            st = st or self._last_status
            if st is not None and "error" not in st:
                out.update(st)
                return out
            # The worker couldn't reach Resolve (or hasn't answered yet): ask directly before
            # saying "not connected" - the helper's own connection may well work
            if st is not None and not self._worker_doubted:
                self._worker_doubted = True
                print(time.strftime("%H:%M:%S"), f"[resolve] the worker process says: {st['error']} - "
                      "checking from the helper itself", flush=True)
        try:
            with self.b.lock:
                info = self.b.tl_info(self.b.timeline())
            out.update(connected=True, timeline=info["name"])
        except NoTimeline:  # (connected; nothing open: Organize & sync can still work from the Media Pool)
            out.update(connected=True, timeline=None)
        except ResolveError as e:
            out.update(connected=False, error=str(e))
        except Exception as e:
            out.update(connected=False, error=f"Resolve connection failed: {e}")
        return out


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            try:
                self._send_now(code, body, ctype)
            except (ConnectionError, TimeoutError):
                pass  # the panel stopped waiting; nothing to tell it

        def _send_now(self, code, body, ctype):
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _run(self, fn):
            try:
                self._send(200, fn())
            except Stale:
                self._send(409, {"error": "The transcript was out of date and has been refreshed. Try again."})
            except (ResolveError, keymod.KeyError_) as e:
                self._send(400, {"error": str(e)})
            except (KeyError, TypeError, ValueError) as e:
                self._send(400, {"error": f"Bad request ({e.__class__.__name__}: {e})"})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": f"Unexpected error: {e}"})

        def _trusted(self, post):
            host = (self.headers.get("Host") or "").lower()
            if host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
                return False
            # a web page elsewhere can't add this header without a CORS preflight, which we never allow
            return not post or self.headers.get("X-TextEdit") == "1"

        def do_GET(self):
            if not self._trusted(False):
                return self._send(403, {"error": "forbidden"})
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                with open(os.path.join(WEB, "index.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if p in ("/i18n_ja.js", "/help_en.html", "/help_ja.html"):  # Japanese, and the Instructions
                with open(os.path.join(WEB, p[1:]), "rb") as f:
                    kind = "text/javascript" if p.endswith(".js") else "text/html"
                    return self._send(200, f.read(), kind + "; charset=utf-8")
            routes = {
                "/api/ping": lambda: {"ok": True, "build": BUILD},
                "/api/state": app.state,
                "/api/doc": app.build_doc,
                "/api/sig": app.sig_poll,
                "/api/playhead": app.playhead,
                "/api/transport": app.transport_state,
                "/api/keys": app.key_settings,
                "/api/mock": app.mock_layout,
            }
            if p in routes:
                return self._run(routes[p])
            if p == "/api/wave":
                from urllib.parse import parse_qs, urlsplit
                q = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
                try:
                    return self._run(lambda: app.wave(q["k"], int(q.get("level", 0)), int(q.get("i", 0))))
                except (KeyError, ValueError):
                    return self._send(400, {"error": "bad request"})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if not self._trusted(True):
                return self._send(403, {"error": "forbidden"})
            p = self.path.split("?")[0]
            if p == "/api/import_model_file":  # (one model file, as it is, written as it arrives)
                import data_transfer
                from urllib.parse import parse_qs, urlsplit
                rel = (parse_qs(urlsplit(self.path).query).get("path") or [""])[0]
                n = int(self.headers.get("Content-Length") or 0)

                def put():
                    try:
                        return data_transfer.import_model_file(rel, self.rfile, n)
                    except ValueError as e:
                        raise ResolveError(str(e))
                return self._run(put)
            if p == "/api/import_data":  # (the file itself, not JSON)
                n = int(self.headers.get("Content-Length") or 0)
                if n > (1 << 31):
                    return self._send(400, {"error": "That file is too large."})
                data = self.rfile.read(n) if n else b""
                return self._run(lambda: app.import_data(data))
            try:
                body = self._body()
            except ValueError:
                return self._send(400, {"error": "bad json"})

            def settings():
                in_sync = app.own_sig == app.sig()
                if "tracks" in body:
                    app.tracks = sorted({int(t) for t in body["tracks"]}) or None
                if "video_tracks" in body:
                    v = body["video_tracks"]
                    app.vtracks = None if v is None else sorted({int(t) for t in v})
                if in_sync:  # choosing tracks isn't a timeline change; keep undo history
                    app.own_sig = app.sig()
                if "pause" in body:
                    app.pause = max(0.25, float(body["pause"]))
                if "model" in body:
                    app.model = app.keycfg["model"] = str(body["model"])
                if "language" in body:
                    app.language = app.keycfg["language"] = str(body["language"]).strip()
                if "silence_gap" in body:  # Remove Silence's settings, remembered as they're changed
                    try:
                        app.keycfg["silence_gap"] = max(0.0, min(2.0, float(body["silence_gap"])))
                    except (TypeError, ValueError):
                        pass
                if body.get("silence_breaths") in ("keep_before", "cut", "keep"):
                    app.keycfg["silence_breaths"] = body["silence_breaths"]
                if "silence_gap" in body or "silence_breaths" in body:
                    keymod.save_config(app.keycfg)
                if body.get("restart_seen"):
                    app.restarted = None
                if isinstance(body.get("convert_prefix"), str):
                    app.keycfg["convert_prefix"] = " ".join(body["convert_prefix"].split())[:60]
                    keymod.save_config(app.keycfg)
                if isinstance(body.get("convert_vertical"), bool):
                    app.keycfg["convert_vertical"] = body["convert_vertical"]
                    keymod.save_config(app.keycfg)
                if body.get("timing") in ("sharpen", "align", "mms"):
                    app.timing = app.keycfg["timing"] = body["timing"]
                    app.use_stored_timings()
                if any(k in body for k in ("model", "language", "timing")):
                    keymod.save_config(app.keycfg)  # remembered for next time
                return app.state()

            def transcribe():
                spans = body.get("gap_spans")
                app.start_job(bool(body.get("force")), caseless_only=bool(body.get("caseless")),
                              gaps_only=bool(body.get("gaps")),
                              gap_spans=[g for g in spans if isinstance(g, dict)] if isinstance(spans, list) else None)
                return app.state()

            routes = {
                "/api/seek": lambda: app.seek(float(body["t"]), bool(body.get("come_back"))),
                "/api/inout": lambda: app.set_in_out(float(body["s"]), float(body["e"])),
                "/api/focus": app.focus_resolve,
                "/api/playtest": lambda: app.play_test(str(body.get("action", "play"))),
                "/api/play": lambda: app.play(body.get("want"), bool(body.get("come_back")), bool(body.get("force"))),
                "/api/refresh": app.refresh,
                "/api/shutdown": lambda: (threading.Timer(0.2, lambda: os._exit(0)).start(), {"ok": True})[1],
                "/api/settings": settings,
                "/api/export_data": lambda: (app.export_all_job if body.get("all_projects") else app.export_data)(
                    bool(body.get("models")), body.get("dest") or None),
                "/api/import_folder": lambda: app.import_folder(str(body.get("folder") or "")),
                "/api/models_missing": lambda: {"missing": __import__("data_transfer").models_missing(body.get("files"))},
                "/api/transcribe": transcribe,
                "/api/delete": lambda: app.delete([int(i) for i in body.get("ids", [])], int(body.get("version", -1))),
                "/api/keys": lambda: app.key_settings(body),
                "/api/delete_range": lambda: app.delete_range(float(body["s"]), float(body["e"])),
                "/api/names": lambda: app.set_names(list(body.get("names", []))),
                "/api/trim": lambda: app.trim("q" if body.get("side") == "q" else "w"),
                "/api/undo": lambda: app.step("undo"),
                "/api/redo": lambda: app.step("redo"),
                "/api/newtimeline": lambda: app.new_timeline(int(body["first"]), int(body["last"]),
                                                             int(body.get("version", -1)), body.get("name"),
                                                             bool(body.get("vertical", False))),
                "/api/subtitles": lambda: app.subtitles(int(body.get("version", -1)), str(body.get("format", "1x10")),
                                                        body.get("chars"), bool(body.get("place", True)),
                                                        body.get("lines")),
                "/api/captions": lambda: app.update_captions(body.get("cues")) if body.get("cues") is not None
                else app.captions(),
                "/api/from_selection": lambda: app.timeline_from_selection(
                    body.get("prefix"), body.get("vertical") if "vertical" in body else None,
                    convert=bool(body.get("convert", False))),
                "/api/silence": lambda: app.silence_preview(body.get("gap"), body.get("breaths"),
                                                            body.get("first"), body.get("last"), body.get("version")),
                "/api/silence_apply": lambda: app.silence_apply(int(body["version"]), list(body.get("cuts", []))),
                "/api/stop": lambda: app.stop(),
                "/api/sync": lambda: app.sync_job(body.get("source", "timeline"), body.get("method", "timecode+sound"),
                                                  bool(body.get("fine"))),
                "/api/bleed": lambda: app.bleed_preview_job(body.get("version"), bool(body.get("fresh"))),
                "/api/bleed_apply": lambda: app.bleed_apply(body.get("version"), lower=bool(body.get("lower"))),
                "/api/lower_backchannels": lambda: app.lower_backchannels(),
                "/api/bleed_undo": lambda: app.bleed_undo(),
                "/api/multicam": lambda: app.multicam_job(body.get("settings") or {}),
                "/api/multicam_preview": lambda: app.multicam_preview(body.get("settings") or {}),
                "/api/multicam_undo": lambda: app.multicam_undo(),
                "/api/cleanup_names": lambda: app.cleanup_names(),
                "/api/compare": lambda: app.clear_comparison() if body.get("clear") else
                app.compare_timings(str(body.get("format", "1x10")), body.get("chars"), body.get("lines")),
                "/api/reveal": lambda: app.reveal(str(body.get("path", ""))),
                "/api/compounds": lambda: app.convert_compounds(str(body.get("prefix") or "short"),
                                                                bool(body.get("vertical", True))),
                "/api/correct": lambda: app.correct(int(body["id"]), str(body["text"]), int(body.get("version", -1))),
            }
            if p in routes:
                return self._run(routes[p])
            self._send(404, {"error": "not found"})

    return H


def _alive(pid):
    if os.name == "nt":
        import ctypes
        import ctypes.wintypes as wt
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = wt.HANDLE
        k.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
        k.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
        k.CloseHandle.argtypes = (wt.HANDLE,)
        h = k.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not h:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such process
        still = k.WaitForSingleObject(h, 0) == 0x102  # WAIT_TIMEOUT: still running
        k.CloseHandle(h)
        return still
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _exit_with_parent(pid):
    """Quit when the FS Text-based Editor window that started us is gone, so no old helper lingers."""
    def watch():
        while True:
            time.sleep(2)
            if not _alive(pid):
                print("FS Text-based Editor window closed; helper exiting", flush=True)
                os._exit(0)
    threading.Thread(target=watch, daemon=True).start()


def _align_version():
    import align
    return align.ALIGN_VERSION


_align_ready_cache = {}


def _align_ready(method="align"):
    """Is the chosen alignment model downloaded? (Checked at most every 30 s: it looks on disk.)"""
    if method not in ("align", "mms"):
        return True
    c = _align_ready_cache.setdefault(method, {"t": 0.0, "v": False})
    if time.time() - c["t"] > 30:
        try:
            import align
            c.update(t=time.time(), v=align.model_ready(method))
        except Exception:
            c.update(t=time.time(), v=False)
    return c["v"]


def _needs_timing(data, method):
    """Does this recording still need aligning by `method`?"""
    t = data.get("timings") or {}
    if method in t:
        return False
    if method == "align":  # aligned by an earlier version, or English-only and not English
        return data.get("aligned") not in (_align_version(), -1)
    return True


def _folder_name(folder):
    try:
        return folder.GetName()
    except Exception:
        return None


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # The panel gave up waiting for an answer (it moves on after a timeout) and closed the
        # connection: harmless, and it used to fill the log with pages of tracebacks.
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)
    # On Windows, SO_REUSEADDR would let a second helper bind the same port as a running one,
    # and requests would go to either. Claim the port exclusively instead.
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        import socket
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _remove_preview_copies():
    """Version 2.0.0 made small preview copies of source media; they're no longer used."""
    import glob
    for pattern in ("*.preview.jpgs", "*.preview.json", "*.preview.pcm", "*.preview.*.tmp"):
        for f in glob.glob(os.path.join(transcriber.CACHE, pattern)):
            try:
                os.remove(f)
            except OSError:
                pass


def _load_resolve_first():
    """Load Resolve's scripting library before anything else that loads native libraries (ONNX
    Runtime's GPU build, for one). Windows shares libraries of the same name within a process, so
    whichever loads first wins; loading Resolve's first keeps the connection to Resolve working."""
    try:
        from resolve_bridge import load_dvr
        load_dvr()
    except Exception as e:  # reported properly when the first connection is tried
        print(time.strftime("%H:%M:%S"), f"[resolve] couldn't load Resolve's scripting library at start: {e}", flush=True)


def main():
    if "--mock" not in sys.argv:
        _load_resolve_first()
    _remove_preview_copies()
    if "--mock" in sys.argv:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))
        from mock_resolve import make_demo_bridge, FakeDriver
        bridge = make_demo_bridge()
        drv = FakeDriver(bridge._mock.project.tl)
        drv.project = bridge._mock.project
        app = App(bridge, drv)
    else:
        app = App(ResolveBridge())
        from resolve_worker import ResolveWorker
        app.worker = ResolveWorker()
    try:
        srv = Server(("127.0.0.1", PORT), make_handler(app))
    except OSError as e:
        print(f"Port {PORT} is already in use ({e}); another FS Text-based Editor helper is probably running.", flush=True)
        sys.exit(1)
    if "--parent-pid" in sys.argv:
        try:
            _exit_with_parent(int(sys.argv[sys.argv.index("--parent-pid") + 1]))
        except (IndexError, ValueError):
            pass
    print(f"FS Text-based Editor {BUILD} running at http://127.0.0.1:{PORT}"
          f"{' (watching Space/J/K/L in Resolve)' if app.watcher else ''}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
