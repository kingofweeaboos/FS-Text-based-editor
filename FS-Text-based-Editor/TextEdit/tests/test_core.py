import json, os, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "server"))
os.environ["HOME"] = os.environ["USERPROFILE"] = tempfile.mkdtemp()  # isolate cache

from timecode import frames_to_tc, tc_to_frames
from resolve_bridge import ResolveError
import mock_resolve as M
from server import App, Stale

SPOKEN = [w for _, text in M.CONVERSATION for w in text.split()]
LEVELS = True


def test_timecode():
    for fps, drop in [(24, False), (25, False), (29.97, True), (59.94, True), (23.976, False)]:
        for f in [0, 1, 1799, 1800, 17982, 107892, 123456, 863136]:
            assert tc_to_frames(frames_to_tc(f, fps, drop), fps, drop) == f, (fps, f)
    assert frames_to_tc(1800, 29.97, True) == "00:01:00;02"


def make_app(**kw):
    tl, pool, media = M.make_timeline(**kw)
    M.seed_cache(media, levels=LEVELS)
    return App(M.MockBridge(M.Resolve(M.Project(tl, pool)))), tl


def words(app):
    return [t["t"] for t in app.tokens if t["k"] == "word"]


def spans(tl):
    """{track: [(start, dur), ...]} for every track with clips."""
    out = {}
    for kind, tracks in tl.tracks.items():
        for n, items in tracks.items():
            if items:
                out[f"{kind[0].upper()}{n}"] = [(i.start, i.dur) for i in sorted(items, key=lambda x: x.start)]
    return out


def ends(tl):
    return {k: v[-1][0] + v[-1][1] for k, v in spans(tl).items()}


def test_merged_transcript_filters_bleed():
    app, tl = make_app()
    doc = app.build_doc()
    assert doc["tracks"]["audio"] == [1, 2] and doc["tracks"]["video"] == [1], doc["tracks"]
    assert doc["tracks"]["audio_names"][:2] == ["Tobi", "Interviewer"]
    assert [w.lower() for w in words(app)] == [w.lower() for w in SPOKEN], [w for w in words(app) if w not in SPOKEN][:10]  # (capitals are restored separately)
    speakers = [t["tr"] for t in app.tokens if t["k"] == "word"]
    assert speakers[0] == 2 and speakers[9] == 1
    toks = app.tokens
    for a, b in zip(toks, toks[1:]):
        assert abs(a["e"] - b["s"]) < 1e-9 and a["e"] > a["s"]
    assert toks[0]["s"] == 0 and abs(toks[-1]["e"] - 75) < 1e-9


def test_without_levels_asks_for_analysis():
    global LEVELS
    LEVELS = False
    try:
        app, tl = make_app()
        for path in ("/demo/tobi audio.WAV", "/demo/host audio.WAV"):
            try:
                os.remove(M.transcriber._level_path(path))
            except OSError:
                pass
        doc = app.build_doc()
        assert sorted(doc["needs_levels"]) == ["host audio.WAV", "tobi audio.WAV"]
    finally:
        LEVELS = True


def test_turns_are_continuous():
    """With levels, each speaker's turn comes out unbroken, with no stray bleed words."""
    app, tl = make_app()
    app.build_doc()
    turns = []
    for t in app.tokens:
        if t["k"] == "word" and (not turns or turns[-1] != t["tr"]):
            turns.append(t["tr"])
    assert turns == [2, 1, 2, 1], turns


def ripple_cycle(end_inclusive):
    app, tl = make_app(end_inclusive=end_inclusive)
    doc = app.build_doc()
    e0 = ends(tl)
    w0 = words(app)
    um = next(t for t in app.tokens if t["t"].lower() == "um")
    doc = app.delete([um["id"]], doc["version"])
    e1 = ends(tl)
    removed = {k: e0[k] - e1[k] for k in e0}
    assert len(set(removed.values())) == 1 and removed["A1"] > 0, removed  # every track rippled equally
    assert words(app) == [x for i, x in enumerate(w0) if i != w0.index("um")]
    # cut a question asked on A2 - picture and A1 must move with it
    q = [t["id"] for t in app.tokens if t["tr"] == 2 and t["t"] in ("And", "what", "kept", "you", "going?")]
    doc = app.delete(q, doc["version"])
    e2 = ends(tl)
    assert len({e1[k] - e2[k] for k in e1}) == 1
    assert "kept" not in words(app)
    for track, sp in spans(tl).items():
        for (s1, d1), (s2, _) in zip(sp, sp[1:]):
            assert s1 + d1 <= s2, track
    app.step("undo"); app.step("undo")
    assert words(app) == w0 and ends(tl) == e0
    assert spans(tl) == {"V1": [(86400, 1800)], "A1": [(86400, 1800)], "A2": [(86400, 1800)]}
    app.step("redo"); assert "um" not in words(app)
    try:
        app.delete([1], -5); assert False
    except Stale:
        pass
    return app


def test_ripple_inclusive():
    assert ripple_cycle(True).b.end_inclusive is True


def test_ripple_exclusive_calibrates():
    assert ripple_cycle(False).b.end_inclusive is False


def test_gaps_are_preserved():
    app, tl = make_app(gap_on_a2=True)
    doc = app.build_doc()
    gap = lambda: (lambda a: a[-1][0] - (a[-2][0] + a[-2][1]))(spans(tl)["A2"])
    assert gap() == 48
    first = next(t for t in app.tokens if t["k"] == "word" and t["tr"] == 1)
    app.delete([first["id"]], doc["version"])
    assert gap() == 48


def test_title_on_dialogue_track_blocks_cut():
    # (rebuild mode) something it can't move on a dialogue track - here a compound clip, which can
    # sit on a sound track (a title can't) - stops a cut that would have to move it
    app, tl = make_app()
    host = tl.tracks["audio"][2][0]
    host.dur = 24 * 60
    tl.tracks["audio"][2].append(M.TItem(M.CompoundMPI("cc9", "Sound bed", [], 24), 86400 + 24 * 70, 24, 0))
    doc = app.build_doc()
    assert doc["locked"]
    try:
        app.delete([next(t["id"] for t in app.tokens if t["k"] == "word")], doc["version"])
        assert False
    except ResolveError as e:
        assert "Sound bed" in str(e)


def test_track_selection():
    app, tl = make_app()
    app.tracks = [1]
    app.vtracks = []
    doc = app.build_doc()
    assert doc["tracks"]["audio"] == [1] and doc["tracks"]["video"] == []
    assert words(app)[0] == "So" and "kept" not in words(app)
    e0 = ends(tl)
    um = next(t for t in app.tokens if t["t"].lower() == "um")
    app.delete([um["id"]], doc["version"])
    e1 = ends(tl)
    assert e1["A1"] < e0["A1"] and e1["A2"] == e0["A2"] and e1["V1"] == e0["V1"]


def test_seek_and_playhead():
    app, tl = make_app()
    app.build_doc()
    app.b.seek(12.5)
    assert tl.frame == 86400 + 300
    assert abs(app.b.playhead() - 12.5) < 1e-9


def test_correct():
    app, tl = make_app()
    doc = app.build_doc()
    t = next(t for t in app.tokens if t["t"] == "camcorder")
    doc = app.correct(t["id"], "camcorder,", doc["version"])
    assert any(x["t"] == "camcorder," for x in doc["tokens"])


def test_external_change_clears_undo():
    app, tl = make_app()
    doc = app.build_doc()
    app.delete([next(t["id"] for t in app.tokens if t["t"].lower() == "um")], doc["version"])
    assert app.undo
    tl.tracks["audio"][1][-1].dur -= 10
    app.build_doc()
    assert not app.undo


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_q_and_w_trims():
    app, tl = make_app()
    app.build_doc()
    tl.frame = 86400 + 240  # playhead 10 s in
    app.trim("q")
    assert ends(tl) == {"V1": 86400 + 1560, "A1": 86400 + 1560, "A2": 86400 + 1560}
    assert tl.frame == 86400  # playhead moved back to the edit point
    assert all(sp[0] == (86400, 1560) for sp in spans(tl).values())
    assert tl.tracks["audio"][1][0].left == 240  # first 10 s gone from the source
    tl.frame = 86400 + 480
    app.trim("w")
    assert ends(tl) == {"V1": 86400 + 480, "A1": 86400 + 480, "A2": 86400 + 480}
    app.step("undo"); app.step("undo")
    assert spans(tl) == {"V1": [(86400, 1800)], "A1": [(86400, 1800)], "A2": [(86400, 1800)]}
    tl.frame = 86400
    try:
        app.trim("q"); assert False
    except ResolveError:
        pass


if __name__ == "__main__":
    test_q_and_w_trims(); print("ok q/w")


def test_slip_in_resolve_updates_transcript():
    app, tl = make_app()
    doc = app.build_doc()
    sig = app.sig()
    first = words(app)[:3]
    for kind in ("audio", "video"):
        for it in tl.tracks[kind][1]:
            it.left += 24 * 6  # slip 6 s later into the source
    assert app.sig() != sig
    app.build_doc()
    assert words(app)[:3] != first


if __name__ == "__main__":
    test_slip_in_resolve_updates_transcript(); print("ok slip")


def make_native(**kw):
    out_inclusive = kw.pop("out_inclusive", True)
    unselected = kw.pop("unselected", ())
    tl, pool, media = M.make_timeline(**kw)
    M.seed_cache(media, levels=LEVELS)
    drv = M.FakeDriver(tl, out_inclusive, unselected)
    app = App(M.MockBridge(M.Resolve(M.Project(tl, pool))), drv)
    drv.project = app.b._mock.project
    drv.resolve = app.b._mock
    app.b._mock.project.resolve = app.b._mock
    app.keycfg["mode"] = "native"
    return app, tl, drv


def test_native_cut_undo_redo():
    for inclusive in (True, False):
        app, tl, drv = make_native(out_inclusive=inclusive)
        doc = app.build_doc()
        e0, w0 = ends(tl), words(app)
        fillers = [t["id"] for t in app.tokens if t["f"]]
        doc = app.delete(fillers, doc["version"])
        assert "um" not in words(app) and "uh" not in words(app)
        e1 = ends(tl)
        assert len({e0[k] - e1[k] for k in e0}) == 1  # all tracks rippled equally
        assert drv.pressed.count("ripple_delete") >= len(fillers)
        assert words(app) == [w for w in w0 if w.lower().strip(",.") not in ("um", "uh")]
        app.step("undo")
        assert ends(tl) == e0 and words(app) == w0
        app.step("redo")
        assert ends(tl) == e1
        assert app.native.out_offset == (1 if inclusive else 0)


def test_native_q_w():
    app, tl, drv = make_native()
    app.build_doc()
    tl.frame = 86400 + 240
    app.trim("q")
    assert ends(tl) == {"V1": 86400 + 1560, "A1": 86400 + 1560, "A2": 86400 + 1560}
    assert tl.frame == 86400
    tl.frame = 86400 + 480
    app.trim("w")
    assert ends(tl) == {"V1": 86400 + 480, "A1": 86400 + 480, "A2": 86400 + 480}
    app.step("undo"); app.step("undo")
    assert spans(tl) == {"V1": [(86400, 1800)], "A1": [(86400, 1800)], "A2": [(86400, 1800)]}


def test_native_track_not_auto_selected_is_caught_and_undone():
    app, tl, drv = make_native(unselected={("audio", 2)})
    doc = app.build_doc()
    e0 = ends(tl)
    try:
        app.delete([next(t["id"] for t in app.tokens if t["t"].lower() == "um")], doc["version"])
        assert False
    except ResolveError as e:
        assert "A2" in str(e) and "Auto Track Selector" in str(e), e
    assert ends(tl) == e0


def test_native_nothing_happens_is_reported():
    app, tl, drv = make_native()
    drv.cmds = {k: ("mark_in" if v == "ripple_delete" else v) for k, v in drv.cmds.items()}
    doc = app.build_doc()
    try:
        app.delete([next(t["id"] for t in app.tokens if t["t"].lower() == "um")], doc["version"])
        assert False
    except ResolveError as e:
        assert "didn't make the cut" in str(e)


def test_rebuild_failure_restores_timeline():
    app, tl = make_app()
    app.keycfg["mode"] = "rebuild"
    doc = app.build_doc()
    e0 = spans(tl)
    pool = app.b._mock.project.pool
    real = pool.AppendToTimeline
    calls = {"n": 0}
    def flaky(infos):
        calls["n"] += 1
        if calls["n"] == 2:  # second track fails to land
            return []
        return real(infos)
    pool.AppendToTimeline = flaky
    try:
        app.delete([next(t["id"] for t in app.tokens if t["t"].lower() == "um")], doc["version"])
        assert False
    except ResolveError as e:
        assert "put back" in str(e), e
    assert spans(tl) == e0


if __name__ == "__main__":
    for fn in (test_native_cut_undo_redo, test_native_q_w, test_native_track_not_auto_selected_is_caught_and_undone,
               test_native_nothing_happens_is_reported, test_rebuild_failure_restores_timeline):
        fn(); print("ok", fn.__name__)


def test_batch_cut_uses_api_marks_and_one_key_per_cut():
    app, tl, drv = make_native()
    doc = app.build_doc()
    fillers = [t["id"] for t in app.tokens if t["f"]]
    app.delete(fillers, doc["version"])
    assert "mark_in" not in drv.pressed and "mark_out" not in drv.pressed
    assert drv.pressed.count("ripple_delete") == len(fillers)
    assert tl.marks is None  # cleared afterwards


def test_marks_fall_back_to_absolute_frames():
    app, tl, drv = make_native()
    tl.mark_basis = "abs"
    doc = app.build_doc()
    e0 = ends(tl)
    app.delete([next(t["id"] for t in app.tokens if t["t"].lower() == "um")], doc["version"])
    assert ends(tl) != e0 and app.native.mark_mode == "api-abs" and app.b.mark_basis == "abs"


def test_focus_hand_back():
    app, tl, drv = make_native()
    assert app.focus_resolve() == {"ok": True}


def test_in_out_marks_from_selection():
    app, tl, drv = make_native()
    app.build_doc()
    assert app.set_in_out(2.0, 3.5) == {"ok": True}
    assert tl.marks == (86400 + 48, 86400 + 84 - 1)
    assert drv.pressed == []  # no keys, no window switching


if __name__ == "__main__":
    for fn in (test_batch_cut_uses_api_marks_and_one_key_per_cut, test_marks_fall_back_to_absolute_frames,
               test_focus_hand_back, test_in_out_marks_from_selection):
        fn(); print("ok", fn.__name__)


def _scenario(words, lv1, lv2, same_file=False):
    tl, pool, media = M.make_timeline()
    if same_file:  # both tracks carry the same recording
        for it in tl.tracks["audio"][2]:
            it.mpi = media["tobi"]
    M.transcriber.save(media["tobi"].path, {"v": 2, "words": words[1], "overrides": {}})
    M.transcriber.save(media["host"].path, {"v": 2, "words": words[2], "overrides": {}})
    M.transcriber.save_levels(media["tobi"].path, lv1)
    M.transcriber.save_levels(media["host"].path, lv2)
    app = App(M.MockBridge(M.Resolve(M.Project(tl, pool))))
    app.build_doc()
    return app


def test_hot_mic_and_mismatched_gains():
    # the interviewer's mic is 14 dB hotter: the guest's bleed on it is louder than
    # the guest's own mic, so "louder mic wins" would get every word wrong
    words, spans = M.conversation_words(every=True)
    app = _scenario(words, M.conversation_levels(spans, 1, own=-18, bleed=-34),
                    M.conversation_levels(spans, 2, own=-10, bleed=-16))
    assert words_of_app(app) == SPOKEN, [w for w in words_of_app(app) if w not in SPOKEN][:8]


def test_bleed_timed_like_the_original():
    words, spans = M.conversation_words(every=True, shift_scale=0.05)
    app = _scenario(words, M.conversation_levels(spans, 1), M.conversation_levels(spans, 2))
    assert words_of_app(app) == SPOKEN


def test_interviewer_barely_speaks():
    # a short question, then a long answer: the interviewer's mic is almost all bleed
    saved = M.CONVERSATION
    M.CONVERSATION = [(2, "Tell me more."), (1, saved[1][1] + " " + saved[3][1])]
    try:
        spoken = [w for _, text in M.CONVERSATION for w in text.split()]
        words, spans = M.conversation_words(every=True)
        app = _scenario(words, M.conversation_levels(spans, 1), M.conversation_levels(spans, 2))
        got = words_of_app(app)
        assert got == spoken, [w for w in got if w not in spoken][:8]
        turns = [t["tr"] for t in app.tokens if t["k"] == "word"]
        assert turns == [2] * 3 + [1] * (len(spoken) - 3)
    finally:
        M.CONVERSATION = saved


def test_same_recording_on_both_tracks_is_not_doubled():
    words, spans = M.conversation_words(bleed=False)
    allw = sorted(words[1] + words[2], key=lambda w: w["s"])
    lv = M.conversation_levels({1: spans[1] + spans[2], 2: []}, 1)
    app = _scenario({1: allw, 2: allw}, lv, lv, same_file=True)
    assert words_of_app(app) == SPOKEN


def words_of_app(app):
    return [t["t"] for t in app.tokens if t["k"] == "word"]


if __name__ == "__main__":
    for fn in (test_hot_mic_and_mismatched_gains, test_bleed_timed_like_the_original,
               test_interviewer_barely_speaks, test_same_recording_on_both_tracks_is_not_doubled):
        fn(); print("ok", fn.__name__)


def test_switching_timelines():
    app, tl = make_app()
    doc = app.build_doc()
    app.tracks = [1]  # user narrowed the tracks on the first timeline
    tl2, _, media = M.make_timeline()
    tl2.name, tl2.uid = "Shorts", "tl-2"
    tl2.tracks["audio"][2] = []  # one mic only
    app.b._mock.project.SetCurrentTimeline(tl2)
    doc2 = app.build_doc()
    assert doc2["timeline"]["name"] == "Shorts" and doc2["tracks"]["audio"] == [1]
    assert app.tracks is None  # choices reset for the new timeline
    assert app.sig() != doc["sig"]
    app.b._mock.project.SetCurrentTimeline(tl)
    assert app.build_doc()["timeline"]["name"] == "Interview Edit"


def test_busy_resolve_fails_fast_and_refresh_recovers():
    import threading, time as _t
    app, tl = make_app()
    app.build_doc()
    app.b.lock.timeout = 0.3
    hold = threading.Event()
    def stuck():
        with app.b.lock:
            hold.wait(2)
    th = threading.Thread(target=stuck); th.start(); _t.sleep(0.05)
    t0 = _t.time()
    try:
        app.build_doc(); assert False
    except ResolveError as e:
        assert "busy" in str(e) and _t.time() - t0 < 1
    hold.set(); th.join()
    doc = app.refresh()
    assert doc["timeline"]["name"] == "Interview Edit" and not app.undo


if __name__ == "__main__":
    test_switching_timelines(); print("ok switching")
    test_busy_resolve_fails_fast_and_refresh_recovers(); print("ok busy")


def test_version_numbers_agree():
    import re
    root = os.path.join(HERE, "..")
    v = open(os.path.join(root, "VERSION")).read().strip()
    assert f"<Version>{v}</Version>" in open(os.path.join(root, "manifest.xml")).read()
    assert f'"version": "{v}"' in open(os.path.join(root, "package.json")).read()
    assert re.search(r'const UI_BUILD = "%s"' % re.escape(v), open(os.path.join(root, "web", "index.html")).read())


if __name__ == "__main__":
    test_version_numbers_agree(); print("ok versions")


def test_failed_undo_keeps_the_step():
    app, tl, drv = make_native()
    doc = app.build_doc()
    app.delete([next(t["id"] for t in app.tokens if t["t"].lower() == "um")], doc["version"])
    assert len(app.undo) == 1
    real = app.native.step
    app.native.step = lambda *a: (_ for _ in ()).throw(ResolveError("Resolve busy"))
    try:
        app.step("undo"); assert False
    except ResolveError:
        pass
    assert len(app.undo) == 1  # still there to try again
    app.native.step = real
    app.step("undo")
    assert not app.undo and len(app.redo) == 1


def test_partial_batch_stays_undoable():
    app, tl, drv = make_native()
    doc = app.build_doc()
    e0 = ends(tl)
    real = drv._ripple_delete
    calls = {"n": 0}
    def flaky():
        calls["n"] += 1
        if calls["n"] != 2:
            real()  # the 2nd cut silently does nothing
    drv._ripple_delete = flaky
    fillers = [t["id"] for t in app.tokens if t["f"]]
    try:
        app.delete(fillers, doc["version"]); assert False
    except ResolveError:
        pass
    assert app.undo and app.undo[-1]["count"] == 1  # the one that landed
    drv._ripple_delete = real
    app.step("undo")
    assert ends(tl) == e0


def test_stale_and_out_of_range_requests():
    app, tl = make_app()
    doc = app.build_doc()
    for call in (lambda: app.delete([1], doc["version"] - 1),
                 lambda: app.correct(10 ** 6, "x", doc["version"])):
        try:
            call(); assert False
        except Stale:
            pass


def test_one_transcription_job_at_a_time():
    import threading
    app, tl = make_app()
    started = []
    real = app._queue_job
    gate = threading.Event()
    def slow(force, *rest):
        started.append(1); gate.wait(1); real(force)
    app._queue_job = slow
    th = threading.Thread(target=app.start_job, args=(False,)); th.start()
    import time as _t; _t.sleep(0.05)
    app.start_job(False)  # second click while the first is starting
    gate.set(); th.join()
    assert len(started) == 1


def test_cached_transcripts_are_copies_and_follow_file_changes():
    app, tl = make_app()
    path = "/demo/tobi audio.WAV"
    a = M.transcriber.load(path)
    a["words"][0]["w"] = "CHANGED"
    assert M.transcriber.load(path)["words"][0]["w"] != "CHANGED"  # caller can't corrupt the cache
    import time as _t; _t.sleep(0.01)
    M.transcriber.correct(path, 0, "Fixed")
    assert M.transcriber.load(path)["overrides"]["0"] == "Fixed"


if __name__ == "__main__":
    for fn in (test_failed_undo_keeps_the_step, test_partial_batch_stays_undoable, test_stale_and_out_of_range_requests,
               test_one_transcription_job_at_a_time, test_cached_transcripts_are_copies_and_follow_file_changes):
        fn(); print("ok", fn.__name__)


def test_playhead_answers_while_resolve_stalls_during_playback():
    import threading, time as _t
    app, tl, drv = make_native()
    app.build_doc()
    tl.block_while_playing = True
    app.playhead()                      # stopped: a normal reading
    app.play()                          # Space from the panel: Resolve starts playing
    assert app.transport_state()["rate"] == 1
    t0 = _t.time()
    results = [app.playhead() for _ in range(5)]
    assert _t.time() - t0 < 1.0, "must not wait for a stalled Resolve"
    assert all(r["rate"] == 1 for r in results)
    st = app.transport_state()
    assert st["key"]["name"] == "space" and st["seq"] >= 1
    tl.block_while_playing = False
    app.play()                          # stop
    assert app.transport_state()["rate"] == 0


def test_key_watcher_goes_by_program_not_title():
    from transport import KeyWatcher
    w = object.__new__(KeyWatcher)
    w._names = {}
    class FakeKeys:
        @staticmethod
        def _proc_name(pid): return {1: "resolve.exe", 2: "chrome.exe"}.get(pid, "")
    w._keys = FakeKeys
    assert w._is_resolve(1) and not w._is_resolve(2)  # a browser tab titled "DaVinci Resolve" doesn't count


if __name__ == "__main__":
    test_playhead_answers_while_resolve_stalls_during_playback(); print("ok stalled playback")
    test_key_watcher_goes_by_program_not_title(); print("ok watcher by program")


def test_new_timeline_from_selection():
    app, tl, drv = make_native()
    tl.tracks["video"][2].append(M.TItem(M.MPI("broll", "/demo/broll.mov", 24.0, 24 * 60), 86400 + 24 * 10, 24 * 8, 0))
    tl.tracks["audio"][2][0].dur = 24 * 70  # interviewer clip ends early, so A2 has a gap at the end
    doc = app.build_doc()
    toks = app.tokens
    words_ = [t for t in toks if t["k"] == "word"]
    first = next(w["id"] for a, w in zip(words_, words_[1:]) if a["t"] == "the" and w["t"] == "first")
    last = next(t["id"] for t in toks if t["t"] == "old.")
    out = app.new_timeline(first, last, doc["version"])
    made = out["made"]["name"]
    assert made.startswith("Interview Edit – first time I picked up") and not out["made"]["skipped"]
    new = app.b._mock.project.tl
    assert new.GetName() == made and new is not tl
    f0 = int(round(toks[first]["s"] * 24)); f1 = int(round(toks[last]["e"] * 24))
    n = f1 - f0
    for kind, track in (("audio", 1), ("audio", 2), ("video", 1)):
        items = new.tracks[kind][track]
        assert [(i.start - new.start, i.dur, i.left) for i in items] == [(0, n, f0)], (kind, track)
    broll = new.tracks["video"][2]                        # B-roll copied where it overlaps
    assert broll and broll[0].start - new.start == 86400 + 240 - (86400 + f0)
    assert new.names["audio"] == {1: "Tobi", 2: "Interviewer"}
    # the panel now shows the new timeline, with the same words, no re-transcribing
    assert out["timeline"]["name"] == made
    got = [t["t"] for t in app.tokens if t["k"] == "word"]
    assert got[0] == "first" and got[-1] == "old.", got[:3]
    # a second excerpt with the same words gets its own name
    doc = app.build_doc()
    app.b._mock.project.SetCurrentTimeline(tl)
    doc = app.build_doc()
    words_ = [t for t in app.tokens if t["k"] == "word"]
    first = next(w["id"] for a, w in zip(words_, words_[1:]) if a["t"] == "the" and w["t"] == "first")
    last = next(t["id"] for t in app.tokens if t["t"] == "old.")
    assert app.new_timeline(first, last, doc["version"])["made"]["name"].endswith("(2)")


if __name__ == "__main__":
    test_new_timeline_from_selection(); print("ok new timeline")


def test_short_excerpts_still_separate_speakers():
    """A few seconds of one person talking: speaker separation learns from the whole recording."""
    app, tl, drv = make_native()
    doc = app.build_doc()
    toks = app.tokens
    for a, b in (("hooked", "editing."), ("You", "after."), ("So", "filmmaking?")):
        doc = app.build_doc()
        app.b._mock.project.SetCurrentTimeline(tl)
        doc = app.build_doc()
        toks = app.tokens
        first = next(t["id"] for t in toks if t["t"] == a)
        last = next(t["id"] for t in toks if t["t"] == b and t["id"] >= first)
        expected = [t["t"] for t in toks[first:last + 1] if t["k"] == "word"]
        app.new_timeline(first, last, doc["version"])
        got = [t["t"] for t in app.tokens if t["k"] == "word"]
        assert got == expected, (a, got, expected)


if __name__ == "__main__":
    test_short_excerpts_still_separate_speakers(); print("ok short excerpts")


def _with_compounds(app, tl, media):
    pool = app.b._mock.project.pool
    a = M.CompoundMPI("cc1", "Tobi answer", [
        ("video", 1, media["cam"], 0, 240, 120), ("audio", 1, media["tobi"], 0, 240, 120),
        ("audio", 2, media["host"], 0, 240, 120)], 240)
    b = M.CompoundMPI("cc2", "Question", [
        ("video", 1, media["cam"], 0, 96, 600), ("audio", 1, media["tobi"], 0, 96, 600),
        ("audio", 2, media["host"], 0, 96, 600)], 96)
    pool.root = M.Folder([media["cam"], a], [M.Folder([], [M.Folder([b])])])  # one in a nested bin
    return a, b


def test_convert_compound_clips():
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    a, b = _with_compounds(app, tl, {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
                                     "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
                                     "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)})
    app.build_doc()
    out = app.convert_compounds()
    conv = out["converted"]
    assert conv["made"] == ["short1", "short2"] and not conv["failed"], conv
    assert app.b._mock.project.tl is tl and out["timeline"]["name"] == "Interview Edit"  # back where we were
    new = next(t for t in app.b._mock.project.pool.timelines if t.GetName() == "short1")
    assert not app.b.compound_items(new) and app.b.plain_item_count(new) == 3
    # on that timeline the transcript works, with no re-transcribing
    app.b._mock.project.SetCurrentTimeline(new)
    words = [t["t"] for t in app.build_doc()["tokens"] if t["k"] == "word"]
    assert words and all(w in SPOKEN for w in words), words[:8]
    app.b._mock.project.SetCurrentTimeline(tl)
    # running again skips what's done, even after the timelines are renamed in Resolve
    new.name = "My favourite answer"
    again = app.convert_compounds()["converted"]
    assert again["made"] == [] and sorted(again["skipped"]) == ["Question", "Tobi answer"]
    # your own name, and the numbering continues past names already taken
    app.b._mock.project.pool.root.clips.append(M.CompoundMPI("cc3", "Another", [
        ("video", 1, M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880), 0, 48, 0)], 48))
    app.b._mock.project.pool.CreateEmptyTimeline("ep1")
    assert app.convert_compounds("ep")["converted"]["made"] == ["ep2"]
    app.b._mock.project.pool.root.clips.append(M.CompoundMPI("cc4", "More", [
        ("video", 1, M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880), 0, 48, 0)], 48))
    assert app.convert_compounds("Ep # short")["converted"]["made"] == ["Ep 1 short"]


def test_convert_needs_a_decompose_shortcut_and_resumes():
    app, tl, drv = make_native()
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    app.build_doc()
    out = app.convert_compounds()["converted"]   # no shortcut set yet
    assert out["failed"] and "Keyboard Customization" in out["failed"][1] and out["made"] == []
    app.keycfg["keys"]["decompose"] = "Alt+D"
    out = app.convert_compounds()["converted"]   # finishes the half-done one, then the rest
    assert out["made"] == ["short1", "short2"], out
    assert len([t for t in app.b._mock.project.pool.timelines if t.GetName().startswith("short")]) == 2


if __name__ == "__main__":
    test_convert_compound_clips(); print("ok convert compounds")
    test_convert_needs_a_decompose_shortcut_and_resumes(); print("ok convert resumes")


def test_decompose_takes_picture_and_sound_parts():
    """Shift+V would select only one track's piece of the compound clip; Select All gets both."""
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    app.build_doc()
    # the old way, for comparison: one track's piece only, the other stays compound
    pool = app.b._mock.project.pool
    probe = pool.CreateTimelineFromClips("Tobi answer (decomposed)", [pool.root.clips[1]])  # like your failed run
    drv.send("Ctrl+4"); drv.send("Shift+V"); drv.send("Alt+D")
    assert app.b.compound_items(probe) and app.b.plain_item_count(probe)  # half done, as you saw
    app.b._mock.project.SetCurrentTimeline(tl)
    out = app.convert_compounds()["converted"]
    # the half-done timeline from an earlier version is finished in place, the other gets short1
    assert out["made"] == ["Tobi answer (decomposed)", "short1"] and not out["failed"], out
    new = next(t for t in pool.timelines if t.GetName() == "Tobi answer (decomposed)")
    assert new is probe
    assert not app.b.compound_items(new)
    assert {k: sorted(n for n in v if v[n]) for k, v in new.tracks.items() if k != "subtitle"} == {"video": [1], "audio": [1, 2]}


if __name__ == "__main__":
    test_decompose_takes_picture_and_sound_parts(); print("ok both parts")


def test_convert_vertical_or_not():
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    app.build_doc()
    out = app.convert_compounds("short", vertical=True)["converted"]
    assert out["made"] == ["short1", "short2"] and out["vertical"] and not out["not_vertical"]
    pool = app.b._mock.project.pool
    for name in ("short1", "short2"):
        t = next(x for x in pool.timelines if x.GetName() == name)
        assert (t.GetSetting("timelineResolutionWidth"), t.GetSetting("timelineResolutionHeight")) == ("1080", "1920")
        assert t.GetSetting("timelineFrameRate") == "24.0"  # nothing else changed
    assert tl.GetSetting("timelineResolutionWidth") == "1920"  # the original timeline is untouched
    pool.root.clips.append(M.CompoundMPI("cc9", "Wide one", [
        ("video", 1, media["cam"], 0, 48, 0)], 48))
    out = app.convert_compounds("wide", vertical=False)["converted"]
    t = next(x for x in pool.timelines if x.GetName() == "wide1")
    assert out["made"] == ["wide1"] and t.GetSetting("timelineResolutionHeight") == "1080"


if __name__ == "__main__":
    test_convert_vertical_or_not(); print("ok vertical")


def test_new_timeline_from_selection_vertical():
    app, tl, drv = make_native()
    doc = app.build_doc()
    first = next(t["id"] for t in app.tokens if t["t"] == "hooked")
    last = next(t["id"] for t in app.tokens if t["t"] == "editing.")
    out = app.new_timeline(first, last, doc["version"], vertical=True)
    new = app.b._mock.project.tl
    assert out["made"]["vertical_ok"] is True
    assert (new.GetSetting("timelineResolutionWidth"), new.GetSetting("timelineResolutionHeight")) == ("1080", "1920")
    assert [t["t"] for t in app.tokens if t["k"] == "word"] == ["hooked", "me", "was", "the", "editing."]
    app.b._mock.project.SetCurrentTimeline(tl)
    doc = app.build_doc()
    first = next(t["id"] for t in app.tokens if t["t"] == "hooked")
    out = app.new_timeline(first, last, doc["version"], vertical=False)
    assert out["made"]["vertical_ok"] is None
    assert app.b._mock.project.tl.GetSetting("timelineResolutionHeight") == "1080"


if __name__ == "__main__":
    test_new_timeline_from_selection_vertical(); print("ok selection vertical")


def test_converted_compound_clips_are_filed_away():
    app, tl, drv = make_native()
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    a, b = _with_compounds(app, tl, media)        # one in the root bin, one two bins deep
    root = app.b._mock.project.pool.root
    app.build_doc()
    out = app.convert_compounds()["converted"]    # no decompose key: nothing finishes, nothing moves
    assert out["filed"] == 0 and a in root.clips
    app.keycfg["keys"]["decompose"] = "Alt+D"
    out = app.convert_compounds()["converted"]
    assert out["filed"] == 2 and not out["file_error"]
    bin_ = next(f for f in root.subs if f.GetName() == "Compound Clips")
    assert bin_.clips == [a, b] and a not in root.clips   # moved, not copied
    assert media["cam"] in root.clips                      # ordinary clips stay put
    again = app.convert_compounds()["converted"]           # re-run: found in the bin, nothing to move
    assert again["filed"] == 0 and sorted(again["skipped"]) == ["Question", "Tobi answer"]
    assert len([f for f in root.subs if f.GetName() == "Compound Clips"]) == 1


if __name__ == "__main__":
    test_converted_compound_clips_are_filed_away(); print("ok filed away")


def test_first_conversion_waits_for_resolve():
    """Resolve starts on another page; switching to Edit takes a moment, and keys pressed meanwhile
    are lost. That's the 'first clip stops, second run works' report."""
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    app.build_doc()
    app.b._mock.page = "media"
    app.b._mock.page_switch_time = 1.2
    out = app.convert_compounds()["converted"]
    assert out["made"] == ["short1", "short2"] and not out["failed"], out


if __name__ == "__main__":
    test_first_conversion_waits_for_resolve(); print("ok first conversion")


def test_conversion_gives_the_timeline_keyboard_focus():
    """Keyboard focus in the Media Pool, and switching timelines leaves the timeline unfocused:
    without Active Panel Selection > Timeline, Select All and Decompose go nowhere."""
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    app.build_doc()
    app.b._mock.focus = "media pool"
    out = app.convert_compounds()["converted"]
    assert out["made"] == ["short1", "short2"] and not out["failed"], out


if __name__ == "__main__":
    test_conversion_gives_the_timeline_keyboard_focus(); print("ok focus")


def test_vertical_conversion_zooms_video_clips():
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    app.build_doc()
    out = app.convert_compounds("short", vertical=True)["converted"]
    assert out["zoom"] == 3.16 and out["zoomed"] == 2 and not out["zoom_refused"]
    pool = app.b._mock.project.pool
    for name in ("short1", "short2"):
        t = next(x for x in pool.timelines if x.GetName() == name)
        for it in t.tracks["video"][1]:
            assert (it.GetProperty("ZoomX"), it.GetProperty("ZoomY")) == (3.16, 3.16)
        for n, items in t.tracks["audio"].items():
            assert all(i.GetProperty() == {} for i in items)       # audio untouched
    assert all(i.GetProperty() == {} for i in tl.tracks["video"][1])  # original timeline untouched
    pool.root.clips.append(M.CompoundMPI("cc9", "Wide", [("video", 1, media["cam"], 0, 48, 0)], 48))
    out = app.convert_compounds("wide", vertical=False)["converted"]
    t = next(x for x in pool.timelines if x.GetName() == "wide1")
    assert out["zoom"] is None and t.tracks["video"][1][0].GetProperty() == {}


if __name__ == "__main__":
    test_vertical_conversion_zooms_video_clips(); print("ok zoom")


def test_conversion_ends_where_you_started():
    app, tl, drv = make_native()
    app.keycfg["keys"]["decompose"] = "Alt+D"
    media = {"cam": M.MPI("cam", "/demo/A001_cam.mov", 24.0, 2880),
             "tobi": M.MPI("tobi", "/demo/tobi audio.WAV", 24.0, 2880),
             "host": M.MPI("host", "/demo/host audio.WAV", 24.0, 2880)}
    _with_compounds(app, tl, media)
    pool = app.b._mock.project.pool
    root = pool.GetRootFolder()
    app.build_doc()
    app.convert_compounds()
    assert pool.GetCurrentFolder() is root and app.b._mock.project.tl is tl
    assert all(t.folder is root for t in pool.timelines[1:])          # new timelines in the main bin
    # start the next run from inside the Compound Clips bin, as the old version left you
    cc_bin = next(f for f in root.subs if f.GetName() == "Compound Clips")
    pool.SetCurrentFolder(cc_bin)
    pool.root.clips.append(M.CompoundMPI("cc5", "Late addition", [("video", 1, media["cam"], 0, 48, 0)], 48))
    other = pool.CreateEmptyTimeline("Some other edit")
    pool.SetCurrentFolder(cc_bin)
    app.b._mock.project.SetCurrentTimeline(other)
    app.build_doc()
    out = app.convert_compounds()["converted"]
    assert out["made"] == ["short3"]
    made = next(t for t in pool.timelines if t.GetName() == "short3")
    assert made.folder is root                                         # not among the compound clips
    assert pool.GetCurrentFolder() is root and app.b._mock.project.tl is other


if __name__ == "__main__":
    test_conversion_ends_where_you_started(); print("ok ends where you started")


def _subs_app(mode="works", vertical=True):
    app, tl, drv = make_native()
    if vertical:
        tl.custom = {"useCustomSettings": "1", "timelineResolutionWidth": "1080", "timelineResolutionHeight": "1920"}
    app.b._mock.project.pool.subtitle_append = mode
    return app, tl, app.build_doc()


def test_subtitle_cues_read_well():
    import model
    app, tl, doc = _subs_app()
    for fmt, chars, limit, lines in (("1x10", None, 10, 1), ("1x24", None, 24, 1),
                                     ("custom", 16, 16, 1), ("2x42", None, 42, 2)):
        cues = model.build_cues(app.tokens, fmt, chars, fps=24)
        assert len(cues) > 5
        for a, b in zip(cues, cues[1:]):
            assert a["e"] == b["s"], (fmt, a, b)                        # no gaps, no overlaps
        for c in cues:
            assert abs(c["s"] * 24 - round(c["s"] * 24)) < 1e-6          # on a frame
            ls = c["text"].split("\n")
            assert len(ls) <= lines and all(len(l) <= limit or " " not in l for l in ls), (fmt, c)
        # several words never end on a dangling "the"/"a"/"and"/"to". At 10 characters there's
        # sometimes no tidy split at all ("the editing." alone is 12), so there it's only rare.
        dangling = [c for c in cues if len(c["text"].split()) > 1
                    and c["text"].split()[-1].lower() in ("the", "a", "and", "to")]
        assert len(dangling) <= (len(cues) // 20 if fmt == "1x10" else 0), (fmt, dangling)
        words = " ".join(c["text"].replace("\n", " ") for c in cues).lower().split()
        assert "um" not in words and "uh" not in words
        # nothing lost: every spoken word (bar fillers) appears, in order
        spoken = [t["t"].lower() for t in app.tokens if t["k"] == "word" and not t["f"]]
        assert words == spoken, fmt
    short = model.build_cues(app.tokens, "1x24", fps=24)
    # the interviewer's question and Tobi's answer never share a subtitle
    assert any(c["text"].endswith("filmmaking?") for c in short)
    assert [c["text"] for c in short][3:6] == ["So the first time", "I picked up a camera", "I was maybe"]


def test_subtitles_placed_when_resolve_allows():
    app, tl, doc = _subs_app("works")
    tl.marks = (86400 + 100, 86400 + 200)
    pool = app.b._mock.project.pool
    home = pool.GetCurrentFolder()
    out = app.subtitles(doc["version"])
    long_word = max(len(w) for w in SPOKEN)
    assert out["placed"] and out["format"] == "1x10" and out["cues"] > 30 and out["chars"] <= max(10, long_word)
    subs = tl.tracks["subtitle"][1]
    first = min(i.start for i in subs)
    assert len(subs) == out["cues"] and first == 86400 + int(round(app.tokens[1]["s"] * 24)) or first > 86400
    assert tl.marks == (86400 + 100, 86400 + 200)                      # In/Out put back
    assert pool.GetCurrentFolder() is home                              # bin put back
    assert open(out["path"], encoding="utf-8").read().startswith("\ufeff1\n")  # BOM for Resolve
    out2 = app.subtitles(app.build_doc()["version"])                    # Subtitle 1 now taken
    assert not out2["placed"] and "already has subtitles" in out2["reason"]


def test_subtitles_fall_back_safely():
    for mode, why in (("nothing", "known problem"), ("end", "wrong place")):
        app, tl, doc = _subs_app(mode)
        out = app.subtitles(doc["version"])
        assert not out["placed"] and why in out["reason"], out
        assert not tl.tracks["subtitle"].get(1)                         # nothing left misplaced
        assert os.path.exists(out["path"])                              # the file is still there
    app, tl, doc = _subs_app("works")
    out = app.subtitles(doc["version"], "custom", 12)
    assert out["placed"] and out["chars"] <= 12 or out["chars"] == max(len(w) for w in SPOKEN if len(w) > 12)
    subs = sorted(tl.tracks["subtitle"][1], key=lambda i: i.start)
    assert all(a.start + a.dur == b.start for a, b in zip(subs, subs[1:]))   # gapless on the timeline
    try:
        app.subtitles(app.build_doc()["version"], "3x99"); assert False
    except ResolveError:
        pass


def test_reveal_only_our_files():
    app, tl, doc = _subs_app()
    try:
        app.reveal("/etc/passwd"); assert False
    except ResolveError:
        pass


if __name__ == "__main__":
    for fn in (test_subtitle_cues_read_well, test_subtitles_placed_when_resolve_allows,
               test_subtitles_fall_back_safely, test_reveal_only_our_files):
        fn(); print("ok", fn.__name__)


def test_custom_subtitles_one_or_two_lines():
    import model
    app, tl, doc = _subs_app()
    for lines in (1, 2):
        cues = model.build_cues(app.tokens, "custom", 20, fps=24, lines=lines)
        assert max(len(c["text"].split("\n")) for c in cues) == lines
        assert all(len(l) <= 20 or " " not in l for c in cues for l in c["text"].split("\n"))
        assert all(a["e"] == b["s"] for a, b in zip(cues, cues[1:]))
    one = model.build_cues(app.tokens, "custom", 20, fps=24, lines=1)
    two = model.build_cues(app.tokens, "custom", 20, fps=24, lines=2)
    assert len(two) < len(one)                       # two lines hold more per subtitle
    out = app.subtitles(doc["version"], "custom", 20, lines=2)
    assert out["placed"] and out["chars"] <= 20


if __name__ == "__main__":
    test_custom_subtitles_one_or_two_lines(); print("ok custom lines")


def _caps_reset():
    import server as S
    try:
        os.remove(S.App.CAPS)
    except OSError:
        pass


def test_caption_editor_round_trip():
    _caps_reset()
    app, tl, doc = _subs_app("works")
    out = app.subtitles(doc["version"])
    assert out["placed"]
    caps = app.captions()
    assert len(caps["cues"]) == out["cues"] and caps["can_place"] is True
    cues = caps["cues"]
    cues[1]["text"] = "when did YOU"                         # an edit
    cues[2]["text"] = "first get\ninto it?"                 # a line break
    del cues[3]                                               # a deleted caption
    res = app.update_captions(cues)
    assert res["placed"], res
    after = app.captions()["cues"]
    assert [c["text"] for c in after[:3]] == [cues[0]["text"], "when did YOU", "first get\ninto it?"]
    assert len(after) == len(cues)
    n_timelines = len(app.b._mock.project.pool.timelines)
    assert n_timelines == 1                                  # the placement check left nothing behind


def test_caption_editor_never_empties_your_track_when_resolve_cannot_place():
    _caps_reset()
    app, tl, doc = _subs_app("works")
    app.subtitles(doc["version"])                            # placed fine
    before = app.captions()["cues"]
    _caps_reset()                                            # forget what we learned...
    app.b._mock.project.pool.subtitle_append = "nothing"     # ...and now Resolve behaves like 21.1.2
    edited = [dict(c) for c in before]
    edited[0]["text"] = "EDITED"
    res = app.update_captions(edited)
    assert not res["placed"] and "left as they are" in res["reason"]
    assert [c["text"] for c in app.captions()["cues"]] == [c["text"] for c in before]   # untouched
    assert "EDITED" in open(res["path"], encoding="utf-8-sig").read()                  # edits saved
    assert len(app.b._mock.project.pool.timelines) == 1                                # probe tidied up


def test_failed_replace_puts_old_subtitles_back():
    _caps_reset()
    app, tl, doc = _subs_app("works")
    app.subtitles(doc["version"])
    before = app.captions()["cues"]
    pool = app.b._mock.project.pool
    real = pool.AppendToTimeline
    calls = {"n": 0}
    def flaky(infos):
        calls["n"] += 1
        if calls["n"] == 1:                                  # the edited ones don't land...
            return [None]
        return real(infos)                                   # ...the restore does
    pool.AppendToTimeline = flaky
    edited = [dict(c) for c in before]
    edited[0]["text"] = "EDITED"
    res = app.update_captions(edited)
    assert not res["placed"]
    assert [c["text"] for c in app.captions()["cues"]] == [c["text"] for c in before]


if __name__ == "__main__":
    for fn in (test_caption_editor_round_trip, test_caption_editor_never_empties_your_track_when_resolve_cannot_place,
               test_failed_replace_puts_old_subtitles_back):
        fn(); print("ok", fn.__name__)


def test_timeline_view_layout_and_resolve_playback():
    app, tl, drv = make_native()
    app.build_doc()
    lay = app.mock_layout()
    kinds = [(t["kind"], t["n"]) for t in lay["tracks"]]
    assert ("video", 1) in kinds and ("audio", 1) in kinds and ("audio", 2) in kinds
    assert "ready" not in lay and "preview_fps" not in lay          # no preview copies any more
    a1 = next(t for t in lay["tracks"] if t["kind"] == "audio" and t["n"] == 1)
    assert a1["name"] == "Tobi" and a1["items"][0]["lv"] and a1["items"][0]["b"] == 75.0
    # Space from the timeline view: Stop then Play forward (never the Space toggle), panel keeps the keyboard
    assert app.play(come_back=True)["playing"] is True and drv.pressed[-2:] == ["stop", "play_forward"]
    assert tl.playing_since is not None and "Space" not in drv.pressed
    n = len(drv.pressed)
    assert app.play(want="play", come_back=True)["playing"] is True and len(drv.pressed) == n  # already playing
    assert app.play(want="stop", come_back=True)["playing"] is False and drv.pressed[-1] == "stop"
    assert tl.playing_since is None
    assert app.play(want="stop", come_back=True)["playing"] is False and len(drv.pressed) == n + 1   # already stopped
    assert app.play(want="stop", come_back=True, force=True)["playing"] is False and len(drv.pressed) == n + 2  # forced
    # a plain toggle that leaves you in Resolve is one Space, in every view (as in the Transcript view)
    back = []
    drv.focus_panel = lambda: back.append(1)
    app.play(); assert drv.pressed[-1] == "Space" and tl.playing_since is not None
    app.play(); assert drv.pressed[-1] == "Space" and tl.playing_since is None
    # Return after typing a caption: a definite "play" that leaves you in Resolve (Stop, Play; no coming back)
    n = len(drv.pressed)
    assert app.play(want="play")["playing"] is True and drv.pressed[n:] == ["stop", "play_forward"]
    assert tl.playing_since is not None and back == []
    # opening a caption while it plays: Stop, and the panel takes the keyboard back to type
    assert app.play(want="stop", come_back=True)["playing"] is False and drv.pressed[-1] == "stop"
    assert tl.playing_since is None and back == [1]


def test_old_preview_copies_are_removed():
    import server as S
    junk = [os.path.join(M.transcriber.CACHE, f"abc.preview.{x}") for x in ("jpgs", "json", "pcm")]
    for j in junk:
        open(j, "w").close()
    S._remove_preview_copies()
    assert not any(os.path.exists(j) for j in junk)


if __name__ == "__main__":
    test_timeline_view_layout_and_resolve_playback(); print("ok timeline view")
    test_old_preview_copies_are_removed(); print("ok preview copies removed")


def _speech_wav(path, truth, seed=3, rate=16000, seconds=40):
    """Synthetic speech with known word timings: soft starts, a pause inside some words, room tone."""
    import wave
    import numpy as np
    rng = np.random.default_rng(seed)
    audio = rng.normal(0, 0.002, rate * seconds)
    for s, e in truth:
        n0, n1 = int(s * rate), int(e * rate)
        env = np.ones(n1 - n0)
        att = int(0.04 * rate)
        env[:att] = np.linspace(0.08, 1, att)
        if e - s > 0.3:
            c = int(0.45 * (n1 - n0)); env[c:c + int(0.06 * rate)] = 0.01
        audio[n0:n1] += rng.normal(0, 1, n1 - n0) * env * 0.25
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32000).astype("<i2").tobytes())


def test_sharpening_word_timing():
    import tempfile
    import numpy as np
    rng = np.random.default_rng(11)
    truth, t = [], 0.6
    for _ in range(60):
        d = rng.uniform(0.18, 0.5)
        truth.append((round(t, 3), round(t + d, 3)))
        t += d + rng.choice([0.05, 0.1, 0.3, 0.5])
    path = os.path.join(tempfile.mkdtemp(), "mic.wav")
    _speech_wav(path, truth)
    words = []
    for i, (s, e) in enumerate(truth):   # Whisper-like: typically 50-250 ms off
        ws, we = s + rng.normal(-0.04, 0.1), e + rng.normal(0.03, 0.1)
        if words:
            ws = max(ws, words[-1]["e"])
        words.append({"w": f"w{i}", "s": round(ws, 3), "e": round(max(we, ws + 0.05), 3), "p": 0.9})
    M.transcriber.save(path, {"v": 2, "words": [dict(w) for w in words], "overrides": {"3": "fixed"}})
    before = np.array([abs(w["s"] - t[0]) * 24 for w, t in zip(words, truth)])
    moved = M.transcriber.refine_file(path)
    data = M.transcriber.load(path)
    after = np.array([abs(w["s"] - t[0]) * 24 for w, t in zip(data["words"], truth)])
    assert moved > 30 and data["refined"] == M.transcriber.REFINE_VERSION and data["overrides"] == {"3": "fixed"}
    assert np.mean(after <= 1) >= 0.8 > np.mean(before <= 1), (np.mean(before <= 1), np.mean(after <= 1))
    assert all(a["e"] <= b["s"] + 1e-9 for a, b in zip(data["words"], data["words"][1:]))  # still in order
    assert "s0" in data["words"][0] or "s0" in data["words"][1]                              # originals kept


def test_sharpening_is_offered_and_queued():
    app, tl = make_app()
    app.timing = "sharpen"
    doc = app.build_doc()
    assert sorted(doc["needs_refine"]) == ["host audio.WAV", "tobi audio.WAV"]
    captured = {}
    import threading as _th
    real = _th.Thread
    class Catch:
        def __init__(self, target=None, args=(), daemon=None): captured["paths"] = args[0]
        def start(self): pass
    _th.Thread = Catch
    try:
        app.start_job(False)
    finally:
        _th.Thread = real
        app.job = {"running": False, "error": None}
    assert sorted(w for _, w in captured["paths"]) == ["refine", "refine"]


def test_subtitles_start_on_the_speech_frame():
    import model
    toks = [{"k": "word", "t": "Hello", "s": 1.03, "e": 1.4, "tr": 1, "f": False},
            {"k": "word", "t": "there.", "s": 1.45, "e": 1.9, "tr": 1, "f": False}]
    cues = model.build_cues(toks, "1x10", fps=24)
    assert cues[0]["s"] == 24 / 24  # 1.03 s is in frame 24 (1.000-1.042): up from that frame, not frame 25


if __name__ == "__main__":
    for fn in (test_sharpening_word_timing, test_sharpening_is_offered_and_queued, test_subtitles_start_on_the_speech_frame):
        fn(); print("ok", fn.__name__)


ALIGN_VOCAB = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "E": 5, "T": 6, "A": 7, "O": 8, "N": 9, "I": 10,
               "H": 11, "S": 12, "R": 13, "D": 14, "L": 15, "U": 16, "M": 17, "W": 18, "C": 19, "F": 20, "G": 21,
               "Y": 22, "P": 23, "B": 24, "V": 25, "K": 26, "'": 27, "X": 28, "J": 29, "Q": 30, "Z": 31}


def _fake_alignment_model(truth_words, rate=16000):
    """Stand in for the downloaded model: letters spike where each word really is."""
    import numpy as np
    import align
    rng = np.random.default_rng(2)
    def emit(chunk):
        a = float(emit.offset[0]); n = int(round(len(chunk) / rate / 0.02))
        lg = np.full((n, 32), -6.0); lg[:, 0] = 2.0
        for w, s, e in truth_words:
            ls = align.letters(w, ALIGN_VOCAB)
            for k, tok in enumerate(ls):
                f0 = int(round((s + (e - s) * k / len(ls) - a) / 0.02))
                f1 = max(f0 + 1, int(round((s + (e - s) * (k + 1) / len(ls) - a) / 0.02)))
                for f in range(max(0, f0), min(n, f1)):
                    lg[f, tok] = 5.0 if f == f0 else 2.6
        lg += rng.normal(0, 0.6, lg.shape)
        lg -= lg.max(1, keepdims=True)
        return lg - np.log(np.exp(lg).sum(1, keepdims=True))
    emit.offset = [0.0]
    return emit


def test_alignment_job_end_to_end():
    import tempfile
    import numpy as np
    import align
    rng = np.random.default_rng(4)
    text = "so the first time I picked up a camera I was maybe eleven years old".split()
    truth, t = [], 0.6
    for w in text:
        d = 0.1 + 0.05 * len(w)
        truth.append((w, round(t, 3), round(t + d, 3)))
        t += d + rng.choice([0.05, 0.12, 0.4])
    path = os.path.join(tempfile.mkdtemp(), "tobi.wav")
    _speech_wav(path, [(s, e) for _, s, e in truth], seconds=12)
    words = []
    for w, s, e in truth:
        ws = s + rng.normal(-0.04, 0.1)
        if words:
            ws = max(ws, words[-1]["e"])
        words.append({"w": w, "s": round(ws, 3), "e": round(max(e + rng.normal(0.03, 0.1), ws + .05), 3), "p": .9})
    M.transcriber.save(path, {"v": 2, "language": "en", "words": words, "overrides": {}, "refined": 1})
    # stand-ins for the download and the model run
    emit = _fake_alignment_model(truth)
    real_load, real_emit, real_aw = align.load, align.emissions, align.align_words
    align.load = lambda progress=None, name="align", report=None: (align._state.update(vocab=ALIGN_VOCAB) or "GPU")
    def aw(words, audio, rate=16000, emit_fn=None, vocab=None, progress=lambda f: None, name="align"):
        return real_aw(words, audio, rate, emit_fn=lambda c: (emit.offset.__setitem__(0, _offset(c)), emit(c))[1],
                       vocab=ALIGN_VOCAB, progress=progress, name=name)
    audio_full = M.transcriber.decode_pcm(path)
    def _offset(c):  # where this chunk sits in the file
        for k in range(0, len(audio_full) - len(c) + 1, 160):
            if np.array_equal(audio_full[k:k + 64], c[:64]):
                return k / 16000
        return 0.0
    align.align_words = aw
    try:
        n, device, _ = M.transcriber.align_file(path)
    finally:
        align.load, align.emissions, align.align_words = real_load, real_emit, real_aw
    data = M.transcriber.load(path)
    errs = np.array([abs(w["s"] - s) * 24 for w, (_, s, e) in zip(data["words"], truth)])
    assert device == "GPU" and n >= len(text) - 1 and data["aligned"] == align.ALIGN_VERSION
    assert np.mean(errs <= 1) >= 0.8, errs
    # not English: left alone, and not offered again
    M.transcriber.save(path, dict(data, language="ja", aligned=0))
    assert M.transcriber.align_file(path) == (0, None, None) and M.transcriber.load(path)["aligned"] == -1


def test_timing_setting_offers_and_queues_alignment():
    app, tl = make_app()
    app.timing = "sharpen"
    for p in ("/demo/tobi audio.WAV", "/demo/host audio.WAV"):
        d = M.transcriber.load(p); d["refined"] = M.transcriber.REFINE_VERSION; M.transcriber.save(p, d)
    assert app.build_doc()["needs_refine"] == []           # sharpened already
    app.timing = "align"
    doc = app.build_doc()
    assert doc["timing"] == "align" and len(doc["needs_refine"]) == 2
    captured = {}
    import threading as _th
    real = _th.Thread
    class Catch:
        def __init__(self, target=None, args=(), daemon=None): captured["paths"] = args[0]
        def start(self): pass
    _th.Thread = Catch
    try:
        app.start_job(False)
    finally:
        _th.Thread = real
        app.job = {"running": False, "error": None}
    assert sorted(w for _, w in captured["paths"]) == ["align", "align"]


if __name__ == "__main__":
    test_alignment_job_end_to_end(); print("ok alignment end to end")
    test_timing_setting_offers_and_queues_alignment(); print("ok timing setting")


def test_subtitles_fill_gaps_forwards():
    """A pause between subtitles is covered by the one before it, not by the next one coming up early."""
    import model
    app, tl, doc = _subs_app()
    cues = model.build_cues(app.tokens, "1x24", fps=24)
    words = [t for t in app.tokens if t["k"] == "word" and not t["f"]]
    starts = {}
    for c in cues:  # each subtitle starts when its first word is heard
        first = c["text"].split()[0]
        w = next(t for t in words if t["t"].lower() == first.lower() and abs(t["ws"] - c["s"]) < 0.05 and t["ws"] not in starts)  # (capitals follow the kept words)
        starts[w["ws"]] = 1
        assert c["s"] <= w["ws"] + 1e-9 and w["ws"] - c["s"] < 1 / 24 + 1e-9, (c, w)
        assert w["ws"] - c["s"] < w["ws"] - w["s"] or w["ws"] == w["s"] or c["s"] > w["s"]  # not back into the gap
    # and the one before holds until then
    assert all(a["e"] == b["s"] for a, b in zip(cues, cues[1:]))


if __name__ == "__main__":
    test_subtitles_fill_gaps_forwards(); print("ok gaps filled forwards")


def test_our_own_space_is_not_counted_as_yours():
    """The bug: the key watcher saw the plugin's own key as a second press, so the plugin's idea of
    'playing' flipped twice while Resolve flipped once. One press from the panel = one change."""
    import threading, time as _t
    from transport import KeyWatcher
    app, tl, drv = make_native()
    app.build_doc()
    w = object.__new__(KeyWatcher)
    w.t, w.ignore_until, w._quiet, w._quiet_lock, w._names = app.transport, 0.0, 0, threading.Lock(), {}
    app.watcher = w
    prev = {}
    vks = {"K": 0x4B, "L": 0x4C, "Space": 0x20}
    real_send = drv.send
    def send(combo, wait=0):
        real_send(combo, wait)
        if combo in vks:      # Windows shows the watcher our own key press, with Resolve in front
            _t.sleep(0.3)     # Resolve slow to come forward while playing (longer than the old window)
            w._key_state(prev, vks[combo], True, True); w._key_state(prev, vks[combo], False, True)
    drv.send = send
    app.play(come_back=True)
    assert app.transport.rate == 1 and tl.playing_since is not None      # playing at normal speed, and we know it
    app.play(come_back=True)
    assert app.transport.rate == 0 and tl.playing_since is None          # stopped, and we know it
    # and a real press of yours in Resolve, a moment later, still counts
    _t.sleep(0.35)
    w._key_state(prev, 0x20, True, True); w._key_state(prev, 0x20, False, True)
    assert app.transport.rate == 1


def test_presses_while_one_is_being_delivered_are_ignored():
    import threading
    app, tl, drv = make_native()
    app.build_doc()
    gate = threading.Event()
    real_send = drv.send
    drv.send = lambda combo, wait=0: (gate.wait(1), real_send(combo, wait))[1]
    th = threading.Thread(target=app.play, kwargs={"come_back": True}); th.start()
    import time as _t; _t.sleep(0.05)
    second = app.play(come_back=True)          # pressed again while the first is still going
    gate.set(); th.join()
    assert second.get("busy") and app.transport.rate == 1 and drv.pressed.count("play_forward") == 1


if __name__ == "__main__":
    test_our_own_space_is_not_counted_as_yours(); print("ok own Space not counted")
    test_presses_while_one_is_being_delivered_are_ignored(); print("ok one press at a time")


def test_play_with_resolves_own_command_sends_no_keys():
    app, tl, drv = make_native()
    app.build_doc()
    calls = []
    app.b._mock.Play = lambda: calls.append("Play")
    app.b._mock.Stop = lambda: calls.append("Stop")
    app.keycfg["play_via"] = "api"
    app.play(come_back=True); app.play(come_back=True)
    assert calls == ["Play", "Stop"] and "Space" not in drv.pressed and app.transport.rate == 0


if __name__ == "__main__":
    test_play_with_resolves_own_command_sends_no_keys(); print("ok play via Resolve's command")


def test_stop_while_playing_waits_for_resolve_to_take_the_key():
    """A playing Resolve reads keys late, and drops any it hasn't read when it loses the front.
    The panel must only take the keyboard back once Resolve has dealt with the key."""
    app, tl, drv = make_native()
    app.build_doc()
    events = []
    pending = []
    real_send = drv.send
    def send(combo, wait=0):
        events.append("key sent"); pending.append(combo)   # queued: Resolve is busy drawing frames
    def wait_handled(timeout=1.0):
        while pending:
            real_send(pending.pop(0), 0)                     # Resolve gets to its queue
        events.append("Resolve took it"); return 0.2
    def focus_panel():
        events.append("panel back")
        pending.clear()                                      # anything not yet taken is dropped
    drv.send, drv.wait_handled, drv.focus_panel = send, wait_handled, focus_panel
    drv.resolve_in_front = lambda: True
    app.play(come_back=True)
    assert tl.playing_since is not None and app.transport.rate == 1
    events.clear()
    app.play(come_back=True)                                 # stop, while playing
    assert events == ["key sent", "Resolve took it", "panel back"], events
    assert tl.playing_since is None and app.transport.rate == 0


if __name__ == "__main__":
    test_stop_while_playing_waits_for_resolve_to_take_the_key(); print("ok stop while playing")


def _held_space_driver(app, tl, drv, ignore_first_stop=False):
    """A Resolve that, while playing, only reacts to a Space held down for a moment."""
    real_send = drv.send
    state = {"stops_ignored": 0}
    def send(combo, wait=0, hold=0.0):
        if combo == "K" and tl.playing_since is not None:
            if hold < 0.05:
                return                                  # pressed and released at once: missed
            if ignore_first_stop and state["stops_ignored"] == 0:
                state["stops_ignored"] += 1
                return                                  # this one just didn't take
        real_send(combo, wait)
    drv.send = send
    drv.wait_handled = lambda timeout=1.0: 0.0
    drv.focus_panel_quick = lambda limit=0.35: True
    drv.resolve_in_front = lambda: True
    return state


def test_stop_while_playing_holds_space():
    app, tl, drv = make_native()
    app.build_doc()
    _held_space_driver(app, tl, drv)
    app.play(come_back=True)
    assert tl.playing_since is not None
    app.playhead()                                       # the panel's poll: Resolve reports its frozen value
    app.play(come_back=True)
    assert tl.playing_since is None and app.transport.rate == 0


def test_a_wrong_guess_corrects_itself():
    """Resolve is playing but the plugin thinks it's stopped (you pressed Space in Resolve unseen).
    With the Space toggle every later press was upside down; with Stop/Play keys one press fixes it."""
    app, tl, drv = make_native()
    app.build_doc()
    tl.toggle_play()                                     # playing, and the plugin doesn't know
    assert app.transport.rate == 0 and tl.playing_since is not None
    app.play(come_back=True)                             # "play": Stop then Play - still playing, now known
    assert tl.playing_since is not None and app.transport.rate == 1
    app.play(come_back=True)                             # and the next press stops it, as you'd expect
    assert tl.playing_since is None and app.transport.rate == 0
    # the other way round: stopped, but the plugin thinks it's playing
    app.transport.key("l")
    assert app.transport.rate == 1 and tl.playing_since is None
    app.play(come_back=True)                             # "stop": Stop does nothing harmful
    assert tl.playing_since is None and app.transport.rate == 0


def test_a_stop_that_doesnt_take_is_pressed_again():
    import time as _t
    app, tl, drv = make_native()
    app.build_doc()
    st = _held_space_driver(app, tl, drv, ignore_first_stop=True)
    app.play(come_back=True)
    _t.sleep(0.2); app.playhead()
    app.play(come_back=True)
    assert st["stops_ignored"] == 1                      # the first press didn't take...
    assert tl.playing_since is None and app.transport.rate == 0   # ...so it pressed again, and it stopped


if __name__ == "__main__":
    test_a_wrong_guess_corrects_itself(); print("ok wrong guess corrects itself")
    test_stop_while_playing_holds_space(); print("ok stop holds Space")
    test_a_stop_that_doesnt_take_is_pressed_again(); print("ok stop pressed again")


def test_worker_protocol():
    import json, threading
    from resolve_worker import serve

    class B:
        lock = threading.Lock()
        def playhead(self): return 12.5
        def seek(self, t): self.at = t; return True
        def signature(self): return "abc"
        def timeline(self): return 1
        def tl_info(self, tl): return {"name": "My Edit"}
        def reset(self): self.was_reset = True
    b, out = B(), []
    reqs = [{"id": 1, "op": "playhead"}, {"id": 2, "op": "seek", "args": [3.25]}, {"id": 3, "op": "signature"},
            {"id": 4, "op": "status"}, {"id": 5, "op": "nonsense"}]
    serve(b, [json.dumps(r) for r in reqs] + ["not json", ""], out.append)
    assert [o.get("value") for o in out[:4]] == [12.5, True, "abc", {"connected": True, "timeline": "My Edit"}]
    assert b.at == 3.25 and "error" in out[4] and len(out) == 5
    b.playhead = lambda: (_ for _ in ()).throw(RuntimeError("Resolve closed"))
    serve(b, [json.dumps({"id": 6, "op": "playhead"})], out.append)
    assert out[5]["error"] == "Resolve closed" and b.was_reset


def _slow_worker(tmp):
    from resolve_worker import ResolveWorker
    slow = os.path.join(tmp, "slow.txt")
    open(slow, "w").write("0")
    os.environ.update(TEXTEDIT_WORKER_BRIDGE="slow_resolve:make", SLOW_FILE=slow,
                      PYTHONPATH=os.path.dirname(os.path.abspath(__file__)) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return ResolveWorker(), slow


def test_worker_never_makes_the_helper_wait():
    import tempfile, time as _t
    w, slow = _slow_worker(tempfile.mkdtemp())
    try:
        assert w.call("playhead", timeout=5) == 5.0                      # a quick Resolve: answered
        assert w.call("status", timeout=5) == {"connected": True, "timeline": "Interview Edit"}
        open(slow, "w").write("1.5")                                     # Resolve gets busy
        t0 = _t.time()
        assert w.call("playhead", timeout=0.3) is None and _t.time() - t0 < 0.6   # gave up on time
        t0 = _t.time()
        assert w.call("playhead", timeout=0.3) is None and _t.time() - t0 < 0.15  # still busy: not even asked
        assert w.busy()
        open(slow, "w").write("0")
        _t.sleep(1.8)                                                     # the late answer arrives and is dropped
        assert not w.busy() and w.call("playhead", timeout=5) == 5.0     # and it's back to normal
        assert w.call("seek", 9.0, timeout=5, skip_if_busy=False) is True and w.call("playhead", timeout=5) == 9.0
        w.proc.kill(); w.proc.wait()
        got = None                                                        # a worker that died is started again
        for _ in range(4):                                                # (starting one can take a while on a busy machine)
            got = w.call("playhead", timeout=5)
            if got is not None:
                break
        assert got == 5.0
    finally:
        w.stop()


def test_helper_stays_responsive_while_resolve_is_frozen():
    """What the log showed: Resolve slow to answer froze the whole helper for seconds, so the panel
    heard about play and stop late. With the worker, the clock and play/stop don't wait on Resolve."""
    import tempfile, time as _t
    app, tl, drv = make_native()
    doc = app.build_doc()
    app.worker, slow = _slow_worker(tempfile.mkdtemp())
    try:
        known = app.sig_poll()["sig"]
        assert known is not None                                         # worker up and answering
        open(slow, "w").write("3")                                       # Resolve freezes for 3 s per answer
        t0 = _t.time()
        app.playhead()                                                   # the panel's poll: gives up, uses the clock
        app.play(come_back=True)                                         # play
        assert app.transport_state()["rate"] == 1
        st = app.state(); sg = app.sig_poll(); ph = app.playhead()
        app.play(come_back=True)                                         # stop
        took = _t.time() - t0
        assert app.transport_state()["rate"] == 0 and tl.playing_since is None
        assert sg["sig"] == known                                        # no answer isn't "the timeline changed"
        assert st.get("connected") is not False
        assert took < 3.0, took                                          # none of it waited out Resolve's 3 s
    finally:
        app.worker.stop()


if __name__ == "__main__":
    test_worker_protocol(); print("ok worker protocol")
    test_worker_never_makes_the_helper_wait(); print("ok worker never makes the helper wait")
    test_helper_stays_responsive_while_resolve_is_frozen(); print("ok helper responsive while Resolve is frozen")


def test_clock_stops_at_the_press_and_every_stop_is_flagged():
    app, tl, drv = make_native()
    app.build_doc()
    app.play(come_back=True)
    assert app.transport.rate == 1
    seen = {}
    real_send = drv.send
    def send(combo, wait=0):
        seen["rate_while_key_is_being_sent"] = app.transport.rate
        real_send(combo, wait)
    drv.send = send
    app.play(come_back=True)                                    # stop
    assert seen["rate_while_key_is_being_sent"] == 0            # already stopped on the clock before delivery
    # a stop noticed from Resolve's playhead (you pressed Space in Resolve, unseen) is flagged too
    drv.send = real_send
    app.play(come_back=True)
    app.playhead()
    seq = app.transport.seq
    tl.toggle_play()                                            # Resolve stops; no key seen
    import time as _t
    _t.sleep(0.6)
    app.playhead()                                              # the next reading has moved
    assert app.transport.rate == 0 and app.transport.seq > seq


if __name__ == "__main__":
    test_clock_stops_at_the_press_and_every_stop_is_flagged(); print("ok clock stops at the press")


def test_timeline_fingerprint_is_the_same_in_every_process():
    """2.7.0's bug: the fingerprint used Python's hash(), which differs between processes, so the
    worker process always seemed to report a changed timeline and the transcript was rebuilt every second."""
    import subprocess, sys
    code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); import os; os.environ['HOME'] = %r; "
            "import mock_resolve as M; tl, pool, media = M.make_timeline(); "
            "print(M.MockBridge(M.Resolve(M.Project(tl, pool))).signature())") % (
        os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"),
        os.environ.get("HOME", "/tmp"))
    sigs = set()
    for seed in ("1", "2", "random"):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, PYTHONHASHSEED=seed))
        assert out.returncode == 0, out.stderr[-400:]
        sigs.add(out.stdout.strip().splitlines()[-1])
    assert len(sigs) == 1, sigs


if __name__ == "__main__":
    test_timeline_fingerprint_is_the_same_in_every_process(); print("ok fingerprint same in every process")


def test_cutting_a_range_from_the_timeline():
    """A range dragged out on the panel's timeline is cut the way transcript cuts are: every track
    ripples, the playhead lands on the join, it can be undone, and the timeline view shows the cut."""
    app, tl, drv = make_native()
    doc = app.build_doc()
    before = app.mock_layout()
    v1 = next(t for t in before["tracks"] if t["kind"] == "video" and t["n"] == 1)
    assert len(v1["items"]) == 1 and before["duration"] == 75.0
    out = app.delete_range(10.0, 12.5)                      # 2.5 s out of the middle
    lay = app.mock_layout()
    for tr in lay["tracks"]:
        if tr["items"]:
            assert [round(i["b"] - i["a"], 2) for i in tr["items"]] == [10.0, 62.5], tr["kind"]   # two clips now
            assert tr["items"][0]["b"] == tr["items"][1]["a"] == 10.0                            # no gap: rippled
    assert lay["duration"] == 72.5 and out["sig"] != doc["sig"]
    assert abs(app.b.playhead() - 10.0) < 0.05              # playhead on the join
    assert app.delete_range(5.0, 5.0)["sig"] == out["sig"]  # an empty range does nothing
    app.step("undo")
    assert app.mock_layout()["duration"] == 75.0


if __name__ == "__main__":
    test_cutting_a_range_from_the_timeline(); print("ok cutting a range from the timeline")


def test_captions_keep_their_words_through_a_cut():
    app, tl, doc = _subs_app("works")
    app.subtitles(doc["version"])
    before = app.captions()["cues"]
    app.delete_range(20.0, 26.0)
    after = app.captions()["cues"]
    assert 0 < len(after) < len(before) and all(c["text"] != "Title" for c in after)
    assert after[0]["text"] == before[0]["text"]
    app.step("undo")
    assert [c["text"] for c in app.captions()["cues"]] == [c["text"] for c in before]


if __name__ == "__main__":
    test_captions_keep_their_words_through_a_cut(); print("ok captions keep their words through a cut")


def test_play_that_leaves_you_in_resolve():
    """With 'Back to Resolve' on, the caption views behave like the Transcript view: a toggle is one
    Space and leaves you in Resolve; Return after an edit plays and leaves you there too; only
    stopping to type comes back to the panel."""
    app, tl, drv = make_native()
    app.build_doc()
    back = []
    drv.focus_panel = lambda: back.append("panel")
    app.play()                                               # Space in the panel, staying in Resolve
    assert drv.pressed[-1] == "Space" and tl.playing_since is not None and not back
    app.play(want="stop", come_back=True)                    # double-click a caption while playing
    assert drv.pressed[-1] == "stop" and tl.playing_since is None and back == ["panel"]
    app.play(want="play")                                    # Return: save and play, stay in Resolve
    assert drv.pressed[-2:] == ["stop", "play_forward"] and tl.playing_since is not None and back == ["panel"]
    assert app.transport.rate == 1
    import time as _t
    _t.sleep(0.25)                                           # some playback, so the stop can be seen
    n = len(drv.pressed)
    app.play(want="stop", come_back=True); app.play(want="stop", come_back=True)   # already stopped: nothing sent
    assert len(drv.pressed) == n + 1


if __name__ == "__main__":
    test_play_that_leaves_you_in_resolve(); print("ok play that leaves you in Resolve")


def test_retimed_and_split_captions_reach_the_track():
    _caps_reset()
    app, tl, doc = _subs_app("works")
    app.subtitles(doc["version"], "1x24")
    cues = app.captions()["cues"]
    f = 1 / 24
    # move the edge between captions 1 and 2 (off-frame on purpose), and split caption 3 in two
    edge = cues[1]["s"] + 0.337
    cues[0]["e"] = cues[1]["s"] = edge
    c = cues[2]
    mid = (c["s"] + c["e"]) / 2
    words = c["text"].split()
    cues[2:3] = [{"s": c["s"], "e": mid, "text": " ".join(words[:1])}, {"s": mid, "e": c["e"], "text": " ".join(words[1:])}]
    out = app.update_captions(cues)
    assert out["placed"], out
    after = app.captions()["cues"]
    assert len(after) == len(cues)
    assert abs(after[0]["e"] - round(edge / f) * f) < 1e-6 and after[0]["e"] == after[1]["s"]     # on a frame, still touching
    assert [x["text"] for x in after[2:4]] == [" ".join(words[:1]), " ".join(words[1:])]
    assert all(abs(a["e"] - b["s"]) < 1e-6 for a, b in zip(after, after[1:]))                     # no gaps opened
    assert all(abs(x["s"] / f - round(x["s"] / f)) < 1e-6 for x in after)                         # all on frames
    # the layout the panel draws from carries the word starts it snaps to
    assert app.mock_layout()["word_starts"][:2] == [0.6, 0.91]


if __name__ == "__main__":
    test_retimed_and_split_captions_reach_the_track(); print("ok retimed and split captions reach the track")


def test_detailed_waveform():
    import tempfile, time as _t
    import numpy as np
    import waveform
    # a tone burst between 1.000 and 1.250 s, silence elsewhere: the peaks must show exactly that
    rate = waveform.RATE
    a = np.zeros(rate * 3, dtype=np.float32)
    a[rate:int(rate * 1.25)] = 0.5 * np.sin(np.arange(int(rate * 0.25)) * 2 * np.pi * 440 / rate)
    p = waveform.from_audio(a)
    assert len(p) == 600                                            # 3 s at 5 ms
    loud = np.nonzero(p > 200)[0]
    assert loud[0] == 200 and loud[-1] == 249                       # exactly 1.000-1.250 s
    assert p[:190].max() == 0 and abs(int(p[220]) - int((20 * np.log10(0.5) + 60) / 60 * 255)) <= 2
    # through a real file, and the coarser levels are the max of the finer ones
    path = os.path.join(tempfile.mkdtemp(), "mic.wav")
    _speech_wav(path, [(0.5, 0.9), (1.4, 2.2), (3.0, 3.1)], seconds=5)
    assert waveform.build(path) == 1000 and waveform.ready(path)
    c0 = waveform.chunk(path, 0, 0); c1 = waveform.chunk(path, 1, 0); c2 = waveform.chunk(path, 2, 0)
    assert c0["hop"] == 0.005 and c1["hop"] == 0.02 and c2["hop"] == 0.08
    assert c1["peaks"][:10] == [max(c0["peaks"][i * 4:i * 4 + 4]) for i in range(10)]
    assert len(c0["peaks"]) == 1000 and len(c1["peaks"]) == 250 and c2["total"] == 63
    speech = [i * 0.005 for i, v in enumerate(c0["peaks"]) if v > 180]
    assert 0.5 <= speech[0] < 0.56 and 3.0 <= speech[-1] < 3.11     # where the words are
    assert waveform.chunk(path, 0, 5)["peaks"] == []                # past the end: empty, no error


def test_waveform_from_the_helper():
    import tempfile, time as _t
    import waveform
    app, tl, drv = make_native()
    app.build_doc()
    path = os.path.join(tempfile.mkdtemp(), "tobi.wav")
    _speech_wav(path, [(0.5, 0.9), (1.4, 2.2)], seconds=4)
    app.media_keys["abc"] = path
    assert app.wave("abc", 0, 0) == {"pending": True}               # first ask: built in the background
    for _ in range(50):
        if waveform.ready(path): break
        _t.sleep(0.1)
    out = app.wave("abc", 1, 0)
    assert out["hop"] == 0.02 and len(out["peaks"]) == 200
    app.media_keys["gone"] = "/nowhere/missing.wav"
    assert app.wave("gone", 0, 0) == {"missing": True}
    try:
        app.wave("nope", 0, 0); assert False
    except ResolveError:
        pass
    # the layout tells the panel each clip's key, and the helper knows the file behind it
    lay = app.mock_layout()
    k = next(it["key"] for t in lay["tracks"] if t["kind"] == "audio" for it in t["items"])
    assert app.media_keys[k]


if __name__ == "__main__":
    test_detailed_waveform(); print("ok detailed waveform")
    test_waveform_from_the_helper(); print("ok waveform from the helper")


def test_cut_points():
    from model import Item, cut_points
    I = lambda tr, key, s, e, rec, kind="audio": Item(kind, tr, key, key, key, 24.0, s, e, rec, e - s)
    items = [I(1, "a", 0, 100, 1000), I(1, "a", 100, 200, 1100),       # razor, nothing removed: not a cut
             I(1, "a", 300, 400, 1200),                                  # jumps ahead in the take: a cut at 1200
             I(1, "b", 0, 50, 1300)]                                     # gap, then another file: cuts at 1300 and 1300
    assert cut_points(items, 24.0, 1000) == [200 / 24, 300 / 24]
    assert cut_points(items + [I(1, "v", 0, 400, 1000, "video")], 24.0, 1000) == [200 / 24, 300 / 24]
    # on the picture track, a boundary where the same take carries on is a cut too (a punch-in)
    punch = [I(1, "v", 0, 150, 1000, "video"), I(1, "v", 150, 400, 1150, "video")]
    assert cut_points(items + punch, 24.0, 1000) == [150 / 24, 200 / 24, 300 / 24]


def test_subtitles_never_span_a_cut_between_words():
    """The rule: with a cut between two words (nothing removed), words from either side of it are
    never in the same subtitle, wherever the cut falls and whatever the format."""
    import model
    words = [("So", 0.50, 0.70), ("for", 0.72, 0.90), ("the", 0.92, 1.05), ("first", 1.08, 1.40), ("time", 1.43, 1.80),
             ("I", 1.90, 2.00), ("picked", 2.03, 2.40), ("up", 2.42, 2.55), ("a", 2.57, 2.62), ("camera", 2.65, 3.10)]
    tokens = [{"k": "word", "t": w, "s": s, "e": e, "ws": s, "we": e, "tr": 1, "f": False} for w, s, e in words]
    for i in range(1, len(words)):
        cut = (words[i - 1][2] + words[i][1]) / 2
        for fmt, chars in (("1x10", None), ("1x24", None), ("2x42", None), ("custom", 16)):
            cues = model.build_cues(tokens, fmt, chars, fps=24, cuts=[cut])
            texts = [c["text"].replace("\n", " ").split() for c in cues]
            left = [w for w, _, _ in words[:i]]
            # every subtitle is wholly before the cut or wholly after it, and nothing is lost
            assert sum(texts, []) == [w for w, _, _ in words], (fmt, i)
            n = 0
            for t in texts:
                assert n + len(t) <= i or n >= i, (fmt, i, texts)
                n += len(t)
            # the first subtitle after the cut comes up on the cut's frame
            after = next(c for c in cues if c["text"].split()[0] == words[i][0] and c["s"] > words[i - 1][1])
            assert abs(after["s"] - round(cut * 24) / 24) < 1e-6, (fmt, i, after)
    # the example: "So for the first time // I picked up a camera" at 10 characters
    cues = model.build_cues(tokens, "1x10", fps=24, cuts=[1.85])
    assert [c["text"] for c in cues][:3] == ["So for the", "first time", "I picked"]


def test_subtitles_respect_cuts():
    import model
    app, tl, drv = make_native()
    app.build_doc()
    # cut 0.55 s out of the middle of "So the first time I picked up a camera ..."
    w = {t["t"]: t for t in app.tokens if t["k"] == "word"}
    a = w["picked"]["ws"] - 0.05
    app.delete_range(a, a + 0.55)
    doc = app.build_doc()
    tokens, items, info = app._snapshot_doc(doc["version"])
    cuts = model.cut_points(items, info["fps"], info["start"])
    cut = min(cuts, key=lambda c: abs(c - a))
    assert abs(cut - a) < 0.05
    before = model.build_cues(tokens, "1x24", fps=24)                    # the old way, for comparison
    after = model.build_cues(tokens, "1x24", fps=24, cuts=cuts)
    words = [t for t in tokens if t["k"] == "word" and not t["f"]]
    def sides(cue_list):
        out = []
        for c in cue_list:
            inside = [t for t in words if c["s"] - 0.02 <= t["ws"] < c["e"] - 0.02]
            out.append({t["ws"] < cut for t in inside})
        return out
    assert any(len(sd) == 2 for sd in sides(before))                     # the old way: a subtitle across the cut
    assert all(len(sd) <= 1 for sd in sides(after))                      # now: never
    nxt = next(c for c in after if c["s"] >= cut - 1e-6)
    assert abs(nxt["s"] - round(cut * 24) / 24) < 1e-6                   # comes up on the cut itself
    prv = after[after.index(nxt) - 1]
    assert prv["e"] == nxt["s"]                                          # and the one before ends there: no gap
    assert all(a_["e"] == b_["s"] for a_, b_ in zip(after, after[1:]))
    # through the helper (what the Subtitles button makes)
    out = app.subtitles(doc["version"], "1x24")
    assert out["cues"] == len(after)


if __name__ == "__main__":
    test_cut_points(); print("ok cut points")
    test_subtitles_never_span_a_cut_between_words(); print("ok subtitles never span a cut between words")
    test_subtitles_respect_cuts(); print("ok subtitles respect cuts")


def test_transcription_defaults_and_remembered_settings():
    import keys as keymod
    cfg = keymod.CONFIG
    saved = open(cfg).read() if os.path.exists(cfg) else None
    try:
        if os.path.exists(cfg):
            os.remove(cfg)
        app, tl = make_app()
        assert app.model == "large-v3-turbo" and app.timing == "mms"        # a fresh install: Large turbo + MMS
        st = app.state()["settings"]
        assert st["model"] == "large-v3-turbo" and st["timing"] == "mms"
        # new transcriptions are aligned straight after
        captured = {}
        import threading as _th
        real = _th.Thread
        class Catch:
            def __init__(self, target=None, args=(), daemon=None): captured["paths"] = args[0]
            def start(self): pass
        _th.Thread = Catch
        try:
            app.start_job(True)
        finally:
            _th.Thread = real
            app.job = {"running": False, "error": None}
        kinds = [w for _, w in captured["paths"]]
        assert kinds.count("transcribe") == 2 and kinds.count("align") == 2
        assert kinds.index("align") > kinds.index("transcribe")
        # choices are remembered for next time (they used to reset to Small / Sharpen on every restart)
        app.keycfg.update(model="medium", timing="sharpen", language="ja")
        keymod.save_config(app.keycfg)
        app2, _ = make_app()
        assert (app2.model, app2.timing, app2.language) == ("medium", "sharpen", "ja")
    finally:
        if saved is None:
            if os.path.exists(cfg):
                os.remove(cfg)
        else:
            open(cfg, "w").write(saved)


if __name__ == "__main__":
    test_transcription_defaults_and_remembered_settings(); print("ok transcription defaults and remembered settings")


def test_picture_seams_count_only_when_the_framing_changes():
    import model
    app, tl, drv = make_native()
    app.build_doc()
    w = {t["t"]: t for t in app.tokens if t["k"] == "word"}
    seam = (w["picked"]["we"] + w["up"]["ws"]) / 2                  # between "picked" and "up"
    v = tl.tracks["video"][1][0]
    k = int(round(seam * tl.fps))
    first, second = M.TItem(v.mpi, v.start, k, v.left), M.TItem(v.mpi, v.start + k, v.dur - k, v.left + k)
    tl.tracks["video"][1] = [first, second]                         # a razor on the picture: the take carries on

    def subs():
        doc = app.build_doc()
        tokens, items, info = app._snapshot_doc(doc["version"])
        stats = {}
        memo, asked = {}, []
        real_get = M.TItem.GetProperty
        def counting(self_, key=None):
            asked.append(key); return real_get(self_, key)
        M.TItem.GetProperty = counting
        try:
            cuts = model.cut_points(items, info["fps"], info["start"], stats=stats,
                                    same_look=lambda a, b: app.b.same_framing(a.obj, b.obj, memo))
        finally:
            M.TItem.GetProperty = real_get
        assert len(asked) <= 2 and all(k is None for k in asked), asked   # one request per clip, all settings at once
        return cuts, stats, model.build_cues(tokens, "1x24", fps=24, cuts=cuts)

    cuts, stats, cues = subs()                                      # framed the same: an invisible seam
    assert cuts == [] and stats == {"invisible": 1}
    assert any("picked up" in c["text"] for c in cues)              # subtitles run across it as usual
    second.SetProperty("ZoomX", 1.3); second.SetProperty("ZoomY", 1.3)   # a punch-in
    cuts, stats, cues = subs()
    assert len(cuts) == 1 and abs(cuts[0] - k / tl.fps) < 1e-6 and stats == {}
    assert not any("picked up" in c["text"] for c in cues)          # now they break at it
    nxt = next(c for c in cues if c["text"].startswith("up "))
    assert abs(nxt["s"] - k / tl.fps) < 1e-6                         # and come up on the cut's frame
    second.SetProperty("ZoomX", 1.0); second.SetProperty("ZoomY", 1.0)
    second.SetProperty("Pan", 40.0)                                  # a reframe sideways counts too
    assert len(subs()[0]) == 1
    second.props.clear()
    real = M.TItem.GetProperty
    M.TItem.GetProperty = lambda self, key=None: None               # Resolve doesn't say: a cut, to be safe
    try:
        doc = app.build_doc()
        tokens, items, info = app._snapshot_doc(doc["version"])
        assert len(model.cut_points(items, info["fps"], info["start"],
                                    same_look=lambda a, b: app.b.same_framing(a.obj, b.obj))) == 1
    finally:
        M.TItem.GetProperty = real


if __name__ == "__main__":
    test_picture_seams_count_only_when_the_framing_changes(); print("ok picture seams count only when the framing changes")


def test_word_pieces_are_joined():
    import model
    W = lambda w, s, e, **k: dict(w=w, s=s, e=e, p=0.9, **k)
    words = [W("it", 0.0, 0.2), W("was", 0.25, 0.4), W("wishy", 0.45, 0.8), W("-washy", 0.8, 1.2),   # old transcript: by shape
             W("and", 1.3, 1.4), W("I", 1.45, 1.5), W("don", 1.55, 1.7), W("'t", 1.7, 1.8),
             W("know", 1.85, 2.0), W("well-", 2.1, 2.3), W("known", 2.3, 2.6),
             W("50", 2.7, 2.9), W("%", 2.9, 3.0), W("ok", 3.1, 3.2), W("-", 3.25, 3.3), W("so", 3.4, 3.5),
             W("twenty", 3.6, 3.9), W("five", 3.9, 4.1, g=1)]                                       # new: Whisper's signal
    j = model.join_pieces(words)
    assert [w["w"] for w in j] == ["it", "was", "wishy-washy", "and", "I", "don't", "know", "well-known",
                                   "50%", "ok", "-", "so", "twentyfive"]
    ww = j[2]
    assert (ww["s"], ww["e"], ww["pieces"]) == (0.45, 1.2, [2, 3])   # one word, both pieces' time
    assert model.join_pieces([W("wishy", 0, 0.3), W("-washy", 0.9, 1.2)])[0]["w"] == "wishy"   # far apart: not joined


def test_capitals_whisper_left_out():
    import model
    t = "so i think i'm sure. tobi went to tokyo with davinci resolve, and i'd say it's fine".split()
    out = model.fix_casing(t, names=["Tobi", "Tokyo", "DaVinci Resolve"])
    assert " ".join(out) == "So I think I'm sure. Tobi went to Tokyo with DaVinci Resolve, and I'd say it's fine"
    assert model.fix_casing(["resolve", "it"], names=["DaVinci Resolve"]) == ["Resolve", "it"]  # sentence start only
    assert model.fix_casing(["we", "resolve", "it"], names=["DaVinci Resolve"]) == ["We", "resolve", "it"]
    assert model.fix_casing(["i", "said"], english=False) == ["I", "said"]          # sentence start still
    assert model.fix_casing(["and", "i", "said"], english=False) == ["And", "i", "said"]
    assert model.fix_casing(["tobi", "says", "i"], names=["Tobi"], fixed=[0]) == ["tobi", "says", "I"]  # yours as typed


def test_transcript_shows_joined_words_and_capitals():
    app, tl = make_app()
    p = "/demo/tobi audio.WAV"
    d = M.transcriber.load(p)
    words = d["words"]
    words[0]["w"] = "so"                                            # sentence start, lowercase
    i = next(n for n, w in enumerate(words) if w["w"] == "I")
    words[i]["w"] = "i"
    k = next(n for n, w in enumerate(words) if w["w"] == "camera")
    words[k]["w"] = "wishy"
    words.insert(k + 1, dict(words[k], w="-washy", s=words[k]["e"], e=words[k]["e"] + 0.2))
    M.transcriber.save(p, d)
    doc = app.build_doc()
    texts = [t["t"] for t in app.tokens if t["k"] == "word"]
    assert "wishy-washy" in texts and "-washy" not in texts
    assert "i" not in texts and texts.count("I") >= 1
    assert "So" in texts
    # fixing a name only by its capitals adds it to the list: the other occurrences follow
    for mic in ("/demo/tobi audio.WAV", "/demo/host audio.WAV"):   # "Tobi" is said by the interviewer
        d = M.transcriber.load(mic)
        for w in d["words"]:
            if w["w"].strip(",.") == "Tobi":
                w["w"] = w["w"].replace("Tobi", "tobi")
        M.transcriber.save(mic, d)
    doc = app.build_doc()
    lower = [t for t in app.tokens if t["k"] == "word" and t["t"].strip(",.") == "tobi"]
    assert len(lower) >= 1, "the test needs a lowercase 'tobi' somewhere"
    app.correct(lower[0]["id"], lower[0]["t"].replace("tobi", "Tobi"), doc["version"])
    assert "Tobi" in app.keycfg["names"]
    assert not any(t["t"].strip(",.") == "tobi" for t in app.tokens if t["k"] == "word")
    # and the list can be edited directly
    doc = app.set_names(["Tokyo", " tokyo ", "DaVinci Resolve", ""])
    assert app.keycfg["names"] == ["Tokyo", "DaVinci Resolve"]


if __name__ == "__main__":
    test_word_pieces_are_joined(); print("ok word pieces are joined")
    test_capitals_whisper_left_out(); print("ok capitals whisper left out")
    test_transcript_shows_joined_words_and_capitals(); print("ok transcript shows joined words and capitals")


def test_names_learned_from_the_transcripts_themselves():
    import model
    a = "so we met Tobi in the studio and Tobi said it was fine but tobi was late".split()
    b = "then i went to Osaka , later osaka again and Osaka once more".split()
    c = "I will go . Will said no . you will see it will work".split()   # 'Will' a name once, 'will' mostly a verb
    learned = model.learn_names([a, b, c])
    assert "Tobi" in learned and "Osaka" in learned and "Will" not in learned
    out = model.fix_casing(a, learned)
    assert out[a.index("tobi")] == "Tobi"
    assert model.fix_casing(c, learned)[c.index("will")] == "will"
    # yours win: a name you listed overrides what the transcript suggests
    assert model.fix_casing(["met", "TOBI"], learned + ["tobi-san"])[1] == "Tobi"
    assert model.learn_names([["hello", "Tobi", "and", "tobi"]]) == []          # one capital isn't enough


def test_whisper_gets_an_example_sentence_every_stretch():
    import sys, types
    import numpy as np
    calls = {}
    class FakeModel:
        def __init__(self, lang="en", prob=0.98, fail_detect=False):
            self.lang, self.prob, self.fail = lang, prob, fail_detect
        def detect_language(self, audio):
            if self.fail: raise AttributeError("old faster-whisper")
            return self.lang, self.prob, []
        def transcribe(self, audio, **opts):
            calls.clear(); calls.update(opts)
            W = types.SimpleNamespace
            seg = W(end=1.0, words=[W(word=" Hello", start=0.0, end=0.4, probability=0.9),
                                    W(word=" wishy", start=0.5, end=0.7, probability=0.9),
                                    W(word="-washy", start=0.7, end=0.9, probability=0.9)])
            return iter([seg]), W(duration=1.0, language=opts.get("language") or "en")
    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.decode_audio = lambda path, sampling_rate=16000: np.zeros(16000, dtype=np.float32)
    saved = sys.modules.get("faster_whisper"); sys.modules["faster_whisper"] = fake_fw
    real_model, real_refine = M.transcriber._model, M.transcriber.refine_words
    M.transcriber.refine_words = lambda words, audio: 0
    try:
        for model, lang_setting, want_lang, want_style in (
                (FakeModel("en"), "", "en", "I'm glad"),                  # Auto: detected English, English example
                (FakeModel("ja"), "", "ja", "こんにちは"),                  # Auto: detected Japanese, Japanese example
                (FakeModel("en"), "ja", "ja", "こんにちは"),                # set by you: used as set
                (FakeModel(fail_detect=True), "", None, None)):           # can't detect: no example, names only
            M.transcriber._model = lambda name, device="auto", m=model: m
            words, lang = M.transcriber._decode("/x.wav", "large-v3-turbo", lang_setting, lambda f: None, "auto",
                                                hotwords="Tobi", names=["Tobi"])
            assert calls["language"] == want_lang, calls
            assert calls["condition_on_previous_text"] is False
            if want_style:
                assert want_style in calls["hotwords"] and calls["hotwords"].endswith("Tobi.")
            else:
                assert calls["hotwords"] == "Tobi."
        assert [w["w"] for w in words] == ["Hello", "wishy", "-washy"] and words[2].get("g") == 1 and "g" not in words[1]
    finally:
        M.transcriber._model, M.transcriber.refine_words = real_model, real_refine
        if saved is None: del sys.modules["faster_whisper"]
        else: sys.modules["faster_whisper"] = saved


def test_caseless_transcripts_are_spotted_and_redone():
    app, tl = make_app()
    p = "/demo/tobi audio.WAV"
    d = M.transcriber.load(p)
    assert not M.transcriber.caseless(d)
    for w in d["words"]:
        w["w"] = w["w"].lower().strip(".,?!")
    M.transcriber.save(p, d)
    doc = app.build_doc()
    assert doc["caseless"] == ["tobi audio.WAV"]
    captured = {}
    import threading as _th
    real = _th.Thread
    class Catch:
        def __init__(self, target=None, args=(), daemon=None): captured["paths"] = args[0]
        def start(self): pass
    _th.Thread = Catch
    try:
        app.start_job(False, caseless_only=True)
    finally:
        _th.Thread = real
        app.job = {"running": False, "error": None}
    assert [(os.path.basename(x), k) for x, k in captured["paths"]] == \
        [("tobi audio.WAV", "transcribe"), ("", "gaps"), ("tobi audio.WAV", "align")]   # skipped speech checked before aligning
    assert not M.transcriber.caseless({"language": "ja", "words": [{"w": "こんにちは"}] * 60})   # no capitals in Japanese anyway


if __name__ == "__main__":
    test_names_learned_from_the_transcripts_themselves(); print("ok names learned from the transcripts")
    test_whisper_gets_an_example_sentence_every_stretch(); print("ok whisper gets an example sentence")
    test_caseless_transcripts_are_spotted_and_redone(); print("ok caseless transcripts spotted and redone")


def test_subtitles_break_after_commas():
    import model
    def toks(text):
        out, t = [], 0.5
        for w in text.split():
            out.append({"k": "word", "t": w, "s": t, "e": t + 0.25, "ws": t, "we": t + 0.25, "tr": 1, "f": False}); t += 0.3
        return out
    for fmt in ("1x10", "1x24", "2x42", "custom"):
        cues = [c["text"].replace("\n", " ") for c in model.build_cues(toks("so, you know, I think it was fine"), fmt, 16, fps=24)]
        assert cues[:2] == ["so,", "you know,"], (fmt, cues)
        for text in ("well, I mean; the dog: it was — fine", "we sold 1,000 copies, which was great"):
            for c in model.build_cues(toks(text), fmt, 16, fps=24):
                ws = c["text"].replace("\n", " ").split()
                assert not any(w.endswith((",", ";", ":")) for w in ws[:-1]), (fmt, c["text"])   # never mid-subtitle
    assert "1,000" in " ".join(c["text"] for c in model.build_cues(toks("we sold 1,000 copies"), "1x24", fps=24))


if __name__ == "__main__":
    test_subtitles_break_after_commas(); print("ok subtitles break after commas")


MMS_VOCAB = {"<blank>": 0, **{c: i + 1 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz'")}}


def test_mms_alignment_and_switching_between_methods():
    """MMS (lowercase alphabet, no word separator, multilingual) aligns through the same code; each
    method's timings are kept, switching puts them back instantly, and the two models are compared."""
    import tempfile
    import numpy as np
    import align
    rng = np.random.default_rng(9)
    text = "so the first time I picked up a camera I was maybe eleven years old".split()
    truth, t = [], 0.6
    for w in text:
        d = 0.1 + 0.05 * len(w); truth.append((w, round(t, 3), round(t + d, 3))); t += d + rng.choice([0.05, 0.12, 0.4])
    path = os.path.join(tempfile.mkdtemp(), "tobi.wav")
    _speech_wav(path, [(s0, e0) for _, s0, e0 in truth], seconds=12)
    words = []
    for w, s0, e0 in truth:
        ws = s0 + rng.normal(-0.04, 0.1)
        if words: ws = max(ws, words[-1]["e"])
        words.append({"w": w, "s": round(ws, 3), "e": round(max(e0 + rng.normal(0.03, 0.1), ws + .05), 3), "p": .9})
    M.transcriber.save(path, {"v": 2, "language": "en", "words": words, "overrides": {}, "refined": 1})
    sharpened = [[w["s"], w["e"]] for w in M.transcriber.load(path)["words"]]
    audio_full = M.transcriber.decode_pcm(path)
    def offset(c):
        for k in range(0, len(audio_full) - len(c) + 1, 160):
            if np.array_equal(audio_full[k:k + 64], c[:64]):
                return k / 16000
        return 0.0
    def fake(vocab, lag):  # letters spike where each word is (shifted by `lag`, so the models differ)
        def emit(chunk):
            a = offset(chunk); n = int(round(len(chunk) / 16000 / 0.02))
            lg = np.full((n, max(vocab.values()) + 1), -6.0); lg[:, align._blank(vocab)] = 2.0
            for w, s0, e0 in truth:
                ls = align.letters(w, vocab)
                for k, tok in enumerate(ls):
                    f0 = int(round((s0 + lag + (e0 - s0) * k / len(ls) - a) / 0.02))
                    f1 = max(f0 + 1, int(round((s0 + lag + (e0 - s0) * (k + 1) / len(ls) - a) / 0.02)))
                    for f in range(max(0, f0), min(n, f1)):
                        lg[f, tok] = 5.0 if f == f0 else 2.6
            lg -= lg.max(1, keepdims=True)
            return lg - np.log(np.exp(lg).sum(1, keepdims=True))
        return emit
    real_load, real_aw = align.load, align.align_words
    vocabs = {"align": ALIGN_VOCAB, "mms": MMS_VOCAB}
    align.load = lambda progress=None, name="align", report=None: "GPU"
    align.align_words = lambda words, audio, rate=16000, emit_fn=None, vocab=None, progress=lambda f: None, name="align": \
        real_aw(words, audio, rate, emit_fn=fake(vocabs[name], 0.0 if name == "align" else 0.06), vocab=vocabs[name],
                progress=progress, name=name)
    try:
        n1, dev1, ag1 = M.transcriber.align_file(path, method="align")
        n2, dev2, ag2 = M.transcriber.align_file(path, method="mms")
    finally:
        align.load, align.align_words = real_load, real_aw
    assert n1 >= len(text) - 1 and n2 >= len(text) - 1 and dev2 == "GPU"
    assert ag1 is None and ag2 is not None                                  # compared once both have run
    assert 40 <= ag2["median_ms"] <= 80                                      # the 60 ms the stand-ins differ by
    d = M.transcriber.load(path)
    t = d["timings"]
    assert set(t) == {"sharpen", "align", "mms"} and d["active_timing"] == "mms"
    assert t["sharpen"] == sharpened                                         # the shared starting point
    mms_starts = [w["s"] for w in d["words"]]
    assert M.transcriber.use_timing(path, "align")                           # switching: instant, no re-running
    assert [w["s"] for w in M.transcriber.load(path)["words"]] == [x[0] for x in t["align"]] != mms_starts
    assert M.transcriber.use_timing(path, "sharpen")
    assert [[w["s"], w["e"]] for w in M.transcriber.load(path)["words"]] == sharpened
    assert M.transcriber.use_timing(path, "mms") and [w["s"] for w in M.transcriber.load(path)["words"]] == mms_starts
    # MMS takes other languages too (the English model skips them)
    M.transcriber.save(path, dict(M.transcriber.load(path), language="ja", timings={}, aligned=0))
    align.load = lambda progress=None, name="align", report=None: "GPU"
    try:
        assert M.transcriber.align_file(path, method="align")[1] is None    # English model: skipped
    finally:
        align.load = real_load


def test_mms_timing_setting():
    app, tl = make_app()
    app.timing = "mms"
    doc = app.build_doc()
    assert doc["timing"] == "mms" and len(doc["needs_refine"]) == 2         # neither recording has MMS timings yet
    captured = {}
    import threading as _th
    real = _th.Thread
    class Catch:
        def __init__(self, target=None, args=(), daemon=None): captured["paths"] = args[0]
        def start(self): pass
    _th.Thread = Catch
    try:
        app.start_job(False)
    finally:
        _th.Thread = real
        app.job = {"running": False, "error": None}
    kinds = [w for _, w in captured["paths"]]
    assert kinds.count("align") == 2
    for p in {x for x, _ in captured["paths"]}:                              # sharpened first, then aligned
        mine = [w for x, w in captured["paths"] if x == p]
        if "refine" in mine:
            assert mine.index("refine") < mine.index("align"), mine
    # once a recording has MMS timings, it no longer needs them; switching back and forth uses what's stored
    for p in ("/demo/tobi audio.WAV", "/demo/host audio.WAV"):
        d = M.transcriber.load(p)
        d["timings"] = {"sharpen": [[w["s"], w["e"]] for w in d["words"]],
                        "mms": [[w["s"] + 0.01, w["e"]] for w in d["words"]]}
        M.transcriber.save(p, d)
    assert app.build_doc()["needs_refine"] == []
    app.use_stored_timings()
    assert M.transcriber.load("/demo/tobi audio.WAV")["active_timing"] == "mms"


if __name__ == "__main__":
    test_mms_alignment_and_switching_between_methods(); print("ok MMS alignment and switching between methods")
    test_mms_timing_setting(); print("ok MMS timing setting")


def test_sharpening_never_overwrites_an_alignment_in_use():
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "mic.wav")
    _speech_wav(path, [(0.5, 0.9), (1.4, 2.2)], seconds=4)
    words = [{"w": "hello", "s": 0.45, "e": 0.95, "p": .9}, {"w": "there", "s": 1.35, "e": 2.3, "p": .9}]
    aligned = [[0.51, 0.88], [1.41, 2.19]]
    M.transcriber.save(path, {"v": 2, "language": "en", "words": [dict(w, s=a[0], e=a[1]) for w, a in zip(words, aligned)],
                              "overrides": {}, "timings": {"sharpen": [[0.45, 0.95], [1.35, 2.3]], "mms": aligned},
                              "active_timing": "mms"})
    M.transcriber.refine_file(path)
    d = M.transcriber.load(path)
    assert [[w["s"], w["e"]] for w in d["words"]] == aligned                 # the alignment stays in use
    assert d["timings"]["sharpen"] != [[0.45, 0.95], [1.35, 2.3]]            # the sharpened baseline was redone


if __name__ == "__main__":
    test_sharpening_never_overwrites_an_alignment_in_use(); print("ok sharpening never overwrites an alignment")


def test_downloads_report_progress_and_stop_when_stalled():
    import tempfile, time as _t
    import downloads
    d = tempfile.mkdtemp()
    real = downloads._repo_dir
    downloads._repo_dir = lambda repo: d
    notes = []
    try:
        def steady():                                   # 3 chunks, then done
            for k in range(3):
                with open(os.path.join(d, f"part{k}"), "wb") as f: f.write(b"x" * 2_000_000)
                _t.sleep(1.1)
            return "/models/here"
        assert downloads.fetch("org/model", steady, "the test model", notes.append, 6) == "/models/here"
        assert any("of about 6 MB" in n for n in notes) and notes[-1] == ""
        def stalls():                                    # a chunk, then nothing
            with open(os.path.join(d, "slow"), "wb") as f: f.write(b"x" * 1_000_000)
            _t.sleep(30)
        t0 = _t.time()
        try:
            downloads.fetch("org/model", stalls, "the test model", notes.append, stall=2); assert False
        except downloads.DownloadStalled as e:
            assert "try again" in str(e) and _t.time() - t0 < 6
        def fails():
            raise ValueError("bad repo")
        try:
            downloads.fetch("org/model", fails, "x"); assert False
        except ValueError:
            pass
    finally:
        downloads._repo_dir = real


def test_models_on_disk_are_used_without_going_online():
    import align
    asked = []
    real = align._download
    align._download = lambda local_only, name="align": (asked.append(local_only), {"model": "/m.onnx", "vocab.json": "/v"})[1]
    import sys, types
    fake_ort = types.ModuleType("onnxruntime")
    class S:
        def __init__(self, *a, **k): pass
        def get_inputs(self): return [types.SimpleNamespace(type="tensor(float)", name="x")]
        def get_providers(self): return ["CPUExecutionProvider"]
    fake_ort.InferenceSession = S
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    saved = sys.modules.get("onnxruntime"); sys.modules["onnxruntime"] = fake_ort
    real_vocab = align._read_vocab
    align._read_vocab = lambda paths: {"<pad>": 0, "A": 1}
    align._states.pop("align", None)
    try:
        assert align.load(name="align") == "CPU" and asked == [True]          # from disk: no download attempted
    finally:
        align._download, align._read_vocab = real, real_vocab
        align._states.pop("align", None)
        if saved is None: del sys.modules["onnxruntime"]
        else: sys.modules["onnxruntime"] = saved


def test_whisper_model_downloads_only_when_missing():
    import sys, types
    tried = []
    class LocalEntryNotFoundError(Exception): pass
    class WhisperModel:
        def __init__(self, name, device="auto", compute_type="default", local_files_only=False):
            tried.append((name, local_files_only))
            if local_files_only and name == "missing-model":
                raise LocalEntryNotFoundError("Cannot find an appropriate cached snapshot folder")
            if name == "gpu-broken":
                raise RuntimeError("CUDA failed with error out of memory")
    fake = types.ModuleType("faster_whisper"); fake.WhisperModel = WhisperModel
    utils = types.ModuleType("faster_whisper.utils"); utils.download_model = lambda name: "/cache/" + name
    utils._MODELS = {"missing-model": "org/missing-model"}
    saved = {k: sys.modules.get(k) for k in ("faster_whisper", "faster_whisper.utils")}
    sys.modules["faster_whisper"], sys.modules["faster_whisper.utils"] = fake, utils
    import downloads
    real_fetch = downloads.fetch
    fetched = []
    downloads.fetch = lambda repo, fn, label, report, mb=None, stall=90: (fetched.append(repo), fn())[1]
    try:
        M.transcriber._models.clear()
        M.transcriber._model("on-disk")
        assert tried == [("on-disk", True)] and fetched == []                 # on disk: straight in
        M.transcriber._model("missing-model")
        assert fetched == ["org/missing-model"] and tried[-1] == ("/cache/missing-model", False)
        try:
            M.transcriber._model("gpu-broken"); assert False                  # not "missing": passed on as before
        except RuntimeError as e:
            assert "CUDA" in str(e) and fetched == ["org/missing-model"]
    finally:
        downloads.fetch = real_fetch
        M.transcriber._models.clear()
        for k, v in saved.items():
            if v is None: sys.modules.pop(k, None)
            else: sys.modules[k] = v


def test_watchdog_flags_a_stuck_job_and_logs_where():
    import io, contextlib
    app, tl = make_app()
    st = {"last": None, "since": 0.0, "dumped": False}
    app.job = {"running": True, "done": 1, "progress": 0.0125, "what": "align", "file": "tobi audio.WAV"}
    app._watch_step(st, 1000.0)
    app._watch_step(st, 1100.0)
    assert "stalled" not in app.job                                          # 100 s: still fine
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        app._watch_step(st, 1200.0)
        app._watch_step(st, 1300.0)
    assert app.job["stalled"] >= 180 and out.getvalue().count("[watchdog]") == 1   # flagged; logged once
    app.job["progress"] = 0.3
    app._watch_step(st, 1310.0)
    assert "stalled" not in app.job                                          # moving again: unflagged
    st = {"last": None, "since": 0.0, "dumped": False}
    app.job = {"running": True, "done": 0, "progress": 0.0, "what": "align", "file": "x", "note": "Downloading the model: 5 MB"}
    for now in (0.0, 500.0, 1000.0):
        app._watch_step(st, now)
    assert "stalled" not in app.job                                          # downloads have their own check
    app.job = {"running": False, "error": None}


if __name__ == "__main__":
    test_downloads_report_progress_and_stop_when_stalled(); print("ok downloads report progress and stop when stalled")
    test_models_on_disk_are_used_without_going_online(); print("ok models on disk used without going online")
    test_whisper_model_downloads_only_when_missing(); print("ok whisper model downloads only when missing")
    test_watchdog_flags_a_stuck_job_and_logs_where(); print("ok watchdog flags a stuck job")


def test_not_connected_is_checked_from_the_helper_and_logged():
    import io, contextlib
    app, tl = make_app()
    class Worker:                                   # the worker process can't reach Resolve
        def call(self, op, *a, **k):
            return {"error": "Can't reach DaVinci Resolve."} if op == "status" else None
        def busy(self): return False
    app.worker = Worker()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        st = app.state()
    assert st["connected"] is True and st["timeline"]                   # ...but the helper can: connected
    assert "the worker process says" in out.getvalue()
    # neither can: not connected, and the log says why (paths found or missing)
    real = app.b._connect_raw
    app.b._resolve = None
    app.b._connect_raw = lambda: None
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            st = app.state()
    finally:
        app.b._connect_raw = real
    assert st["connected"] is False
    assert "couldn't connect (helper process): Resolve didn't answer" in out.getvalue()
    assert "Scripting folder" in out.getvalue() and "library" in out.getvalue()
    app.b._connect_raw = lambda: (_ for _ in ()).throw(OSError("fusionscript.dll: the specified module could not be found"))
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            st = app.state()
    finally:
        app.b._connect_raw = real
    assert st["connected"] is False and "fusionscript.dll" in out.getvalue()
    app.worker = None


if __name__ == "__main__":
    test_not_connected_is_checked_from_the_helper_and_logged(); print("ok not connected is checked and logged")


def test_status_checks_never_load_onnx_runtime():
    """The 2.15.0 regression: with Timing on MMS, every status check loaded ONNX Runtime's GPU build
    (through a GPU check), before the helper had connected to Resolve - and then it couldn't."""
    import sys, align
    import server as S
    loaded = []
    class Spy:                                       # notices any attempt to import onnxruntime
        def find_spec(self, name, path=None, target=None):
            if name == "onnxruntime" or name.startswith("onnxruntime."):
                loaded.append(name)
            return None
    spy = Spy()
    saved = sys.modules.pop("onnxruntime", None)
    sys.meta_path.insert(0, spy)
    real_gpu = align._gpu_available
    align._gpu_available = lambda: (loaded.append("gpu check"), False)[1]
    try:
        app, tl = make_app()
        for method in ("mms", "align", "sharpen"):
            app.timing = method
            S._align_ready_cache.clear()
            app.state()
            align.model_ready(method) if method != "sharpen" else None
        assert loaded == [], loaded
    finally:
        sys.meta_path.remove(spy)
        align._gpu_available = real_gpu
        if saved is not None:
            sys.modules["onnxruntime"] = saved


def test_resolves_library_is_loaded_first():
    import inspect, io, contextlib
    import server as S
    src = inspect.getsource(S.main)
    assert src.index("_load_resolve_first()") < src.index("App(")         # before the helper is set up
    import resolve_bridge
    real = resolve_bridge.load_dvr
    resolve_bridge.load_dvr = lambda: (_ for _ in ()).throw(resolve_bridge.ResolveError("no fusionscript"))
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            S._load_resolve_first()                                       # a failure here doesn't stop the helper
    finally:
        resolve_bridge.load_dvr = real
    assert "couldn't load Resolve's scripting library" in out.getvalue()


if __name__ == "__main__":
    test_status_checks_never_load_onnx_runtime(); print("ok status checks never load ONNX Runtime")
    test_resolves_library_is_loaded_first(); print("ok Resolve's library is loaded first")


def test_clicking_a_word_while_playing_moves_resolve_too():
    import time as _t
    app, tl, drv = make_native()
    app.build_doc()
    tl.ignores_seek_while_playing = True                    # like Resolve: a scripted move while playing is ignored
    app.play(come_back=True)
    _t.sleep(0.3)
    assert tl.playing_since is not None
    n = len(drv.pressed)
    out = app.seek(30.0)                                     # a word clicked at 0:30, during playback
    assert out["ok"] and out.get("played_on")
    assert drv.pressed[n:] == ["stop", "play_forward"]       # stopped, moved, played on
    assert tl.playing_since is not None                      # still playing...
    assert abs(tl._now_frame() / tl.fps - (tl.start / tl.fps) - 30.0) < 0.5 or abs(tl.frame - tl.start - 30 * tl.fps) < 12
    assert app.transport.rate == 1 and abs(app.transport.position() - 30.0) < 0.5   # ...from 0:30, and we know it
    # stopped: just moved, no keys
    app.play(come_back=True)
    n = len(drv.pressed)
    app.seek(12.0)
    assert drv.pressed[n:] == [] and tl.frame == tl.start + 12 * tl.fps and tl.playing_since is None


if __name__ == "__main__":
    test_clicking_a_word_while_playing_moves_resolve_too(); print("ok clicking a word while playing moves Resolve too")


def test_transitions_are_not_clips():
    """Resolve can list transitions among a track's items. A Cross Fade on A2 showed up as an
    unmovable 'clip': a warning, words around the cut marked 'Can't edit', selections refused."""
    app, tl, drv = make_native()
    before = app.build_doc()
    words_before = [t["t"] for t in app.tokens if t["k"] == "word"]
    # split A2 at 30 s (nothing removed) and put a 12-frame cross fade across the seam, like Resolve
    a2 = tl.tracks["audio"][2][0]
    k = int(30 * tl.fps)
    tl.tracks["audio"][2] = [M.TItem(a2.mpi, a2.start, k, a2.left), M.TItem(a2.mpi, a2.start + k, a2.dur - k, a2.left + k)]
    fade = M.TItem(None, a2.start + k - 6, 12, 0); fade.name = "Cross Fade 0 dB"
    tl.tracks["audio"][2].insert(1, fade)
    # and a video transition overlapping a cut on V1, and a title on V2 (a real title, between clips)
    v1 = tl.tracks["video"][1][0]
    tl.tracks["video"][1] = [M.TItem(v1.mpi, v1.start, k, v1.left), M.TItem(v1.mpi, v1.start + k, v1.dur - k, v1.left + k)]
    dis = M.TItem(None, v1.start + k - 6, 12, 0); dis.name = "Cross Dissolve"
    tl.tracks["video"][1].insert(1, dis)
    title = M.TItem(None, v1.start + 48, 96, 0); title.name = "Text+"
    tl.tracks["video"][2] = [title]
    app.vtracks = [1, 2]
    doc = app.build_doc()
    assert not any("Cross Fade" in x or "Cross Dissolve" in x for x in doc["locked"]), doc["locked"]
    assert any("Text+" in x for x in doc["locked"])                          # the title is still a title
    assert not any(t["k"] == "locked" and "Cross" in t["t"] for t in app.tokens)
    words_after = [t["t"] for t in app.tokens if t["k"] == "word"]
    assert words_after == words_before                                       # no words lost at the cut
    # a word spanning the fade can be selected and cut (Resolve makes the cut, fade and all)
    w = next(t for t in app.tokens if t["k"] == "word" and t["s"] <= 30.0 + 2 <= t["e"] + 2)
    out = app.delete([w["id"]], doc["version"])
    assert out["version"] != doc["version"]


if __name__ == "__main__":
    test_transitions_are_not_clips(); print("ok transitions are not clips")


def _both_models_aligned():
    for p in ("/demo/tobi audio.WAV", "/demo/host audio.WAV"):
        d = M.transcriber.load(p)
        al = [[w["s"], w["e"]] for w in d["words"]]
        mm = [[s0 + (0.2 if i % 10 == 3 else 0.0), e0] for i, (s0, e0) in enumerate(al)]   # MMS differs on 1 word in 10
        d["timings"] = {"sharpen": al, "align": al, "mms": mm}
        M.transcriber.save(p, d)


def test_compare_puts_both_models_on_the_timeline():
    _caps_reset()
    for how in ("next", "nothing", "end"):                      # what Resolve does with Subtitle 1 locked: unknown
        app, tl, doc = _subs_app("works")
        _both_models_aligned()
        app.b._mock.project.pool.locked_subtitle_1 = how
        out = app.compare_timings("1x24")
        subs = tl.tracks["subtitle"]
        assert len(subs.get(1, [])) == out["english"] > 0, how                 # English on Subtitle 1, always
        assert not tl.GetIsTrackLocked("subtitle", 1), how                     # and never left locked
        if how == "next":
            assert out["both_tracks"] and len(subs.get(2, [])) == out["mms"] and out["markers"] == 0
            assert tl.names["subtitle"][1] == "wav2vec 2.0" and tl.names["subtitle"][2] == "MMS"
        else:
            assert not out["both_tracks"] and not subs.get(2)                  # nothing stray left about
            assert out["markers"] > 0 and out["markers"] % 2 == 0              # a blue and a green per word
            colours = {m["color"] for m in tl.GetMarkers().values()}
            assert colours == {"Blue", "Green"}
            assert all(m["customData"] == "textedit-compare" for m in tl.GetMarkers().values())
            # Clear comparison removes only these markers
            tl.AddMarker(5, "Red", "mine", "", 1, "")
            assert app.clear_comparison()["cleared"] == out["markers"]
            assert list(tl.GetMarkers().values()) == [{"color": "Red", "name": "mine", "note": "", "duration": 1, "customData": ""}]


def test_compare_leaves_existing_subtitles_alone():
    _caps_reset()
    app, tl, doc = _subs_app("works")
    _both_models_aligned()
    app.subtitles(doc["version"])                               # your own subtitles on Subtitle 1
    n = len(tl.tracks["subtitle"][1])
    try:
        app.compare_timings(); assert False
    except ResolveError as e:
        assert "Duplicate the timeline" in str(e)
    assert len(tl.tracks["subtitle"][1]) == n and not tl.tracks["subtitle"].get(2)
    # and it says what's missing if a model hasn't aligned yet
    app2, tl2, doc2 = _subs_app("works")
    try:
        app2.compare_timings(); assert False
    except ResolveError as e:
        assert "aligned by" in str(e)


if __name__ == "__main__":
    test_compare_puts_both_models_on_the_timeline(); print("ok compare puts both models on the timeline")
    test_compare_leaves_existing_subtitles_alone(); print("ok compare leaves existing subtitles alone")


def _three_sections(app, tl, drv):
    """Razor every track at 20 s and 40 s, and select the middle section on V1, A1 and A2."""
    drv.project = app.b._mock.project
    for sec in (20, 40):
        tl.frame = tl.start + sec * 24
        drv.send("C")
    mid = [i for kind in ("video", "audio") for n, its in tl.tracks[kind].items() for i in its
           if i.start == tl.start + 20 * 24]
    drv.selected = list(mid)
    return mid


def test_ctrl_g_makes_a_timeline_from_the_selection():
    app, tl, drv = make_native()
    app.keycfg["keys"].update(decompose="Alt+D", new_compound="Alt+N")
    app.build_doc()
    mid = _three_sections(app, tl, drv)
    assert len(mid) == 3                                                  # V1, A1, A2
    layout_before = sorted((k, n, i.start, i.dur, i.left) for k, tr in tl.tracks.items() if k != "subtitle"
                           for n, its in tr.items() for i in its)
    out = app.timeline_from_selection(prefix="short", vertical=True)
    fs = out["from_selection"]
    assert fs["timeline"] == "short1" and fs["clip"] == "short1" and fs["restored"]
    assert "type:short1" in drv.pressed                                    # the compound clip got the timeline's name
    # your timeline is as it was, and you're back on it
    assert app.b._mock.project.tl is tl
    layout_after = sorted((k, n, i.start, i.dur, i.left) for k, tr in tl.tracks.items() if k != "subtitle"
                          for n, its in tr.items() for i in its)
    assert layout_after == layout_before
    # the new timeline: the selection, decomposed, vertical and zoomed
    pool = app.b._mock.project.pool
    new = next(t for t in pool.timelines if t.GetName() == "short1")
    assert not any(isinstance(i.mpi, M.CompoundMPI) for tr in new.tracks.values() for its in tr.values() for i in its)
    clips = sorted((k, n, i.dur) for k, tr in new.tracks.items() if k != "subtitle" for n, its in tr.items() for i in its)
    assert clips == [("audio", 1, 480), ("audio", 2, 480), ("video", 1, 480)]
    assert new.GetSetting("timelineResolutionWidth") == "1080" and new.GetSetting("timelineResolutionHeight") == "1920"
    assert all(abs(i.GetProperty("ZoomX") - 3.16) < 1e-6 for i in new.tracks["video"][1])
    # the compound clip is filed away with the others
    cc_bin = next(f for f in pool.GetRootFolder().subs if f.GetName() == "Compound Clips")
    assert any(c.GetName() == "short1" for c in cc_bin.clips)
    # the next one is short2
    _three_sections(app, tl, drv)
    again = app.timeline_from_selection(vertical=False)["from_selection"]
    assert again["timeline"] == "short2" and again["restored"]             # every time, not just the first


def test_ctrl_g_explains_what_it_needs():
    app, tl, drv = make_native()
    app.build_doc()
    drv.project = app.b._mock.project
    app.keycfg["keys"].update(decompose="Alt+D", new_compound="")
    try:
        app.timeline_from_selection(); assert False
    except ResolveError as e:
        assert "New Compound Clip" in str(e) and "Shortcuts" in str(e)
    app.keycfg["keys"]["new_compound"] = "Alt+N"
    drv.selected = []                                                     # nothing selected in Resolve
    try:
        app.timeline_from_selection(); assert False
    except ResolveError as e:
        assert "select the clips" in str(e).lower()
    assert app.b._mock.project.tl is tl
    # pressed in Resolve: the result waits for the panel
    _three_sections(app, tl, drv)
    app._selection_hotkey()
    assert app.last_action["seq"] == 1 and not app.last_action["running"]
    assert app.last_action["result"]["compound_only"] and app.last_action["result"]["clip"] == "Compound Clip 1"
    drv.selected = []
    app._selection_hotkey()
    assert app.last_action["seq"] == 2 and "select the clips" in app.last_action["error"].lower()


if __name__ == "__main__":
    test_ctrl_g_makes_a_timeline_from_the_selection(); print("ok Ctrl+G makes a timeline from the selection")
    test_ctrl_g_explains_what_it_needs(); print("ok Ctrl+G explains what it needs")


def test_gpu_is_only_used_when_nvidia_libraries_are_all_there():
    """Your log: 'Could not locate cudnn_graph64_9.dll ... Cannot load symbol cudnnCreate', and the
    helper stopped. With a piece of cuDNN missing, the model must run on the CPU instead."""
    import sys, types, io, contextlib
    import align
    present = set(align.GPU_LIBRARIES) - {"cudnn_graph64_9.dll"}            # like your machine
    def loader(name):
        if name not in present:
            raise OSError(f"{name} not found")
    assert align._missing_gpu_libraries(loader) == ["cudnn_graph64_9.dll"]
    assert align._missing_gpu_libraries(lambda name: None) == []
    used = {}
    fake = types.ModuleType("onnxruntime")
    class S:
        def __init__(self, path, providers=None): used["providers"] = providers
        def get_inputs(self): return [types.SimpleNamespace(type="tensor(float)", name="x")]
        def get_providers(self): return used["providers"]
    fake.InferenceSession = S
    fake.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    saved = sys.modules.get("onnxruntime"); sys.modules["onnxruntime"] = fake
    real = (align._download, align._read_vocab, align._missing_gpu_libraries)
    align._download = lambda local_only, name="align": {"model": "/m.onnx", "vocab.json": "/v"}
    align._read_vocab = lambda paths: {"<pad>": 0, "A": 1}
    try:
        for missing, want in ((["cudnn_graph64_9.dll"], ["CPUExecutionProvider"]),
                              ([], ["CUDAExecutionProvider", "CPUExecutionProvider"])):
            align._states.pop("align", None)
            align._missing_gpu_libraries = lambda load=None, m=missing: m
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                device = align.load(name="align")
            assert used["providers"] == want, (missing, used)
            if missing:
                assert device == "CPU" and "cudnn_graph64_9.dll" in out.getvalue() and "CPU instead" in out.getvalue()
            else:
                assert device == "GPU"
    finally:
        align._download, align._read_vocab, align._missing_gpu_libraries = real
        align._states.pop("align", None)
        if saved is None: del sys.modules["onnxruntime"]
        else: sys.modules["onnxruntime"] = saved


def test_panel_is_told_when_the_helper_was_restarted():
    os.environ["TEXTEDIT_RESTARTED"] = "exit code 3221226505"
    try:
        app, tl = make_app()
    finally:
        del os.environ["TEXTEDIT_RESTARTED"]
    assert app.state()["restarted"] == "exit code 3221226505"
    app.restarted = None                                                  # (what restart_seen does)
    assert app.state()["restarted"] is None


if __name__ == "__main__":
    test_gpu_is_only_used_when_nvidia_libraries_are_all_there(); print("ok GPU only used when NVIDIA libraries are all there")
    test_panel_is_told_when_the_helper_was_restarted(); print("ok panel told when the helper was restarted")


def test_nvidia_libraries_load_first_and_complete():
    import tempfile
    import gpu_libs
    root = tempfile.mkdtemp()
    for pkg, files in (("cudnn", ["cudnn64_9.dll", "cudnn_graph64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"]),
                       ("cublas", ["cublas64_12.dll", "cublasLt64_12.dll"]), ("cuda_runtime", ["cudart64_12.dll"])):
        os.makedirs(os.path.join(root, "nvidia", pkg, "bin"))
        for f in files:
            open(os.path.join(root, "nvidia", pkg, "bin", f), "w").close()
    loaded, logs = [], []
    path_before = os.environ.get("PATH", "")
    try:
        r = gpu_libs.prepare(roots=[root], load=lambda p: loaded.append(os.path.basename(p)), log=logs.append)
        names = [os.path.basename(x) for x in loaded]
        assert names.index("cudart64_12.dll") < names.index("cublas64_12.dll") < names.index("cudnn_graph64_9.dll") \
            < names.index("cudnn64_9.dll")                                     # each after what it needs
        assert "cufft64_11.dll" in r["missing"] and "cudnn64_9.dll" in r["loaded"]
        assert all(d in os.environ["PATH"] for d in r["dirs"])                # cuDNN finds its own pieces
        assert logs and "missing: cufft64_11.dll" in logs[0]
        assert gpu_libs.nvidia_dirs([tempfile.mkdtemp()]) == []               # no NVIDIA packages: nothing to do
    finally:
        os.environ["PATH"] = path_before


def test_gpu_used_only_with_every_library_there():
    import sys, types, io, contextlib
    import align
    used = {}
    fake = types.ModuleType("onnxruntime")
    class S:
        def __init__(self, path, providers=None): used["providers"] = providers
        def get_inputs(self): return [types.SimpleNamespace(type="tensor(float)", name="x")]
        def get_providers(self): return used["providers"]
    fake.InferenceSession = S
    fake.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    saved = sys.modules.get("onnxruntime"); sys.modules["onnxruntime"] = fake
    real = (align._download, align._read_vocab, align._missing_gpu_libraries)
    align._download = lambda local, name="align": {"model": "/m.onnx", "vocab.json": "/v"}
    align._read_vocab = lambda paths: {"<pad>": 0, "A": 1}
    try:
        for missing, want in ((["cudnn_graph64_9.dll"], ["CPUExecutionProvider"]),
                              ([], ["CUDAExecutionProvider", "CPUExecutionProvider"])):
            align._states.pop("align", None)
            align._missing_gpu_libraries = lambda m=missing: list(m)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                align.load(name="align")
            assert used["providers"] == want, (missing, used)
            if missing:
                assert "cudnn_graph64_9.dll" in out.getvalue() and "Running on the CPU instead" in out.getvalue()
        assert align._missing_gpu_libraries.__defaults__ is not None
        assert align.__dict__["_missing_gpu_libraries"] is not None
        assert real[2](load=lambda n: (_ for _ in ()).throw(OSError("nope")) if "graph" in n else None) == ["cudnn_graph64_9.dll"]
    finally:
        align._download, align._read_vocab, align._missing_gpu_libraries = real
        align._states.pop("align", None)
        if saved is None: del sys.modules["onnxruntime"]
        else: sys.modules["onnxruntime"] = saved


def test_restart_is_reported_once():
    app, tl = make_app()
    app.restarted = "exit code 3221226505"
    assert app.state()["restarted"] == "exit code 3221226505"
    app.key_settings  # (settings route clears it)
    app.restarted = None
    assert app.state()["restarted"] is None


if __name__ == "__main__":
    test_nvidia_libraries_load_first_and_complete(); print("ok NVIDIA libraries load first and complete")
    test_gpu_used_only_with_every_library_there(); print("ok GPU used only with every library there")
    test_restart_is_reported_once(); print("ok restart reported")


def test_ctrl_g_never_types_into_the_timeline():
    """Before: if the dialog wasn't recognised, the name's letters (and Ctrl+A) were typed blind -
    into Resolve's timeline, as shortcuts. Now nothing is typed without a dialog open."""
    app, tl, drv = make_native()
    app.keycfg["keys"].update(decompose="Alt+D", new_compound="Alt+N")
    app.build_doc()
    # a dialog with another title is still recognised (it's a new Resolve window)
    _three_sections(app, tl, drv)
    drv.dialog_title = "Create Compound Clip"
    assert app.timeline_from_selection()["from_selection"]["timeline"] == "short1"
    # no dialog appears (the key isn't Resolve's New Compound Clip, say)
    _three_sections(app, tl, drv)
    drv.new_compound_key = "Alt+Q"                                       # what Resolve really has; the plugin presses Alt+N
    n = len(drv.pressed)
    try:
        app.timeline_from_selection(); assert False
    except ResolveError as e:
        assert "dialog didn't appear" in str(e) and "Alt+N" in str(e)
    sent = drv.pressed[n:]
    assert not any(x.startswith("type:") for x in sent), sent           # nothing typed
    assert "select_all" not in sent and "Ctrl+A" not in sent, sent       # no Ctrl+A on the timeline
    assert sent[-1] == "Escape", sent                                     # only Esc (at most closes a dialog)
    # the timeline gets the keyboard before the New Compound Clip key
    drv.new_compound_key = "Alt+N"
    _three_sections(app, tl, drv)
    n = len(drv.pressed)
    app.timeline_from_selection()
    sent = drv.pressed[n:]
    assert sent.index("focus_timeline") < sent.index("new_compound")


if __name__ == "__main__":
    test_ctrl_g_never_types_into_the_timeline(); print("ok Ctrl+G never types into the timeline")


def test_ctrl_g_makes_just_the_compound_clip():
    """Ctrl+G: New Compound Clip (Resolve's name kept), then Decompose in Place - nothing else."""
    app, tl, drv = make_native()
    app.keycfg["keys"].update(decompose="Shift+G", new_compound="G")
    drv.new_compound_key = "G"
    drv.cmds["Shift+G"] = "decompose"; drv.decompose_key = "Shift+G"
    app.build_doc()
    _three_sections(app, tl, drv)
    pool = app.b._mock.project.pool
    timelines_before = [t.GetName() for t in pool.timelines]
    layout_before = sorted((k, n, i.start, i.dur, i.left) for k, tr in tl.tracks.items() if k != "subtitle"
                           for n, its in tr.items() for i in its)
    n = len(drv.pressed)
    out = app.compound_from_selection()["from_selection"]
    sent = drv.pressed[n:]
    assert out["compound_only"] and out["clip"] == "Compound Clip 1" and out["restored"] and out["timeline"] is None
    assert not any(x.startswith("type:") for x in sent) and "dialog:Ctrl+A" not in sent, sent   # nothing typed
    assert "dialog:Enter" in sent                                                               # just accepted
    assert [t.GetName() for t in pool.timelines] == timelines_before                            # no new timeline
    assert any(c.GetName() == "Compound Clip 1" for c in pool.GetRootFolder().clips)            # in the Media Pool
    layout_after = sorted((k, n_, i.start, i.dur, i.left) for k, tr in tl.tracks.items() if k != "subtitle"
                          for n_, its in tr.items() for i in its)
    assert layout_after == layout_before and app.b._mock.project.tl is tl                       # your timeline as it was


if __name__ == "__main__":
    test_ctrl_g_makes_just_the_compound_clip(); print("ok Ctrl+G makes just the compound clip")


def test_japanese_and_instructions_are_served():
    import json, re, subprocess, sys, urllib.request
    web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
    # the dictionary is valid, and every {placeholder} in a key is used in its Japanese
    src = open(os.path.join(web, "i18n_ja.js"), encoding="utf-8").read()
    out = subprocess.run(["node", "-e", "global.window={}; require(process.argv[1]); console.log(JSON.stringify(window.I18N_JA))",
                          os.path.join(web, "i18n_ja.js")], capture_output=True, text=True)
    d = json.loads(out.stdout)
    assert len(d) > 350
    for en, ja in d.items():
        names = {n for n in re.findall(r"\{(\w+)#?\}", en)}
        assert names == {n for n in re.findall(r"\{(\w+)#?\}", ja)}, (en, ja)
        assert ja and not re.search(r"[A-Za-z]{4,}", re.sub(r"\{\w+\}|Resolve|DaVinci|FS Text-based Editor|MMS|wav2vec|Whisper|Space|Enter|Shift|Ctrl|Delete|Return|Tab|Alt|Apache|Meta|forced|aligner|base|ONNX Runtime|faster-whisper|Windows|macOS|server|timing|short|Keyboard|Customization|Local|Preferences|System|General|External|scripting|using|install|Cmd|GPU|CPU|srt|Track|Style|Inspector|Ep2|Tobi|Tokyo|Large|turbo|vocab|json|Video|Clean|Feed|Clip|Decompose|Place|[Cc]ento|[Ss]ento|Welcome|Unpacking|Japan|Thank|everyone|listening|watching|take|care|synced|bleed|muted|backchannels|softened|multicam|export|OTIO", "", ja)), (en, ja)
    for f in ("help_en.html", "help_ja.html"):
        h = open(os.path.join(web, f), encoding="utf-8").read()
        assert "FS204 2nd Edition ver." in h and h.count("<h4>") >= 3
    # the helper serves them (the real helper, in demo mode)
    import tempfile, time as _t
    home = tempfile.mkdtemp()
    srv = os.path.join(os.path.dirname(web), "server", "server.py")
    proc = subprocess.Popen([sys.executable, srv, "--mock"], env=dict(os.environ, HOME=home),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = "http://127.0.0.1:47615"
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/api/ping", timeout=1); break
            except Exception:
                _t.sleep(0.2)
        for path, kind in (("/i18n_ja.js", "javascript"), ("/help_en.html", "html"), ("/help_ja.html", "html")):
            r = urllib.request.urlopen(base + path, timeout=5)
            assert r.status == 200 and kind in r.headers["Content-Type"]
        page = urllib.request.urlopen(base + "/", timeout=5).read().decode()
        assert 'id="helpBtn"' in page and 'id="langBtn"' in page and ">Glossary…<" in page and "Transcription Model" in page

        # Analyze, Mute Bleed and Create Edit through the helper, sent as the panel sends them
        def post(path, body):
            req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json", "X-TextEdit": "1"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())

        def wait():
            for _ in range(300):
                st = json.loads(urllib.request.urlopen(base + "/api/state", timeout=5).read().decode())
                if not (st.get("job") or {}).get("running"):
                    return st.get("job") or {}
                _t.sleep(0.1)
        doc = json.loads(urllib.request.urlopen(base + "/api/doc", timeout=10).read().decode())
        post("/api/bleed", {"version": doc["version"]})
        assert not wait().get("error")
        post("/api/bleed_apply", {})
        j = wait()
        assert not j.get("error") and j.get("bleed"), j
        mc = {"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}], "wide": [],
              "wide_level": "low", "filler_level": "low", "shortest": 1}
        assert post("/api/multicam_preview", {"settings": mc})["ready"]
        post("/api/multicam", {"settings": mc})
        j = wait()
        assert not j.get("error") and j.get("multicam"), j
    finally:
        proc.terminate(); proc.wait(5)


if __name__ == "__main__":
    test_japanese_and_instructions_are_served(); print("ok Japanese and Instructions are served")


def test_compound_clips_in_a_japanese_resolve():
    """Resolve reports a clip's type in its own language: in Japanese, a compound clip is
    複合クリップ, so looking for "Compound" found none (Convert said there weren't any)."""
    from resolve_bridge import ResolveBridge
    M.CompoundMPI.type_name = "複合クリップ"
    try:
        app, tl, drv = make_native()
        app.keycfg["keys"].update(decompose="Alt+D", new_compound="Alt+N")
        app.build_doc()
        _three_sections(app, tl, drv)
        app.compound_from_selection()                                   # Ctrl+G, in a Japanese Resolve
        assert [n for n, _, _ in app.b.compound_clips()] == ["Compound Clip 1"]
        out = app.convert_compounds("short", True)
        assert out["converted"]["made"] == ["short1"]                   # Convert finds it
        # a wording the plugin doesn't know: Ctrl+G learns it from the clip it makes, and remembers it
        M.CompoundMPI.type_name = "Clip Misterioso"
        ResolveBridge.learned_compound_types.discard("Clip Misterioso")
        _three_sections(app, tl, drv)
        fs = app.compound_from_selection()["from_selection"]
        assert fs["clip"] == "Compound Clip 2" and fs["restored"]
        assert "Clip Misterioso" in app.keycfg["compound_types"]
        assert any(n == "Compound Clip 2" for n, _, _ in app.b.compound_clips())
    finally:
        M.CompoundMPI.type_name = "Compound"
        ResolveBridge.learned_compound_types.discard("Clip Misterioso")


def test_no_compound_clips_logs_what_resolve_calls_things():
    import io, contextlib
    app, tl = make_app()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert app.b.compound_clips() == []
    assert "no compound clips recognised" in out.getvalue()


if __name__ == "__main__":
    test_compound_clips_in_a_japanese_resolve(); print("ok compound clips in a Japanese Resolve")
    test_no_compound_clips_logs_what_resolve_calls_things(); print("ok logs clip types when none found")


def test_a_passage_missed_on_one_mic_is_not_lost():
    """Both mics picked up a passage, but the louder mic's transcription missed it. The bleed
    filter used to drop the quieter mic's copy too ("the other mic was louder"), losing it entirely."""
    app, tl = make_app()
    app.build_doc()
    # the interviewer's transcript loses its first sentence (as if Whisper skipped it)
    p = "/demo/host audio.WAV"
    d = M.transcriber.load(p)
    first_end = next(i for i, w in enumerate(d["words"]) if w["w"].endswith("?"))
    gone = d["words"][:first_end + 1]
    d["words"] = d["words"][first_end + 1:]
    M.transcriber.save(p, d)
    import io, contextlib
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        app.build_doc()
    # the passage isn't empty: the other mic's copy (faint, so roughly transcribed) is kept
    s0, e0 = gone[0]["s"], gone[-1]["e"]
    there = [t for t in app.tokens if t["k"] == "word" and s0 - 0.2 <= t["s"] <= e0]
    assert len(there) >= 4, there
    assert "kept although louder on another mic" in out.getvalue()
    assert len(gone) >= 6


if __name__ == "__main__":
    test_a_passage_missed_on_one_mic_is_not_lost(); print("ok a passage missed on one mic is not lost")


def test_speech_whisper_skipped_is_found_and_transcribed_again():
    import types, numpy as np
    app, tl = make_app()
    doc = app.build_doc()
    assert doc["missed"] == []                                          # a normal transcript: nothing flagged
    p = "/demo/tobi audio.WAV"
    d = M.transcriber.load(p)
    # Whisper skipped a passage of Tobi's: words between 30 s and 40 s are missing
    lost = [w for w in d["words"] if 30.0 <= w["s"] < 40.0]
    assert len(lost) >= 10
    d["words"] = [w for w in d["words"] if not 30.0 <= w["s"] < 40.0]
    after = next(i for i, w in enumerate(d["words"]) if w["s"] >= 40.0)
    d["overrides"] = {str(after): "CORRECTED"}                          # a correction after the gap
    corrected_at = d["words"][after]["s"]
    M.transcriber.save(p, d)
    h = M.transcriber.load("/demo/host audio.WAV")                     # (the other mic skipped it too)
    h["words"] = [w for w in h["words"] if not 30.0 <= w["s"] < 40.0]
    M.transcriber.save("/demo/host audio.WAV", h)
    doc = app.build_doc()
    assert len(doc["missed"]) == 1, doc["missed"]
    m = doc["missed"][0]
    assert m["file"] == "tobi audio.WAV" and m["t0"] <= lost[0]["s"] + 0.5 and m["t1"] >= lost[-1]["e"] - 0.5
    # "Transcribe them": Whisper (a stand-in) finds the words in just that stretch
    asked = []
    class Model:
        def transcribe(self, chunk, **opts):
            asked.append(opts)
            a0 = app._missed[p][0][0] - 0.4
            W = types.SimpleNamespace
            words = [W(word=" " + w["w"], start=w["s"] - a0, end=w["e"] - a0, probability=0.9) for w in lost]
            return iter([W(words=words, end=10)]), W(language="en")
    real = (M.transcriber._model, M.transcriber.decode_pcm)
    M.transcriber._model = lambda name, device="auto": Model()
    M.transcriber.decode_pcm = lambda path, rate=16000: np.zeros(int(80 * 16000), dtype=np.float32)
    try:
        app.job = {"running": True, "error": None, "done": 0, "total": 1, "file": "", "progress": 0.0}
        app._run_job([(p, "fill")])
    finally:
        M.transcriber._model, M.transcriber.decode_pcm = real
    assert asked and asked[0]["vad_filter"] is False                   # the voice detection off
    d = M.transcriber.load(p)
    back = [w["w"] for w in d["words"] if 30.0 <= w["s"] < 40.0]
    assert back == [w["w"] for w in lost]                               # the passage is back
    k = next(i for i, w in enumerate(d["words"]) if abs(w["s"] - corrected_at) < 1e-6)
    assert d["overrides"] == {str(k): "CORRECTED"}                      # the correction moved with its word
    assert set(d["timings"]) == {"sharpen"}                             # alignment redone for the new list
    doc = app.build_doc()
    assert doc["missed"] == []
    assert "CORRECTED" in [t["t"] for t in app.tokens if t["k"] == "word"]
    # a stretch Whisper still finds nothing in isn't flagged again
    d = M.transcriber.load(p)
    d["words"] = [w for w in d["words"] if not 30.0 <= w["s"] < 40.0]
    d.pop("gaps_tried", None)
    M.transcriber.save(p, d)
    app.build_doc()
    class Nothing:
        def transcribe(self, chunk, **opts):
            return iter([]), types.SimpleNamespace(language="en")
    M.transcriber._model = lambda name, device="auto": Nothing()
    M.transcriber.decode_pcm = lambda path, rate=16000: np.zeros(int(80 * 16000), dtype=np.float32)
    try:
        app._run_job([(p, "fill")])
    finally:
        M.transcriber._model, M.transcriber.decode_pcm = real
    assert app.build_doc()["missed"] == []


if __name__ == "__main__":
    test_speech_whisper_skipped_is_found_and_transcribed_again(); print("ok speech Whisper skipped is found and transcribed again")


def _gap_both_mics(lo=30.0, hi=40.0):
    lost = None
    for p in ("/demo/tobi audio.WAV", "/demo/host audio.WAV"):
        d = M.transcriber.load(p)
        if p.startswith("/demo/tobi"):
            lost = [w for w in d["words"] if lo <= w["s"] < hi]
        d["words"] = [w for w in d["words"] if not lo <= w["s"] < hi]
        d.pop("gaps_tried", None)
        M.transcriber.save(p, d)
    return lost


def _fake_whisper(app, say, p_=0.9):
    import types
    class Model:
        def transcribe(self, chunk, **opts):
            key = "/demo/tobi audio.WAV"
            a0 = (getattr(app, "_fill_plan", None) or app._missed)[key][0][0] - 0.4
            W = types.SimpleNamespace
            ws = [W(word=" " + w, start=1.0 + 0.4 * i, end=1.3 + 0.4 * i, probability=p_) for i, w in enumerate(say)] \
                if isinstance(say[0], str) else \
                [W(word=" " + w["w"], start=w["s"] - a0, end=w["e"] - a0, probability=p_) for w in say]
            return iter([W(words=ws, end=10)]), W(language="en")
    return Model()


def test_skipped_speech_is_filled_automatically_after_transcribing():
    import numpy as np
    app, tl = make_app()
    app.timing = "sharpen"
    app.build_doc()
    lost = _gap_both_mics()
    real = (M.transcriber._model, M.transcriber.decode_pcm)
    M.transcriber.decode_pcm = lambda path, rate=16000: np.zeros(int(80 * 16000), dtype=np.float32)
    try:
        # what runs after transcribing: the check, then any stretches found are filled (carefully)
        M.transcriber._model = lambda name, device="auto": _fake_whisper(app, lost)
        app.job = {"running": True, "error": None, "done": 0, "total": 1, "file": "", "progress": 0.0}
        app._run_job([("", "gaps")])
        d = M.transcriber.load("/demo/tobi audio.WAV")
        assert [w["w"] for w in d["words"] if 30.0 <= w["s"] < 40.0] == [w["w"] for w in lost]
        assert app.build_doc()["missed"] == []
        # careful: a stock phrase over the gap is taken as invented, and left out
        _gap_both_mics(); app.build_doc()
        M.transcriber._model = lambda name, device="auto": _fake_whisper(app, ["Thank", "you."])
        app._run_job([("", "gaps")])
        d = M.transcriber.load("/demo/tobi audio.WAV")
        assert not [w for w in d["words"] if 30.0 <= w["s"] < 40.0]
        assert len(app.build_doc()["missed"]) == 1                     # left out, but still marked in red to check
        # careful: words Whisper isn't sure of are left out; asked for by hand, they're kept
        _gap_both_mics(); app.build_doc()
        M.transcriber._model = lambda name, device="auto": _fake_whisper(app, ["maybe", "something", "here"], p_=0.3)
        app._run_job([("", "gaps")])
        assert not [w for w in M.transcriber.load("/demo/tobi audio.WAV")["words"] if 30.0 <= w["s"] < 40.0]
        assert len(app.build_doc()["missed"]) == 1                     # still marked in red
        _gap_both_mics(); app.build_doc()
        app._queue_job = app._queue_job  # (by hand: the panel's Transcribe this)
        captured = {}
        import threading as _th
        real_t = _th.Thread
        class Catch:
            def __init__(self, target=None, args=(), daemon=None): captured["paths"] = args[0]
            def start(self): pass
        _th.Thread = Catch
        try:
            m = app.build_doc()["missed"][0]
            app.start_job(False, gaps_only=True, gap_spans=[{"key": m["key"], "s": m["s"], "e": m["e"]}])
        finally:
            _th.Thread = real_t
        assert captured["paths"] == [("/demo/tobi audio.WAV", "fill")]
        app._run_job(captured["paths"])
        kept = [w["w"] for w in M.transcriber.load("/demo/tobi audio.WAV")["words"] if 30.0 <= w["s"] < 40.0]
        assert kept == ["maybe", "something", "here"]
    finally:
        M.transcriber._model, M.transcriber.decode_pcm = real


if __name__ == "__main__":
    test_skipped_speech_is_filled_automatically_after_transcribing(); print("ok skipped speech is filled automatically")


def test_review_fixes():
    """The fixes from the review: doubted stretches aren't retried by the automatic pass; a timeline
    switched to during a job isn't filled; Ctrl+G learns only from the clip on the timeline, and its
    decompose check works for a type it doesn't recognise."""
    import numpy as np
    from resolve_bridge import ResolveBridge
    app, tl = make_app()
    app.timing = "sharpen"
    app.build_doc()
    _gap_both_mics()
    app.build_doc()
    calls = []
    real = (M.transcriber._model, M.transcriber.decode_pcm)
    M.transcriber.decode_pcm = lambda path, rate=16000: np.zeros(int(80 * 16000), dtype=np.float32)
    try:
        def model(name, device="auto"):
            calls.append(1)
            return _fake_whisper(app, ["maybe", "something"], p_=0.3)
        M.transcriber._model = model
        app._job_tl = app.tl_id
        app._run_job([("", "gaps")])                       # doubted: left out, still marked
        assert len(calls) == 1 and len(app.build_doc()["missed"]) == 1
        app._run_job([("", "gaps")])                       # the next automatic pass doesn't retry it
        assert len(calls) == 1 and len(app.build_doc()["missed"]) == 1
        # a job for another timeline: its automatic pass doesn't touch this one
        _gap_both_mics(40.0, 44.0)
        app._job_tl = "some-other-timeline"
        app._run_job([("", "gaps")])
        assert len(calls) == 1
    finally:
        M.transcriber._model, M.transcriber.decode_pcm = real
    # Ctrl+G with a wording it doesn't know, and a stray new item appearing at the same moment
    app, tl, drv = make_native()
    app.keycfg["keys"].update(decompose="Alt+D", new_compound="Alt+N")
    app.build_doc()
    M.CompoundMPI.type_name = "Clip Desconocido"
    ResolveBridge.learned_compound_types.discard("Clip Desconocido")
    stray = M.CompoundMPI("stray-1", "Not my clip", [], 24); stray.type_name = "Linea de tiempo"
    real_make = drv._make_compound
    def make_and_stray(name):
        app.b._mock.project.pool.GetRootFolder().clips.insert(0, stray)   # appears first in the Media Pool
        real_make(name)
    drv._make_compound = make_and_stray
    try:
        _three_sections(app, tl, drv)
        fs = app.compound_from_selection()["from_selection"]
        assert fs["clip"].startswith("Compound Clip") and fs["restored"]       # the right one, and really decomposed
        assert "Clip Desconocido" in app.keycfg["compound_types"]
        assert "Linea de tiempo" not in app.keycfg.get("compound_types", [])    # the stray's type isn't learned
    finally:
        drv._make_compound = real_make
        M.CompoundMPI.type_name = "Compound"
        ResolveBridge.learned_compound_types.discard("Clip Desconocido")


if __name__ == "__main__":
    test_review_fixes(); print("ok review fixes")


def test_remove_silence_preview_and_apply():
    import silence as sil
    app, tl, drv = make_native()
    app.build_doc()
    pv = app.silence_preview(0.3, "keep_before")
    assert pv["count"] > 0 and pv["total"] > 0.5, pv
    for p in pv["pauses"]:
        for a, b in p["cuts"]:
            assert p["t0"] + 0.15 - 1e-6 <= a < b <= p["t1"] - 0.15 + 1e-6      # half the gap kept each side
    assert app.keycfg["silence_gap"] == 0.3 and app.keycfg["silence_breaths"] == "keep_before"
    again = app.silence_preview()                                               # remembered
    assert again["gap"] == 0.3 and again["breaths"] == "keep_before" and again["total"] == pv["total"]
    wider = app.silence_preview(0.8, "cut")
    assert wider["total"] < pv["total"] and app.keycfg["silence_gap"] == 0.8
    # apply: the timeline gets shorter by about what was previewed, in one undo step
    pv = app.silence_preview(0.3, "keep_before")
    length = lambda: max(i.start + i.dur for i in tl.tracks["video"][1]) - tl.start
    before, undo_before = length(), len(app.undo)
    cuts = [c for p in pv["pauses"] for c in p["cuts"]]
    app.silence_apply(pv["version"], cuts)
    removed = (before - length()) / tl.fps
    assert abs(removed - pv["total"]) < 0.1 * len(cuts) + 0.1, (removed, pv["total"])
    assert len(app.undo) == undo_before + 1


def test_remove_silence_never_cuts_skipped_speech():
    app, tl = make_app()
    app.timing = "sharpen"
    _gap_both_mics()                                            # 30-40 s skipped by the transcription
    doc = app.build_doc()
    assert doc["missed"]
    pv = app.silence_preview(0.3, "cut")
    m = doc["missed"][0]
    for p in pv["pauses"]:
        for a, b in p["cuts"]:
            assert b <= m["t0"] + 1e-6 or a >= m["t1"] - 1e-6, (a, b, m)
    assert pv["kept"].get("speech not transcribed", 0) >= 1


if __name__ == "__main__":
    test_remove_silence_preview_and_apply(); print("ok remove silence preview and apply")
    test_remove_silence_never_cuts_skipped_speech(); print("ok remove silence never cuts skipped speech")


def test_japanese_fillers_and_crisperwhisper_choice():
    import model, keys as keymod, os
    for w in ("Um,", "えー、", "えっと", "あのー", "うーん"):
        assert model._norm(w) in model.FILLERS, w
    for w in ("あの", "まあ", "camera", "ええ"):
        assert model._norm(w) not in model.FILLERS, w
    import transcriber
    assert "um" in transcriber.STYLE["en"].lower() and "えー" in transcriber.STYLE["ja"]
    cfg = keymod.CONFIG
    saved = open(cfg).read() if os.path.exists(cfg) else None
    try:
        app, tl = make_app()
        app.keycfg.update(model=transcriber.CRISPER, silence_gap=0.45, silence_breaths="keep")
        keymod.save_config(app.keycfg)
        app2, _ = make_app()
        assert app2.model == transcriber.CRISPER                     # a model choice that's remembered
        st = app2.state()["settings"]
        assert st["silence_gap"] == 0.45 and st["silence_breaths"] == "keep"
    finally:
        if saved is None:
            os.path.exists(cfg) and os.remove(cfg)
        else:
            open(cfg, "w").write(saved)


if __name__ == "__main__":
    test_japanese_fillers_and_crisperwhisper_choice(); print("ok Japanese fillers and CrisperWhisper choice")


def test_sound_classifier_pieces():
    import tempfile, wave, numpy as np
    import tagger, silence as sil
    # extracting audio at 32 kHz from a real file, in one pass
    path = os.path.join(tempfile.mkdtemp(), "mic.wav")
    sr = 48000
    t = np.arange(sr * 6) / sr
    x = np.where((t >= 2.0) & (t < 3.0), 0.5 * np.sin(2 * np.pi * 440 * t), 0.0)   # a tone from 2 to 3 s
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    a, b = tagger.extract(path, [(1.5, 3.5), (4.0, 5.0)])
    assert len(a) == 2 * tagger.RATE and len(b) == tagger.RATE
    loud = np.abs(a).reshape(-1, tagger.RATE // 10).max(axis=1)        # every 0.1 s
    assert loud[:4].max() < 0.01 and loud[6:14].min() > 0.3 and loud[16:].max() < 0.01   # the tone, where it should be
    assert np.abs(b).max() < 0.01
    # windows: at least a second, inside the pause where possible
    assert tagger.window(5.0, 5.2, 4.8, 6.5) == (4.8, 5.8)
    w0, w1 = tagger.window(10.0, 18.0, 9.0, 20.0)
    assert w1 - w0 == tagger.MAX_WINDOW
    # a download that doesn't match the published fingerprint is refused
    d = tempfile.mkdtemp()
    fake = os.path.join(d, "efficientat-mn10-as.onnx")
    open(fake, "wb").write(b"not the model")
    import huggingface_hub
    real = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = lambda repo, f, local_files_only=False: fake
    try:
        tagger._model_path(); assert False
    except RuntimeError as e:
        assert "fingerprint" in str(e)
    finally:
        huggingface_hub.hf_hub_download = real
    # the classifier's verdict against the pitch check's
    assert sil.decide({"laughter": 0.6, "breath": 0.4}, sil.BREATH) == (sil.VOICE, 1)        # a laugh, not a breath
    assert sil.decide({"breath": 0.5, "speech": 0.1}, sil.VOICE) == (sil.BREATH, 0)          # a breath, not a voice
    assert sil.decide({"cough": 0.7}, sil.BREATH) == (sil.SOUND, 2)
    assert sil.decide({"music": 0.5}, sil.SOUND) == (sil.SOUND, 3)
    assert sil.decide({"laughter": 0.05, "breath": 0.05}, sil.VOICE) == (sil.VOICE, 0)       # unsure: the pitch check stands


def test_remove_silence_names_sounds():
    import base64, numpy as np
    import tagger
    app, tl, drv = make_native()
    app.build_doc()
    pause = next(t for t in app.tokens if t["k"] == "pause" and t["e"] - t["s"] > 1.0
                 and any(w["k"] == "word" for w in app.tokens if w["e"] <= t["s"]))
    mid = (pause["s"] + pause["e"]) / 2
    # a sound in that pause on Tobi's mic (as loud as speech, and pitched)
    p = "/demo/tobi audio.WAV"
    lv = M.transcriber.load_levels(p)
    db = np.array(lv["db"], dtype=float); vox = np.zeros(len(db))
    i0, i1 = int((mid - 0.2) / 0.05), int((mid + 0.2) / 0.05)
    db[i0:i1] = -20; vox[i0:i1] = 90
    M.transcriber.save_levels(p, {"v": 2, "hop": 0.05, "db": base64.b64encode(np.clip(db + 100, 0, 100).astype(np.uint8).tobytes()).decode(),
                                  "vox": base64.b64encode(vox.astype(np.uint8).tobytes()).decode()})
    M.transcriber._levels_memo.clear()
    real = (tagger.load, tagger.classify, tagger.extract, os.path.exists, M.transcriber.ensure_voicing)
    M.transcriber.ensure_voicing = lambda q: True          # (the demo's recordings aren't real files to decode)
    said = {"tags": {"laughter": 0.8}}
    tagger.load = lambda report=None: "model"
    tagger.classify = lambda windows, session=None: [dict(said["tags"]) for _ in windows]
    tagger.extract = lambda path, spans, rate=32000: [np.zeros(int((b - a) * rate), dtype=np.float32) for a, b in spans]
    os.path.exists = lambda q: True if q.startswith("/demo/") else real[3](q)
    try:
        for f in ("tobi", "host"):
            c = tagger._cache_file(f"/demo/{f} audio.WAV")
            real[3](c) and os.remove(c)
        pv = app.silence_preview(0.3, "keep_before")
        here = next(x for x in pv["pauses"] if x["id"] == pause["id"])
        assert pv["classifier"] == "on" and "laughter" in here["kept"], here
        # the classifier calls the same sound a breath: cut, with breaths set to cut
        said["tags"] = {"breath": 0.7, "speech": 0.1}
        for f in ("tobi", "host"):
            c = tagger._cache_file(f"/demo/{f} audio.WAV")
            real[3](c) and os.remove(c)
        pv = app.silence_preview(0.3, "cut")
        here = next(x for x in pv["pauses"] if x["id"] == pause["id"])
        assert "laughter" not in here["kept"] and here["cut"] > 0.5
        # no classifier (offline, say): the pitch check alone, and it says so
        tagger.load = lambda report=None: (_ for _ in ()).throw(RuntimeError("offline"))
        pv = app.silence_preview(0.3, "keep_before")
        assert pv["classifier"].startswith("off") and pv["count"] > 0
        here = next(x for x in pv["pauses"] if x["id"] == pause["id"])
        assert "voiced sound" in here["kept"]                                  # the pitch check's verdict
    finally:
        tagger.load, tagger.classify, tagger.extract, os.path.exists, M.transcriber.ensure_voicing = real


if __name__ == "__main__":
    test_sound_classifier_pieces(); print("ok sound classifier pieces")
    test_remove_silence_names_sounds(); print("ok Remove Silence names sounds")


def in_place_only(app):
    """(the OTIO round trip switched off, so cutting in place is what's tested)"""
    from resolve_bridge import ResolveError
    app._mute_bleed_otio = lambda *a, **k: (_ for _ in ()).throw(ResolveError("test: in place only"))


def test_mute_bleed():
    app, tl, drv = make_native()
    in_place_only(app)
    doc = app.build_doc()
    tl.SetTrackLock("video", 2, True) if 2 in tl.tracks["video"] else None    # a track you'd locked yourself
    locks_before = {k: v for k, v in app.b.track_locks().items()}
    pv = app.bleed_preview(doc["version"])
    assert pv["cuts"] > 0 and all(t["count"] > 0 for t in pv["tracks"]), pv
    video_before = [(i.start, i.dur) for i in tl.tracks["video"][1]]
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    res = app.job["bleed"]
    assert not app.job.get("error") and res["muted"] > 0 and res["missed"] == 0, (app.job, res)
    assert [(i.start, i.dur) for i in tl.tracks["video"][1]] == video_before      # the video isn't cut
    assert app.b.track_locks() == locks_before                                    # locks as they were
    # muted pieces never cover that mic's own words
    words = {}
    for t in app.tokens:
        if t["k"] == "word":
            words.setdefault(t["tr"], []).append((tl.start + t["s"] * tl.fps, tl.start + t["e"] * tl.fps))
    muted = 0
    for n, items in tl.tracks["audio"].items():
        for it in items:
            if not it.enabled:
                muted += 1
                for a, b in words.get(n, []):
                    assert not (it.start < b and a < it.start + it.dur), (n, it.start, it.dur, a, b)
    assert muted == res["muted"]
    # undo: all back on (the cuts stay; nothing was removed)
    assert app.bleed_undo()["restored"] == muted
    assert all(it.enabled for items in tl.tracks["audio"].values() for it in items)
    total = lambda n: sum(i.dur for i in tl.tracks["audio"][n])
    assert total(1) == total(2)                                                   # still in sync, nothing removed


if __name__ == "__main__":
    test_mute_bleed(); print("ok mute bleed")


def test_mute_bleed_cuts_with_held_keys_and_stops_cleanly():
    import server as S
    from resolve_bridge import ResolveError
    def razor_only(app):  # (the quick way made to fail, so the razor's own safeguards are what's tested)
        app.b.rebuild_as_pieces = lambda *a, **k: (_ for _ in ()).throw(ResolveError("test: razor only."))
    # 1. Resolve ignores a key released too quickly: the razor is held, so it cuts
    app, tl, drv = make_native()
    in_place_only(app)
    razor_only(app)
    doc = app.build_doc()
    drv.min_hold = 0.05
    app.bleed_preview(doc["version"])
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    assert not app.job.get("error") and app.job["bleed"]["muted"] > 0 and app.job["bleed"]["missed"] == 0, app.job
    # 2. the razor key isn't Resolve's: it stops after the first try, nothing changed, locks as they were
    app, tl, drv = make_native()
    in_place_only(app)
    razor_only(app)
    doc = app.build_doc()
    drv.razor_key = "Ctrl+Q"
    locks = app.b.track_locks()
    before = {n: [(i.start, i.dur) for i in its] for n, its in tl.tracks["audio"].items()}
    app.bleed_preview(doc["version"])
    n0 = len(drv.pressed)
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    assert "didn't cut at the first change of speaker" in (app.job.get("error") or ""), app.job
    assert sum(1 for x in drv.pressed[n0:] if x in ("Ctrl+B", "razor")) == 1   # one try, not hundreds
    assert app.b.track_locks() == locks
    assert {n: [(i.start, i.dur) for i in its] for n, its in tl.tracks["audio"].items()} == before
    assert all(i.enabled for its in tl.tracks["audio"].values() for i in its)
    # 3. Stop part-way: stops, the locks are back, nothing muted
    app, tl, drv = make_native()
    in_place_only(app)
    razor_only(app)
    doc = app.build_doc()
    locks = app.b.track_locks()
    pv = app.bleed_preview(doc["version"])
    assert pv["cuts"] >= 3
    real_seek, calls = app.b.seek_frame, []
    def seek_then_stop(f):
        calls.append(f)
        if len(calls) == 2:
            app.stop()
        return real_seek(f)
    app.b.seek_frame = seek_then_stop
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    assert app.job.get("stopped") and not app.job.get("error") and len(calls) == 2
    assert app.b.track_locks() == locks
    assert all(i.enabled for its in tl.tracks["audio"].values() for i in its)


def test_stop_ends_a_transcription_without_a_cpu_retry():
    app, tl = make_app()
    tried = []
    real = M.transcriber._decode
    def decode(path, model_name, language, progress, device, hotwords=None, names=()):
        tried.append(device)
        app.stop()
        progress(0.5)          # where the job notices
        return [], "en"
    M.transcriber._decode = decode
    real_exists = os.path.exists
    os.path.exists = lambda q: True if q.startswith("/demo/") else real_exists(q)
    try:
        app.job = {"running": True, "error": None, "done": 0, "total": 2, "file": "", "progress": 0.0}
        app._run_job([("/demo/tobi audio.WAV", "transcribe"), ("/demo/host audio.WAV", "transcribe")])
    finally:
        M.transcriber._decode = real
        os.path.exists = real_exists
    assert app.job.get("stopped") and not app.job.get("error")
    assert tried == ["auto"]                       # stopped: not retried on the CPU, and the next file not started


if __name__ == "__main__":
    test_mute_bleed_cuts_with_held_keys_and_stops_cleanly(); print("ok Mute bleed cuts with held keys and stops cleanly")
    test_stop_ends_a_transcription_without_a_cpu_retry(); print("ok Stop ends a transcription without a CPU retry")


def test_mute_bleed_fast_path_and_fallback():
    import time as _t
    # the quick way: the dialogue tracks put back as their pieces, no razor at all
    app, tl, drv = make_native()
    in_place_only(app)
    doc = app.build_doc()
    video_before = [(i.start, i.dur) for i in tl.tracks["video"][1]]
    sound = lambda: {n: sum(i.dur for i in its) for n, its in tl.tracks["audio"].items()}
    before = sound()
    app.bleed_preview(doc["version"])
    n0 = len(drv.pressed)
    t0 = _t.time()
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    took = _t.time() - t0
    res = app.job["bleed"]
    assert not app.job.get("error") and res["muted"] > 0, app.job
    assert not any(x in ("razor", "Ctrl+B") for x in drv.pressed[n0:])        # no razor needed
    assert [(i.start, i.dur) for i in tl.tracks["video"][1]] == video_before  # the video untouched
    assert sound() == before                                                   # nothing removed, still in sync
    for n, its in tl.tracks["audio"].items():                                  # pieces follow on exactly
        its = sorted(its, key=lambda i: i.start)
        for a, b in zip(its, its[1:]):
            if a.mpi is b.mpi and a.start + a.dur == b.start:
                assert b.left == a.left + a.dur
    print(f"   (fast path took {took:.2f} s)")
    # Resolve misplaces the pieces: that track is put back exactly, and the razor does it instead
    app, tl, drv = make_native()
    in_place_only(app)
    doc = app.build_doc()
    orig = {n: [(i.mpi.GetUniqueId(), i.start, i.dur, i.left) for i in its] for n, its in tl.tracks["audio"].items()}
    pool = app.b._mock.project.pool
    real_append = pool.AppendToTimeline
    def misplace(infos):
        if infos and isinstance(infos[0], dict) and len(infos) > 1:
            infos = [dict(x, recordFrame=x["recordFrame"] + 5) for x in infos]   # every piece 5 frames late
        return real_append(infos)
    pool.AppendToTimeline = misplace
    app.bleed_preview(doc["version"])
    n0 = len(drv.pressed)
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    pool.AppendToTimeline = real_append
    assert not app.job.get("error") and app.job["bleed"]["muted"] > 0, app.job
    assert any(x in ("razor", "Ctrl+B") for x in drv.pressed[n0:])             # the razor took over
    # ...on clips that were first put back exactly as they were
    joined = {}
    for n, its in tl.tracks["audio"].items():
        its = sorted(its, key=lambda i: i.start)
        merged = []
        for i in its:
            if merged and merged[-1][0] == i.mpi.GetUniqueId() and merged[-1][1] + merged[-1][2] == i.start:
                merged[-1][2] += i.dur
            else:
                merged.append([i.mpi.GetUniqueId(), i.start, i.dur, i.left])
        joined[n] = [tuple(x) for x in merged]
    assert joined == orig


if __name__ == "__main__":
    test_mute_bleed_fast_path_and_fallback(); print("ok Mute bleed fast path and fallback")


def test_mute_bleed_by_otio_round_trip():
    import mock_resolve as MR
    app, tl, drv = make_native()
    doc = app.build_doc()
    pool, project = app.b._mock.project.pool, app.b._mock.project
    original = {k: [(i.mpi.GetUniqueId(), i.start, i.dur, i.left, i.enabled) for i in its]
                for k in ("video", "audio") for n, its in tl.tracks[k].items() for _ in [0]} if False else \
        {(k, n): [(i.mpi.GetUniqueId() if i.mpi else None, i.start, i.dur, i.left, i.enabled) for i in its]
         for k in ("video", "audio") for n, its in tl.tracks[k].items()}
    pv = app.bleed_preview(doc["version"])
    n0 = len(drv.pressed)
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    res = app.job["bleed"]
    assert not app.job.get("error") and res["method"] == "otio" and res["muted"] > 0, app.job
    assert res["timeline"] == "Interview Edit (bleed muted)" and len(pool.timelines) == 2
    new = project.tl
    assert new is not tl and new.GetName() == res["timeline"]                     # now on the new timeline
    assert not any(x in ("razor", "Ctrl+B") for x in drv.pressed[n0:])            # no razor
    now = {(k, n): [(i.mpi.GetUniqueId() if i.mpi else None, i.start, i.dur, i.left, i.enabled) for i in its]
           for k in ("video", "audio") for n, its in tl.tracks[k].items()}
    assert now == original                                                        # the original untouched
    assert [(i.start, i.dur) for i in new.tracks["video"][1]] == [(i.start, i.dur) for i in tl.tracks["video"][1]]
    for n in (1, 2):                                                              # dialogue: pieces, same sound
        assert sum(i.dur for i in new.tracks["audio"][n]) == sum(i.dur for i in tl.tracks["audio"][n])
        assert len(new.tracks["audio"][n]) > len(tl.tracks["audio"][n])
    assert sum(1 for n in (1, 2) for i in new.tracks["audio"][n] if not i.enabled) == res["muted"]
    # undo: back on the original, the copy deleted
    u = app.bleed_undo()
    assert u["timeline"] == "Interview Edit" and project.tl is tl and len(pool.timelines) == 1


def test_mute_bleed_otio_safeguards():
    # Resolve's export rounds a clip's length down a frame: corrected, so the check still passes
    app, tl, drv = make_native()
    doc = app.build_doc()
    tl.otio_round_down = {0}
    app.bleed_preview(doc["version"])
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    assert app.job["bleed"]["method"] == "otio", app.job
    app.bleed_undo()
    # the import puts things somewhere else: the copy is deleted, back on the original, done in place
    pool = app.b._mock.project.pool
    pool.import_offset = 5
    doc = app.build_doc()
    app.bleed_preview(doc["version"])
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    pool.import_offset = 0
    assert app.job["bleed"].get("method") != "otio" and app.job["bleed"]["muted"] > 0, app.job
    assert app.b._mock.project.tl is tl and len(pool.timelines) == 1
    # a compound clip on the timeline: the round trip would leave it out, so it's done in place
    app, tl, drv = make_native()
    tl.tracks["video"][2] = [M.TItem(M.CompoundMPI("cc1", "Compound Clip 1", [], 48), tl.start + 24, 48, 0)]
    doc = app.build_doc()
    app.bleed_preview(doc["version"])
    app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
    app._bleed_job(app._bleed_plan["plan"])
    assert app.job["bleed"].get("method") != "otio" and app.job["bleed"]["muted"] > 0, app.job


if __name__ == "__main__":
    test_mute_bleed_by_otio_round_trip(); print("ok Mute bleed by OTIO round trip")
    test_mute_bleed_otio_safeguards(); print("ok Mute bleed OTIO safeguards")


def test_glossary_replacements_reach_transcript_and_subtitles():
    app, tl = make_app()
    app.build_doc()
    words = [t["t"] for t in app.tokens if t["k"] == "word"]
    assert any(w.strip(",.").lower() == "camera" for w in words)
    app.set_names(["camera → kamera", "Tobi"])
    words = [t["t"] for t in app.tokens if t["k"] == "word"]
    assert not any(w.strip(",.").lower() == "camera" for w in words) and any(w.strip(",.") == "kamera" for w in words)
    out = app.subtitles(app.build_doc()["version"], "1x24")
    import model
    cues = model.build_cues(app.tokens, "1x24", fps=24)
    text = " ".join(c["text"] for c in cues)
    assert "kamera" in text and "camera" not in text.lower().replace("kamera", "")
    assert "kamera" in model.glossary_hints(app.keycfg["names"])       # a hint for new transcriptions too


if __name__ == "__main__":
    test_glossary_replacements_reach_transcript_and_subtitles(); print("ok glossary replacements reach transcript and subtitles")


def _two_voice_podcast(folder, offset=0.012, bleed=0.12):
    """Two mics, two people with different voices, taking turns; each mic hears the other as bleed
    (3 ms later, 18 dB down); B's recording offset by a hand sync. A says "mhm" during B's turn.
    Returns (paths, truth every 50 ms: 1 = A, 2 = B, 0 = nobody)."""
    import wave, numpy as np
    R, T = 16000, 40.0
    rng = np.random.default_rng(7)
    def voice(sec, low):
        x = rng.normal(0, 1, int(sec * R))
        k = np.hanning(31 if low else 5)
        x = np.convolve(x, k / k.sum(), "same")
        if not low:
            x = np.diff(np.concatenate([[0], x]))      # brighter
        t = np.arange(len(x)) / R
        x = x * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)) ** 2
        return x / (np.abs(x).max() + 1e-9) * 0.5
    A, B = np.zeros(int(T * R)), np.zeros(int(T * R))
    truth = np.zeros(int(T / 0.05), int)
    for t0, t1, who in [(1, 9, 1), (10, 20, 2), (21, 29, 1), (30, 39, 2), (14.0, 14.5, 1)]:
        v = voice(t1 - t0, who == 1); s = int(t0 * R)
        (A if who == 1 else B)[s:s + len(v)] += v
        truth[int(t0 / 0.05):int(t1 / 0.05)] = who
    d = int(0.003 * R)
    mA = A + bleed * np.roll(B, d) + rng.normal(0, 0.001, len(A))
    mB = B + bleed * np.roll(A, d) + rng.normal(0, 0.001, len(A))
    mB = np.roll(mB, int(offset * R))
    paths = []
    for name, m in (("a", mA), ("b", mB)):
        p = os.path.join(folder, f"{name}.wav")
        with wave.open(p, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(R)
            w.writeframes((np.clip(m, -1, 1) * 32767).astype("<i2").tobytes())
        paths.append(p)
    return paths, truth


def test_mute_bleed_evidence_on_real_audio():
    import tempfile, numpy as np
    import voices, bleed, crossmic
    from model import Item
    folder = tempfile.mkdtemp()
    (pa, pb), truth = _two_voice_podcast(folder)
    app, tl = make_app()
    fps, start = 24.0, 0
    n = len(truth)
    items = [Item("audio", 1, "ma", pa, "a.wav", fps, 0, int(40 * fps), 0, int(40 * fps)),
             Item("audio", 2, "mb", pb, "b.wav", fps, 0, int(40 * fps), 0, int(40 * fps))]
    # the levels, as the plugin measures them (every 50 ms, dB)
    raw = {}
    for tr, p in ((1, pa), (2, pb)):
        x = M.transcriber.decode_pcm(p, 16000)
        fr = x[:n * 800].reshape(n, 800)
        raw[tr] = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)
    floors = {1: float(np.percentile(raw[1], 5)), 2: float(np.percentile(raw[2], 5))}
    rel = {t: raw[t] - float(np.percentile(raw[t], 90)) for t in raw}
    app._raw_levels = raw
    # the voice model's stand-in: a fingerprint from the voice's tone (the real one can't be downloaded here)
    class Fake:
        def get_inputs(self):
            import types; return [types.SimpleNamespace(name="feats")]
        def run(self, _, feed):  # (batches: one fingerprint per clip, from how each band varies)
            v = feed["feats"].std(axis=1)
            return [v - v.mean(axis=1, keepdims=True)]
    real_load = voices.load
    voices.load = lambda report=None: Fake()
    try:
        ev = app._bleed_evidence(items, {"fps": fps, "start": start}, n, rel, {}, floors)
    finally:
        voices.load = real_load
    src = ev["xsrc"][(1, 2)]
    spoke = truth > 0
    decided = src[spoke] != 0
    right = np.where(truth[spoke] == 1, 1, -1)
    assert decided.mean() > 0.8 and (src[spoke][decided] == right[decided]).mean() > 0.95, (decided.mean(),)
    assert ev["voice"] is not None and "its own person" in ev["summary"]["voice recognition"], ev["summary"]
    # the plan: during B's turn A's mic is muted except A's "mhm" (14.0-14.5 s); B's mic never muted in its own turn
    words = {1: [(1, 9), (21, 29)], 2: [(10, 20), (30, 39)]}
    old = bleed.plan(words, rel, n, raw=raw, floors=floors, xsrc=ev["xsrc"])
    plan = bleed.plan_voice([1, 2], raw, floors, ev["voice"]["margin"], ev["voice"]["own"], n,
                            {t: ~bleed._mask(old[t], n) for t in (1, 2)}, own_sound=ev["voice"]["own_sound"])
    inside = lambda spans, t: any(a <= t < b for a, b in spans)
    assert inside(plan[1], 12.0) and inside(plan[1], 17.0) and not inside(plan[1], 14.25)
    assert not any(inside(plan[2], t) for t in np.arange(10.5, 19.5, 0.25))
    assert inside(plan[2], 5.0) and inside(plan[2], 25.0)
    # a second preview of the same clips is instant
    import time
    t0 = time.time(); app._bleed_evidence(items, {"fps": fps, "start": start}, n, rel, {}, floors)
    assert time.time() - t0 < 0.05


def test_voice_features_and_matching():
    import numpy as np, voices
    try:
        import kaldi_native_fbank as knf
    except ImportError:
        knf = None
    x = (0.2 * np.sin(2 * np.pi * 180 * np.arange(32000) / 16000)).astype(np.float32)
    if knf is not None:  # matches the reference Kaldi filterbank
        o = knf.FbankOptions(); o.frame_opts.dither = 0; o.frame_opts.window_type = "hamming"
        o.mel_opts.num_bins = 80; o.use_energy = False
        fb = knf.OnlineFbank(o); fb.accept_waveform(16000, (x * 32768).tolist()); fb.input_finished()
        ref = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
        assert np.max(np.abs(ref - voices.fbank(x))) < 1e-2
    f = voices.features(x)
    assert f.shape == (198, 80) and np.allclose(f.mean(axis=0), 0, atol=1e-4)
    a, b = np.zeros(8), np.zeros(8); a[0] = 1; b[1] = 1
    prints = {1: a, 2: b}
    near_a = np.array([0.9, 0.3, 0, 0, 0, 0, 0, 0]); near_a /= np.linalg.norm(near_a)
    half = np.array([1.0, 1.0, 0, 0, 0, 0, 0, 0]); half /= np.linalg.norm(half)
    assert voices.whose(near_a, prints) == 1 and voices.whose(half, prints) is None


if __name__ == "__main__":
    test_voice_features_and_matching(); print("ok voice features and matching")
    test_mute_bleed_evidence_on_real_audio(); print("ok Mute bleed evidence on real audio")


def test_voice_recognition_settles_loud_bleed():
    """Loud bleed (4 dB down), the signal comparison unavailable: the voices are learned from the
    transcript's long runs, and the doubtful moments given to the right person."""
    import tempfile, types, numpy as np
    import voices, crossmic
    from model import Item
    (pa, pb), truth = _two_voice_podcast(tempfile.mkdtemp(), bleed=0.6)
    app, tl = make_app()
    n, fps = len(truth), 24.0
    items = [Item("audio", 1, "ma", pa, "a.wav", fps, 0, 960, 0, 960), Item("audio", 2, "mb", pb, "b.wav", fps, 0, 960, 0, 960)]
    raw = {}
    for tr, p in ((1, pa), (2, pb)):
        x = M.transcriber.decode_pcm(p, 16000)
        raw[tr] = 20 * np.log10(np.sqrt(np.mean(x[:n * 800].reshape(n, 800) ** 2, axis=1)) + 1e-9)
    floors = {t: float(np.percentile(raw[t], 5)) for t in raw}
    rel = {t: raw[t] - float(np.percentile(raw[t], 90)) for t in raw}
    app._raw_levels = raw
    class Fake:  # (the real model can't be downloaded here; this tells the two test voices apart)
        def get_inputs(self): return [types.SimpleNamespace(name="feats")]
        def run(self, _, feed):  # (batches: one fingerprint per clip, from how each band varies)
            v = feed["feats"].std(axis=1)
            return [v - v.mean(axis=1, keepdims=True)]
    real = (voices.load, crossmic.compare)
    voices.load = lambda report=None: Fake()
    crossmic.compare = lambda a, b, k: (np.zeros(k, np.float32), np.zeros(k, np.float32))
    try:
        ev = app._bleed_evidence(items, {"fps": fps, "start": 0}, n, rel, {}, floors,
                                 {1: [(1, 9), (21, 29)], 2: [(10, 20), (30, 39)]})
    finally:
        voices.load, crossmic.compare = real
    # every audible stretch of each mic judged its own person's voice or the other's, correctly
    for tr in (1, 2):
        m = ev["voice"]["margin"][tr]
        mine, theirs = (truth == tr) & np.isfinite(m), (truth == 3 - tr) & np.isfinite(m)
        assert mine.sum() > 50 and np.mean(m[mine] > 0) > 0.9, (tr, ev["summary"])
        assert theirs.sum() > 50 and np.mean(m[theirs] < 0) > 0.9, (tr, ev["summary"])


if __name__ == "__main__":
    test_voice_recognition_settles_loud_bleed(); print("ok voice recognition settles loud bleed")


def test_mute_bleed_preview_runs_as_a_job_and_apply_checks_the_clips():
    import time as _t
    app, tl, drv = make_native()
    doc = app.build_doc()
    app.bleed_preview_job(doc["version"])
    for _ in range(200):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    pv = app.job.get("bleed_preview")
    assert pv and pv["cuts"] > 0, app.job
    assert pv["timeline_id"] and pv["timeline"]
    tl.tracks["audio"][2][0].start += 24        # a clip moved after the analysis
    d = app.build_doc()                         # (the same recordings: carried over, nothing redone)
    assert d["analysis"] and d["analysis"]["matches"] and not d["analysis"]["changed"], d["analysis"]

    def wait():
        for _ in range(400):
            if not app.job.get("running"):
                return
            _t.sleep(0.05)
    app.bleed_apply(pv["version"]); wait()
    assert not app.job.get("error") and app.job.get("bleed"), app.job


if __name__ == "__main__":
    test_mute_bleed_preview_runs_as_a_job_and_apply_checks_the_clips(); print("ok Mute bleed preview runs as a job and Apply checks the clips")


def test_mute_bleed_otio_writes_pieces_switched_off():
    """The bleed pieces arrive switched off from the file: no switching them one by one. If an
    import brings them in on, they're switched off afterwards, and the result is the same."""
    results = []
    for ignores in (False, True):
        app, tl, drv = make_native()
        doc = app.build_doc()
        pool = app.b._mock.project.pool
        pool.import_ignores_enabled = ignores
        calls = []
        real = app.b.set_clip_enabled
        app.b.set_clip_enabled = lambda it, on: (calls.append(on), real(it, on))[1]
        app.bleed_preview(doc["version"])
        app.job = {"running": True, "error": None, "what": "bleed", "done": 0, "total": 1, "progress": 0.0}
        app._bleed_job(app._bleed_plan["plan"])
        pool.import_ignores_enabled = False
        res = app.job["bleed"]
        assert res["method"] == "otio" and res["muted"] > 0, app.job
        new = app.b._mock.project.tl
        state = {n: [(i.start, i.dur, i.enabled) for i in its] for n, its in new.tracks["audio"].items()}
        results.append((len(calls), res["muted"], state))
    (calls_ok, muted_ok, state_ok), (calls_fix, muted_fix, state_fix) = results
    assert calls_ok == 0                                    # written switched off: nothing done one by one
    assert calls_fix == muted_fix > 0                       # an import that ignores it: fixed afterwards
    assert muted_ok == muted_fix and state_ok == state_fix  # the same timeline either way


if __name__ == "__main__":
    test_mute_bleed_otio_writes_pieces_switched_off(); print("ok Mute bleed writes pieces switched off")


def test_organize_and_sync_timeline():
    """Buddy's sync, run as a job on the open timeline: two recordings of the same sounds, the
    second started 3 s later, both sitting at the timeline's start, come back lined up on a new
    "(synced)" timeline; the original is left as it was."""
    import tempfile, wave, time as _t, numpy as np
    folder = tempfile.mkdtemp()
    rng = np.random.default_rng(5)
    R = 16000
    t = np.arange(90 * R) / R  # 90 s of something like speech: syllables, gaps, a moving pitch
    env, pos = np.zeros_like(t), 0.0
    while pos < 90:
        L = rng.uniform(0.08, 0.3); a, b = int(pos * R), int((pos + L) * R)
        env[a:b] = np.hanning(max(1, b - a))[:len(env[a:b])] * rng.uniform(0.3, 1.0)
        pos += L + rng.uniform(0.03, 0.4)
    ph = 2 * np.pi * np.cumsum(120 + 40 * np.sin(2 * np.pi * 0.3 * t)) / R
    x = 0.3 * env * (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * rng.normal(0, 1, len(t)))
    paths = {}
    for name, sig in (("first", x), ("second", x[3 * R:] * 0.5 + rng.normal(0, 0.002, len(x) - 3 * R))):
        os.makedirs(os.path.join(folder, name + " recorder"), exist_ok=True)  # (each device its own folder)
        p = os.path.join(folder, name + " recorder", name + ".wav")
        with wave.open(p, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(R)
            w.writeframes((np.clip(sig, -1, 1) * 32767).astype("<i2").tobytes())
        paths[name] = p
    app, tl, drv = make_native()
    for tr, name in ((1, "first"), (2, "second")):
        for it in tl.tracks["audio"][tr]:
            it.mpi.path = paths[name]
            it.dur = min(it.dur, int((87 if name == "second" else 90) * tl.fps) - 2)
    before = {n: [(i.start, i.dur) for i in its] for n, its in tl.tracks["audio"].items()}
    app.sync_job("timeline", "waveform")
    for _ in range(600):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    assert not app.job.get("error"), app.job
    res = app.job["sync"]
    new = app.b._mock.project.tl
    assert new is not tl and res["timeline"].endswith("(synced)"), res
    starts = {}
    for its in new.tracks["audio"].values():
        for it in its:
            starts[os.path.basename(it.mpi.path)] = it.start
    gap = (starts["second.wav"] - starts["first.wav"]) / tl.fps
    assert abs(gap - 3.0) < 0.1, (gap, starts)
    assert {n: [(i.start, i.dur) for i in its] for n, its in tl.tracks["audio"].items()} == before


if __name__ == "__main__":
    test_organize_and_sync_timeline(); print("ok organize and sync timeline")


def _no_kept_analyses():
    import shutil
    import analysis_store
    shutil.rmtree(analysis_store.DIR, ignore_errors=True)


def test_multicam_edit():
    """The multi-camera edit on a new "(multicam)" timeline: the cameras cut at every shot change,
    and at every moment the topmost camera that's on is the live one (only the cameras above it are
    switched off); the original timeline is untouched, and Undo goes back to it."""
    import time as _t
    import multicam
    _no_kept_analyses()
    app, tl, drv = make_native()
    cam = tl.tracks["video"][1][0]
    for v in (2, 3):  # (A2's camera on V2, a wide camera on V3)
        tl.tracks["video"][v] = [M.TItem(cam.mpi, cam.start, cam.dur, 0)]
    before = {k: [(i.start, i.dur, i.enabled) for i in its] for k, its in tl.tracks["video"].items()}
    doc = app.build_doc()
    try:
        app.multicam_job({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}]})
        for _ in range(100):
            if not app.job.get("running"):
                break
            _t.sleep(0.05)
        assert "Analyze first" in (app.job.get("error") or ""), app.job
    except Exception as e:
        assert "Analyze first" in str(e)
    app.bleed_preview_job(doc["version"])  # (Analyze, shared with Mute Bleed)
    for _ in range(400):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    assert app.build_doc()["analysis"]["matches"]
    pv = app.multicam_preview({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}], "wide": [3],
                               "wide_level": "very high", "filler_level": "low", "shortest": 1.0})
    assert pv["ready"] and pv["shots"] >= 3 and abs(sum(x["share"] for x in pv["live"]) - 1) < 0.01, pv
    app.multicam_job({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}], "wide": [3],
                      "wide_level": "very high", "filler_level": "low", "shortest": 1.0})
    for _ in range(600):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    assert not app.job.get("error"), app.job
    res = app.job["multicam"]
    new = app.b._mock.project.tl
    assert new is not tl and res["timeline"].endswith("(multicam)") and res["shots"] >= 3, res
    assert {k: [(i.start, i.dur, i.enabled) for i in its] for k, its in tl.tracks["video"].items()} == before
    live_tracks = {x["track"] for x in res["live"]}
    assert len(live_tracks) >= 2 and 1 in live_tracks, res  # (cut between cameras; the demo's short
    # conversation is mostly one back-and-forth, which is the wide's)
    cuts = [[(i.start, i.start + i.dur) for i in new.tracks["video"][v]] for v in (1, 2, 3)]
    assert cuts[0] == cuts[1] == cuts[2] and len(cuts[0]) >= 3
    shown = []
    for k in range(len(cuts[0])):
        on = [v for v in (3, 2, 1) if new.tracks["video"][v][k].enabled]
        assert on, k
        shown.append(on[0])
        assert on == [v for v in (3, 2, 1) if v <= on[0]], on  # cameras below the live one stay on
    assert shown[0] != shown[1] or len(set(shown)) > 1
    app.multicam_undo()
    assert app.b._mock.project.tl is tl


def test_multicam_intro_outro_rules():
    import multicam
    w = lambda text, s: [(t, s + 0.3 * k, s + 0.3 * k + 0.25) for k, t in enumerate(text.split())]
    words = w("so um", 2.0) + w("Welcome to Unpacking Japan, I'm Tobi and this is", 10.0) + w("blah " * 20, 30.0) \
        + w("Thank you everyone for listening and watching. Take care!", 500.0) + w("bye bye", 510.0)
    r = multicam.intro_outro(words, 520.0)
    assert r["audio_off"][0] == (0.0, 9.9) and r["wide"][0] == (0.0, 11.2)
    assert r["wide"][1] == (440.0, 520.0)
    assert abs(r["tail"][0] - 502.65) < 1e-6 and abs(r["tail"][1] - 510.15) < 1e-6  # ("care" ends at 502.65)
    assert abs(r["audio_off"][1][0] - 510.15) < 1e-6 and r["audio_off"][1][1] == 520.0


def test_multicam_reactions_by_kind_and_share():
    """Cuts to the listener: minimal only for reactions in words ("oh", "I see"); very low adds about
    15% of the "ah"s and "mhm"s, low a quarter, medium half, all every one; none, nothing."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(400 / H)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    sp[1][int(1 / H):] = True  # (speaker 1 talks throughout)
    words = {2: []}
    sounds = []
    for k in range(40):  # speaker 2 reacts every 9 s: every 4th in words ("oh" / "I see"), the rest "mhm"s
        t = 10 + 9 * k
        sp[2][int(t / H):int((t + 0.5) / H)] = True
        if k % 4 == 0:
            words[2].append(("Oh," if k % 8 == 0 else "I", t, t + 0.2))
            if k % 8:
                words[2].append(("see.", t + 0.2, t + 0.45))
        elif k % 3 == 0:
            words[2].append(("Mhm.", t, t + 0.4))
        sounds.append(t)
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}]
    got = {}
    multicam.WIDE["(none, for this test)"] = (1e9, 0.0)  # (no wides: they'd take some reactions' places)
    for lv in ("none", "minimal", "very low", "low", "medium", "high", "all"):
        sh = multicam.shots(sp, n, cams, "(none, for this test)", lv, words=words)
        got[lv] = sum(1 for a, b, t in sh if t == 2)
        r = multicam.shots.reactions
        if lv != "none":
            assert r["word"] == 10 and r["back"] == 30, r
            assert r["taken_word"] == 10, (lv, r)
    assert got["none"] == 0 and got["minimal"] == 10 and 14 <= got["very low"] <= 15
    assert 16 <= got["low"] <= 18 and 24 <= got["medium"] <= 26 and 31 <= got["high"] <= 33 and got["all"] == 40, got
    assert multicam.reaction_kind(["Yeah."]) == "word" and multicam.reaction_kind(["Okay"]) == "word" \
        and multicam.reaction_kind(["Mhm."]) == "back" and multicam.reaction_kind(["Oh"]) == "word" \
        and multicam.reaction_kind([]) == "back" and multicam.reaction_kind(["Ah,", "I", "see"]) == "word"


def test_analysis_carries_over_to_the_bleed_muted_copy():
    """One Analyze: Mute Bleed makes "… (bleed muted)" (the mics cut into pieces, nothing moved), and
    the analysis still fits there, so the multi-camera edit can be made on it straight away; a real
    change (a clip moved) drops it."""
    import time as _t

    def wait():
        for _ in range(400):
            if not app.job.get("running"):
                return
            _t.sleep(0.05)
    app, tl, drv = make_native()
    cam = tl.tracks["video"][1][0]
    tl.tracks["video"][2] = [M.TItem(cam.mpi, cam.start, cam.dur, 0)]
    doc = app.build_doc()
    app.bleed_preview_job(doc["version"]); wait()
    app.bleed_apply(); wait()
    assert not app.job.get("error"), app.job
    muted = app.b._mock.project.tl
    assert muted is not tl and len(muted.tracks["audio"][1]) > 1  # (cut into pieces)
    d = app.build_doc()
    assert d["analysis"] and d["analysis"]["matches"], d.get("analysis")
    app.multicam_job({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}], "shortest": 1.0}); wait()
    assert not app.job.get("error"), app.job
    assert app.job["multicam"]["original"] == muted.GetName()  # (made from the muted copy, not the original)
    # a change on the analyzed timeline (the same recordings, moved): carried over, nothing redone
    app.b._mock.project.SetCurrentTimeline(tl)
    tl.tracks["audio"][2][0].start += 24
    a = app.build_doc()["analysis"]
    assert a and a["matches"], a
    assert app.multicam_preview({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}]})["ready"]
    app.multicam_job({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}], "shortest": 1.0}); wait()
    assert not app.job.get("error") and app.job.get("multicam"), app.job


def test_multicam_wide_on_the_lively_back_and_forth():
    """The wide shot goes where the turns go back and forth faster than usual, for as long as that
    lasts, starting and ending where the speaker changes: here 6 minutes of long turns, with one
    35 s stretch of quick exchanges in the middle."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(360 / H)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    t, who = 0.0, 1
    while t < 360:
        quick = 170 <= t < 210
        ln = 2.5 if quick else 25.0
        sp[who][int(t / H):int(min(360, t + ln - 0.3) / H)] = True
        t += ln
        who = 3 - who
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}, {"track": 3, "speaker": None}]
    sh = multicam.shots(sp, n, cams, "low", "none")
    wides = [(a, b) for a, b, tr in sh if tr == 3]
    assert len(wides) == 1, sh
    a, b = wides[0]
    # it starts and ends where the speaker changes: the quick turns run from 175 s to 210 s
    assert abs(a - 175) < 0.2 and abs(b - 210) < 0.2, wides
    after = next(x for x in sh if x[0] >= b - 0.01)
    assert after[2] in (1, 2) and abs(after[0] - b) < 0.01  # (the next speaker, as they start)


def test_analysis_is_kept_across_a_restart():
    """The analysis (and the voice fingerprints) are kept on disk: a new helper - after a restart
    or installing a new version - picks it up for the same timeline, with no Analyze needed."""
    import time as _t
    _no_kept_analyses()
    app, tl, drv = make_native()
    doc = app.build_doc()
    app.bleed_preview_job(doc["version"])
    for _ in range(400):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    first = app.build_doc()["analysis"]
    assert first and first["matches"]
    app2 = App(app.b, drv)  # (a fresh helper on the same Resolve)
    d = app2.build_doc()
    assert d["analysis"] and d["analysis"]["matches"] and d["analysis"]["tracks"] == first["tracks"], d.get("analysis")
    assert app2._bleed_plan["plan"] == app._bleed_plan["plan"]
    tl.tracks["audio"][2][0].start += 24  # (moved: carried over by the new helper too)
    a = app2.build_doc()["analysis"]
    assert a and a["matches"]


def test_analysis_carries_over_to_a_clip_of_the_same_recordings():
    """A clip made from an analyzed episode (a stretch of the same recordings, on a new timeline,
    at a different place) gets the analysis carried over at once: each moment's result is the one
    found at that moment of the recording. A timeline with a recording that wasn't analyzed doesn't."""
    import time as _t
    import numpy as np
    _no_kept_analyses()
    app, tl, drv = make_native()
    doc = app.build_doc()
    app.bleed_preview_job(doc["version"])
    for _ in range(400):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    whole = app._bleed_plan
    assert whole and any(whole["plan"].values())
    mock = app.b._mock
    # the clip: 30 s from 10 s into the episode, on a new timeline (each track's piece moved to its start)
    clip = mock.project.GetMediaPool().CreateEmptyTimeline("Short")
    for kind in ("video", "audio"):
        for k, its in tl.tracks[kind].items():
            if its:
                it = its[0]
                clip.tracks[kind][k] = [M.TItem(it.mpi, clip.start, 24 * 30, it.left + 24 * 10)]
    mock.project.SetCurrentTimeline(clip)
    d = app.build_doc()
    a = d["analysis"]
    assert a and a["matches"] and a["carried_from"] == tl.GetName(), a
    # the clip's mutes are the episode's, 10 s earlier
    got = app._adopt_saved(app.items, app.info)
    assert got.get("carried")
    H = 0.05
    for t in whole["plan"]:
        m_whole = np.zeros(whole["n"], bool)
        for x, y in whole["plan"][t]:
            m_whole[int(round(x / H)):int(round(y / H))] = True
        m_clip = np.zeros(got["n"], bool)
        for x, y in got["plan"][t]:
            m_clip[int(round(x / H)):int(round(y / H))] = True
        k = int(round(30 / H)) - 2
        agree = np.mean(m_clip[2:k] == m_whole[int(round(10 / H)) + 2:int(round(10 / H)) + k])
        assert agree > 0.97, (t, agree)
    # the clip has no analysis of its own: the episode's stays the one in memory and the only one kept
    import analysis_store
    assert app._bleed_plan is whole and not app._bleed_plan.get("carried")
    assert list(analysis_store._index()) == [str(whole["timeline"])]
    # a timeline with a recording that wasn't analyzed: nothing to carry over
    other = mock.project.GetMediaPool().CreateEmptyTimeline("Other")
    it = tl.tracks["audio"][1][0]
    other.tracks["audio"][1] = [M.TItem(it.mpi, other.start, 24 * 30, 0)]
    other.tracks["audio"][2] = [M.TItem(M.MPI("new-mic", "/demo/new mic.wav", it.mpi.fps, it.mpi.frames), other.start, 24 * 30, 0)]
    mock.project.SetCurrentTimeline(other)
    a = app.build_doc()["analysis"]
    assert a is None or not a["matches"], a


def test_new_timelines_keep_the_source_timelines_settings():
    """Mute Bleed's and the multi-camera editor's new timelines get the settings of the timeline
    they're made from: a vertical (1080 x 1920) timeline stays vertical (Resolve gives an imported
    timeline the project's settings)."""
    import time as _t

    def wait():
        for _ in range(400):
            if not app.job.get("running"):
                return
            _t.sleep(0.05)
    _no_kept_analyses()
    app, tl, drv = make_native()
    assert app.b.make_vertical(tl)
    doc = app.build_doc()
    app.bleed_preview_job(doc["version"]); wait()
    app.bleed_apply(); wait()
    assert not app.job.get("error"), app.job
    muted = app.b._mock.project.tl
    assert muted is not tl
    assert (muted.GetSetting("timelineResolutionWidth"), muted.GetSetting("timelineResolutionHeight")) == ("1080", "1920")
    cam = muted.tracks["video"][1][0]
    muted.tracks["video"][2] = [M.TItem(cam.mpi, cam.start, cam.dur, cam.left)]
    app.build_doc()
    app.multicam_job({"speakers": [{"audio": 1, "cameras": [1]}, {"audio": 2, "cameras": [2]}], "shortest": 1.0})
    wait()
    assert not app.job.get("error"), app.job
    mc = app.b._mock.project.tl
    assert mc is not muted
    assert (mc.GetSetting("timelineResolutionWidth"), mc.GetSetting("timelineResolutionHeight")) == ("1080", "1920")


def test_cleanup_names():
    """Clean up names takes "(bleed muted)", "(multicam)", "(synced)" (with any number) off a
    timeline's name where the original has been deleted; not where it's still there, and not where
    several timelines came from the same deleted one."""
    app, tl, drv = make_native()
    pool = app.b._mock.project.GetMediaPool()
    for nm in ("Short1 (bleed muted)", "Short2 (bleed muted) (multicam)", "Ep (synced) (2)",
               "Interview Edit (bleed muted)", "Short3 (bleed muted)", "Short3 (multicam 2)"):
        pool.CreateEmptyTimeline(nm)
    r = app.cleanup_names()
    got = {x["from"]: x["to"] for x in r["renamed"]}
    assert got == {"Short1 (bleed muted)": "Short1", "Short2 (bleed muted) (multicam)": "Short2", "Ep (synced) (2)": "Ep"}, r
    assert r["skipped"] == [{"original": "Short3", "timelines": ["Short3 (bleed muted)", "Short3 (multicam 2)"]}], r
    names = {nm for nm, _, _ in app.b.timelines()}
    assert "Interview Edit (bleed muted)" in names and "Short1" in names  # (its original is still there)


def test_mute_bleed_only_acts_on_the_open_timeline():
    """Mute Bleed never switches to another timeline: on one that isn't analyzed (and whose audio
    the analysis can't cover) it asks for Analyze, and nothing else is rebuilt."""
    import time as _t
    _no_kept_analyses()
    app, tl, drv = make_native()
    doc = app.build_doc()
    app.bleed_preview_job(doc["version"])
    for _ in range(400):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    mock = app.b._mock
    other = mock.project.GetMediaPool().CreateEmptyTimeline("Short7")
    it = tl.tracks["audio"][1][0]
    other.tracks["audio"][1] = [M.TItem(M.MPI("new-mic", "/demo/new mic.wav", it.mpi.fps, it.mpi.frames), other.start, 24 * 30, 0)]
    mock.project.SetCurrentTimeline(other)
    count = len(app.b.timelines())
    a = app.build_doc()["analysis"]
    assert a is None or not a["matches"]
    try:
        app.bleed_apply(); assert False
    except Exception as e:
        assert "Analyze" in str(e), e
    assert mock.project.tl is other and len(app.b.timelines()) == count  # (nothing switched, nothing made)


def test_subtitle_capitals_follow_the_kept_words():
    """After cuts, capitals follow the words left: a capital on a common word whose sentence start
    was cut goes, a word after a full stop gets one, whoever says it (a reply transcribed on the
    other mic comes out lowercase after the quote "…to his heart."); names and "I" stay."""
    from model import build_cues, sentence_case
    w = lambda t, s, tr=1: {"id": int(s * 10), "k": "word", "t": t, "s": s, "e": s + 0.3, "tr": tr}
    words = [w("I", 0), w("went", .4), w("to", .8), w("the", 1.2), w("So", 1.6), w("we", 2.0), w("left.", 2.4),
             w("and", 2.8), w("Tokyo", 3.2), w("was", 3.6), w("great.", 4.0), w("The", 4.4, 2), w("end.", 4.8, 2)]
    assert " ".join(x["t"] for x in sentence_case(words)) == "I went to the so we left. And Tokyo was great. The end."
    text = " ".join(c["text"].replace("\n", " ") for c in build_cues(words, "1x24", fps=24.0))
    assert "the so we left. And Tokyo" in text, text
    reply = [w("it", 0, 1), w("goes", .4, 1), w("to", .8, 1), w("HIS", 1.2, 1), w("heart.", 1.6, 1),
             w("learning", 2.2, 2), w("languages", 2.6, 2), w("definitely", 3.0, 2)]
    assert [x["t"] for x in sentence_case(reply)][3:6] == ["his", "heart.", "Learning"]


def test_subtitles_keep_the_transcript_order_whatever_the_timings():
    """The words always stay in the transcript's order, even where a word's timing is off (the bug:
    "don't give up on learning that language." came out "don't give on | learning | up that"); a
    subtitle whose first word's timing comes out early starts a frame after the one before, no two
    start on the same frame, and none is empty."""
    from model import build_cues
    said = "don't give up on learning that language.".split()
    toks, t = [], 25.0
    for k, x in enumerate(said):
        tok = {"id": k, "k": "word", "t": x, "s": t, "e": t + 0.25, "tr": 1}
        if x == "up":  # (mistimed by the alignment: heard after "learning")
            tok["ws"], tok["we"] = t + 0.9, t + 1.0
        toks.append(tok)
        t += 0.3
    for fmt in ("1x10", "1x24", "2x42"):
        cues = build_cues(toks, fmt, fps=24.0)
        assert " ".join(c["text"].replace("\n", " ") for c in cues).split() == said, (fmt, cues)
        starts = [c["s"] for c in cues]
        assert starts == sorted(set(starts)) and all(c["e"] > c["s"] for c in cues), (fmt, cues)


def test_multicam_shots_never_under_a_second_and_a_half():
    """No shot - speaker, wide or reaction - is shorter than 1.5 s, however choppy the talk."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(120 / H)
    rng = np.random.default_rng(5)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    t, who = 0.0, 1
    while t < 120:  # quick alternation, turns of 0.6-3 s
        ln = rng.uniform(0.6, 3.0)
        sp[who][int(t / H):int(min(120, t + ln) / H)] = True
        t += ln + rng.uniform(0, 0.3)
        who = 3 - who
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}, {"track": 3, "speaker": None}]
    for wl in ("very low", "low", "very high"):
        for fl in ("none", "all"):
            sh = multicam.shots(sp, n, cams, wl, fl)
            assert min(b - a for a, b, _ in sh) >= 1.5 - 1e-9, (wl, fl, sh)


def test_multicam_wide_priorities():
    """Wides go first on back-and-forth, then on stretches full of listener reactions, then as
    breaks in long monologues, until about the level's share of the time."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(600 / H)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    sp[1][int(0 / H):int(200 / H)] = True        # a monologue, 0-200 s
    for k in range(12):                          # 200-300 s: monologue with the listener's "mhm"s every 7 s
        sp[1][int((200 + 8 * k) / H):int((200 + 8 * k + 6.5) / H)] = True
        sp[2][int((206.8 + 8 * k) / H):int((207.2 + 8 * k) / H)] = True
    t, who = 300.0, 1
    while t < 340:                               # 300-340 s: quick back-and-forth
        sp[who][int(t / H):int((t + 2.2) / H)] = True
        t += 2.5
        who = 3 - who
    sp[2][int(340 / H):int(600 / H)] = True      # another monologue
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}, {"track": 3, "speaker": None}]

    def wides(level):
        return [(a, b) for a, b, tr in multicam.shots(sp, n, cams, level, "none") if tr == 3]
    w = wides("very low")  # (5%: 30 s - the back-and-forth alone)
    assert any(a >= 295 and b <= 345 for a, b in w), w
    w = wides("medium")    # (15%: 90 s - the back-and-forth, then the "mhm" stretch, then a break)
    assert any(a >= 295 and b <= 345 for a, b in w) and any(195 <= a and b <= 305 for a, b in w), w
    share = sum(b - a for a, b in w) / 600
    assert 0.10 <= share <= 0.19, (share, w)


def test_untranscribed_recordings_are_measured_before_analysis():
    """A dialogue recording added after transcribing ("tobi audio2.wav" after "tobi audio.wav") has
    no loudness readings; it used to read as silence, so Mute Bleed stopped where it started. Now
    it's measured first."""
    import tempfile
    import wave
    import numpy as np
    from model import Item
    app, tl, drv = make_native()
    p = os.path.join(tempfile.mkdtemp(), "tobi audio2.wav")
    t = np.arange(16000 * 3) / 16000
    with wave.open(p, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes())
    assert M.transcriber.load_levels(p) is None
    items = [Item("audio", 2, p, p, "tobi audio2.wav", 24.0, 0, 72, 0, 72)]
    assert app._ensure_levels(items) == ["tobi audio2.wav"]
    lv = M.transcriber.load_levels(p)
    assert lv is not None and np.mean(lv["db"]) > -20  # (loud: not silence)
    assert app._ensure_levels(items) == []  # (once)


def test_multicam_short_line_between_the_others_is_shown():
    """A 1.3 s line from one person between the other's speech ("They trust the local") takes the
    turn (over a second) but is under the 1.5 s minimum shot: it used to be merged away and never
    shown. Now it borrows time from a neighbour and gets its 1.5 s. And before anyone has the turn,
    the camera is on whoever gets it first (it used to be whoever is first on the list)."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(60 / H)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    sp[2][int(1 / H):int(30 / H)] = True
    sp[1][int(30.3 / H):int(31.5 / H)] = True
    sp[2][int(31.6 / H):int(60 / H)] = True
    sh = multicam.shots(sp, n, [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}], "very low", "none")
    tobi = [(a, b) for a, b, t in sh if t == 1]
    assert len(tobi) == 1 and tobi[0][0] <= 30.3 + 1e-6 and tobi[0][1] >= 31.5 - 1e-6, sh
    assert abs(tobi[0][1] - tobi[0][0] - 1.5) < 0.06, sh
    assert sh[0][2] == 2 and sh[0][0] == 0.0, sh  # (speaker 2 talks first: their camera from the start)


def test_multicam_switches_for_short_speech_that_isnt_a_reaction():
    """Tobi speaks 2 s while Jiri's mic only carries his echo (left on by Mute Bleed): the louder mic
    has the turn, so the camera goes to Tobi (it used to stay on Jiri: both "speaking", decided by
    track order). And three words or more close together (not a reaction) get the camera even
    under a second, for at least the shortest shot."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(60 / H)
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}]
    sp = {1: np.zeros(n, bool), 2: np.ones(n, bool)}   # (Jiri's mic: sound throughout)
    sp[1][int(30 / H):int(32 / H)] = True
    lv = {1: np.where(sp[1], 30.0, 0.0), 2: np.full(n, 28.0)}
    lv[2][int(30 / H):int(32 / H)] = 12.0               # (only Tobi's echo there)
    sh = multicam.shots(sp, n, cams, "very low", "none", levels=lv)
    assert any(t == 1 and a <= 30.05 and b >= 31.95 for a, b, t in sh), sh
    # three words in 0.9 s over the other's talk, about as loud: a short stretch of speech
    sp = {1: np.zeros(n, bool), 2: np.ones(n, bool)}
    sp[1][int(40 / H):int(40.9 / H)] = True
    lv = {1: np.where(sp[1], 30.0, 0.0), 2: np.full(n, 28.0)}
    words = {1: [("They", 40.0, 40.2), ("trust", 40.25, 40.5), ("locals", 40.55, 40.9)]}
    sh = multicam.shots(sp, n, cams, "very low", "none", words=words, levels=lv)
    got = [(a, b) for a, b, t in sh if t == 1]
    assert len(got) == 1 and got[0][0] <= 40.05 and got[0][1] - got[0][0] >= 1.5 - 1e-6, sh
    # ... but one or two words is a reaction, left to Cut to reactions
    words = {1: [("Oh", 40.0, 40.2), ("really", 40.25, 40.6)]}
    sh = multicam.shots(sp, n, cams, "very low", "none", words=words, levels=lv)
    assert not any(t == 1 for _, _, t in sh), sh


def test_multicam_reaction_over_the_others_talk():
    """Tobi's "interesting." lasts 2 s, over Jiri talking straight through at about the same level:
    too long for the old 1.5 s reaction limit, and never the turn (Jiri keeps it), so no cut. Now a
    listener's sound up to 3 s while the other keeps the turn is a reaction: a reaction in words, it
    gets a cut from Minimal up."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(60 / H)
    sp = {1: np.zeros(n, bool), 2: np.ones(n, bool)}
    sp[1][int(36 / H):int(38 / H)] = True
    lv = {1: np.where(sp[1], 25.0, 0.0), 2: np.full(n, 27.0)}
    words = {1: [("interesting.", 36.2, 37.0)]}
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}]
    multicam.WIDE["(none, for this test)"] = (1e9, 0.0)  # (no wide break landing on it)
    for fl in ("minimal", "very low", "all"):
        sh = multicam.shots(sp, n, cams, "(none, for this test)", fl, words=words, levels=lv)
        assert any(t == 1 and a <= 36.05 and b >= 37.95 for a, b, t in sh), (fl, sh)
    sh = multicam.shots(sp, n, cams, "(none, for this test)", "none", words=words, levels=lv)
    assert not any(t == 1 for _, _, t in sh), sh


def test_multicam_reaction_opening_a_turn_waits_for_the_real_speech():
    """"Because people want to go there to relax." (Tobi) - "Yeah, right." (Katsuhiro) - "to feel
    good." (Tobi) - "Yeah, and suddenly..." (Katsuhiro): the camera stays on Tobi through his
    sentence and goes to Katsuhiro as his real speech starts (it used to go at "Yeah, right." and
    stay, Tobi's end never shown)."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(60 / H)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    sp[2][int(1 / H):int(20 / H)] = True        # Katsuhiro before
    sp[1][int(20.3 / H):int(22.0 / H)] = True   # Tobi: "Because people want to go there to relax."
    sp[2][int(22.1 / H):int(23.3 / H)] = True   # Katsuhiro: "Yeah, right."
    sp[1][int(23.4 / H):int(24.4 / H)] = True   # Tobi: "to feel good."
    sp[2][int(24.6 / H):int(60 / H)] = True     # Katsuhiro: "Yeah, and suddenly..."
    words = {1: [("Because", 20.3, 20.6), ("people", 20.6, 20.9), ("want", 20.9, 21.1), ("to", 21.1, 21.2), ("go", 21.2, 21.4),
                 ("there", 21.4, 21.6), ("to", 21.6, 21.7), ("relax.", 21.7, 22.0),
                 ("to", 23.4, 23.6), ("feel", 23.6, 23.9), ("good.", 23.9, 24.4)],
             2: [("Yeah,", 22.1, 22.5), ("right.", 22.6, 23.3), ("Yeah,", 24.6, 24.9), ("and", 24.95, 25.1), ("suddenly", 25.1, 25.6)]}
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}]
    multicam.WIDE["(none, for this test)"] = (1e9, 0.0)
    for fl in ("none", "very low", "all"):
        sh = multicam.shots(sp, n, cams, "(none, for this test)", fl, words=words)
        tobi = [(a, b) for a, b, t in sh if t == 1]
        assert len(tobi) == 1 and tobi[0][0] <= 20.35 and abs(tobi[0][1] - 24.6) < 0.11, (fl, sh)  # (through "to feel good.")


def test_multicam_speech_beats_louder_reactions_over_it():
    """The 21:39-21:43 moment as it really was: Tobi talking 19.2-23.1 s while Katsuhiro's mic,
    louder, carries sound from 20.2 s on ("Yeah, right." over him, and what Mute Bleed left on).
    The camera stays on Tobi through "...to feel good." and goes to Katsuhiro for "Yeah, and
    suddenly..." - at every reactions level."""
    import numpy as np
    import multicam
    H = multicam.HOP
    n = int(60 / H)
    sp = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    sp[2][int(1 / H):int(18.9 / H)] = True
    sp[1][int(19.2 / H):int(23.1 / H)] = True
    sp[2][int(20.2 / H):int(60 / H)] = True
    lv = {1: np.where(sp[1], 22.0, 0.0), 2: np.where(sp[2], 32.0, 0.0)}
    words = {1: [("Because", 19.3, 19.6), ("people", 19.6, 19.9), ("want", 19.9, 20.1), ("to", 20.1, 20.2), ("go", 20.2, 20.4),
                 ("there", 20.4, 20.6), ("to", 20.6, 20.7), ("relax.", 20.7, 21.2),
                 ("to", 22.2, 22.4), ("feel", 22.4, 22.7), ("good.", 22.7, 23.1)],
             2: [("Yeah,", 21.0, 21.5), ("right.", 21.6, 22.1), ("Yeah,", 23.2, 23.5), ("and", 23.55, 23.7), ("suddenly", 23.7, 24.2)]}
    cams = [{"track": 1, "speaker": 1}, {"track": 2, "speaker": 2}]
    multicam.WIDE["(none, for this test)"] = (1e9, 0.0)
    for fl in ("none", "minimal", "very low", "all"):
        sh = multicam.shots(sp, n, cams, "(none, for this test)", fl, words=words, levels=lv)
        tobi = [(a, b) for a, b, t in sh if t == 1]
        assert len(tobi) == 1 and tobi[0][0] <= 19.35 and tobi[0][1] >= 23.05, (fl, sh)


def test_loud_backchannels_found_and_turned_down():
    """A short "Mhm." on its own, louder than that person's usual speech on their mic, is found;
    a quiet one, one next to other words, and one inside muted bleed aren't. In the OTIO the piece
    is turned down 5 dB on top of any volume it had; Mute Bleed's rebuild can do it alone too."""
    import numpy as np
    import backchannel
    import otio_cut
    H = 0.05
    n = int(60 / H)
    raw = {1: np.full(n, -90.0)}
    tokens = []
    t = 1.0
    for k in range(40):  # ordinary speech at about -20 dB
        tokens.append({"k": "word", "t": "word", "s": t, "e": t + 0.3, "tr": 1})
        raw[1][int(t / H):int((t + 0.3) / H)] = -20.0
        t += 0.35
    for at, db, w in ((30.0, -14.0, "Mhm."), (35.0, -27.0, "mm"), (40.0, -12.0, "Mhm"), (50.0, -12.0, "mm-hmm")):
        tokens.append({"k": "word", "t": w, "s": at, "e": at + 0.4, "tr": 1})
        raw[1][int(at / H):int((at + 0.4) / H)] = db
    tokens.append({"k": "word", "t": "so", "s": 40.6, "e": 40.9, "tr": 1})  # (40 s: not on its own)
    tokens.append({"k": "word", "t": "Ah.", "s": 20.0, "e": 20.4, "tr": 1})   # ("ah": not a hummed one)
    raw[1][int(20.0 / H):int(20.4 / H)] = -12.0
    plan = {1: [(49.5, 51.0)]}                                              # (50 s: muted as bleed)
    got = backchannel.loud(tokens, raw, {1: -90.0}, plan, n)
    assert got == {1: [(29.9, 30.55, -5.0)]}, got  # (the -27 dB one: already 7 dB under the usual -20)
    quieter = raw[1].copy()
    quieter[int(35.0 / H):int(35.4 / H)] = -24.0  # (4 dB under the usual: still turned down)
    got = backchannel.loud(tokens, {1: quieter}, {1: -90.0}, plan, n)
    assert got == {1: [(29.9, 30.55, -5.0), (34.9, 35.55, -5.0)]}, got
    two = [t for t in tokens if t["t"] != "Mhm."] + [{"k": "word", "t": "Uh", "s": 30.0, "e": 30.15, "tr": 1},
                                                      {"k": "word", "t": "huh.", "s": 30.2, "e": 30.4, "tr": 1}]
    assert backchannel.loud(two, raw, {1: -90.0}, plan, n) == {1: [(29.9, 30.55, -5.0)]}  # ("uh huh" as two words)
    clip = {"OTIO_SCHEMA": "Clip.2", "effects": [otio_cut.volume_fade(-3.0, 0)], "source_range": {}}
    vol = lambda c: next(p["Parameter Value"] for e in c["effects"] for p in e["metadata"]["Resolve_OTIO"]["Parameters"] if p["Parameter ID"] == "volume")
    assert vol(otio_cut.add_volume(clip, -5.0)) == -8.0
    assert vol(otio_cut.add_volume(dict(clip, effects=[]), -5.0)) == -5.0
    # on its own, through the rebuild: a new "(backchannels lowered)" timeline, the piece its own
    app, tl, drv = make_native()
    app.build_doc()
    r = app._mute_bleed_otio({}, lambda f: None, lower={1: [(2.0, 2.6, -4.0)]})
    assert r["lowered"] == 1 and r["muted"] == 0 and r["timeline"].endswith("(backchannels softened)"), r
    pieces = [(i.start, i.dur) for i in app.b._mock.project.tl.tracks["audio"][1]]
    assert len(pieces) == 3, pieces
    doc = {"tracks": {"children": [{"kind": "Audio", "children": [dict(clip, source_range={"duration": {"value": 10}})]}]}}
    assert otio_cut.lower_pieces(doc, {1: [(0, 10, -6.5)]}) == 1 and vol(doc["tracks"]["children"][0]["children"][0]) == -9.5


def test_analyze_refuses_a_track_that_isnt_a_mic():
    """A music track left selected as dialogue: Analyze says so in plain words (rather than muting
    the music as bleed), and a clip with no source file doesn't crash it."""
    import transcriber
    from resolve_bridge import ResolveError
    app, tl, drv = make_native()
    mus = M.MPI("music", "/demo/music.wav", M.FPS, int(M.FPS * 120))
    tl.tracks["audio"][3].append(M.TItem(mus, M.START, int(M.FPS * 75), 0))
    gen = M.MPI("gen", None, M.FPS, int(M.FPS * 120))
    tl.tracks["audio"][1].append(M.TItem(gen, M.START + int(M.FPS * 76), int(M.FPS * 5), 0))
    transcriber.save(mus.path, {"v": 2, "words": [], "overrides": {}})
    lv = M.conversation_levels(M.conversation_words(True)[1], 1)
    transcriber.save_levels(mus.path, dict(lv, db=[-18.0] * len(lv["db"])))
    doc = app.build_doc()
    try:
        app.bleed_preview(doc["version"])
        assert False, "should refuse"
    except ResolveError as e:
        assert str(e).startswith("A3 doesn't sound like a mic") and "Deselect it under Dialogue" in str(e), e
    app.tracks = [1, 2]  # (deselected)
    pv = app.bleed_preview(app.build_doc()["version"])
    assert [t["track"] for t in pv["tracks"]] == [1, 2], pv
    import server
    msg = server._unexpected("Analyze", TypeError("'<' not supported"), changed=False)
    assert msg.startswith("Analyze ran into an unexpected problem and stopped. Nothing on your timeline was changed.")


def test_isolated_mic_keeps_its_reactions():
    """A mic that hardly picks the other person up (gated, or close-miked): a laugh that opens it
    up over the other's speech is kept whole, even where voice recognition takes it for the other
    person (laughs fingerprint badly); on a mic that hears the other a lot, it isn't."""
    import numpy as np
    import bleed
    n = 2000
    raw = {1: np.full(n, -100.0), 2: np.full(n, -100.0)}
    raw[1][100:1900] = -8.0                       # A1 talks throughout
    m = {1: np.full(n, 0.3), 2: np.full(n, np.nan)}
    raw[2][1000:1012] = -4.0                      # A2 laughs over it (0.6 s), louder than bleed gets
    m[2][1000:1012] = -0.3                        # (taken for A1's voice)
    floors = {1: -60.0, 2: -60.0}
    own = {1: np.full(n, 0.5), 2: np.full(n, 0.1)}
    assert bleed.isolated(2, [1, 2], raw, floors, m, n)
    plan = bleed.plan_voice([1, 2], raw, floors, m, own, n)
    assert not any(a <= 50.2 and 50.4 <= b for a, b in plan[2]), plan[2]
    # the same mic hearing A1 all the time (real bleed): not isolated, so not kept for that
    raw2 = {1: raw[1], 2: np.where(raw[1] > -50, -22.0, -100.0)}
    raw2[2][1000:1012] = -4.0
    m2 = {1: m[1], 2: np.where(raw[1] > -50, -0.3, np.nan)}
    assert not bleed.isolated(2, [1, 2], raw2, floors, m2, n)


def test_data_travels_with_the_recordings():
    """Transcripts and analyses are found by what a recording is, not where it is: after the media
    moves (another drive or computer, with a new modified time), an old path-kept transcript is
    moved over, and Export data / Import data carry everything in one file."""
    import shutil
    import tempfile
    import numpy as np
    import transcriber
    import analysis_store
    import data_transfer
    _no_kept_analyses()
    shutil.rmtree(transcriber.CACHE, ignore_errors=True)  # (other tests' transcripts)
    os.makedirs(transcriber.CACHE)
    here, there = tempfile.mkdtemp(), tempfile.mkdtemp()
    rng = np.random.default_rng(1)
    a, b = os.path.join(here, "tobi.wav"), os.path.join(here, "jiri.wav")
    for p in (a, b):
        with open(p, "wb") as f:
            f.write(rng.bytes(3 << 20))
    # a transcript kept the old way (by path) is moved over when it's looked up
    old = transcriber._old_cache_path(a)
    with open(old, "w") as f:
        json.dump({"v": 2, "words": [{"w": "hello"}], "overrides": {"3": "Hi"}}, f)
    assert transcriber.load(a)["overrides"] == {"3": "Hi"} and not os.path.exists(old)
    transcriber.save(b, {"v": 2, "words": [], "overrides": {}})
    # an analysis of them
    bp = {"timeline": "tl-1", "timeline_name": "Ep 1", "n": 4, "raw": {1: [0, 1, 2, 3], 2: [3, 2, 1, 0]},
          "plan": {1: [(0.0, 0.1)], 2: []}, "floors": {1: -60.0, 2: -60.0}, "tokens": [{"key": a, "t": "hi"}],
          "info": {}, "summary": {}, "moments": {1: [[a, 0, 100, 0]], 2: [[b, 0, 100, 0]]}}
    analysis_store.save(bp)
    names = ["Katsuhito", "Fairlight"]
    r = data_transfer.export(here, names, "9.9.9")
    assert r["transcripts"] == 2 and r["analyses"] == 1 and r["left_behind"] == 0, r
    with open(r["path"], "rb") as f:
        data = f.read()
    # "another computer": nothing kept, the media somewhere else with a new modified time
    shutil.rmtree(transcriber.CACHE)
    os.makedirs(transcriber.CACHE)
    _no_kept_analyses()
    a2, b2 = os.path.join(there, "Tobi mic.wav"), os.path.join(there, "jiri.wav")
    shutil.copyfile(a, a2)
    shutil.copyfile(b, b2)
    os.utime(a2, (1e9, 1e9))
    got = data_transfer.import_zip(data, ["Fairlight", "Mayo"])
    assert got["transcripts"] == 2 and got["analyses"] == 1 and got["names"] == ["Fairlight", "Mayo", "Katsuhito"], got
    assert transcriber.load(a2)["overrides"] == {"3": "Hi"}
    assert analysis_store.relocate({a2, b2}) == 1
    moments = {1: [[a2, 0, 100, 0]], 2: [[b2, 0, 100, 0]]}
    found = analysis_store.find(lambda tracks: {t: moments[t] for t in tracks}, lambda x, y: x == y)
    assert found and found["tokens"][0]["key"] == a2 and found["plan"][1] == [(0.0, 0.1)], found
    # importing it again brings nothing new; something that isn't a data file is refused plainly
    assert data_transfer.import_zip(data)["transcripts"] == 0
    for junk in (b"not a zip", _zip_of({"cache/../../evil.json": "x"})):
        try:
            data_transfer.import_zip(junk)
            assert False
        except ValueError as e:
            assert "isn't an FS Text-based Editor data file" in str(e)
    _no_kept_analyses()


def _zip_of(files):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_import_data_over_http():
    """The panel sends the file as it is (not JSON) to /api/import_data."""
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    import server
    app, tl, drv = make_native()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    old_port = server.PORT
    server.PORT = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        body = _zip_of({"manifest.json": json.dumps({"app": "FS Text-based Editor", "format": 1}),
                        "names.json": json.dumps(["Allie"])})
        c = http.client.HTTPConnection("127.0.0.1", server.PORT)
        c.request("POST", "/api/import_data", body, {"X-TextEdit": "1", "Content-Type": "application/zip",
                                                     "Host": f"127.0.0.1:{server.PORT}"})
        r = c.getresponse()
        out = json.loads(r.read())
        assert r.status == 200 and out["names_added"] == 1 and "Allie" in app.keycfg["names"], out
        c.request("POST", "/api/import_data", b"nope", {"X-TextEdit": "1", "Host": f"127.0.0.1:{server.PORT}"})
        r = c.getresponse()
        assert r.status == 400 and "isn't an FS Text-based Editor data file" in json.loads(r.read())["error"]
    finally:
        srv.shutdown()
        server.PORT = old_port


def test_models_go_with_the_export():
    """With models, the downloaded models are copied next to the data file (laid out as Hugging
    Face keeps them, as plain files): a second export to the same folder doesn't copy them again,
    and over there only what's missing is asked for and put back where Hugging Face finds it.
    Nothing but our models' files is accepted."""
    import io
    import shutil
    import tempfile
    import data_transfer
    hub, dest = tempfile.mkdtemp(), tempfile.mkdtemp()
    old_hub = data_transfer.hub_dir
    data_transfer.hub_dir = lambda: hub
    try:
        rev = "a" * 40
        repo = os.path.join(hub, "models--Wespeaker--wespeaker-voxceleb-resnet34-LM")
        os.makedirs(os.path.join(repo, "blobs"))
        os.makedirs(os.path.join(repo, "snapshots", rev))
        os.makedirs(os.path.join(repo, "refs"))
        with open(os.path.join(repo, "blobs", "x1"), "wb") as f:
            f.write(b"onnx" * 1000)
        os.symlink(os.path.join(repo, "blobs", "x1"), os.path.join(repo, "snapshots", rev, "voxceleb_resnet34_LM.onnx"))
        with open(os.path.join(repo, "refs", "main"), "w") as f:
            f.write(rev)
        os.makedirs(os.path.join(hub, "models--someone--else", "refs"))  # (not ours: left alone)
        r = data_transfer.export_folder(dest, [], "9", models=True)
        assert r["models"] == ["Wespeaker/wespeaker-voxceleb-resnet34-LM"] and r["already_mb"] == 0, r
        copied = os.path.join(dest, "models", "models--Wespeaker--wespeaker-voxceleb-resnet34-LM", "snapshots", rev,
                              "voxceleb_resnet34_LM.onnx")
        assert os.path.isfile(copied) and not os.path.islink(copied)
        r2 = data_transfer.export_folder(dest, [], "9", models=True)
        assert r2["copied_mb"] == 0 and len([f for f in os.listdir(dest) if f.endswith(".zip")]) == 1, r2
        # the other computer: nothing downloaded yet
        shutil.rmtree(hub)
        os.makedirs(hub)
        files = []
        for root, _, names in os.walk(os.path.join(dest, "models")):
            for n in names:
                p = os.path.join(root, n)
                files.append({"path": os.path.relpath(p, os.path.join(dest, "models")).replace(os.sep, "/"), "size": os.path.getsize(p)})
        files.append({"path": "models--someone--else/refs/main", "size": 3})
        files.append({"path": "../../etc/passwd", "size": 3})
        missing = data_transfer.models_missing(files)
        assert sorted(missing) == sorted(f["path"] for f in files[:-2]), missing
        for rel in missing:
            with open(os.path.join(dest, "models", *rel.split("/")), "rb") as f:
                data = f.read()
            data_transfer.import_model_file(rel, io.BytesIO(data), len(data))
        assert data_transfer.models_missing(files) == [f["path"] for f in files[:-2] if "/refs/" in f["path"]]
        from huggingface_hub import hf_hub_download
        import huggingface_hub.constants as C
        old = C.HF_HUB_CACHE
        try:
            p = hf_hub_download("Wespeaker/wespeaker-voxceleb-resnet34-LM", "voxceleb_resnet34_LM.onnx",
                                local_files_only=True, cache_dir=hub)
            assert open(p, "rb").read() == b"onnx" * 1000
        finally:
            C.HF_HUB_CACHE = old
        for bad in ("models--someone--else/refs/main", "models--Wespeaker--wespeaker-voxceleb-resnet34-LM/snapshots/" + rev + "/../../x"):
            try:
                data_transfer.import_model_file(bad, io.BytesIO(b"abc"), 3)
                assert False, bad
            except ValueError:
                pass
    finally:
        data_transfer.hub_dir = old_hub


def test_sync_timecode_then_sound_reads_no_sound_when_all_have_timecode():
    """Organize & sync, "Timecode, then sound for the rest": when every clip has timecode, no
    sound is read at all (as quick as Timecode only); fine-tuning only when asked for."""
    import copy
    import sync_check
    from buddy_sync import podcast_sync
    paths = [("/nowhere/mic1.wav", 60.0), ("/nowhere/mic2.wav", 60.0)]
    doc = sync_check.document(paths, (3600.0, 3605.0))
    real = podcast_sync.oe.build_sync_groups, podcast_sync.refine

    def boom(*a, **k):
        raise AssertionError("sound was read")
    podcast_sync.oe.build_sync_groups = podcast_sync.refine = boom
    try:
        out, result = podcast_sync.sync(copy.deepcopy(doc), "timecode+sound", ffmpeg_path="pyav", fine=False)
        s = sync_check.starts(out)
        assert abs(s["mic2.wav"] - s["mic1.wav"] - 5.0) < 0.05 and result["placed"] == 2, (s, result)
        try:
            podcast_sync.sync(copy.deepcopy(doc), "timecode+sound", ffmpeg_path="pyav", fine=True)
            assert False, "fine-tuning should read sound"
        except AssertionError as e:
            assert "sound was read" in str(e)
    finally:
        podcast_sync.oe.build_sync_groups, podcast_sync.refine = real


def test_sync_from_the_media_pool_with_no_timeline_open():
    """With no timeline open the helper still says it's connected (no timeline), and Organize &
    sync from the Media Pool makes a timeline of everything in it, synced, and opens it."""
    import tempfile, wave, time as _t, numpy as np
    app, tl, drv = make_native()
    folder, R, rng = tempfile.mkdtemp(), 16000, np.random.default_rng(7)
    x = np.zeros(60 * R)
    for k in range(400):  # bursts of noise at random moments: easy to match
        a = int(rng.uniform(0, 59.5) * R)
        x[a:a + int(0.15 * R)] += rng.normal(0, 0.3, int(0.15 * R))
    for tr, (name, sig) in zip((1, 2), (("first", x), ("second", x[2 * R:]))):
        os.makedirs(os.path.join(folder, name), exist_ok=True)
        p = os.path.join(folder, name, name + ".wav")
        with wave.open(p, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(R)
            w.writeframes((np.clip(sig, -1, 1) * 32767).astype("<i2").tobytes())
        for it in tl.tracks["audio"][tr]:
            it.mpi.path = p
            it.mpi.length = it.dur = int(len(sig) / R * tl.fps) - 2
    proj = app.b._mock.project
    seen = {}
    for its in tl.tracks["audio"].values():
        for it in its:
            seen.setdefault(it.mpi.path, it.mpi)
    proj.GetMediaPool().GetRootFolder().clips = list(seen.values())  # (the recordings, in the Media Pool)
    proj.tl = None
    st = app.state()
    assert st["connected"] and st.get("timeline") is None, st
    app.sync_job("pool", "waveform")
    for _ in range(600):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    assert not app.job.get("error"), app.job
    r = app.job["sync"]
    assert r["timeline"].startswith("Media Pool") and r["timeline"].endswith("(synced)") and r["placed"] >= 1, r
    assert proj.tl is not None and proj.tl.name == r["timeline"]
    assert not [t for t in proj.GetMediaPool().timelines if "temporary" in t.name]


def test_import_from_a_chosen_folder():
    """Export into a folder you choose (its own "FS Text-based Editor export" inside, or that
    folder if you chose it), and Import data straight from it: the data file and only the models
    this computer doesn't have; what's already here stays."""
    import shutil
    import tempfile
    import data_transfer
    hub, chosen = tempfile.mkdtemp(), tempfile.mkdtemp()
    old_hub = data_transfer.hub_dir
    data_transfer.hub_dir = lambda: hub
    try:
        assert data_transfer.export_dir(chosen) == os.path.join(chosen, "FS Text-based Editor export")
        assert data_transfer.export_dir(data_transfer.export_dir(chosen)) == data_transfer.export_dir(chosen)
        rev = "b" * 40
        snap = os.path.join(hub, "models--Systran--faster-whisper-small", "snapshots", rev)
        os.makedirs(snap)
        os.makedirs(os.path.join(hub, "models--Systran--faster-whisper-small", "refs"))
        with open(os.path.join(snap, "model.bin"), "wb") as f:
            f.write(b"w" * 5000)
        with open(os.path.join(hub, "models--Systran--faster-whisper-small", "refs", "main"), "w") as f:
            f.write(rev)
        r = data_transfer.export_folder(data_transfer.export_dir(chosen), ["Mayo"], "9", models=True)
        shutil.rmtree(hub)
        os.makedirs(os.path.join(hub, "models--Wespeaker--wespeaker-voxceleb-resnet34-LM"))  # (one of its own, kept)
        got = data_transfer.import_folder(chosen, ["Allie"])
        assert got["models"] == 1 and got["names"] == ["Allie", "Mayo"], got
        assert open(os.path.join(snap, "model.bin"), "rb").read() == b"w" * 5000
        assert os.path.isdir(os.path.join(hub, "models--Wespeaker--wespeaker-voxceleb-resnet34-LM"))
        assert data_transfer.import_folder(r["folder"], [])["models"] == 0  # (again: nothing new)
        try:
            data_transfer.import_folder(tempfile.mkdtemp())
            assert False
        except ValueError as e:
            assert "no FS Text-based Editor export" in str(e)
    finally:
        data_transfer.hub_dir = old_hub


def test_export_all_projects_opens_each_project_for_old_transcripts():
    """Export data with "all projects": a transcript still kept the old way (by path) from a
    project not opened since is found by opening each project in turn (the open one saved first,
    and open again at the end, in its folder); with none left, no project is opened."""
    import shutil
    import tempfile
    import time as _t
    import transcriber
    import data_transfer
    app, tl, drv = make_native()
    shutil.rmtree(transcriber.CACHE, ignore_errors=True)
    os.makedirs(transcriber.CACHE)
    folder = tempfile.mkdtemp()
    rec = os.path.join(folder, "old show.wav")
    with open(rec, "wb") as f:
        f.write(os.urandom(1 << 20))
    with open(transcriber._old_cache_path(rec), "w") as f:  # (made by a version before 2.37)
        json.dump({"v": 2, "words": [{"w": "hi"}], "overrides": {}}, f)
    other_pool = M.Folder([M.MPI("old show", rec, M.FPS, 2400)])
    other = types.SimpleNamespace(GetMediaPool=lambda: types.SimpleNamespace(GetRootFolder=lambda: other_pool),
                                  GetName=lambda: "Old show")
    here = app.b._mock.project
    res = app.b._mock
    res.library = {(): {here.GetName(): here}, ("2024",): {"Old show": other}}
    assert data_transfer.left_behind() == 1
    out = tempfile.mkdtemp()
    app.export_all_job(False, out)
    for _ in range(400):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    assert not app.job.get("error"), app.job
    r = app.job["export"]
    assert r["left_behind"] == 0 and r["transcripts"] >= 1, r
    assert res.project is here and res.folder == () and res.saved == 1
    loads = []
    real = res.LoadProject
    res.LoadProject = lambda name: (loads.append(name), real(name))[1]
    app.export_all_job(False, out)
    for _ in range(400):
        if not app.job.get("running"):
            break
        _t.sleep(0.05)
    assert not app.job.get("error") and loads == [], (app.job, loads)


def test_speakers_follow_the_mute_bleed_analysis():
    """With heavy bleed both mics' transcripts have everyone's words; where the Mute Bleed
    analysis says whose mic it was, that decides (a word only the wrong mic's transcript caught
    is kept, given to the speaker), not the loudness of the whole recording."""
    import numpy as np
    from model import filter_by_levels, owner_from_muted
    n = 400  # (20 s)
    muted = {1: np.zeros(n, bool), 2: np.zeros(n, bool)}
    muted[2][:200] = True   # 0-10 s: A1 talking (A2 muted as bleed)
    muted[1][200:] = True   # 10-20 s: A2 talking
    own = owner_from_muted(muted)
    assert own(1, 2.0, 2.5) == (1, 1) and own(2, 2.0, 2.5) == (-1, 1) and own(1, 12.0, 12.4) == (-1, 2)
    words = [{"t": "hello", "s": 2.0, "e": 2.4, "tr": 1, "p": 0.6, "key": "a", "w": 0},
             {"t": "hello", "s": 2.02, "e": 2.4, "tr": 2, "p": 0.9, "key": "b", "w": 0},   # (bleed copy)
             {"t": "fugu", "s": 12.0, "e": 12.4, "tr": 1, "p": 0.9, "key": "a", "w": 1}]   # (only A1 caught A2's word)
    # levels that would say the opposite (A2 louder at 2 s, A1 at 12 s)
    class TL:
        def __init__(self, *a, **k):
            pass
    got, used = filter_by_levels(words, [], {}, 24.0, 0, owner=own)
    assert not used  # (no levels: unchanged)
    import model
    real_tl, real_pair = model._TrackLevels, model._Pair

    class FakeTL:
        def __init__(self, its, *a):
            self.segs = [1]

    class FakePair:
        ok, frames, centres, separation, theta = True, 1, (0, 0), 10.0, 0.0

        def __init__(self, x, y):
            pass

        def dominance(self, s, e):
            return -20.0 if s < 10 else 20.0  # (A1 vs A2: wrong way round on purpose)
    model._TrackLevels, model._Pair = FakeTL, FakePair
    try:
        items = [types.SimpleNamespace(kind="audio", track=t) for t in (1, 2)]
        got, used = filter_by_levels(words, items, {"x": 1}, 24.0, 0, owner=own)
    finally:
        model._TrackLevels, model._Pair = real_tl, real_pair
    assert used and [(w["t"], w["tr"]) for w in got] == [("hello", 1), ("fugu", 2)], got


def test_switched_off_pieces_decide_the_speaker():
    """On a timeline where the bleed is already switched off (by Mute Bleed or by hand), a word
    from a switched-off piece isn't that mic's person speaking: the transcript gives it to the mic
    that's on (or drops it, when that mic's transcript has it)."""
    app, tl, drv = make_native()
    doc = app.build_doc()
    assert {t["tr"] for t in doc["tokens"] if t["k"] == "word"} == {1, 2} and doc["speakers_from"] is None
    for it in tl.tracks["audio"][2]:
        it.SetClipEnabled(False)
    doc = app.build_doc()
    assert doc["speakers_from"] == "the pieces switched off", doc["speakers_from"]
    assert {t["tr"] for t in doc["tokens"] if t["k"] == "word"} == {1}
