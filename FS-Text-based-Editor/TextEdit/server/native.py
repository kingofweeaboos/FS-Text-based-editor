"""Edits made by Resolve itself, driven through its keyboard shortcuts.

A cut of [c0, c1) is: playhead to c0, Mark In; playhead to c1 - 1, Mark Out; Ripple Delete.
Resolve then trims and ripples every auto-selected track natively, so clip attributes,
links and Resolve's own undo history are all kept. Every step is checked against the
timeline afterwards; a cut that doesn't land exactly is undone and reported.
"""
from __future__ import annotations

import time

from keys import KeyError_
from resolve_bridge import ResolveError, _call


def log(*a):
    print(time.strftime("%H:%M:%S"), "[native]", *a, flush=True)


class NativeEditor:
    def __init__(self, bridge, driver, keymap):
        self.b = bridge
        self.d = driver
        self.keymap = keymap  # callable -> dict of command -> shortcut
        self.out_offset = 1  # Mark Out goes on frame c1 - out_offset (Resolve's Out is inclusive)
        self.calibrated = False  # out_offset confirmed by a cut that landed exactly
        self.mark_mode = "api-rel"  # how In/Out is set: API (relative or absolute frames) or I/O keys
        self.marks_ok = False  # a cut has landed using the current mark_mode

    def _mark(self, c0, c1):
        f_out = c1 - self.out_offset
        if self.mark_mode.startswith("api"):
            if self.b.set_marks(c0, f_out, "rel" if self.mark_mode == "api-rel" else "abs"):
                self.b.mark_basis = "rel" if self.mark_mode == "api-rel" else "abs"
                return
            self.mark_mode = "keys"  # this Resolve has no SetMarkInOut
        self.b.seek_frame(c0)
        time.sleep(0.04)
        self._press("mark_in")
        self.b.seek_frame(f_out)
        time.sleep(0.04)
        self._press("mark_out")

    # ----- timeline state -----
    def ends(self, keys):
        with self.b.lock:
            tl = self.b.timeline()
            out = {}
            for kind, t in keys:
                items = _call(tl, "GetItemListInTrack", kind, t, default=[]) or []
                out[(kind, t)] = max((int(i.GetStart()) + int(i.GetDuration()) for i in items), default=0)
            return out

    @staticmethod
    def expected(ends, c0, c1):
        return {k: (e - max(0, min(e, c1) - c0) if e > c0 else e) for k, e in ends.items()}

    def wait_for(self, keys, want, timeout=2.5):
        t0 = time.time()
        got = self.ends(keys)
        while got != want and time.time() - t0 < timeout:
            time.sleep(0.08)
            got = self.ends(keys)
        return got

    # ----- session -----
    def _begin(self):
        """Get Resolve ready for keys: Edit page, in front, timeline panel focused, nothing selected."""
        with self.b.lock:
            r = self.b.resolve()
            _call(r, "OpenPage", "edit")
        # a page switch takes Resolve a moment, and keys pressed meanwhile are lost
        t0 = time.time()
        while time.time() - t0 < 4.0:
            with self.b.lock:
                if _call(self.b.resolve(), "GetCurrentPage", default="edit") == "edit":
                    break
            time.sleep(0.1)
        try:
            self.d.focus_resolve()
            time.sleep(0.25)  # let Resolve finish activating before it gets keys
            # switching timelines leaves the timeline panel without keyboard focus (Resolve 20.1+),
            # and focus may be in the Media Pool: give it back to the timeline before anything else
            self.d.send(self.keymap()["focus_timeline"])
            self.d.send(self.keymap()["deselect"])
        except KeyError_ as e:
            raise ResolveError(str(e))

    def _end(self):
        if not self.b.clear_marks():
            try:
                self.d.send(self.keymap()["clear_marks"])
            except KeyError_:
                pass
        self.d.focus_panel()

    def _press(self, cmd):
        try:
            self.d.send(self.keymap()[cmd])
        except KeyError_ as e:
            raise ResolveError(f"Couldn't press “{cmd}” in Resolve: {e}")

    # ----- operations -----
    def _cut_one(self, c0, c1, keys):
        k = self.keymap()
        before = self.ends(keys)
        want = self.expected(before, c0, c1)
        self._mark(c0, c1)
        self._press("ripple_delete")
        got = self.wait_for(keys, want)
        if got == want:
            self.calibrated = True
            self.marks_ok = True
            return
        if not self.marks_ok and got == before and self.mark_mode != "keys":
            # nothing happened and In/Out has never worked yet: try the other way of setting it
            self.mark_mode = {"api-rel": "api-abs", "api-abs": "keys"}[self.mark_mode]
            log("In/Out had no effect; switching to", self.mark_mode)
            return self._cut_one(c0, c1, keys)
        log("cut", (c0, c1), "before", before, "want", want, "got", got)
        changed = got != before
        # first cut ever, off by exactly one frame everywhere: Resolve's Out is exclusive here
        if changed and not self.calibrated and all(
                got[t] == want[t] + 1 for t in keys if before[t] != want[t]):
            self._press("undo")
            self.wait_for(keys, before)
            self.out_offset = 0
            self.calibrated = True
            return self._cut_one(c0, c1, keys)
        if changed:
            self._press("undo")
            restored = self.wait_for(keys, before) == before
        else:
            restored = True
        short = [f"{kind[0].upper()}{t}" for (kind, t) in keys if got[(kind, t)] == before[(kind, t)]
                 and want[(kind, t)] != before[(kind, t)]]
        if not changed and not self.marks_ok:
            self.mark_mode = "api-rel"  # nothing has worked yet: don't stay on a guess
        if not changed:
            msg = (f"Resolve didn't make the cut. Click once on Resolve's timeline so it's the active panel, "
                   f"and check that “Ripple delete” in Shortcuts matches your Resolve keyboard ({k['ripple_delete']}).")
        elif short:
            msg = (f"Resolve cut some tracks but not {', '.join(short)}, which would put them out of sync. "
                   f"Turn on the Auto Track Selector for {', '.join(short)} in Resolve's track header.")
        else:
            msg = "Resolve made a different cut than expected."
        raise ResolveError(msg + ("" if restored else " Press Ctrl+Z in Resolve to undo it."))

    def cut(self, cuts, keys):
        """Ripple-delete absolute-frame ranges. Returns an undo record."""
        if not cuts:
            return None
        before = self.ends(keys)
        done = 0
        self._begin()
        try:
            for c0, c1 in sorted(cuts, reverse=True):  # last first, so earlier frames don't move
                self._cut_one(c0, c1, keys)
                done += 1
            self.b.seek_frame(min(c[0] for c in cuts))
        except ResolveError as e:
            if done:  # the cuts that did land can still be undone as one step
                e.partial = {"native": True, "count": done, "before": before,
                             "after": self.ends(keys), "keys": keys}
            raise
        finally:
            self._end()
        return {"native": True, "count": done, "before": before, "after": self.ends(keys), "keys": keys}

    def decompose(self, tl):
        """Decompose the compound clip on `tl` (which must be current) with Resolve's own command.

        Resolve's scripting has no decompose function, so: Select All (the compound clip is the
        only thing on this new timeline, and Select All picks up its picture *and* sound parts;
        "Select Nearest Clip/Gap" would only take one track), then Decompose in Place. Done when
        no compound clip is left anywhere on the timeline.
        """
        keys = self.keymap()
        if not keys.get("decompose"):
            raise ResolveError(
                "Decompose in Place has no keyboard shortcut yet. In Resolve, open DaVinci Resolve > "
                "Keyboard Customization, search for “Decompose”, give it a key, then enter the same key "
                "under Shortcuts… in this panel.")
        if not self.b.compound_items(tl):
            return
        self._begin()
        try:
            for attempt in range(3):  # later passes catch a missed piece or a slow Resolve
                if attempt:
                    self.d.focus_resolve()
                    time.sleep(0.5 * attempt)
                    self._press("focus_timeline")
                self._press("select_all")
                self._press("decompose")
                t0 = time.time()
                while time.time() - t0 < 4.0:
                    if not self.b.compound_items(tl):
                        return
                    time.sleep(0.1)
                log("compound clip still on the timeline after decompose; pass", attempt + 1)
        finally:
            self.d.focus_panel()
        left = self.b.compound_items(tl)
        where = sorted({self.b.item_track_label(tl, it) for it in left} - {None})
        partly = self.b.plain_item_count(tl) > 0
        raise ResolveError(
            ("Resolve decomposed part of the clip, but " if partly else "Resolve didn't decompose the clip: ")
            + (f"a compound clip is still on {', '.join(where)}. " if where else "")
            + f"Shortcuts used: “{keys['focus_timeline']}” (Active Panel Selection > Timeline), "
              f"“{keys['select_all']}” (Select All), “{keys['decompose']}” (Decompose in Place). "
              f"Check they match Resolve's Keyboard Customization.")

    def focus_resolve(self):
        """Hand the keyboard back to Resolve, nothing else."""
        try:
            self.d.focus_resolve()
        except KeyError_ as e:
            raise ResolveError(str(e))

    def press_in_resolve(self, combo, come_back=False, hold=0.08, after=None):
        """Bring Resolve to the front and press keys there, as a person would.

        `combo` is one key or a list of them (pressed in order, each held `hold` seconds: a playing
        Resolve misses a key pressed and released in the same instant). `after`, if given, runs
        while Resolve is still in front - used to wait until it has actually reacted - and may
        return a note for the log. With come_back, the panel then takes the keyboard back; that
        runs on its own with a time limit, so a busy Resolve can't hold the press up. Every step
        is timed in the log."""
        import threading
        combos = [combo] if isinstance(combo, str) else list(combo)
        t0 = time.time()
        steps = []
        if not getattr(self, "_window_logged", False) and hasattr(self.d, "resolve_window_info"):
            self._window_logged = True
            log(f"[play] keys go to Resolve's window {self.d.resolve_window_info()}")
        try:
            self.d.focus_resolve()
            steps.append(f"Resolve in front after {int((time.time() - t0) * 1000)} ms")
            time.sleep(0.04)
            if hasattr(self.d, "resolve_in_front") and not self.d.resolve_in_front():
                self.d.focus_resolve()  # something took the front back: try once more
                steps.append("brought forward again")
            for n, c in enumerate(combos):
                if n:
                    time.sleep(0.03)
                # the first key may land on a playing Resolve, which needs it held; later ones in
                # the same press arrive after that and can be quicker
                h = hold if n == 0 else min(hold, 0.05)
                try:
                    self.d.send(c, wait=0, hold=h)
                except TypeError:  # a driver without key holding
                    self.d.send(c, wait=0)
            took = self.d.wait_handled() if hasattr(self.d, "wait_handled") else None
            steps.append(f"{' then '.join(combos)} held {int(hold * 1000)} ms"
                         + (f", Resolve took it after {int(took * 1000)} ms" if took is not None else ""))
            if after:
                t1 = time.time()
                note = after()
                steps.append(f"{note or 'waited'} ({int((time.time() - t1) * 1000)} ms)")
        except KeyError_ as e:
            steps.append(f"failed: {e}")
            raise ResolveError(str(e))
        finally:
            if come_back:
                t1 = time.time()
                done = {}

                def back():
                    if hasattr(self.d, "focus_panel_quick"):
                        done["ok"] = self.d.focus_panel_quick()
                    else:
                        self.d.focus_panel()
                        done["ok"] = True
                th = threading.Thread(target=back, daemon=True)
                th.start()
                th.join(0.6)
                detail = getattr(self.d, "last_back", "")
                if th.is_alive():
                    steps.append("panel not back yet: Windows is still switching (click the panel to type)")
                else:
                    steps.append((f"panel back after {int((time.time() - t1) * 1000)} ms" if done.get("ok")
                                  else "panel not back (click it to type)") + (f" [{detail}]" if detail else ""))
            log(f"[play] {'; '.join(steps)} (total {int((time.time() - t0) * 1000)} ms)")

    def step(self, record, direction):
        """Undo or redo a recorded native edit with Resolve's own undo."""
        keys = record["keys"]
        target = record["before"] if direction == "undo" else record["after"]
        cmd = "undo" if direction == "undo" else "redo"
        self._begin()
        try:
            for _ in range(record["count"] * 2 + 2):
                if self.ends(keys) == target:
                    break
                self._press(cmd)
                time.sleep(0.12)
            ok = self.wait_for(keys, target, timeout=1.5) == target
        finally:
            self._end()
        if not ok:
            raise ResolveError(f"Resolve's {cmd} didn't restore the timeline as expected. "
                               f"Use Ctrl+Z / Ctrl+Shift+Z in Resolve to check it.")
