"""Where the playhead really is while Resolve plays.

On the Edit page, Resolve's scripting reports the playhead only when playback is stopped;
while playing, GetCurrentTimecode keeps returning the frame where playback started. So we
keep our own clock: transport keys (Space, J, K, L) start and stop it, and as soon as
Resolve's reading moves away from that frozen value, playback has stopped and the reading
is exact again.
"""
from __future__ import annotations

import threading
import time


class Transport:
    def __init__(self, lag=0.0, on_lag=None):
        self.lock = threading.Lock()
        # Resolve takes a moment to actually start playing after the key (getting sound and picture
        # going), so a clock started on the key runs ahead of what you hear. `lag` is that delay.
        # It's learned: each time playback is stopped, Resolve reports where it really stopped, and
        # the difference from where this clock was is the delay, measured on this machine.
        self.lag = lag
        self.on_lag = on_lag      # called with the new value when it's re-measured (to remember it)
        self._run = None          # the current stretch of playback, if it can be measured
        self._cal = None          # a stop waiting for Resolve's reading, to measure against
        self.rate = 0.0  # 1 = playing forward, -1 = reverse, 2/4/... = shuttle
        self.anchor_t = None  # seconds into the timeline at anchor_wall
        self.anchor_wall = 0.0
        self.frozen = None  # Resolve's reading while we believe it's playing
        self.last_reading = None
        self.last_key = None  # (name, wall time) of the last transport key seen, for the panel
        self.seq = 0  # bumped on every start/stop/speed change

    def position(self, now=None):
        if self.anchor_t is None:
            return None
        now = time.time() if now is None else now
        # anchor_wall can be a moment in the future (the start delay): the clock waits there
        return max(0.0, self.anchor_t + self.rate * max(0.0, now - self.anchor_wall))

    def key(self, name, shift=False, now=None, own=False):
        """A transport key pressed in Resolve. `own`: the plugin pressed it (its timing relative
        to Resolve differs from a key of yours, so it isn't used to measure the start delay)."""
        now = time.time() if now is None else now
        with self.lock:
            pos = self.position(now)
            r = self.rate
            if name == "space":
                new = 0.0 if r else (-1.0 if shift else 1.0)
            elif name == "k":
                new = 0.0
            elif name == "l":
                new = min(r * 2, 32.0) if r >= 1 else 1.0
            elif name == "j":
                new = max(r * 2, -32.0) if r <= -1 else -1.0
            else:
                return
            started = r == 0 and new != 0
            self.last_key = (("shift+" if shift else "") + name, now)
            self.seq += 1
            print(time.strftime("%H:%M:%S"), f"[transport] {('shift+' if shift else '')}{name}: "
                  f"{r:g}x -> {new:g}x at {pos if pos is None else round(pos, 2)}s", flush=True)
            self.rate = new
            self.anchor_t, self.anchor_wall = pos, now
            if started and abs(new) == 1:
                # the clock starts when Resolve actually does: after its start delay
                self.anchor_wall = now + max(0.0, self.lag - (0.06 if own else 0.0))
                self._run = None if (own or new != 1) else {"start": now}
                self._cal = None
            elif new == 0 and r == 1 and self._run and not own and now - self._run["start"] > 1.5:
                # stopped by a key of yours after a clean stretch at normal speed: when Resolve
                # reports where it really stopped, that measures the start delay
                self._cal = {"pos": pos, "frozen": self.frozen, "at": now}
                self._run = None
            else:
                self._run = None  # speed changes and the like: nothing to measure from
            if started:
                # When playback really starts, Resolve keeps reporting the frame it was stopped
                # on. If a reading then differs from it, Resolve has actually just *stopped*:
                # we were out of step (a space typed into a text box, say) and reading() resets.
                self.frozen = self.last_reading

    def reading(self, t, now=None):
        """Resolve's reported position; returns our best estimate of the real one."""
        now = time.time() if now is None else now
        with self.lock:
            try:
                return self._reading(t, now)
            finally:
                if t is not None:
                    self.last_reading = t

    def _reading(self, t, now):
        if t is None:
            return self.position(now)
        if self.rate == 0 or self.anchor_t is None:
            cal = self._cal
            if cal and now - cal["at"] > 3.0:
                self._cal = cal = None  # too late to mean anything
            if cal and cal["frozen"] is not None and abs(t - cal["frozen"]) > 1e-3:
                # Resolve's reading has moved off the value it held while playing: this is where it
                # really stopped. How far ahead of that was the clock?
                self._cal = None
                ahead = cal["pos"] - t
                if -0.4 < ahead < 0.8:
                    self.lag = min(0.6, max(0.0, self.lag + 0.5 * ahead))
                    print(time.strftime("%H:%M:%S"), f"[transport] at stop the clock was {ahead * 1000:+.0f} ms from Resolve; "
                          f"start delay now {self.lag * 1000:.0f} ms", flush=True)
                    if self.on_lag:
                        try:
                            self.on_lag(self.lag)
                        except Exception:
                            pass
            self.anchor_t, self.anchor_wall, self.frozen = t, now, t
            return t
        if self.frozen is None:
            self.frozen = t
        elif abs(t - self.frozen) > 1e-3:
            # Resolve's reading moved: playback has stopped (or this version reports live)
            self.rate = 0.0
            self.seq += 1  # a change the panel must hear about, like a key press
            self.anchor_t, self.anchor_wall, self.frozen = t, now, t
            return t
        return self.position(now)

    def state(self, now=None):
        """The clock as the panel needs it: no Resolve involved, so it answers instantly."""
        now = time.time() if now is None else now
        with self.lock:
            key = None
            if self.last_key:
                key = {"name": self.last_key[0], "ago": round(now - self.last_key[1], 2)}
            return {"rate": self.rate, "t": self.position(now), "seq": self.seq, "key": key, **self._line()}

    def _line(self):
        """The clock as a line: at wall-clock time `wall` (seconds since 1970, the computer's own
        clock, which the panel shares) the playhead was at `pos`, moving at `rate`. The panel works
        the position out from this for any moment itself, so how long a reply takes to arrive
        doesn't matter - which is what made the highlight wobble."""
        if self.anchor_t is None:
            return {"line": None}
        return {"line": {"pos": self.anchor_t, "wall": self.anchor_wall, "rate": self.rate}}

    def line(self):
        with self.lock:
            return self._line()

    def seek(self, t, now=None):
        """The panel moved the playhead; playback (if any) carries on from there."""
        now = time.time() if now is None else now
        with self.lock:
            self.anchor_t, self.anchor_wall = t, now
            self.frozen = None
            self._run = self._cal = None  # a jump mid-playback: this stretch can't be measured


class KeyWatcher:
    """Windows: notice Space / J / K / L pressed while Resolve is the active window."""

    VKS = {0x20: "space", 0x4A: "j", 0x4B: "k", 0x4C: "l"}

    def __init__(self, driver, transport):
        self.d = driver
        self.t = transport
        self.ignore_until = 0.0
        self._quiet = 0  # while > 0, the plugin itself is pressing keys in Resolve: don't count them
        self._quiet_lock = threading.Lock()
        self._names = {}
        threading.Thread(target=self._run, daemon=True).start()

    def quiet(self):
        """`with watcher.quiet():` around anything that presses Space/J/K/L in Resolve on our behalf.

        Covers the whole press (bringing Resolve forward, the key, coming back), however long it
        takes, plus a little after, so our own key is never mistaken for one of yours."""
        watcher = self

        class _Quiet:
            def __enter__(self):
                with watcher._quiet_lock:
                    watcher._quiet += 1

            def __exit__(self, *exc):
                with watcher._quiet_lock:
                    watcher._quiet -= 1
                    watcher.ignore_until = max(watcher.ignore_until, time.time() + 0.3)
                return False
        return _Quiet()

    def _is_resolve(self, pid):
        """True if the process is DaVinci Resolve itself (cached per process)."""
        if pid not in self._names:
            self._names[pid] = self._keys._proc_name(pid)
            if len(self._names) > 256:
                self._names.clear()
        return self._names[pid] == "resolve.exe"

    def _key_state(self, prev, vk, down, in_resolve, ctrl=False, alt=False, shift=False):
        """One key's state from one look at the keyboard: a fresh press in Resolve moves the clock."""
        if down and not prev.get(vk) and in_resolve and not ctrl and not alt \
                and not self._quiet and time.time() > self.ignore_until:
            self.t.key(self.VKS[vk], shift=shift)
        prev[vk] = down

    def _run(self):
        import keys
        self._keys = keys
        user32 = keys.user32  # shared, with the argument types declared
        prev = {vk: False for vk in self.VKS}
        while True:
            try:
                fg = user32.GetForegroundWindow()
                in_resolve = bool(fg) and self._is_resolve(keys.window_pid(fg)) \
                    and keys.window_title(fg) != self.d.panel_title
                ctrl = user32.GetAsyncKeyState(0x11) & 0x8000
                alt = user32.GetAsyncKeyState(0x12) & 0x8000
                shift = bool(user32.GetAsyncKeyState(0x10) & 0x8000)
                for vk in self.VKS:
                    self._key_state(prev, vk, bool(user32.GetAsyncKeyState(vk) & 0x8000),
                                    in_resolve, ctrl, alt, shift)
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "[transport] key watcher error:", e, flush=True)
                time.sleep(1)
            time.sleep(0.008)
