"""Drive Resolve's own editing commands by sending its keyboard shortcuts.

Resolve's scripting API can't trim, split or ripple clips, but Resolve's keyboard can.
This module brings Resolve's main window to the front, presses a shortcut, and hands
focus back to the FS Text-based Editor panel.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time

SYSTEM = platform.system()
MOD = "Cmd" if SYSTEM == "Darwin" else "Ctrl"

# Commands the plugin needs, in Resolve's default keyboard layout.
PRESETS = {
    "resolve": {
        "label": "DaVinci Resolve (default)",
        "keys": {
            "focus_timeline": f"{MOD}+4",
            "deselect": f"{MOD}+Shift+A",
            "mark_in": "I",
            "mark_out": "O",
            "clear_marks": "Alt+X",
            "ripple_delete": "Shift+Backspace",
            "undo": f"{MOD}+Z",
            "redo": f"{MOD}+Shift+Z",
            "select_all": f"{MOD}+A",
            "decompose": "",
            "new_compound": "",  # no default in Resolve either: the user assigns one
            "stop": "K",
            "play_forward": "L",
            "razor": f"{MOD}+B",
        },
    },
    "premiere": {
        "label": "Adobe Premiere Pro layout",
        "keys": {
            "focus_timeline": f"{MOD}+4",
            "deselect": f"{MOD}+Shift+A",
            "mark_in": "I",
            "mark_out": "O",
            "clear_marks": f"{MOD}+Shift+X",
            "ripple_delete": "Shift+Delete" if SYSTEM != "Darwin" else "Shift+Backspace",
            "undo": f"{MOD}+Z",
            "redo": f"{MOD}+Shift+Z",
            "select_all": f"{MOD}+A",
            "decompose": "",
            "new_compound": "",  # no default in Resolve either: the user assigns one
            "stop": "K",
            "play_forward": "L",
            "razor": f"{MOD}+K",
        },
    },
}

LABELS = {
    "focus_timeline": "Focus the timeline (Active Panel Selection > Timeline)",
    "deselect": "Deselect all",
    "mark_in": "Mark In",
    "mark_out": "Mark Out",
    "clear_marks": "Clear In and Out",
    "ripple_delete": "Ripple delete",
    "undo": "Undo",
    "redo": "Redo",
    "select_all": "Select all",
    "decompose": "Decompose in place",
    "new_compound": "New compound clip",
    "razor": "Razor (split clips at the playhead)",
    "stop": "Stop (Playback > Stop)",
    "play_forward": "Play forward",
}

# Keys pressed in the FS Text-based Editor window that go straight to Resolve, exactly as pressed.
DEFAULT_PASSTHROUGH = [f"{MOD}+A", "Alt+Y", "C", "B", "D", f"{MOD}+X", f"{MOD}+C", f"{MOD}+V"]

CONFIG = os.path.join(os.path.expanduser("~"), ".resolve-text-edit", "keys.json")


def load_config():
    data = {"preset": "resolve", "keys": dict(PRESETS["resolve"]["keys"]), "passthrough": list(DEFAULT_PASSTHROUGH)}
    try:
        with open(CONFIG, encoding="utf-8") as f:
            saved = json.load(f)
        data["preset"] = saved.get("preset", data["preset"])
        data["keys"].update({k: v for k, v in saved.get("keys", {}).items() if k in LABELS and v})
        if isinstance(saved.get("passthrough"), list):
            data["passthrough"] = [canonical(c) for c in saved["passthrough"] if str(c).strip()]
        if saved.get("mode"):
            data["mode"] = saved["mode"]
        if saved.get("timing") in ("sharpen", "align", "mms"):
            data["timing"] = saved["timing"]
        if saved.get("model") in ("base", "small", "medium", "large-v3-turbo", "large-v3", "nyrahealth/faster_CrisperWhisper"):
            data["model"] = saved["model"]
        if isinstance(saved.get("language"), str) and len(saved["language"]) <= 8:
            data["language"] = saved["language"]
        if isinstance(saved.get("silence_gap"), (int, float)):
            data["silence_gap"] = max(0.0, min(2.0, float(saved["silence_gap"])))
        if saved.get("silence_breaths") in ("keep_before", "cut", "keep"):
            data["silence_breaths"] = saved["silence_breaths"]
        if isinstance(saved.get("compound_types"), list):
            data["compound_types"] = [str(x) for x in saved["compound_types"]][:20]
        for k, kind in (("selection_hotkey", str), ("convert_prefix", str), ("convert_vertical", bool)):
            if isinstance(saved.get(k), kind):
                data[k] = saved[k]
        if isinstance(saved.get("names"), list):
            data["names"] = [str(n) for n in saved["names"] if str(n).strip()][:500]
        if saved.get("play_via") in ("keys", "api"):
            data["play_via"] = saved["play_via"]
        if isinstance(saved.get("start_lag"), (int, float)) and 0 <= saved["start_lag"] <= 0.6:
            data["start_lag"] = float(saved["start_lag"])
    except (OSError, ValueError):
        pass
    return data


def save_config(data):
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    with open(CONFIG, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


class KeyError_(Exception):
    pass


def parse(combo):
    parts = [p.strip() for p in str(combo).replace(" ", "").split("+")]
    # "Ctrl++" style: a literal plus as the key
    if combo.strip().endswith("++"):
        parts = [p for p in parts if p] + ["+"]
    parts = [p for p in parts if p]
    if not parts:
        raise KeyError_(f"Empty shortcut: {combo!r}")
    mods = {p.lower() for p in parts[:-1]}
    unknown = mods - {"ctrl", "control", "shift", "alt", "option", "opt", "cmd", "command", "win", "meta"}
    if unknown:
        raise KeyError_(f"Unknown modifier in {combo!r}: {', '.join(sorted(unknown))}")
    return mods, parts[-1]


_MOD_NAMES = {"ctrl": "Ctrl", "control": "Ctrl", "cmd": "Cmd", "command": "Cmd", "meta": "Cmd", "win": "Cmd",
              "alt": "Alt", "option": "Alt", "opt": "Alt", "shift": "Shift"}
_KEY_NAMES = {"del": "Delete", "delete": "Delete", "esc": "Escape", "escape": "Escape", "return": "Enter",
              "enter": "Enter", "backspace": "Backspace", "space": "Space", "tab": "Tab", "left": "Left",
              "right": "Right", "up": "Up", "down": "Down", "home": "Home", "end": "End",
              "pageup": "PageUp", "pagedown": "PageDown", "insert": "Insert"}


def canonical(combo):
    """One spelling per shortcut, e.g. 'shift+ctrl+z' -> 'Ctrl+Shift+Z', so keys can be compared."""
    mods, key = parse(combo)
    names = {_MOD_NAMES[m] for m in mods}
    k = key.lower()
    key = _KEY_NAMES.get(k) or (key.upper() if len(key) == 1 else key[:1].upper() + key[1:])
    return "+".join([m for m in ("Ctrl", "Cmd", "Alt", "Shift") if m in names] + [key])


# ---------------------------------------------------------------- Windows
if SYSTEM == "Windows":
    import ctypes
    import ctypes.wintypes as wt

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                    ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                    ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]

    class _UNION(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wt.DWORD), ("u", _UNION)]

    EnumProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    # Declared types: window handles are pointer-sized on 64-bit Windows, and without these
    # ctypes would squeeze them into 32-bit ints, so "is Resolve in front?" could compare wrong.
    for _name, _args, _res in (
            ("SendInput", (wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int), wt.UINT),
            ("VkKeyScanW", (wt.WCHAR,), ctypes.c_short),
            ("MapVirtualKeyW", (wt.UINT, wt.UINT), wt.UINT),
            ("GetForegroundWindow", (), wt.HWND),
            ("SetForegroundWindow", (wt.HWND,), wt.BOOL),
            ("BringWindowToTop", (wt.HWND,), wt.BOOL),
            ("ShowWindow", (wt.HWND, ctypes.c_int), wt.BOOL),
            ("IsIconic", (wt.HWND,), wt.BOOL),
            ("IsWindow", (wt.HWND,), wt.BOOL),
            ("IsWindowVisible", (wt.HWND,), wt.BOOL),
            ("GetWindowTextLengthW", (wt.HWND,), ctypes.c_int),
            ("GetWindowTextW", (wt.HWND, wt.LPWSTR, ctypes.c_int), ctypes.c_int),
            ("GetWindowThreadProcessId", (wt.HWND, ctypes.POINTER(wt.DWORD)), wt.DWORD),
            ("GetWindowRect", (wt.HWND, ctypes.POINTER(wt.RECT)), wt.BOOL),
            ("AttachThreadInput", (wt.DWORD, wt.DWORD, wt.BOOL), wt.BOOL),
            ("EnumWindows", (EnumProc, wt.LPARAM), wt.BOOL),
            ("GetAsyncKeyState", (ctypes.c_int,), ctypes.c_short),
            ("SwitchToThisWindow", (wt.HWND, wt.BOOL), None),
            ("RegisterHotKey", (wt.HWND, ctypes.c_int, wt.UINT, wt.UINT), wt.BOOL),
            ("UnregisterHotKey", (wt.HWND, ctypes.c_int), wt.BOOL),
            ("PeekMessageW", (ctypes.c_void_p, wt.HWND, wt.UINT, wt.UINT, wt.UINT), wt.BOOL),
            ("SendMessageTimeoutW", (wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM, wt.UINT, wt.UINT,
                                     ctypes.POINTER(ctypes.c_size_t)), ctypes.c_ssize_t)):
        _fn = getattr(user32, _name)
        _fn.argtypes, _fn.restype = _args, _res
    kernel32.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    kernel32.OpenProcess.restype = wt.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = (wt.HANDLE, wt.DWORD, wt.LPWSTR, ctypes.POINTER(wt.DWORD))
    kernel32.QueryFullProcessImageNameW.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = (wt.HANDLE,)
    kernel32.GetCurrentThreadId.restype = wt.DWORD

    def window_pid(h):
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        return pid.value

    def window_title(h):
        n = user32.GetWindowTextLengthW(h)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(h, buf, n + 1)
        return buf.value

    VK = {"backspace": 0x08, "tab": 0x09, "enter": 0x0D, "return": 0x0D, "escape": 0x1B, "esc": 0x1B,
          "space": 0x20, "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24, "left": 0x25,
          "up": 0x26, "right": 0x27, "down": 0x28, "insert": 0x2D, "delete": 0x2E, "del": 0x2E}
    VK.update({f"f{i}": 0x6F + i for i in range(1, 13)})
    EXTENDED = {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E}
    MODS = {"ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "option": 0x12, "opt": 0x12,
            "win": 0x5B, "meta": 0x5B, "cmd": 0x11, "command": 0x11}

    def _vk(key):
        k = key.lower()
        if k in VK:
            return VK[k]
        if len(key) == 1:
            r = user32.VkKeyScanW(key)
            if r == -1:
                raise KeyError_(f"This keyboard layout has no key for {key!r}")
            return r & 0xFF
        raise KeyError_(f"Unknown key {key!r}")

    def _input(vk, up):
        flags = 0x2 if up else 0
        if vk in EXTENDED:
            flags |= 0x1
        scan = user32.MapVirtualKeyW(vk, 0)
        i = INPUT(type=1)
        i.u.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
        return i

    def _proc_name(pid):
        h = kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wt.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return os.path.basename(buf.value).lower()
            return ""
        finally:
            kernel32.CloseHandle(h)

    def _windows():
        out = []

        def cb(h, _):
            if user32.IsWindowVisible(h):
                n = user32.GetWindowTextLengthW(h)
                if n:
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(h, buf, n + 1)
                    pid = wt.DWORD()
                    user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
                    r = wt.RECT()
                    user32.GetWindowRect(h, ctypes.byref(r))
                    out.append((h, pid.value, buf.value, (r.right - r.left) * (r.bottom - r.top)))
            return True

        user32.EnumWindows(EnumProc(cb), 0)
        return out


class Driver:
    """Sends shortcuts to Resolve. One instance per server."""

    def __init__(self):
        self.available = SYSTEM in ("Windows", "Darwin")
        self.panel_title = "FS Text-based Editor"

    # ----- Windows -----
    def _win_resolve(self):
        # remembered from last time, as long as that window still exists
        h = getattr(self, "_resolve_hwnd", None)
        if h and user32.IsWindow(h) and user32.IsWindowVisible(h):
            return h
        # Resolve's own windows first (by program, so a browser tab titled "DaVinci Resolve"
        # can't be mistaken for it); a title match only if the program name is unexpected
        by_program, by_title = None, None
        for h, pid, title, area in _windows():
            if title == self.panel_title:
                continue
            if _proc_name(pid) == "resolve.exe":
                if by_program is None or area > by_program[1]:
                    by_program = (h, area)
            elif title.lower().startswith("davinci resolve"):
                if by_title is None or area > by_title[1]:
                    by_title = (h, area)
        best = by_program or by_title
        self._resolve_hwnd = best[0] if best else None
        return self._resolve_hwnd

    def _win_panel(self):
        for h, pid, title, area in _windows():
            if title == self.panel_title:
                return h
        return None

    def _win_focus(self, h):
        if not h:
            return False
        if user32.GetForegroundWindow() == h:
            return True
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)
        for _ in range(3):
            fg = user32.GetForegroundWindow()
            fg_tid = user32.GetWindowThreadProcessId(fg, None)
            me = kernel32.GetCurrentThreadId()
            attached = fg_tid and fg_tid != me and user32.AttachThreadInput(me, fg_tid, True)
            user32.BringWindowToTop(h)
            user32.SetForegroundWindow(h)
            if attached:
                user32.AttachThreadInput(me, fg_tid, False)
            for _ in range(20):
                if user32.GetForegroundWindow() == h:
                    return True
                time.sleep(0.025)
        return False

    def _win_send(self, combo, hold=0.0):
        mods, key = parse(combo)
        mvk = []
        for m in ("ctrl", "control", "cmd", "command", "shift", "alt", "option", "opt", "win", "meta"):
            if m in mods and MODS[m] not in mvk:
                mvk.append(MODS[m])
        vk = _vk(key)
        downs = [_input(m, False) for m in mvk] + [_input(vk, False)]
        ups = [_input(vk, True)] + [_input(m, True) for m in reversed(mvk)]
        # With hold, the key stays down for a moment like a real press: a playing Resolve checks
        # whether Space is *held* and misses one pressed and released in the same instant.
        batches = [downs, ups] if hold else [downs + ups]
        for i, seq in enumerate(batches):
            if i:
                time.sleep(hold)
            arr = (INPUT * len(seq))(*seq)
            if user32.SendInput(len(seq), arr, ctypes.sizeof(INPUT)) != len(seq):
                raise KeyError_("Windows blocked the simulated key press.")

    # ----- macOS -----
    MAC_CODES = {"backspace": 51, "delete": 117, "del": 117, "enter": 36, "return": 36, "escape": 53,
                 "esc": 53, "tab": 48, "space": 49, "left": 123, "right": 124, "down": 125, "up": 126,
                 "home": 115, "end": 119, "pageup": 116, "pagedown": 121}

    def _osa(self, script):
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=5)
        if r.returncode:
            msg = r.stderr.strip()
            if "not allowed" in msg or "1002" in msg or "assistive" in msg:
                raise KeyError_("macOS needs permission: System Settings > Privacy & Security > "
                                "Accessibility, then allow DaVinci Resolve.")
            raise KeyError_(msg or "AppleScript failed")
        return r.stdout.strip()

    def _mac_send(self, combo):
        mods, key = parse(combo)
        using = []
        for names, word in ((("cmd", "command", "meta", "win"), "command down"),
                            (("ctrl", "control"), "control down"),
                            (("shift",), "shift down"), (("alt", "option", "opt"), "option down")):
            if mods & set(names):
                using.append(word)
        u = f" using {{{', '.join(using)}}}" if using else ""
        k = key.lower()
        if k in self.MAC_CODES:
            act = f"key code {self.MAC_CODES[k]}{u}"
        elif len(key) == 1:
            act = f'keystroke "{key.lower() if key.isalpha() else key}"{u}'
        else:
            raise KeyError_(f"Unknown key {key!r}")
        self._osa(f'tell application "System Events" to {act}')

    # ----- public -----
    def focus_resolve(self):
        if SYSTEM == "Windows":
            if not self._win_focus(self._win_resolve()):
                raise KeyError_("Couldn't bring DaVinci Resolve to the front.")
        elif SYSTEM == "Darwin":
            self._osa('tell application "System Events" to set frontmost of '
                      '(first process whose name is "Resolve") to true')
            time.sleep(0.1)  # macOS activates asynchronously
        else:
            raise KeyError_("Native editing needs Windows or macOS.")

    def focus_panel_quick(self, limit=0.35):
        """Bring the panel back without waiting on Resolve. Returns True if it's in front.

        The usual way ties our input to the front window's (Resolve's), and while Resolve is busy
        playing, Windows then makes us wait on it - for seconds. Having just pressed a key, we're
        allowed to switch windows directly, so that's tried first, then Windows' own switcher."""
        if SYSTEM != "Windows":
            self.focus_panel()
            return True
        ta = time.time()
        h = getattr(self, "_panel_hwnd", None)
        if not (h and user32.IsWindow(h)):  # looked up once: listing windows can be slow while Resolve is busy
            h = self._panel_hwnd = self._win_panel()
        if not h:
            self.last_back = "panel window not found"
            return False
        t0 = time.time()
        user32.SetForegroundWindow(h)
        t1 = time.time()
        tried_switch = False
        ok = False
        while time.time() - t1 < limit:
            if user32.GetForegroundWindow() == h:
                ok = True
                break
            if not tried_switch and time.time() - t1 > 0.1:
                user32.SwitchToThisWindow(h, True)
                tried_switch = True
            time.sleep(0.02)
        self.last_back = (f"find {int((t0 - ta) * 1000)} ms, switch {int((t1 - t0) * 1000)} ms, "
                          f"in front after {int((time.time() - t1) * 1000)} ms" + ("" if ok else " (not in front)"))
        return ok

    def resolve_window_info(self):
        """Which Resolve window keys are sent to: title and size, for the log."""
        if SYSTEM != "Windows":
            return "Resolve"
        h = self._win_resolve()
        if not h:
            return "no Resolve window found"
        n = user32.GetWindowTextLengthW(h)
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(h, buf, n + 1)
        r = wt.RECT()
        user32.GetWindowRect(h, ctypes.byref(r))
        return f"“{buf.value}” {r.right - r.left}x{r.bottom - r.top}"

    def focus_panel(self):
        try:
            if SYSTEM == "Windows":
                self._win_focus(self._win_panel())
            elif SYSTEM == "Darwin":
                self._osa(f'tell application "System Events" to set frontmost of '
                          f'(first process whose unix id is {os.getppid()}) to true')
        except Exception:
            pass

    def type_text(self, text):
        """Type text into whatever has the keyboard (a Resolve dialog's name box), character by
        character, layout-independent (Windows' Unicode key events)."""
        if SYSTEM != "Windows":
            return False
        seq = []
        for ch in text:
            for up in (False, True):
                i = INPUT(type=1)
                i.u.ki = KEYBDINPUT(0, ord(ch), 0x0004 | (0x2 if up else 0), 0, 0)  # KEYEVENTF_UNICODE
                seq.append(i)
        if seq:
            arr = (INPUT * len(seq))(*seq)
            user32.SendInput(len(seq), arr, ctypes.sizeof(INPUT))
        return True

    def resolve_windows(self):
        """Resolve's open windows, as [(handle, title)] (None where windows can't be seen)."""
        if SYSTEM != "Windows":
            return None
        return [(h, title) for h, pid, title, area in _windows() if _proc_name(pid) == "resolve.exe"]

    def resolve_window_titled(self, words):
        """Is a window of Resolve's whose title contains `words` open (a dialog, say)?"""
        if SYSTEM != "Windows":
            return None
        words = words.lower()
        return any(_proc_name(pid) == "resolve.exe" and words in title.lower()
                   for h, pid, title, area in _windows())

    def resolve_in_front(self):
        if SYSTEM == "Windows":
            h = self._win_resolve()
            return bool(h) and user32.GetForegroundWindow() == h
        return True

    def wait_handled(self, timeout=1.0):
        """Wait until Resolve's interface has worked through its queue, keys included.

        A busy Resolve (playing) reads keys late; switching away before it has means it handles
        "you're no longer in front" first and then drops the key. Windows answers a "nothing"
        message only once Resolve's interface thread gets to it, so two of those in a row mean the
        key before them has been dealt with. Returns how long that took (seconds), or None."""
        t0 = time.time()
        if SYSTEM == "Windows":
            h = self._win_resolve()
            if not h:
                return None
            res = ctypes.c_size_t(0)
            for _ in range(2):  # 0x0002: SMTO_ABORTIFHUNG - don't wait on a hung Resolve
                user32.SendMessageTimeoutW(h, 0x0000, 0, 0, 0x0002, int(timeout * 1000), ctypes.byref(res))
        else:
            time.sleep(0.15)
        return time.time() - t0

    def send(self, combo, wait=0.09, hold=0.0):
        if SYSTEM == "Windows":
            self._win_send(combo, hold)
        elif SYSTEM == "Darwin":
            self._mac_send(combo)
        else:
            raise KeyError_("Native editing needs Windows or macOS.")
        time.sleep(wait)


class Hotkey:
    """A global shortcut (Ctrl+G by default) that's active only while Resolve is the front window,
    so it doesn't take the key from other programs. Calls `action()` (on its own thread) when
    pressed. Windows only: elsewhere it does nothing."""

    MODS = {"ctrl": 0x2, "control": 0x2, "alt": 0x1, "shift": 0x4, "win": 0x8}

    def __init__(self, driver, combo, action):
        self.d, self.combo, self.action = driver, combo, action
        self.running = SYSTEM == "Windows" and bool(combo)
        if self.running:
            threading.Thread(target=self._run, daemon=True).start()

    def _parse(self):
        parts = [p.strip().lower() for p in self.combo.split("+")]
        mods = 0
        for m in parts[:-1]:
            mods |= self.MODS.get(m, 0)
        key = parts[-1]
        vk = ord(key.upper()) if len(key) == 1 else VK.get(key, 0) if "VK" in globals() else 0
        return mods | 0x4000, vk  # 0x4000: MOD_NOREPEAT (holding it down doesn't repeat)

    def _run(self):
        import time as _t
        mods, vk = self._parse()
        if not vk:
            return
        registered = False
        msg = (ctypes.c_byte * 48)()  # a MSG structure (64-bit)
        while self.running:
            try:
                front = self.d.resolve_in_front()
            except Exception:
                front = False
            if front and not registered:
                registered = bool(user32.RegisterHotKey(None, 1, mods, vk))
            elif not front and registered:
                user32.UnregisterHotKey(None, 1)
                registered = False
            while user32.PeekMessageW(msg, None, 0x0312, 0x0312, 1):  # WM_HOTKEY, removed from the queue
                threading.Thread(target=self.action, daemon=True).start()
            _t.sleep(0.03)
        if registered:
            user32.UnregisterHotKey(None, 1)

    def stop(self):
        self.running = False
