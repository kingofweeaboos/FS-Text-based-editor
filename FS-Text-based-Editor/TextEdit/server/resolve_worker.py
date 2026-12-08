"""The regular questions to Resolve, asked from a process of their own.

Resolve's scripting module doesn't let go of Python while it waits for an answer, so when Resolve
is busy (starting playback, playing) a single "where's your playhead?" froze every thread of the
helper for seconds: the playback clock couldn't tell the panel that playback had started or
stopped. The things asked over and over (playhead, status, has-the-timeline-changed, moving the
playhead) now go through this process. If Resolve is slow, only this process waits; the helper
gets an answer within a short time limit or carries on with what it knew.

This file is both sides:
  - run as a script, it is the worker: one JSON request per line on stdin, one reply per line
  - imported, `ResolveWorker` is the helper's handle on it
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

OPS = ("playhead", "seek", "signature", "status")


def serve(bridge, lines, write):
    """Answer requests from `lines` with `write(reply_dict)`, using `bridge` for Resolve."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        out = {"id": req.get("id")}
        try:
            op = req.get("op")
            if op == "playhead":
                out["value"] = bridge.playhead()
            elif op == "seek":
                out["value"] = bool(bridge.seek(float(req["args"][0])))
            elif op == "signature":
                out["value"] = bridge.signature()
            elif op == "status":
                from resolve_bridge import NoTimeline
                try:
                    with bridge.lock:
                        info = bridge.tl_info(bridge.timeline())
                    out["value"] = {"connected": True, "timeline": info["name"]}
                except NoTimeline:  # (connected; the project just has no timeline open)
                    out["value"] = {"connected": True, "timeline": None}
            else:
                out["error"] = f"unknown request {op!r}"
        except Exception as e:  # Resolve closed, no project, no timeline...
            out["error"] = str(e)
            try:
                bridge.reset()
            except Exception:
                pass
        write(out)


def _main():
    os.environ["TEXTEDIT_WORKER"] = "1"  # (so its log lines say which process they're from)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from resolve_bridge import ResolveBridge, load_dvr
    if not os.environ.get("TEXTEDIT_WORKER_BRIDGE"):
        try:
            load_dvr()  # Resolve's scripting library first, before anything else loads (see server.py)
        except Exception:
            pass
    # replies go out on the real stdout; anything else that prints goes to the log instead
    reply = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    sys.stdout = sys.stderr

    def write(obj):
        try:
            reply.write(json.dumps(obj) + "\n")
            reply.flush()
        except (OSError, ValueError):
            raise SystemExit(0)  # the helper has gone (Resolve closed, or it was restarted): so do we

    bridge = ResolveBridge()
    stand_in = os.environ.get("TEXTEDIT_WORKER_BRIDGE")  # tests: "module:factory" instead of Resolve
    if stand_in:
        import importlib
        mod, fn = stand_in.split(":")
        bridge = getattr(importlib.import_module(mod), fn)()
    serve(bridge, sys.stdin, write)


class ResolveWorker:
    """The helper's side: ask the worker, wait only so long, never pile requests up."""

    def __init__(self, cmd=None):
        self.cmd = cmd or [sys.executable, os.path.abspath(__file__)]
        self.proc = None
        self.lock = threading.Lock()
        self.waiting = {}      # id -> [event, reply]
        self.unanswered = 0    # requests sent that haven't come back (Resolve is being slow)
        self.next_id = 0

    def _start(self):
        flags = 0x08000000 if os.name == "nt" else 0  # no console window
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", bufsize=1, creationflags=flags)
        proc = self.proc

        def read():
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                with self.lock:
                    slot = self.waiting.pop(msg.get("id"), None)
                    self.unanswered = max(0, self.unanswered - 1)
                if slot:
                    slot[1] = msg
                    slot[0].set()
            with self.lock:  # the worker went away: nothing more is coming
                self.unanswered = 0
                for slot in self.waiting.values():
                    slot[0].set()
                self.waiting.clear()
        threading.Thread(target=read, daemon=True).start()

    def busy(self):
        return self.unanswered > 0

    def call(self, op, *args, timeout=0.5, skip_if_busy=True):
        """The worker's answer, or None if Resolve didn't answer in time (or is still busy with an
        earlier question and skip_if_busy is set - asking again would only queue up behind it)."""
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                try:
                    self._start()
                except OSError:
                    return None
            if skip_if_busy and self.unanswered:
                return None
            self.next_id += 1
            rid = self.next_id
            slot = [threading.Event(), None]
            self.waiting[rid] = slot
            self.unanswered += 1
            try:
                self.proc.stdin.write(json.dumps({"id": rid, "op": op, "args": list(args)}) + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):
                self.waiting.pop(rid, None)
                self.unanswered = max(0, self.unanswered - 1)
                return None
        slot[0].wait(timeout)
        msg = slot[1]
        if msg is None:
            with self.lock:
                self.waiting.pop(rid, None)  # too late now; the reply is dropped when it arrives
            return None
        return msg.get("value") if "error" not in msg else {"error": msg["error"]} if op == "status" else None

    def stop(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.stdin.close()
                    self.proc.terminate()
                except OSError:
                    pass
            self.proc = None


if __name__ == "__main__":
    _main()
