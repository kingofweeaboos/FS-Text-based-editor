"""A stand-in for Resolve that takes its time, for testing the worker process."""
import os
import threading
import time


class SlowBridge:
    lock = threading.Lock()

    def __init__(self):
        self.t = 5.0

    def _wait(self):
        try:
            time.sleep(float(open(os.environ["SLOW_FILE"]).read() or 0))  # seconds Resolve takes to answer now
        except (OSError, ValueError, KeyError):
            pass

    def playhead(self):
        self._wait()
        return self.t

    def seek(self, t):
        self._wait()
        self.t = t
        return True

    def signature(self):
        self._wait()
        return "sig-1"

    def timeline(self):
        return object()

    def tl_info(self, tl):
        self._wait()
        return {"name": "Interview Edit"}

    def reset(self):
        pass


def make():
    return SlowBridge()
