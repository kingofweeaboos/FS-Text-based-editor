"""Model downloads (Whisper, the alignment models) that never leave a job sitting at 1%.

- A model already on disk is used from disk, with no check online first: on a slow or flaky
  connection that check alone could hang.
- A model that isn't on disk is downloaded while its progress is reported (watched from the size
  of the files arriving in Hugging Face's cache), so the panel can say "120 of 380 MB".
- If nothing arrives for STALL seconds, the job stops with a clear message instead of waiting
  forever. Hugging Face resumes partial downloads, so trying again carries on where it stopped.
"""
from __future__ import annotations

import os
import threading
import time

STALL = 90  # seconds without a byte arriving before a download counts as stalled


class DownloadStalled(RuntimeError):
    pass


def _repo_dir(repo_id):
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        HF_HUB_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    return os.path.join(HF_HUB_CACHE, "models--" + repo_id.replace("/", "--"))


def _bytes_so_far(repo_id):
    total = 0
    for root, _, files in os.walk(_repo_dir(repo_id)):
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                try:
                    total += os.path.getsize(p)
                except OSError:
                    pass
    return total


def fetch(repo_id, do_download, label, report=lambda text: None, expected_mb=None, stall=STALL):
    """Run `do_download()` (which fetches into Hugging Face's cache), reporting progress through
    `report("Downloading …: 120 of 380 MB")`, and stopping with DownloadStalled if nothing arrives
    for `stall` seconds. Returns what `do_download` returns."""
    box = {}

    def run():
        try:
            box["result"] = do_download()
        except BaseException as e:  # handed to the caller
            box["error"] = e
    th = threading.Thread(target=run, daemon=True)
    start_bytes = _bytes_so_far(repo_id)
    th.start()
    last_bytes, last_change = start_bytes, time.time()
    while th.is_alive():
        th.join(1.0)
        now_bytes = _bytes_so_far(repo_id)
        if now_bytes != last_bytes:
            last_bytes, last_change = now_bytes, time.time()
        mb = now_bytes / 1e6
        report(f"Downloading {label}: {mb:,.0f} of about {expected_mb:,} MB" if expected_mb
               else f"Downloading {label}: {mb:,.0f} MB so far")
        if time.time() - last_change > stall:
            raise DownloadStalled(
                f"The download of {label} stopped arriving ({mb:,.0f} MB so far). Check the internet "
                f"connection and try again: it carries on from where it stopped.")
    report("")
    if "error" in box:
        raise box["error"]
    return box.get("result")
