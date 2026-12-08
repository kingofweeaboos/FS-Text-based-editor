"""NVIDIA's GPU libraries (CUDA 12, cuDNN 9) for word alignment on the GPU (Windows).

ONNX Runtime's GPU build loads cuDNN 9, which comes in several files. With only some of them
findable (a partial copy from another program, say), cuDNN stops the whole helper ("Could not
locate cudnn_graph64_9.dll ... Cannot load symbol cudnnCreate"). So the installer puts NVIDIA's
own packages (nvidia-cudnn-cu12 and friends) into the plugin's environment, and the helper loads
them first - before Whisper or ONNX Runtime load anything - so everything uses this complete set.
Windows reuses a library already loaded under the same name, which is what makes "first" work.
"""
from __future__ import annotations

import os
import sys

# Load order: each after what it depends on
ORDER = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll",
         "cudnn_graph64_9.dll", "cudnn_engines_precompiled64_9.dll", "cudnn_engines_runtime_compiled64_9.dll",
         "cudnn_heuristic64_9.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll", "cudnn_adv64_9.dll", "cudnn64_9.dll")

_done = None


def nvidia_dirs(roots=None):
    """The `bin` folders of NVIDIA's packages in this environment (nvidia/cudnn/bin and so on)."""
    roots = roots if roots is not None else [p for p in sys.path if p and os.path.isdir(p)]
    out = []
    for root in roots:
        base = os.path.join(root, "nvidia")
        if not os.path.isdir(base):
            continue
        for pkg in sorted(os.listdir(base)):
            b = os.path.join(base, pkg, "bin")
            if os.path.isdir(b) and b not in out:
                out.append(b)
    return out


def prepare(roots=None, load=None, log=print):
    """Make NVIDIA's packaged libraries findable, and load them first. Safe to call again (does
    the work once). Returns {"dirs": [...], "loaded": [...], "missing": [...]}."""
    global _done
    usual = roots is None and load is None
    if usual and _done is not None:
        return _done
    dirs = nvidia_dirs(roots)
    result = {"dirs": dirs, "loaded": [], "missing": []}
    if load is None:
        if os.name != "nt" or not dirs:
            if usual:
                _done = result
            return result
        import ctypes

        def load(path):
            ctypes.WinDLL(path)
    for d in dirs:  # (cuDNN finds its own pieces through the normal search: PATH covers that too)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
        if d not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    where = {}
    for d in dirs:
        for f in os.listdir(d):
            where.setdefault(f.lower(), os.path.join(d, f))
    for name in ORDER:
        path = where.get(name.lower())
        if not path:
            result["missing"].append(name)
            continue
        try:
            load(path)
            result["loaded"].append(name)
        except OSError as e:
            result["missing"].append(f"{name} ({e})")
    if dirs:
        log(f"[gpu] NVIDIA libraries from the plugin's environment: {len(result['loaded'])} loaded"
            + (f"; missing: {', '.join(result['missing'])}" if result["missing"] else ""))
    if usual:
        _done = result
    return result
