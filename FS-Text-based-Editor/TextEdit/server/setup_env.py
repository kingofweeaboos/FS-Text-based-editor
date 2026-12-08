"""Sets up the plugin's Python environment, run by the installers.

The environment is kept between installs and only changed when it needs to be: it records what it
was built from (the Python version, the package list, and whether the GPU build of ONNX Runtime is
used). If that still matches and it works, nothing is downloaded at all, so an update just copies
the plugin's files. If only the package list changed, the new or different packages are installed
into it. It's rebuilt from scratch only if it's missing or broken, the Python version changed, or
the installer is run with "fresh".

    python setup_env.py <data folder> [fresh]
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STAMP_VERSION = 2  # 2: NVIDIA's CUDA/cuDNN packages are part of the GPU setup
GPU_BUILD = "onnxruntime-gpu>=1.20,<1.23"
# NVIDIA's own libraries, so the GPU has a complete set however the computer is set up: CUDA 12 and
# cuDNN 9 (all its pieces; with some missing, cuDNN stops the whole helper). About 1-1.5 GB, once.
# (cuBLAS capped: its 12.9.3 release has no Windows download)
GPU_LIBRARIES = ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12<=12.9.2.10", "nvidia-cufft-cu12", "nvidia-cudnn-cu12>=9,<10"]


def _python_in(venv):
    return os.path.join(venv, "Scripts", "python.exe") if os.name == "nt" else os.path.join(venv, "bin", "python3")


def _quiet(args):
    return subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def _run(args):
    r = subprocess.run(args)
    if r.returncode != 0:
        raise SystemExit(f"Setup failed running: {' '.join(args[:4])} ...")


def main(argv):
    data = argv[1]
    fresh = "fresh" in [a.lower() for a in argv[2:]]
    requirements = os.environ.get("TEXTEDIT_REQUIREMENTS") or os.path.join(HERE, "requirements.txt")
    check = os.environ.get("TEXTEDIT_SETUP_CHECK", "import faster_whisper, onnxruntime")
    venv = os.path.join(data, "venv")
    vpy = _python_in(venv)
    stamp = os.path.join(venv, "textedit-built-from.json")
    gpu = os.name == "nt" and shutil.which("nvidia-smi") is not None and not os.environ.get("TEXTEDIT_NO_GPU")
    with open(requirements, "rb") as f:
        packages = hashlib.sha1(f.read()).hexdigest()[:12]
    want = {"v": STAMP_VERSION, "python": ".".join(platform.python_version_tuple()[:2]),
            "packages": packages, "gpu": gpu}
    try:
        with open(stamp, encoding="utf-8") as f:
            have = json.load(f)
        have = {k: v for k, v in have.items() if k != "gpu_active"}  # (what was asked for is what counts)
    except (OSError, ValueError, AttributeError):
        have = None
    exists = os.path.exists(vpy) and _quiet([vpy, "-c", "import sys"])
    works = exists and _quiet([vpy, "-c", check])

    if not fresh and works and have == want:
        print("1/3  Your Python environment is up to date: nothing to download.")
        print("2/3  (skipped)")
        return 0

    if fresh or not exists or not have or have.get("python") != want["python"]:
        why = ("as asked" if fresh else "it wasn't there" if not exists
               else "Python's version changed" if have and have.get("python") != want["python"]
               else "it was made by an older installer")
        print(f"1/3  Creating the Python environment in {venv} ({why})")
        shutil.rmtree(venv, ignore_errors=True)
        _run([sys.executable, "-m", "venv", venv])
        _quiet([vpy, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])
        print("2/3  Installing the speech engine (faster-whisper). This can take a few minutes.")
    else:
        print("1/3  Keeping your Python environment; installing only what changed.")
        print("2/3  Checking the speech engine's packages.")
    _run([vpy, "-m", "pip", "install", "-r", requirements])

    gpu_active = False
    if gpu:
        # The package list asks for ONNX Runtime's regular build, which installing it may have put
        # back on top of the GPU build (both are the same "onnxruntime" underneath): take the
        # regular one out and lay the GPU build's files down again.
        print("     NVIDIA GPU found: using ONNX Runtime's GPU build for word alignment")
        _quiet([vpy, "-m", "pip", "uninstall", "-y", "onnxruntime"])
        if _quiet([vpy, "-m", "pip", "install", "--quiet", "--force-reinstall", "--no-deps", GPU_BUILD]):
            gpu_active = True
            print("     Adding NVIDIA's CUDA and cuDNN libraries (about 1-1.5 GB the first time; kept after that)")
            if not _quiet([vpy, "-m", "pip", "install", "--quiet"] + GPU_LIBRARIES):
                print("     Couldn't install them; alignment will use the GPU only if the computer has them already.")
        else:
            print("     Couldn't install it; word alignment will run on the CPU instead.")
            _quiet([vpy, "-m", "pip", "install", "--quiet", "onnxruntime"])

    if not _quiet([vpy, "-c", check]):
        raise SystemExit("Setup finished, but the speech engine doesn't load. Run the installer again with: fresh")
    with open(stamp, "w", encoding="utf-8") as f:
        json.dump(dict(want, gpu_active=gpu_active), f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
