"""Moving FS Text-based Editor's data to another computer: one .zip with the transcripts (with
your edits), the Mute Bleed / multi-camera analyses, the voice fingerprints and the names & terms
list. Everything in it is found by what each recording is (its content), not where it lives, so it
works whatever drive or system the media is on over there.

The downloaded models can go along too, in a "models" folder next to it: laid out as Hugging
Face keeps them (refs/ and snapshots/, as plain files), so over there they're simply put back in
its cache and found without downloading. Only the models this plugin uses.

Only plain JSON and arrays go in and come out: nothing in the file is ever run, and only files
with the names this module writes are taken from it.
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
import zipfile

import analysis_store
import transcriber

FORMAT = 1
SAFE = re.compile(r"^(cache/c-[0-9a-f]{24}(\.lvl)?\.json|analysis/[0-9a-f]{20}\.(json|npz)|"
                  r"analysis/fp-c-[0-9a-f]{24}\.npz|analysis/index\.json|names\.json|manifest\.json)$")
OLD_TRANSCRIPT = re.compile(r"^[0-9a-f]{40}\.json$")  # (kept by path, before 2.37)
MAX_SIZE = 4 << 30   # bytes unpacked: a guard against a broken or hostile file


def prepare(medias):
    """Move the transcripts and fingerprints of these recordings (all the open project uses) over
    to being kept by content, and give analyses their content ids, so they can go in the file."""
    for m in medias:
        try:
            transcriber._cache_path(m)
            analysis_store._fp_path(m)
        except Exception:
            pass
    try:
        analysis_store.relocate(medias)
    except Exception:
        pass


def prepare_old(medias):
    """Like prepare, but only for recordings that still have a transcript kept the old way (by
    path): quick, for going through every project (most media then needs no reading at all)."""
    old = [m for m in medias if m and os.path.exists(transcriber._old_cache_path(m))]
    prepare(old)
    return len(old)


def left_behind():
    """Transcripts still kept the old way (by path): from projects not opened since updating."""
    try:
        return sum(1 for f in os.listdir(transcriber.CACHE) if OLD_TRANSCRIPT.match(f))
    except OSError:
        return 0


def export(dest_dir, names=(), version=""):
    """Write the data file into dest_dir. {"path", "transcripts", "analyses", "fingerprints", "left_behind"}."""
    stamp = time.strftime("%Y-%m-%d %H%M")
    path = os.path.join(dest_dir, f"FS Text-based Editor data {stamp}.zip")
    counts = {"transcripts": 0, "analyses": 0, "fingerprints": 0}
    with zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(transcriber.CACHE)):
            arc = "cache/" + f
            if SAFE.match(arc):
                z.write(os.path.join(transcriber.CACHE, f), arc)
                counts["transcripts"] += not f.endswith(".lvl.json")
        idx = analysis_store._index()
        keep = {u: e for u, e in idx.items() if e.get("ids")}  # (others can't be found over there)
        for uid in keep:
            base = analysis_store._name(uid)
            for ext in (".json", ".npz"):
                p = os.path.join(analysis_store.DIR, base + ext)
                if os.path.exists(p):
                    z.write(p, f"analysis/{base}{ext}")
            counts["analyses"] += 1
        if keep:
            z.writestr("analysis/index.json", json.dumps(keep))
        if os.path.isdir(analysis_store.DIR):
            for f in sorted(os.listdir(analysis_store.DIR)):
                if SAFE.match("analysis/" + f) and f.startswith("fp-c-"):
                    z.write(os.path.join(analysis_store.DIR, f), "analysis/" + f)
                    counts["fingerprints"] += 1
        z.writestr("names.json", json.dumps(list(names)))
        z.writestr("manifest.json", json.dumps({"app": "FS Text-based Editor", "format": FORMAT,
                                                "version": version, "made": time.time(), **counts}))
    os.replace(path + ".tmp", path)
    return {"path": path, **counts, "left_behind": left_behind()}


def _newer(info, local):
    """Is the file's copy newer than the one here?"""
    try:
        here = os.stat(local).st_mtime
    except OSError:
        return True
    return time.mktime(info.date_time + (0, 0, -1)) > here + 2


def import_zip(data, names=()):
    """Bring a data file's contents in, next to what's here: transcripts and fingerprints this
    computer doesn't have, or has older copies of (edits made over there win only if later);
    analyses by the most recently made; the names & terms lists joined. Returns counts and the
    joined names."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("That isn't an FS Text-based Editor data file (it isn't a .zip).")
    with z:
        entries = {i.filename: i for i in z.infolist()}
        if "manifest.json" not in entries:
            raise ValueError("That isn't an FS Text-based Editor data file (made with Export data).")
        try:
            manifest = json.loads(z.read("manifest.json"))
        except ValueError:
            raise ValueError("That data file is damaged.")
        if manifest.get("app") != "FS Text-based Editor":
            raise ValueError("That isn't an FS Text-based Editor data file (made with Export data).")
        if int(manifest.get("format", 0)) > FORMAT:
            raise ValueError("That data file was made by a newer version of FS Text-based Editor: update this one first.")
        if sum(i.file_size for i in entries.values()) > MAX_SIZE:
            raise ValueError("That data file is too large to be one FS Text-based Editor made.")
        got = {"transcripts": 0, "analyses": 0, "fingerprints": 0, "skipped": 0}
        os.makedirs(transcriber.CACHE, exist_ok=True)
        os.makedirs(analysis_store.DIR, exist_ok=True)

        def put(name, dest):
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(z.read(name))
            os.replace(tmp, dest)

        for name, info in entries.items():
            if not SAFE.match(name) or name in ("manifest.json", "names.json", "analysis/index.json"):
                continue
            if name.startswith("cache/"):
                dest = os.path.join(transcriber.CACHE, name[6:])
                if _newer(info, dest):
                    put(name, dest)
                    got["transcripts"] += not name.endswith(".lvl.json")
                else:
                    got["skipped"] += not name.endswith(".lvl.json")
            elif name.startswith("analysis/fp-c-"):
                dest = os.path.join(analysis_store.DIR, name[9:])
                if not os.path.exists(dest):
                    put(name, dest)
                    got["fingerprints"] += 1
        # analyses: whichever was made last, per timeline
        if "analysis/index.json" in entries:
            try:
                theirs = json.loads(z.read("analysis/index.json"))
            except ValueError:
                theirs = {}
            ours = analysis_store._index()
            for uid, e in (theirs.items() if isinstance(theirs, dict) else ()):
                if not isinstance(e, dict) or (uid in ours and ours[uid].get("saved", 0) >= e.get("saved", 0)):
                    continue
                base = analysis_store._name(uid)
                parts = [f"analysis/{base}{ext}" for ext in (".json", ".npz")]
                if not all(p in entries for p in parts):
                    continue
                for p in parts:
                    put(p, os.path.join(analysis_store.DIR, p[9:]))
                ours[uid] = {k: e.get(k) for k in ("name", "saved", "moments", "ids")}
                got["analyses"] += 1
            if got["analyses"]:
                analysis_store._write_index(ours)
        joined = list(names)
        if "names.json" in entries:
            try:
                theirs = json.loads(z.read("names.json"))
            except ValueError:
                theirs = []
            seen = {n.lower() for n in joined}
            for n in theirs if isinstance(theirs, list) else ():
                if isinstance(n, str) and n.strip() and n.lower() not in seen:
                    seen.add(n.lower())
                    joined.append(n)
        got["names_added"] = len(joined) - len(names)
        got["names"] = joined
        got["from_version"] = manifest.get("version")
        return got


# ----- the downloaded models -----
OTHER_REPOS = ("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "nyrahealth/faster_CrisperWhisper",
               "Xenova/wav2vec2-base-960h", "onnx-community/mms-300m-1130-forced-aligner-ONNX",
               "Wespeaker/wespeaker-voxceleb-resnet34-LM", "Chris-Kode/efficientat-mn10-as-onnx")
DATA_NAME = re.compile(r"^FS Text-based Editor data .*\.zip$")
MODEL_FILE = re.compile(r"^models--[A-Za-z0-9_.-]+--[A-Za-z0-9_.-]+/(refs/[A-Za-z0-9_.-]+|snapshots/[0-9a-f]{40}/[A-Za-z0-9_. /-]+)$")


def hub_dir():
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return HF_HUB_CACHE
    except ImportError:
        return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


def known_repos():
    """The models this plugin downloads (Whisper's, the aligners, voice recognition, the sound
    classifier): nothing else in Hugging Face's cache is touched."""
    repos = set(OTHER_REPOS)
    try:
        from faster_whisper.utils import _MODELS
        repos |= set(_MODELS.values())
    except Exception:
        repos |= {f"Systran/faster-whisper-{m}" for m in ("tiny", "base", "small", "medium", "large-v2", "large-v3")}
    return {"models--" + r.replace("/", "--") for r in repos}


def _model_files(hub):
    """{relative path: (source file, size)} of every complete downloaded model of ours."""
    out = {}
    known = known_repos()
    for d in sorted(os.listdir(hub)) if os.path.isdir(hub) else ():
        if d not in known:
            continue
        refs = os.path.join(hub, d, "refs")
        for ref in sorted(os.listdir(refs)) if os.path.isdir(refs) else ():
            try:
                with open(os.path.join(refs, ref), encoding="utf-8") as f:
                    rev = f.read().strip()
            except OSError:
                continue
            snap = os.path.join(hub, d, "snapshots", rev)
            files = {}
            for root, _, names in os.walk(snap):
                for n in names:
                    src = os.path.join(root, n)
                    rel = f"{d}/snapshots/{rev}/" + os.path.relpath(src, snap).replace(os.sep, "/")
                    if n.endswith(".incomplete") or not os.path.isfile(src) or not MODEL_FILE.match(rel):
                        files = None  # (missing or half there: not a model to copy)
                        break
                    files[rel] = (src, os.path.getsize(src))
                if files is None:
                    break
            if files:
                out.update(files)
                out[f"{d}/refs/{ref}"] = (os.path.join(refs, ref), os.path.getsize(os.path.join(refs, ref)))
    return out


def export_models(dest):
    """Copy the downloaded models into dest (the export folder's "models"), skipping any file
    already there at the same size (an earlier export to the same folder). Counts and sizes."""
    copied = skipped = size = 0
    models = set()
    for rel, (src, n) in _model_files(hub_dir()).items():
        models.add(rel.split("/")[0])
        to = os.path.join(dest, *rel.split("/"))
        if os.path.isfile(to) and os.path.getsize(to) == n and "/refs/" not in rel:
            skipped += n
            continue
        os.makedirs(os.path.dirname(to), exist_ok=True)
        shutil.copyfile(src, to + ".tmp")
        os.replace(to + ".tmp", to)
        copied += n
        size += n
    return {"models": sorted(m.split("--", 1)[1].replace("--", "/") for m in models),
            "copied_mb": round(copied / 1e6), "already_mb": round(skipped / 1e6)}


def export_folder(dest_dir, names=(), version="", models=False):
    """The export folder: the data file (replacing any earlier one there) and, if asked, the models."""
    os.makedirs(dest_dir, exist_ok=True)
    for f in os.listdir(dest_dir):
        if DATA_NAME.match(f):
            try:
                os.remove(os.path.join(dest_dir, f))
            except OSError:
                pass
    r = export(dest_dir, names, version)
    r["folder"] = dest_dir
    if models:
        r.update(export_models(os.path.join(dest_dir, "models")))
    return r


def models_missing(files):
    """Of the models files in an export folder ([{"path", "size"}], paths below "models/"), the
    ones this computer doesn't have (at that size). Anything that isn't one of our model files is
    left out."""
    hub = hub_dir()
    known = known_repos()
    out = []
    for f in files if isinstance(files, list) else ():
        rel, n = str(f.get("path", "")), int(f.get("size", -1))
        if not MODEL_FILE.match(rel) or ".." in rel.split("/") or rel.split("/")[0] not in known:
            continue
        here = os.path.join(hub, *rel.split("/"))
        if "/refs/" in rel or not (os.path.isfile(here) and os.path.getsize(here) == n):
            out.append(rel)
    return out


def import_model_file(rel, stream, n):
    """Put one model file (read from stream, n bytes) into Hugging Face's cache."""
    if not MODEL_FILE.match(rel) or ".." in rel.split("/") or rel.split("/")[0] not in known_repos():
        raise ValueError("That isn't one of FS Text-based Editor's model files.")
    to = os.path.join(hub_dir(), *rel.split("/"))
    os.makedirs(os.path.dirname(to), exist_ok=True)
    left = n
    with open(to + ".part", "wb") as f:
        while left > 0:
            chunk = stream.read(min(left, 1 << 20))
            if not chunk:
                break
            f.write(chunk)
            left -= len(chunk)
    if left:
        os.remove(to + ".part")
        raise ValueError("The model file didn't arrive whole: try Import data again.")
    os.replace(to + ".part", to)
    return {"ok": True}


EXPORT_FOLDER = "FS Text-based Editor export"


def export_dir(chosen):
    """The export folder inside a folder someone chose (or that folder, if it is one already)."""
    chosen = os.path.abspath(chosen)
    return chosen if os.path.basename(chosen) == EXPORT_FOLDER else os.path.join(chosen, EXPORT_FOLDER)


def find_export(folder):
    """The export folder at or just inside `folder`, or None."""
    for d in (folder, os.path.join(folder, EXPORT_FOLDER)):
        if os.path.isdir(d) and (any(DATA_NAME.match(f) for f in os.listdir(d)) or os.path.isdir(os.path.join(d, "models"))):
            return d
    return None


def import_folder(folder, names=()):
    """Import Data from an export folder on this computer (chosen in the folder picker): the newest
    data file in it, and the models this computer doesn't have, copied straight from the folder."""
    d = find_export(folder)
    if d is None:
        raise ValueError(f"That folder has no FS Text-based Editor export in it: choose the folder “{EXPORT_FOLDER}”.")
    got = {"transcripts": 0, "analyses": 0, "skipped": 0, "names_added": 0, "names": list(names), "models": 0, "models_mb": 0}
    zips = sorted(f for f in os.listdir(d) if DATA_NAME.match(f))
    if zips:
        with open(os.path.join(d, zips[-1]), "rb") as f:
            got.update(import_zip(f.read(), names))
    models = os.path.join(d, "models")
    if os.path.isdir(models):
        files = []
        for root, _, fs in os.walk(models):
            for n in fs:
                p = os.path.join(root, n)
                files.append({"path": os.path.relpath(p, models).replace(os.sep, "/"), "size": os.path.getsize(p)})
        todo = sorted(models_missing(files), key=lambda rel: "/refs/" in rel)  # (refs last)
        hub = hub_dir()
        for rel in todo:
            to = os.path.join(hub, *rel.split("/"))
            os.makedirs(os.path.dirname(to), exist_ok=True)
            src = os.path.join(models, *rel.split("/"))
            shutil.copyfile(src, to + ".part")
            os.replace(to + ".part", to)
            if "/refs/" not in rel:
                got["models_mb"] += os.path.getsize(to) / 1e6
        got["models"] = len({rel.split("/")[0] for rel in todo if "/refs/" not in rel})
        got["models_mb"] = round(got["models_mb"])
    return got
