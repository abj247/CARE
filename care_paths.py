"""The one place where the repository decides where files live.

Every script and both trainers import their folders from here. Nothing is created at import time.

    ROOT          folder of this file (the repository root)
    DATA          datasets          default ROOT/data     override with CARE_DATA
    RUNS          your own runs     default ROOT/runs     override with CARE_RUNS
    LOGS          launcher logs     default ROOT/logs     override with CARE_LOGS
    SHIPPED_RUNS  ROOT/results/runs, the small logs of the paper's runs that come with the repository
    LOCAL         per-step LoRA adapter on local disk, one folder per user
                  default <system temp dir>/care_adapters_<user id>, override with CARE_LOCAL
    MEDIA_ROOT    the one folder below which vLLM may read local images (see below)
                  override with CARE_MEDIA_ROOT

Why MEDIA_ROOT exists. vLLM loads a local image only if the file is below one folder, the
`allowed_local_media_path` of the engine (trainer) or of the server (judge). It resolves symlinks first and
then tests whether that folder is a parent of the real file. So the images in DATA and the judge images that
the phrase grounding trainer writes below RUNS must really be below MEDIA_ROOT. A symlink from data/ to a
disk somewhere else does not work.

MEDIA_ROOT is computed when it is first read, not at import:
  - CARE_MEDIA_ROOT, if set. It must be a parent of DATA and of RUNS (after resolving symlinks).
  - Otherwise the deepest common parent of ROOT, DATA and RUNS (after resolving symlinks). With the default
    layout this is ROOT.
Guard: a common parent that is not ROOT is refused when it is the file system root, a top-level folder
(for example /mnt) or your home folder, because the judge server could then read any file there. Keep
data/ and runs/ below one project folder, or set CARE_MEDIA_ROOT on purpose.

Analysis and figure scripts read only DATA, RUNS and SHIPPED_RUNS, so the guard never blocks them.
"""
import os
import tempfile

# MEDIA_ROOT is left out on purpose: `from care_paths import *` must not run the guard.
__all__ = ["ROOT", "DATA", "RUNS", "LOGS", "SHIPPED_RUNS", "LOCAL", "MediaRootError", "media_root"]

ROOT = os.path.dirname(os.path.abspath(__file__))


def _folder(var, default):
    value = os.environ.get(var) or default
    return os.path.abspath(os.path.expanduser(value))


def _user_id():
    return os.getuid() if hasattr(os, "getuid") else os.environ.get("USERNAME", "user")


DATA = _folder("CARE_DATA", os.path.join(ROOT, "data"))
RUNS = _folder("CARE_RUNS", os.path.join(ROOT, "runs"))
LOGS = _folder("CARE_LOGS", os.path.join(ROOT, "logs"))
SHIPPED_RUNS = os.path.join(ROOT, "results", "runs")
LOCAL = _folder("CARE_LOCAL", os.path.join(tempfile.gettempdir(), f"care_adapters_{_user_id()}"))


class MediaRootError(RuntimeError):
    """MEDIA_ROOT cannot be used. The message says what to change."""


def _inside(path, parent):
    """True if path is parent or lies below it. Both must be absolute and resolved."""
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:  # different drives
        return False


def _depth(path):
    """Number of folders below the file system root: 0 for /, 1 for /mnt, 2 for /mnt/disk."""
    rest = os.path.splitdrive(path)[1].strip(os.sep)
    return len([p for p in rest.split(os.sep) if p])


def media_root():
    """Compute MEDIA_ROOT from the current ROOT, DATA and RUNS. Raises MediaRootError if it is unsafe."""
    root, data, runs = (os.path.realpath(p) for p in (ROOT, DATA, RUNS))
    chosen = os.environ.get("CARE_MEDIA_ROOT")
    if chosen:
        media = os.path.realpath(os.path.abspath(os.path.expanduser(chosen)))
        outside = [name for name, p in (("DATA", data), ("RUNS", runs)) if not _inside(p, media)]
        if outside:
            raise MediaRootError(
                f"CARE_MEDIA_ROOT={media} is not a parent of {' and '.join(outside)} "
                f"(DATA={data}, RUNS={runs}). vLLM reads local images only from below this one folder. "
                "Point CARE_MEDIA_ROOT at a folder that holds both, or move data/ and runs/ below it.")
        return media
    try:
        media = os.path.commonpath([root, data, runs])
    except ValueError:
        media = None
    if media == root:
        return media
    home = os.path.realpath(os.path.expanduser("~"))
    if media is None or _depth(media) <= 1 or media == home:
        shown = media if media is not None else "(no common folder)"
        raise MediaRootError(
            f"Refusing to use {shown} as the folder vLLM may read images from: it is the common parent of the "
            f"repository ({root}), DATA ({data}) and RUNS ({runs}), and it is the file system root, a top-level "
            "folder or your home folder. Keep data/ and runs/ below one project folder (the default is inside "
            "the repository), or set CARE_MEDIA_ROOT on purpose to a folder that holds both.")
    return media


def __getattr__(name):
    # PEP 562: `care_paths.MEDIA_ROOT` and `from care_paths import MEDIA_ROOT` both land here.
    if name == "MEDIA_ROOT":
        return media_root()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
