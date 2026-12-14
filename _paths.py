"""Central path resolution for the released scoring and table scripts.

The repository root is derived from this file's location
(<ROOT>/_paths.py), so the tree can be checked out anywhere.

Data and result directories are not shipped with the repository. Set the
following environment variables to point at your local copies:

  BENCH_DATA_ROOT     input data root            (default: <ROOT>/data)
  BENCH_RESULTS_ROOT  stored result artifacts    (default: <ROOT>/results)
  BENCH_MANUAL_ROOT   annotation artifacts       (default: <ROOT>/manual_tasks)
  BENCH_NEW_DATA_ROOT additional datasets        (default: <DATA>/new_data)
  BENCH_JAVA_BIN      Java bin directory, if needed

The legacy MVMMUAV_* names are still accepted as fallbacks. Scripts import the
constants from this module after locating it by walking up from their own
directory, so they work from any current working directory.
"""

import os
import re
from pathlib import Path


def _env_or(*names, default):
    """Return the first non-empty environment value, else the default."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# This file sits at the repository root alongside the matching/ directory.
ROOT = _env_or("BENCH_ROOT", "MVMMUAV_ROOT", default=_THIS_DIR)
ROOT_PATH = Path(ROOT)

CODE = ROOT
MAIN = ROOT
BASELINES = os.path.join(ROOT, "baselines")

DATA = _env_or("BENCH_DATA_ROOT", "MVMMUAV_DATA",
               default=os.path.join(ROOT, "data"))
RAW = os.path.join(DATA, "raw")
PROCESSED = os.path.join(DATA, "processed")
PUBLIC_DATASETS = os.path.join(DATA, "public_datasets")
DOTA = os.path.join(PUBLIC_DATASETS, "DOTA")
NEW_DATA = _env_or("BENCH_NEW_DATA_ROOT", "MVMMUAV_NEW_DATA",
                   default=os.path.join(DATA, "new_data"))

RESULTS = _env_or("BENCH_RESULTS_ROOT", "MVMMUAV_RESULTS",
                  default=os.path.join(ROOT, "results"))
MANUAL = _env_or("BENCH_MANUAL_ROOT", default=os.path.join(ROOT, "manual_tasks"))
DRAFT = os.path.join(ROOT, "draft")
FIGURES = os.path.join(DRAFT, "figures")

CAPTION_WEIGHTS = os.path.join(MAIN, "caption", "weights")

_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/](.*)$")


def to_posix(path):
    """Normalize separators to '/' for portable path exchange files."""
    return str(path).replace("\\", "/")


def posix_rel(path, base=None):
    """Return a POSIX-style path relative to base (default: project root)."""
    return to_posix(os.path.relpath(path, base or ROOT))


def resolve_path(path, base=None):
    """Resolve a path recorded in an exchange file on the current machine.

    Accepts POSIX relative paths, Windows relative paths, absolute paths, and
    Windows drive-letter paths. A data-root override is tried as well.
    """
    base = os.path.normpath(base or ROOT)
    text = str(path).strip()
    if not text:
        return text

    candidates = [text] if os.sep == "\\" else [text.replace("\\", "/")]
    drive = _WIN_DRIVE_RE.match(candidates[0])
    if drive:
        tail = drive.group(1).replace("\\", "/")
        candidates.append(tail)
        parts = [part for part in tail.split("/") if part]
        root_name = os.path.basename(base)
        if root_name in parts:
            index = len(parts) - 1 - parts[::-1].index(root_name)
            candidates.append("/".join(parts[index + 1:]))
        candidates.reverse()

    expanded = []
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isabs(candidate):
            expanded.append(candidate)
        else:
            expanded.append(os.path.join(base, candidate))
            rel = candidate.replace("\\", "/")
            if rel.startswith("data/"):
                expanded.append(os.path.join(DATA, rel[len("data/"):]))

    for candidate in expanded:
        if os.path.exists(candidate):
            return candidate
    return expanded[0] if expanded else text


def jre_bin():
    """Return a Java bin directory, or None to fall back to system PATH."""
    value = os.environ.get("BENCH_JAVA_BIN") or os.environ.get("MVMMUAV_JAVA_BIN")
    if value:
        return value
    for candidate in (os.path.join(ROOT, "_jre8", "jre8", "bin"),
                      os.path.join(os.path.dirname(ROOT), "_jre8", "jre8", "bin")):
        if os.path.isdir(candidate):
            return candidate
    return None
