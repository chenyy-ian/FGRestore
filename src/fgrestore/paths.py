"""Portable paths for the historical reference scripts.

Do not point DATA at an original frozen run directory when executing reference
pipelines: they write outputs. The canonical replay CLI reads its explicit input
directory without modifying it.
"""
import os
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def location(key):
    data = Path(os.environ.get("FGRESTORE_DATA", str(REPO / "workspace"))).expanduser()
    defaults = {
        "home": REPO / "reference", "data": data,
        "fgrestore": data / "datasets/FGRestore",
        "sriqa": data / "datasets/SRIQA-Bench",
        "sriqa_pairs": data / "metadata/SRIQA_PAIRS.json",
        "f01_scores": data / "metadata/F01_SRIQA_PREDICTIONS.json",
        "content_split": data / "metadata/F01_CONTENT_DISJOINT_SPLIT.snapshot.json",
        "external": data / "external",
        "clip": data / "external/clip-vit-base-patch16",
    }
    if key not in defaults:
        raise KeyError(key)
    return Path(os.environ.get("FGRESTORE_" + key.upper(), str(defaults[key]))).expanduser()


def artifact_path(value):
    """Resolve legacy checkpoint records without publishing machine-specific roots."""
    p = Path(value).expanduser()
    parts = p.parts
    if "FGRestore_T02" in parts:
        tail = parts[parts.index("FGRestore_T02") + 1:]
        base = location("home") if tail and tail[0] in {"code", "configs"} else location("data")
        return base.joinpath(*tail)
    return p if p.is_absolute() else location("data") / p
