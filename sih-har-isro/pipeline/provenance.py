"""
Provenance: prove that a checkpoint, a cached sequence set and a live detector
belong to the same generation before any number is computed from them.

Why this exists: models/lstm_blender_core.pt was retrained on features from a
re-trained YOLO detector (commit 08954205) while dataset/seq_blender_core*
kept the tensors of the previous generation. Every dimension still matched, so
nothing refused the pair, and scoring one against the other reported 14% where
the matching checkpoint reports 53% (docs/bas-activity-provenance.md).

The rule is fail closed: a field recorded on both sides and different is a
conflict and is never usable; a field either side cannot state is *unrecorded*,
which is not evidence of a match. Callers refuse unrecorded pairs unless told
explicitly that the data is a legacy archive.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from config.experiment_config import RACK_FRAME_NORMALIZE
from pipeline.features import LEGACY_LAYOUT, contract_of

DETECTOR_KEYS = ("detector_backend", "detector_weights_sha256", "detector_thresholds")
# Fields only a weights-file detector has. HSV's thresholds live in config.
_WEIGHTS_KEYS = DETECTOR_KEYS[1:]


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_files(paths: Iterable[Path]) -> str:
    """One digest over many files, in the given order, names included: a
    renamed, reordered, dropped or edited frame all change it."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).name.encode())
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def code_revision() -> Optional[str]:
    """Commit of this checkout, '+dirty' when tracked files differ from it.
    None outside a git checkout (an exported tree): unrecorded, not a guess."""
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "."],
                               cwd=root, capture_output=True, text=True, timeout=10,
                               check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return head + ("+dirty" if dirty else "")


def detector_contract(detector) -> dict:
    """The detector fields of contract_of() for a live detector instance."""
    sha = getattr(detector, "weights_sha256", None)
    return {"detector_backend": type(detector).__name__,
            "detector_weights_sha256": sha,
            "detector_thresholds": dict(detector.thresholds) if sha else None}


def uses_detections(meta: dict) -> bool:
    """Whether any detector output reaches a model built under this contract:
    the object slots of a non-legacy layout, or the rack frame, which reads the
    main-box rectangle. An unrecorded rack flag is served from config, so it
    counts as the config value."""
    contract = contract_of(meta)
    rack = contract["rack_normalized"]
    return contract["feature_layout"] != LEGACY_LAYOUT or bool(
        RACK_FRAME_NORMALIZE if rack is None else rack)


def require_matching_tensors(directory, meta: dict) -> None:
    """The manifest's tensor hashes must be the files on disk. Metadata is
    written after the tensors, so an interrupted rebuild leaves new arrays
    under the previous build's contract; without this the pair reads as
    matched. A set with no manifest (older builds) is not checked here: its
    contract fields are unrecorded and refused upstream."""
    manifest = meta.get("provenance")
    if not manifest:
        return
    for key, name in (("x_sha256", "X_sequences.npy"), ("y_sha256", "y_labels.npy")):
        if manifest.get(key) != sha256_file(Path(directory) / name):
            raise ValueError(f"{directory}: {name} is not the file its metadata.json describes "
                             f"(interrupted or mixed rebuild). Rebuild with tools/build_sequences.py.")


def contract_mismatch(a: dict, b: dict,
                      keys: Optional[Sequence[str]] = None) -> Tuple[List[str], List[str]]:
    """Compare two metadata dicts (checkpoint, sequence metadata.json, or
    detector_contract()) -> (conflicts, unrecorded)."""
    ca, cb = contract_of(a), contract_of(b)
    if not (uses_detections(ca) or uses_detections(cb)):
        skip = DETECTOR_KEYS    # pose only, no rack frame: the detector cannot matter
    elif ca["detector_backend"] == cb["detector_backend"] == "HSVBoxDetector":
        skip = _WEIGHTS_KEYS    # HSV has no weights file; its thresholds live in config
    else:
        skip = ()
    conflicts, unrecorded = [], []
    for key in ca if keys is None else keys:
        if key in skip:
            continue
        va, vb = ca[key], cb[key]
        if va is None or vb is None:
            unrecorded.append(key)
        elif va != vb:
            conflicts.append(f"{key}: {va!r} != {vb!r}")
    return conflicts, unrecorded


def require_same_contract(name_a: str, a: dict, name_b: str, b: dict,
                          allow_unrecorded: bool = False,
                          keys: Optional[Sequence[str]] = None) -> List[str]:
    """Raise ValueError unless a and b were provably built under one contract.
    Returns the unrecorded fields when the caller accepted them, so the result
    it reports can say what was never verified."""
    conflicts, unrecorded = contract_mismatch(a, b, keys)
    if conflicts:
        raise ValueError(f"{name_a} and {name_b} were built under different contracts "
                         f"({'; '.join(conflicts)}). They cannot be scored or trained together.")
    if unrecorded and not allow_unrecorded:
        raise ValueError(f"{name_a} and {name_b}: {', '.join(unrecorded)} unrecorded on at least "
                         f"one side, so nothing shows they match. Rebuild the sequences with "
                         f"tools/build_sequences.py and retrain, or pass the legacy override "
                         f"(--allow-unrecorded) to use an archive knowingly.")
    return unrecorded
