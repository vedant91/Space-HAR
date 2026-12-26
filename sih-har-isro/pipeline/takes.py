"""A take is one recorded or rendered run, with a folder for each camera
(blender/render_dataset.py, tools/record_take.py)."""

from __future__ import annotations

import os
from pathlib import Path


def camera_dir(take: Path, camera: str) -> Path:
    """The folder of one camera of a take. The name is read from the take's meta.json (or given
    with --camera) and tools write into that folder, so a take from someone else must not be
    able to point outside itself."""
    name = os.path.basename(camera)
    if name != camera or name in ("", ".", ".."):
        raise ValueError(f"{take}: {camera!r} is not a camera folder name")
    return take / name
