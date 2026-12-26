"""Load a .pt file without running what is pickled inside it.

A full unpickle runs whatever code the file's author put there. These loaders rebuild only known
types, so a checkpoint from someone else cannot run anything. `YOLO()` is covered by the switch
pipeline/__init__.py sets.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Trainers record label maps and scores as numpy numbers. numpy 1 and numpy 2 pickle the same
# constructor under different module names, and torch matches allow-list entries by name.
_SCALAR = np.float64(0).__reduce__()[0]
_NUMPY_NUMBERS = [
    np.dtype,
    *(type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32", "bool")),
    (_SCALAR, "numpy.core.multiarray.scalar"),
    (_SCALAR, "numpy._core.multiarray.scalar"),
]


def load_checkpoint(path: str | os.PathLike) -> Any:
    """One of this project's own checkpoints: tensors, plain containers and numpy numbers.
    A file that holds anything else raises pickle.UnpicklingError."""
    # add_safe_globals, not the safe_globals() context: that removes its entries on exit, which
    # breaks a load running on another thread at the same time.
    torch.serialization.add_safe_globals(_NUMPY_NUMBERS)
    return torch.load(path, map_location="cpu", weights_only=True)


def load_yolo_checkpoint(path: str | os.PathLike) -> dict:
    """An Ultralytics .pt, which is a whole pickled model, through Ultralytics' own allow-list of
    model classes. A file that holds anything else raises TypeError."""
    from ultralytics.nn.tasks import torch_safe_load

    if not Path(path).is_file():    # torch_safe_load downloads a missing file that has a release name
        raise FileNotFoundError(path)
    return torch_safe_load(str(path), safe_only=True)[0]
