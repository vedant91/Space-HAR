"""Live perception and guidance."""
import os

import numpy  # noqa: F401  (its BLAS must be loaded before it can be limited)
from threadpoolctl import threadpool_limits

# This system runs offline: Ultralytics must not phone home or install packages, whoever imports it first.
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_OFFLINE", "True")
# Nor run code pickled into a model file: YOLO() then rebuilds only known model classes.
os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")

# Every matrix in the live loop is small, and OpenBLAS's worker threads spin against each other when
# the machine is busy: the same 17-joint solve took 97 ms on 10 threads and 0.6 ms on one (M1 Pro).
threadpool_limits(1, "blas")
