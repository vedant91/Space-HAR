"""From the step classifier's probabilities to the step the app names.

The network always answers with one of the eight steps. Two things it cannot
know are settled here, for the live app and for the tools that score it:

  * without the payload case in view nobody is doing the procedure: no step;
  * nothing is put down before it was picked up. Reaching for a box in the open
    case and letting go of it there look alike for seconds; which of the two it
    is depends on what happened before the window.
"""
from __future__ import annotations

import numpy as np

from config.experiment_config import STEP_CONFIDENCE_THRESHOLD, STEP_ENTROPY_MAX
from pipeline.features import case_in

HELD_IN = {5: (3, 4), 8: (6, 7)}      # placing a box: the steps in which it is picked up or held


class StepReader:
    """Reads one session in order; reset() starts the next. A project of the user's
    own has other steps and perhaps no case: its answers are passed on unchanged."""

    def __init__(self, payload_procedure: bool = True):
        self.payload_procedure = payload_procedure
        self.reset()

    def reset(self) -> None:
        self.seen: set = set()

    def read(self, window: np.ndarray, probs: np.ndarray, labels: dict, layout: str) -> tuple[int, float, float]:
        """-> (step, confidence, entropy in nats); step 0 where none is named."""
        probs = np.asarray(probs, dtype=np.float64)
        steps = [int(labels.get(i, i + 1)) for i in range(len(probs))]
        if self.payload_procedure:
            if not case_in(window, layout):
                return 0, 0.0, 0.0
            possible = np.array([s not in HELD_IN or bool(self.seen.intersection(HELD_IN[s])) for s in steps])
            if probs[possible].sum() <= 0:
                return 0, 0.0, 0.0
            probs = np.where(possible, probs, 0.0)
            probs = probs / probs.sum()
        best = int(np.argmax(probs))
        confidence, entropy = float(probs[best]), float(-np.sum(probs * np.log(probs + 1e-12)))
        if confidence >= STEP_CONFIDENCE_THRESHOLD and entropy <= STEP_ENTROPY_MAX:
            self.seen.add(steps[best])
        return steps[best], confidence, entropy
