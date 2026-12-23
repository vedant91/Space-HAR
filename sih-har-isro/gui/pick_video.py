"""Choose a video to analyse with a file dialog (python main.py --pick-video)."""
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QFileDialog

VIDEO_FILTER = "Video (*.mp4 *.mov *.m4v *.avi *.mkv *.webm)"


def pick_video() -> Path | None:
    """The chosen file, or None if the dialog was cancelled."""
    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841  (the dialog needs one)
    name, _ = QFileDialog.getOpenFileName(None, "Choose a video to analyse", str(Path.home()), VIDEO_FILTER)
    return Path(name) if name else None
