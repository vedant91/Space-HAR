"""A camera name read from a take must stay inside that take."""
import cv2
import numpy as np
import pytest

from pipeline.takes import camera_dir
from tools.export_yolo_labels import write_labels_for_take


def test_a_camera_is_a_folder_of_its_take(tmp_path):
    assert camera_dir(tmp_path, "payload_a") == tmp_path / "payload_a"
    for name in ("", ".", "..", "../elsewhere", "a/b", str(tmp_path)):
        with pytest.raises(ValueError, match="not a camera folder name"):
            camera_dir(tmp_path, name)


def test_a_take_cannot_make_a_tool_write_outside_it(tmp_path):
    frames = tmp_path / "elsewhere" / "frames"
    frames.mkdir(parents=True)
    cv2.imwrite(str(frames / "00000.png"), np.zeros((32, 48, 3), dtype=np.uint8))
    (frames.parent / "payload.json").write_text("[{}]")
    take = tmp_path / "take_0000"
    take.mkdir()
    (take / "meta.json").write_text('{"cameras": ["../elsewhere"]}')

    with pytest.raises(ValueError, match="not a camera folder name"):
        write_labels_for_take(take)
    assert not (frames / "00000.txt").exists()
