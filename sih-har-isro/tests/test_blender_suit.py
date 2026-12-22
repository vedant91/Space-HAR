"""The rendered suit must be in the pose its labels claim. Needs Blender."""
import shutil
import subprocess

import pytest

SCRIPT = """
import sys; sys.path.insert(0, {path!r})
import build_scene
from bas_har import astronaut
built = build_scene.build(seed=200, sequence=[3], frames_per_step=40)
scene = built["scene"]
for frame in (scene.frame_start, scene.frame_end):
    scene.frame_set(frame)
    print("SKIN", round(astronaut.skin_error(built["crew"]), 4))
built["crew"]["body"].vertex_groups.clear()
print("SKIN", astronaut.skin_error(built["crew"]))
"""


def test_the_suit_follows_its_skeleton(tmp_path, repo_root):
    blender = shutil.which("blender")
    if not blender:
        pytest.skip("Blender is not installed")
    script = tmp_path / "probe.py"
    script.write_text(SCRIPT.format(path=str(repo_root / "blender")))
    out = subprocess.run([blender, "--background", "--factory-startup", "--python", str(script)],
                         capture_output=True, text=True, timeout=120).stdout
    errors = [float(line.split()[1]) for line in out.splitlines() if line.startswith("SKIN")]
    assert len(errors) == 3, out[-800:]
    assert max(errors[:2]) < 0.01 and errors[2] == float("inf")      # and the check notices a suit that lost its groups
