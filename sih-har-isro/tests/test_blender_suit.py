"""The rendered crew must be in the pose its labels claim. Needs Blender."""
import json
import shutil
import subprocess

import pytest

SCRIPT = """
import json, sys; sys.path.insert(0, {path!r})
import bpy
import build_scene
from bas_har import astronaut, groundtruth, protocol
from mathutils import Vector

def sampler(built):
    camera = built["cameras"]["payload_a"]
    built["scene"].camera = camera
    return groundtruth.GroundTruthSampler(built["scene"], camera, built["crew"]["rig"], built["payload"])

out = {{}}
for outfit in ("suit", "shirt"):
    built = build_scene.build(seed=200, sequence=[1, 2, 3], frames_per_step=40, outfit=outfit)
    scene, held = built["scene"], built["meta"]["held"]
    skin, grip, hidden = [], [], None
    for frame in (scene.frame_start, scene.frame_start + held.index(next(h for h in held if any(h))), scene.frame_end - 65):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        skin.append(astronaut.skin_error(built["crew"]))
        grip.append(astronaut.grip_error(built["crew"], "".join(held[frame - 1])))
        if hidden is None:
            boxes = sampler(built).sample_payload(graph)
            hidden = [boxes[name]["visible_fraction"] for name in ("red_box", "yellow_box")]
    _, world = sampler(built).sample_pose(graph)
    forward = built["crew"]["rig"].matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))
    nose, ears = Vector(world[0]), (Vector(world[7]) + Vector(world[8])) / 2
    out[outfit] = {{"skin": max(skin), "grip": max(grip), "held": sum(any(h) for h in held),
                   "hidden": hidden, "nose_ahead_of_ears": (nose - ears).dot(forward)}}

built["crew"]["body"].vertex_groups.clear()
out["lost_groups"] = str(astronaut.skin_error(built["crew"]))
protocol.ProtocolAnimator._lean = lambda self, loc, *rest: loc      # a body that will not follow its hand
try:
    build_scene.build(seed=200, sequence=[3], frames_per_step=40, crew_offset=(0.0, -1.6, 1.0))
except RuntimeError as error:
    out["refused"] = str(error)
print("RESULT", json.dumps(out))
"""


def test_the_crew_follows_its_skeleton_and_holds_what_it_moves(tmp_path, repo_root):
    blender = shutil.which("blender")
    if not blender:
        pytest.skip("Blender is not installed")
    script = tmp_path / "probe.py"
    script.write_text(SCRIPT.format(path=str(repo_root / "blender")))
    run = subprocess.run([blender, "--background", "--factory-startup", "--python", str(script)],
                         capture_output=True, text=True, timeout=300)
    line = next((x for x in run.stdout.splitlines() if x.startswith("RESULT")), None)
    assert line, (run.stdout + run.stderr)[-1500:]
    out = json.loads(line[7:])
    for outfit in ("suit", "shirt"):
        got = out[outfit]
        assert got["skin"] < 0.01, outfit                   # the picture is in the labelled pose
        assert got["held"] and got["grip"] < 0.01, outfit   # a hand labelled as holding a box is on it
        assert got["hidden"] == [0, 0], outfit              # nobody sees into the closed container
        assert got["nose_ahead_of_ears"] > 0.03, outfit     # face labels are on the face
    assert out["lost_groups"] == "inf"                      # and the check notices a crew that lost its groups
    assert "no hand on it" in out.get("refused", "")        # a box never flies by itself
