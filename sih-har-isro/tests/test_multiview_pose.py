import numpy as np
import pytest

from pipeline.multiview_pose import CalibratedView, triangulate, ReconstructedTrack, video_digest


def test_metric_recovery_outlier_and_occlusion(tmp_path):
    k = np.array([[420, 0, 320], [0, 420, 180], [0, 0, 1]])
    views = [CalibratedView(k, np.eye(3), shift, [640, 360])
             for shift in ([0, 0, 0], [.45, 0, 0], [0, .5, 0], [-.3, 0, 0])]
    truth = np.random.default_rng(4).uniform(-.3, .3, (33, 3)) + [0, 0, 3]
    observations = np.zeros((4, 33, 4))
    for pose, camera in zip(observations, views):
        pixels = (truth + camera.t) @ k.T
        pose[:, :2] = pixels[:, :2] / pixels[:, 2:] / camera.size
        pose[:, 3] = 1
    observations[3, 15, 1] += .2
    observations[1:, 16, 3] = 0
    xyz, support, residual = triangulate(views, observations)
    assert support[15] == 3 and support[16] == 0
    assert np.isnan(xyz[16]).all() and np.isnan(residual[16])
    np.testing.assert_allclose(xyz[support > 0], truth[support > 0], atol=1e-7)
    _, same, _ = triangulate([views[0]] * 2, observations[[0, 0]])
    assert not same.any()
    video = tmp_path / "reference"
    video.write_bytes(b"original")
    track = tmp_path / "track.npz"
    np.savez(track, reference_sha256=video_digest(video), xyz_m=xyz[None], supporting_views=support[None],
             K=k, R=np.eye(3), t=views[0].t, size=views[0].size, distortion=[])
    image, world = ReconstructedTrack(track, video).frame(0)
    assert not world[16].any()
    np.testing.assert_allclose(image[15, :2], observations[0, 15, :2])
    video.write_bytes(b"changed")
    with pytest.raises(ValueError, match="reference video"):
        ReconstructedTrack(track, video)
