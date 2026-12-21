"""CNN training and ONNX compatibility without touching deployed checkpoints."""
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from config import experiment_config
from train import train_cnn as cnn


@pytest.mark.parametrize("system, workers", [("Darwin", 0), ("Windows", 0), ("Linux", 4)])
def test_loader_workers(system, workers):
    assert cnn._loader_workers(system) == workers


def test_export_destinations(tmp_path, monkeypatch):
    deployed = tmp_path / "live.onnx"
    monkeypatch.setattr(experiment_config, "CNN_ONNX_PATH", str(deployed))
    assert cnn._onnx_destination(cnn.CNN_MODEL_PATH) == deployed
    for name in ("trial.onnx", "live.pt"):
        with pytest.raises(ValueError, match="separate CNN"):
            cnn._onnx_destination(tmp_path / name)


def test_trial_export_matches_torch_and_preserves_deployment(tmp_path, monkeypatch):
    deployed = tmp_path / "live.onnx"
    deployed.write_bytes(b"original")
    monkeypatch.setattr(experiment_config, "CNN_ONNX_PATH", str(deployed))
    model = cnn.HARActivityCNN(in_channels=6, num_classes=3).eval()
    checkpoint = tmp_path / "candidate.pt"
    torch.save(dict(model_state=model.state_dict(), in_channels=6, num_classes=3,
                    img_size=64), checkpoint)

    cnn._export_onnx(checkpoint)
    assert deployed.read_bytes() == b"original"
    path = checkpoint.with_suffix(".onnx")
    assert onnx.load(str(path)).opset_import[0].version == 17
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for batch in (1, 2):
        frames = torch.randn(batch, 6, 64, 64)
        with torch.no_grad():
            expected = model(frames).numpy()
        actual, = session.run(["logits"], {"frames": frames.numpy()})
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
