"""The status check must notice a model that Git LFS did not download."""
from main import model_problem


def test_model_problem(tmp_path):
    model = tmp_path / "model.pt"
    assert model_problem(model) == "missing"
    model.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    assert "git lfs pull" in model_problem(model)
    model.write_bytes(b"PK\x03\x04" + bytes(100))
    assert model_problem(model) == ""
