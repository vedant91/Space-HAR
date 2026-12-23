"""
LSTM Sequence Classifier — Training Script
==========================================
Trains an LSTM model on skeleton sequences to classify experiment steps.

Usage:
    python train/train_lstm.py

Colab-ready: Upload dataset/skeleton_sequences/ and run.
"""

import os
import json
import logging
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
# GroupShuffleSplit is training-only (used below in the dataset split), imported
# lazily there instead of here — this module's HARLSTMClassifier class is also
# imported by the live pipeline (pipeline/har_pipeline.py), which must not need
# scikit-learn installed just to load a trained model.

# Force UTF-8 on stdout/stderr. A stock Windows console is cp1252, and both
# this file's progress banners and torch's own ONNX exporter emit non-ASCII
# (the exporter prints a check mark). Without this the export step dies with
# UnicodeEncodeError *after* a successful training run, so the .pt exists but
# the .onnx the pipeline prefers never appears.
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Load config ───────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.experiment_config import (
    LSTM_EPOCHS, LSTM_BATCH_SIZE, LSTM_LEARNING_RATE,
    LSTM_HIDDEN_SIZE, LSTM_NUM_LAYERS, LSTM_DROPOUT,
    TRAIN_VAL_SPLIT, SEQUENCE_WINDOW,
    LSTM_PATH, LSTM_ONNX_PATH, MODEL_FEATURE_DIM,
)
from config.project import Project, load_project
from pipeline.features import ABSENT, CASE_LAYOUT, LAYOUT_DIMS, contract_of  # noqa: E402
from pipeline.provenance import require_matching_tensors, sha256_file  # noqa: E402

# The deployed model input: pose + object channels (config.MODEL_FEATURE_DIM,
# 143). Other layouts still train (e.g. the pose-only baseline), but the live
# pipeline will refuse them, so training one says so loudly.
FEATURE_DIM = MODEL_FEATURE_DIM


# ═══════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════

class SkeletonSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, samples: np.ndarray | None = None):
        """
        X: (N, window_size, feature_dim)
        y: (N,) — step IDs (1-indexed)
        samples: (N, window_size) — the step ID of every sample, if recorded. The target
            is then the share of each step, so that half of one step and half of the
            next is taught as 50/50 and not as a sure answer.
        """
        # Map step IDs to 0-indexed classes
        unique_labels = sorted(np.unique(y))
        self.label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.idx_to_label = {idx: lbl for lbl, idx in self.label_to_idx.items()}

        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor([self.label_to_idx[int(label)] for label in y])
        self.num_classes = len(unique_labels)
        self.shares = nn.functional.one_hot(self.y, self.num_classes).float()
        if samples is not None:
            shares = (samples[..., None] == np.array(unique_labels)).mean(1)
            if len(shares) != len(y) or (shares[np.arange(len(y)), self.y] < shares.max(1)).any():
                raise ValueError("y_samples.npy and y_labels.npy are not from the same build")
            self.shares = torch.FloatTensor(shares / shares.sum(1, keepdims=True))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.shares[idx]


# ═══════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════

class HARLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM for HAR step classification.
    Input: (batch, seq_len, feature_dim)
    Output: (batch, num_classes)
    """
    def __init__(self, feature_dim: int, hidden_size: int, num_layers: int,
                 num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Input normalization
        self.input_bn = nn.BatchNorm1d(feature_dim)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        self.attention = nn.Linear(hidden_size * 2, 1)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        batch, seq, feat = x.shape

        # Normalize features
        x_reshaped = x.reshape(batch * seq, feat)
        x_normed = self.input_bn(x_reshaped).reshape(batch, seq, feat)

        # LSTM
        if sys.platform == "darwin" and x_normed.device.type == "cpu":
            # Some macOS oneDNN builds reject the deployed bidirectional LSTM.
            with torch.backends.mkldnn.flags(enabled=False):
                lstm_out, _ = self.lstm(x_normed)
        else:
            lstm_out, _ = self.lstm(x_normed)  # (batch, seq, hidden*2)

        # Attention pooling
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)  # (batch, seq, 1)
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden*2)

        # Classify
        return self.classifier(context)


# ═══════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════

# MediaPipe joint -> the same joint of the other body half
SWAP_SIDES = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9] + [j for left in range(11, 33, 2) for j in (left + 1, left)]


def other_views(x: torch.Tensor) -> torch.Tensor:
    """Windows (B, T, 143) of CASE_LAYOUT; half of them come back as another camera
    would have seen the same act: turned, mirrored, stretched, nearer or farther, a
    little off, and with a box out of sight for up to two seconds. The takes show few
    viewpoints and a camera on the station may have any."""
    n, t, _ = x.shape
    dev = x.device

    def around(spread):
        return spread * (torch.rand(n, device=dev) - 0.5)
    pose, pts = x[..., :132].reshape(n, t, 33, 4).clone(), x[..., 132:141].reshape(n, t, 3, 3)
    body = (pose[..., 3] > 0).any(-1)
    mirror = torch.rand(n, device=dev) < 0.5
    pose = torch.where(mirror[:, None, None, None], pose[:, :, SWAP_SIDES], pose)
    turn, sx, sy = around(2.4), torch.where(mirror, -1.0, 1.0) * (1 + around(0.3)), 1 + around(0.3)
    view = torch.exp(around(0.5))[:, None, None] * torch.stack([
        torch.stack([torch.cos(turn) * sx, -torch.sin(turn) * sy], -1),
        torch.stack([torch.sin(turn) * sx, torch.cos(turn) * sy], -1)], 1)
    shift = 0.15 * torch.randn(n, 1, 1, 2, device=dev)

    def seen(xy):
        return torch.einsum("bij,btkj->btki", view, xy) + shift + 0.02 * torch.randn_like(xy)
    pose[..., :2] = seen(pose[..., :2])
    pose = pose * body[..., None, None]
    start = torch.randint(0, t, (n, 1, 3), device=dev)
    length = torch.randint(0, 20, (n, 1, 3), device=dev) * (torch.rand(n, 1, 3, device=dev) < 0.3)
    k = torch.arange(t, device=dev)[None, :, None]
    shown = (pts[..., 2] > 0) & ~((k >= start) & (k < start + length))
    xy = torch.where(shown[..., None], seen(pts[..., :2]), ABSENT)
    reach = (pose[:, :, [15, 16], None, :2] - xy[:, :, None]).norm(dim=-1)
    reach = reach.masked_fill(~shown[:, :, None], torch.inf).min(-1).values
    reach = torch.where(body[..., None] & reach.isfinite(), reach, ABSENT)
    new = torch.cat([pose.flatten(2), torch.cat([xy, shown[..., None].float()], -1).flatten(2), reach], -1)
    return torch.where((torch.rand(n, device=dev) < 0.5)[:, None, None], new, x)


def train_model(data_dir: str = "dataset/skeleton_sequences",
                output_path: str = None,
                epochs: int = None,
                hidden_size: int = None,
                dropout: float = None,
                seed: int = 7, project: Project | None = None,
                val_takes: tuple[int, ...] = ()):
    if project and project.library:
        raise ValueError("Library projects use existing weights. Save a custom training project first.")
    if output_path is None:
        output_path = str(project.checkpoint) if project else LSTM_PATH
    epochs = LSTM_EPOCHS if epochs is None else epochs
    hidden_size = LSTM_HIDDEN_SIZE if hidden_size is None else hidden_size
    dropout = LSTM_DROPOUT if dropout is None else dropout
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ── Load data ─────────────────────────────────────────────
    X_path = Path(data_dir) / "X_sequences.npy"
    y_path = Path(data_dir) / "y_labels.npy"

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {data_dir}.\n"
            "Run mediapipe_labeler.py first to generate sequences."
        )

    X = np.load(str(X_path))
    y = np.load(str(y_path))
    logger.info("Loaded dataset: X=%s, y=%s", X.shape, y.shape)
    project_meta = {}
    if project:
        labels = set(np.unique(y).tolist())
        if labels - {0} != project.step_ids:
            raise ValueError(f"Dataset labels {sorted(labels)} do not match project steps {sorted(project.step_ids)}")
        if X.ndim != 3 or X.shape[1] != SEQUENCE_WINDOW:
            raise ValueError(f"The activity model requires {SEQUENCE_WINDOW} samples per window")
        project_meta["project_id"] = project.id
        project_meta["label_names"] = project.label_names

    # The input contract the sequences were built under (metadata.json from
    # tools/build_sequences.py). It is recorded in the checkpoint so the live
    # pipeline and evaluate_real build exactly these inputs, or refuse.
    meta_path = Path(data_dir) / "metadata.json"
    data_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if project:
        project.check_labels(data_meta)
    dataset_project_id = data_meta.get("project_id")
    if project and dataset_project_id is not None and dataset_project_id != project.id:
        raise ValueError(f"Dataset was recorded for project {dataset_project_id!r}, expected {project.id!r}")
    contract = contract_of(data_meta)
    # What produced the pose (pipeline/hmr_backend.check_pose_source refuses
    # to serve the checkpoint under a different HMR_BACKEND).
    pose_rec = {k: data_meta[k] for k in ("pose_source", "hmr_backend") if k in data_meta}
    # Which tensors, from which source takes, this checkpoint was fitted to:
    # hashed here from the files actually loaded, with the builder's manifest.
    require_matching_tensors(data_dir, data_meta)
    training_data = {"x_sha256": sha256_file(X_path), "y_sha256": sha256_file(y_path),
                     "manifest": data_meta.get("provenance")}
    if LAYOUT_DIMS.get(contract["feature_layout"]) != X.shape[-1]:
        raise ValueError(f"{data_dir}: metadata says layout {contract['feature_layout']!r} "
                         f"({LAYOUT_DIMS.get(contract['feature_layout'])}-dim) but X is "
                         f"{X.shape[-1]}-dim")
    if X.shape[-1] != FEATURE_DIM:
        logger.warning("Training layout %r (%d-dim), NOT the deployed %d-dim layout: "
                       "the live pipeline will refuse this checkpoint.",
                       contract["feature_layout"], X.shape[-1], FEATURE_DIM)
    logger.info("Input contract: %s | pose: %s", contract, pose_rec or "unrecorded (MediaPipe)")
    logger.info("Class distribution: %s", {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})

    # ── Dataset split ─────────────────────────────────────────
    # Split by source trial (groups.npy), not by individual window. Adjacent
    # windows overlap 50% (window=30, stride=15) and share their trial's
    # identity jitter (see synthetic_pose.generate_sequence) — splitting at
    # the window level let near-duplicate windows land on both sides of
    # train/val, inflating the reported val accuracy. groups.npy is written
    # by synthetic_pose.generate_dataset(); older datasets generated before
    # that fix won't have it, so fall back to a plain (still seeded, just not
    # leakage-safe) window-level split rather than hard-failing.
    samples_path = Path(data_dir) / "y_samples.npy"
    dataset = SkeletonSequenceDataset(X, y, np.load(samples_path) if samples_path.exists() else None)
    num_classes = dataset.num_classes

    groups_path = Path(data_dir) / "groups.npy"
    if groups_path.exists():
        groups = np.load(str(groups_path))
        if val_takes:
            if missing := set(val_takes) - set(groups.tolist()):
                raise ValueError(f"No windows of take {sorted(missing)} to validate on")
            held = np.isin(groups, val_takes)
            train_idx, val_idx = np.flatnonzero(~held), np.flatnonzero(held)
        else:
            from sklearn.model_selection import GroupShuffleSplit
            gss = GroupShuffleSplit(n_splits=1, train_size=TRAIN_VAL_SPLIT, random_state=seed)
            train_idx, val_idx = next(gss.split(X, y, groups=groups))
        logger.info("Group-aware split: %d source trials -> %d train / %d val windows",
                   len(np.unique(groups)), len(train_idx), len(val_idx))
    elif val_takes:
        raise ValueError(f"{data_dir} has no groups.npy to pick the validation takes from")
    else:
        logger.warning("groups.npy not found in %s — falling back to a window-level split "
                       "(not leakage-safe). Regenerate with the current synthetic_pose.py.",
                       data_dir)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(X))
        split_at = int(TRAIN_VAL_SPLIT * len(X))
        train_idx, val_idx = perm[:split_at], perm[split_at:]

    train_ds = Subset(dataset, train_idx.tolist())
    val_ds = Subset(dataset, val_idx.tolist())
    train_size, val_size = len(train_ds), len(val_ds)

    train_loader = DataLoader(train_ds, batch_size=LSTM_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=LSTM_BATCH_SIZE, shuffle=False)
    logger.info("Train: %d | Val: %d | Classes: %d", train_size, val_size, num_classes)

    # ── Model ─────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    logger.info("Training on: %s", device)

    model = HARLSTMClassifier(
        feature_dim=X.shape[-1],
        hidden_size=hidden_size,
        num_layers=LSTM_NUM_LAYERS,
        num_classes=num_classes,
        dropout=dropout,
    ).to(device)
    steps = {int(i): int(label) for i, label in dataset.idx_to_label.items()}
    payload_steps = (contract["feature_layout"] == CASE_LAYOUT and dataset_project_id is None
                     and set(steps.values()) == set(range(1, 9)))
    if payload_steps:
        read_arms_and_boxes_only(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    # ── Training loop ─────────────────────────────────────────
    best_val_acc = -1.0
    patience_counter = 0
    max_patience = 15

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for X_batch, _, shares in train_loader:
            X_batch, shares = X_batch.to(device), shares.to(device)
            optimizer.zero_grad()
            if payload_steps:
                X_batch, shares = exchange_colours(other_views(X_batch), shares, steps)
            logits = model(X_batch)
            loss = criterion(logits, shares)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        # Validate
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch, shares in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model(X_batch)
                val_loss += criterion(logits, shares.to(device)).item()
                preds = logits.argmax(dim=1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)

        val_acc = correct / total if total > 0 else 0.0
        scheduler.step(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            logger.info(
                "Epoch %03d/%03d | Train Loss: %.4f | Val Loss: %.4f | Val Acc: %.3f",
                epoch, epochs, train_loss / len(train_loader),
                val_loss / len(val_loader), val_acc
            )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "feature_dim": X.shape[-1],
                "hidden_size": hidden_size,
                "num_layers": LSTM_NUM_LAYERS,
                "num_classes": num_classes,
                "label_to_idx": dataset.label_to_idx,
                "idx_to_label": dataset.idx_to_label,
                "val_acc": val_acc,
                "epoch": epoch,
                "window": SEQUENCE_WINDOW,
                **project_meta,
                **contract,   # feature_layout, sample_every, rack_normalized, detector_*
                **pose_rec,   # pose_source, hmr_backend
                "training_data": training_data,
            }, output_path)
            logger.info("  ✓ New best model saved (val_acc=%.3f)", val_acc)
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                logger.info("Early stopping at epoch %d.", epoch)
                break

    logger.info("Training complete. Best Val Accuracy: %.3f", best_val_acc)
    logger.info("Model saved to: %s", output_path)

    # ── Export to ONNX for CPU-optimized inference ──────────
    logger.info("Exporting LSTM to ONNX...")
    _export_lstm_onnx(output_path)

    return best_val_acc


def exchange_colours(x: torch.Tensor, shares: torch.Tensor, steps: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """In half of the windows red is yellow and yellow is red, and steps 3 to 5 are 6 to 8.
    In the takes red always comes first, so "both boxes in sight" or "red is back" gave
    the step away; now only the box that is handled does. `shares`: (B, classes) targets,
    `steps`: class index -> step."""
    index = {s: i for i, s in steps.items()}
    other = torch.tensor([index[{3: 6, 4: 7, 5: 8, 6: 3, 7: 4, 8: 5}.get(steps[i], steps[i])] for i in range(len(steps))],
                         device=shares.device)
    swap = torch.rand(len(x), device=x.device) < 0.5
    red, yellow = x[..., 132:135], x[..., 135:138]
    swapped = torch.cat([x[..., :132], yellow, red, x[..., 138:]], -1)
    return torch.where(swap[:, None, None], swapped, x), torch.where(swap[:, None], shares[:, other], shares)


def read_arms_and_boxes_only(model: HARLSTMClassifier) -> None:
    """Shoulders, elbows and wrists (x, y, visibility) and the boxes; the network learned
    the few rendered bodies by heart from the rest. The other inputs get weight zero and
    keep it, so the checkpoint is served like any other."""
    use = torch.zeros(model.feature_dim, device=model.lstm.weight_ih_l0.device)
    use[132:] = 1.0
    use[[4 * joint + k for joint in range(11, 17) for k in (0, 1, 3)]] = 1.0
    for weight in (model.lstm.weight_ih_l0, model.lstm.weight_ih_l0_reverse):
        with torch.no_grad():
            weight.mul_(use)
        weight.register_hook(lambda grad: grad * use)


def _export_lstm_onnx(model_pt_path: str, onnx_path: str = None):
    """Export a trained LSTM checkpoint to ONNX for CPU inference.

    `onnx_path` defaults to the checkpoint's own path with a .onnx
    suffix, NOT to the single config-level LSTM_ONNX_PATH. Hardcoding
    the config path meant every training run - including experiments
    written to a different --output - silently overwrote the one ONNX
    file the pipeline loads at inference. Training two model variants
    back to back left the second one's weights sitting under the first
    one's name, with nothing to indicate it had happened.
    """
    if not os.path.exists(model_pt_path):
        logger.error("Model not found at %s — cannot export ONNX.", model_pt_path)
        return
    try:
        # weights_only=False is required: torch 2.6 flipped this default to
        # True, and these checkpoints carry non-tensor metadata (label maps,
        # val_acc) alongside the state dict. Without it the ONNX export dies
        # with "Weights only load failed" immediately after a successful
        # training run - so the .pt exists but the .onnx the pipeline prefers
        # never appears, silently falling back to the slower PyTorch path.
        ckpt = torch.load(model_pt_path, map_location="cpu", weights_only=False)
        model = HARLSTMClassifier(
            feature_dim=ckpt["feature_dim"],
            hidden_size=ckpt["hidden_size"],
            num_layers=ckpt["num_layers"],
            num_classes=ckpt["num_classes"],
        )
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        seq_len = SEQUENCE_WINDOW
        feature_dim = ckpt["feature_dim"]
        dummy = torch.randn(1, seq_len, feature_dim)

        if onnx_path is None:
            candidate = Path(model_pt_path).with_suffix(".onnx")
            # Preserve the historical behaviour for the default checkpoint so
            # `python train/train_lstm.py` still refreshes the file the
            # pipeline actually loads.
            onnx_path = (LSTM_ONNX_PATH
                         if Path(model_pt_path).resolve() == Path(LSTM_PATH).resolve()
                         else str(candidate))

        # The deployment contract uses opset 17 and dynamic_axes. Newer
        # PyTorch defaults to the dynamo exporter, which targets newer opsets.
        import inspect
        exporter = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(
            model, dummy, onnx_path,
            **exporter,
            export_params=True,
            opset_version=17,
            input_names=["skeleton_sequence"],
            output_names=["logits"],
            dynamic_axes={
                "skeleton_sequence": {0: "batch"},
                "logits": {0: "batch"},
            },
        )
        logger.info("LSTM ONNX saved: %s", onnx_path)
    except Exception as e:
        logger.error("LSTM ONNX export failed: %s", e)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="Project JSON with class IDs and checkpoint destination")
    parser.add_argument("--data", default="dataset/skeleton_sequences", help="Labelled sequence directory")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--out", help="Where the checkpoint goes. Default: over the live model")
    parser.add_argument("--val-takes", default="", help="Comma-separated take numbers to validate on, instead of a random fifth")
    args = parser.parse_args()
    try:
        project = load_project(args.project) if args.project else None
        train_model(data_dir=args.data, output_path=args.out, epochs=args.epochs, project=project,
                    val_takes=tuple(int(t) for t in args.val_takes.split(",") if t))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
