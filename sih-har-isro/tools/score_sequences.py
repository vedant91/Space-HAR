"""
Score an activity checkpoint on a built sequence set - only when the two
provably belong together.

    python tools/score_sequences.py models/lstm_blender_core.pt runs/bas-trial/seq_holdout
    python tools/score_sequences.py <ckpt.pt> dataset/seq_blender_core_holdout --allow-unrecorded

Refuses a pair whose recorded contracts differ (layout, sampling, rack frame,
detector weights), and a pair where either side never recorded them, unless
--allow-unrecorded names the data a legacy archive. The override is carried
into the report as `contract_unverified`, so a number produced under it cannot
later be quoted as a matched one.

What the number is: top-1 over saved windows, before confidence gating and
procedure logic, on synthetic renders. Windows of one take overlap almost
entirely, so takes are the independent units - quote `takes` beside any pooled
figure. It does not estimate accuracy on a real camera.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "tools"))   # tools/ is not a package, and an unrelated `tools` may be installed

from pipeline.provenance import (  # noqa: E402
    code_revision, require_matching_tensors, require_same_contract, sha256_file,
)
from promote_model import load_lstm  # noqa: E402


def score(checkpoint: Path, sequences: Path, allow_unrecorded: bool = False) -> dict:
    import torch

    meta = json.loads((sequences / "metadata.json").read_text(encoding="utf-8"))
    model, ckpt = load_lstm(checkpoint)
    if meta.get("project_id") != ckpt.get("project_id"):
        raise ValueError(f"{sequences}: sequence set and checkpoint have different project IDs")
    require_matching_tensors(sequences, meta)
    unverified = require_same_contract(str(sequences), meta, str(checkpoint), ckpt,
                                       allow_unrecorded)
    x, y, groups = (np.load(sequences / f"{name}.npy")
                    for name in ("X_sequences", "y_labels", "groups"))
    if x.ndim != 3 or x.shape[2] != ckpt["feature_dim"] or not len(x) == len(y) == len(groups):
        raise ValueError(f"{sequences}: arrays {x.shape}/{y.shape}/{groups.shape} do not fit a "
                         f"{ckpt['feature_dim']}-dim checkpoint")
    if not np.isfinite(x).all():
        raise ValueError(f"{sequences}: X_sequences contains non-finite values")

    idx_to_label = {int(k): int(v) for k, v in ckpt["idx_to_label"].items()}
    labels = np.array([idx_to_label[i] for i in range(ckpt["num_classes"])])
    with torch.no_grad():
        pred = labels[np.concatenate([
            model(torch.from_numpy(x[i:i + 256]).float()).argmax(1).numpy()
            for i in range(0, len(x), 256)])]
    hit = pred == y

    def tally(mask) -> dict:
        return {"correct": int(hit[mask].sum()), "windows": int(mask.sum())}

    tags = {t["index"]: t["tag"] for t in (meta.get("provenance") or {}).get("takes", [])}
    by_take = {int(g): {"tag": tags.get(int(g)), **tally(groups == g)} for g in np.unique(groups)}
    return {
        "evidence": "synthetic renders, cached windows, top-1 before gating; not real-camera accuracy",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "sequences": str(sequences), "x_sha256": sha256_file(sequences / "X_sequences.npy"),
        "code_revision": code_revision(),
        "contract_unverified": unverified,
        "chance": round(1.0 / ckpt["num_classes"], 4),
        "correct": int(hit.sum()), "windows": int(len(hit)),
        "accuracy": round(float(hit.mean()), 4),
        "takes": len(by_take),
        "take_mean_accuracy": round(float(np.mean(
            [t["correct"] / t["windows"] for t in by_take.values()])), 4),
        "by_take": by_take,
        "by_label": {int(k): tally(y == k) for k in np.unique(y)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("sequences", type=Path, help="Folder written by tools/build_sequences.py")
    ap.add_argument("--allow-unrecorded", action="store_true",
                    help="Legacy override: score even though a side does not record its "
                         "contract. Never overrides a recorded mismatch.")
    ap.add_argument("--out", type=Path, help="Also write the report here as JSON")
    args = ap.parse_args()
    try:
        report = score(args.checkpoint, args.sequences, args.allow_unrecorded)
    except ValueError as e:
        sys.exit(f"refusing: {e}")
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
