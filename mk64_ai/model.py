"""Small RBF kernel-ridge imitation baseline; NumPy only, no pretrained weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import ACTION_NAMES, HORIZON, pixels, player_view


def features(images):
    return images.astype(np.float64).reshape(len(images), -1) / 255.0


def kernel(x, reference, gamma):
    distances = (np.sum(x*x, axis=1)[:, None] + np.sum(reference*reference, axis=1)[None, :]
                 - 2 * x @ reference.T) / x.shape[1]
    return np.exp(-gamma * np.maximum(distances, 0))


def fit(x, y, alpha=0.03, gamma=10.0):
    # Fit only on training examples. Center targets to retain a constant baseline.
    bias = y.mean(axis=0)
    gram = kernel(x, x, gamma)
    gram.flat[::len(x) + 1] += alpha
    weights = np.linalg.solve(gram, y - bias)
    return weights, bias


def predict(x, reference, weights, bias, gamma):
    y = kernel(x, reference, gamma) @ weights + bias
    y = y.reshape(-1, HORIZON, len(ACTION_NAMES))
    y[:, :, :2] = np.clip(y[:, :, :2], -1, 1)
    # Button values are regression scores, not calibrated probabilities.
    y[:, :, 2:] = np.clip(y[:, :, 2:], 0, 1)
    return y


def metrics(truth, prediction, polled):
    mask = polled.astype(bool)
    if not mask.any():
        raise ValueError("No input-polled frames to evaluate")
    actual, estimated = truth[mask], prediction[mask]
    result = {"polled_action_frames": int(mask.sum()),
              "steering_mae_n64_units": float(np.mean(np.abs(actual[:, 0] - estimated[:, 0])) * 127),
              "buttons": {}}
    for j, name in enumerate(ACTION_NAMES[2:], 2):
        a, p = actual[:, j] >= .5, estimated[:, j] >= .5
        tp, fp, fn = int(np.sum(a & p)), int(np.sum(~a & p)), int(np.sum(a & ~p))
        result["buttons"][name] = {"positive_frames": int(a.sum()), "predicted_positive_frames": int(p.sum()),
                                  "precision": tp/(tp+fp) if tp+fp else None,
                                  "recall": tp/(tp+fn) if tp+fn else None,
                                  "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    return result


def source_identity(directory):
    summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
    # Older prepared datasets did not store the digest; read the source in that case.
    return summary.get("source_sha256") or hashlib.sha256(Path(summary["source_csv"]).read_bytes()).hexdigest()


def ensure_separate_recordings(training_dir, evaluation_dir):
    if source_identity(training_dir) == source_identity(evaluation_dir):
        raise ValueError("Training and evaluation must use different source recordings")


def train(dataset_dir, output, alpha=0.03, gamma=10.0, validation_dir=None):
    dataset_dir, output = Path(dataset_dir), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new model directory: {output}")
    with np.load(dataset_dir / "dataset.npz", allow_pickle=False) as data:
        x, y = features(data["images"]), data["actions"].astype(np.float64)
        train_idx, validation_idx = data["train_indices"], data["validation_indices"]
        polled = data["input_polled"]
    if validation_dir is not None:
        ensure_separate_recordings(dataset_dir, validation_dir)
        with np.load(Path(validation_dir) / "dataset.npz", allow_pickle=False) as data:
            validation_x = features(data["images"])
            validation_y = data["actions"].astype(np.float64)
            validation_polled = data["input_polled"]
        train_idx = np.arange(len(x))
        validation_idx = np.arange(len(validation_x))
        split = "separate_recording"
    else:
        validation_x, validation_y = x[validation_idx], y[validation_idx]
        validation_polled = polled[validation_idx]
        split = "chronological_within_recording"
    reference = x[train_idx]
    weights, bias = fit(reference, y[train_idx].reshape(len(train_idx), -1), alpha, gamma)
    train_prediction = predict(reference, reference, weights, bias, gamma)
    validation_prediction = predict(validation_x, reference, weights, bias, gamma)
    baseline = np.broadcast_to(bias.reshape(HORIZON, len(ACTION_NAMES)), validation_y.shape)
    train_result = metrics(y[train_idx], train_prediction, polled[train_idx])
    validation_result = metrics(validation_y, validation_prediction, validation_polled)
    baseline_result = metrics(validation_y, baseline, validation_polled)
    report = {"kind": "RBF kernel ridge imitation baseline", "alpha": alpha, "gamma": gamma,
              "split": split, "training_dataset": str(dataset_dir.resolve()),
              "validation_dataset": str(Path(validation_dir or dataset_dir).resolve()),
              "training_source_sha256": source_identity(dataset_dir),
              "validation_source_sha256": source_identity(validation_dir or dataset_dir),
              "train_samples": len(train_idx), "validation_samples": len(validation_idx),
              "train": train_result, "validation": validation_result,
              "constant_training_mean_baseline": baseline_result,
              "steering_beats_constant_baseline": validation_result["steering_mae_n64_units"] < baseline_result["steering_mae_n64_units"],
              "ready_for_unattended_driving": False,
              "limits": ["No closed-loop driving evaluation; offline errors do not establish completion ability.",
                         "Separate-recording evaluation" if validation_dir else "Within-recording evaluation only",
                         "Item presses are sparse; absence of positives makes item recall unmeasurable.",
                         "Button regression scores are not calibrated probabilities.",
                         "Offline model only; this command does not control BizHawk."]}
    output.mkdir(parents=True)
    np.savez_compressed(output / "model.npz", reference=reference.astype(np.float32), weights=weights,
                        bias=bias, gamma=np.array(gamma), alpha=np.array(alpha),
                        action_names=np.array(ACTION_NAMES), horizon=np.array(HORIZON))
    np.savez_compressed(output / "validation_predictions.npz", prediction=validation_prediction,
                        truth=validation_y, indices=validation_idx)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def infer(model_path, image_path, player):
    with Image.open(image_path) as image:
        x = features(pixels(player_view(image, player))[None])
    with np.load(model_path, allow_pickle=False) as model:
        predicted = predict(x, model["reference"].astype(np.float64), model["weights"], model["bias"], float(model["gamma"]))[0]
    actions = []
    for offset, values in enumerate(predicted, 1):
        actions.append({"frame_offset": offset, "stick_x": int(round(values[0]*127)),
                        "stick_y": int(round(values[1]*127)),
                        **{name: bool(values[j] >= .5) for j, name in enumerate(ACTION_NAMES[2:], 2)}})
    return {"player_view": player, "actions": actions, "sent_to_emulator": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("dataset", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--alpha", type=float, default=.03)
    training.add_argument("--gamma", type=float, default=10.)
    training.add_argument("--validation-dataset", type=Path)
    inference = commands.add_parser("infer")
    inference.add_argument("model", type=Path)
    inference.add_argument("image", type=Path)
    inference.add_argument("--player", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.command == "train":
        if args.alpha <= 0 or args.gamma <= 0:
            parser.error("alpha and gamma must be positive")
        train(args.dataset, args.output, args.alpha, args.gamma, args.validation_dataset)
    else:
        print(json.dumps(infer(args.model, args.image, args.player), indent=2))
