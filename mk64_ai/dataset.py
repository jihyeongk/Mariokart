"""Build image -> next six frames of actions; never label an image with past input."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ACTION_NAMES = ("stick_x", "stick_y", "a", "b", "z", "r")
HORIZON = 6
MODEL_SIZE = (80, 30)


def player_view(image, player):
    """Two-player horizontal split only. Retain the entire view, including item HUD."""
    if player not in (1, 2):
        raise ValueError("player must be 1 or 2")
    image = image.convert("RGB")
    w, h = image.size
    if h % 2:
        raise ValueError("Expected an even-height horizontal split image")
    return image.crop((0, 0 if player == 1 else h // 2, w, h // 2 if player == 1 else h))


def pixels(view):
    return np.asarray(view.resize(MODEL_SIZE, Image.Resampling.BOX), dtype=np.uint8)


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Recording has no input rows")
    for i, row in enumerate(rows):
        for key in ("step", "frame", "input_polled", "start", *ACTION_NAMES):
            row[key] = int(row[key])
        if row["step"] != i:
            raise ValueError(f"Discontinuous step at row {i}")
        if i and row["frame"] != rows[i - 1]["frame"] + 1:
            raise ValueError(f"Discontinuous frame at row {i}")
        if any(row[k] not in (0, 1) for k in ("a", "b", "z", "r", "start", "input_polled")):
            raise ValueError(f"Invalid button at row {i}")
        if any(abs(row[k]) > 127 for k in ("stick_x", "stick_y")):
            raise ValueError(f"Invalid stick value at row {i}")
    return rows


def future_actions(rows, index):
    future = rows[index + 1:index + 1 + HORIZON]
    if len(future) != HORIZON:
        return None
    values = np.array([[r[k] for k in ACTION_NAMES] for r in future], dtype=np.float32)
    values[:, :2] /= 127.0
    return values


def chronological_split(frames, end_frames, fraction=0.8, gap=60):
    if len(frames) < 20:
        raise ValueError("Need at least 20 image examples")
    boundary = int(frames[int(len(frames) * fraction)])
    train = np.flatnonzero(end_frames < boundary - gap)
    validation = np.flatnonzero(frames >= boundary)
    if not len(train) or not len(validation):
        raise ValueError("Not enough examples for a split with a temporal gap")
    return train, validation, boundary


def prepare(csv_path, output, start_step=0, end_step=None):
    csv_path, output = Path(csv_path), Path(output)
    # A fresh output folder prevents accidental mixing with a previous dataset.
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    rows = read_rows(csv_path)
    end_step = len(rows) - 1 if end_step is None else end_step
    if not 0 <= start_step < end_step < len(rows):
        raise ValueError("Invalid recording interval")
    output.mkdir(parents=True)
    (output / "p1").mkdir()
    images, targets, frames, end_frames, source_steps, poll_masks = [], [], [], [], [], []
    sample_rows = []
    excluded = {"start_button": 0, "outside_selected_range_or_incomplete": 0}
    for i, row in enumerate(rows):
        if not row["image"]:
            continue
        if i < start_step or i + HORIZON > end_step:
            excluded["outside_selected_range_or_incomplete"] += 1
            continue
        future = rows[i + 1:i + HORIZON + 1]
        if any(r["start"] for r in [row, *future]):
            excluded["start_button"] += 1
            continue
        # Resolve only image files inside this recording directory.
        image_path = (csv_path.parent / row["image"]).resolve()
        if image_path.parent != csv_path.parent.resolve():
            raise ValueError("Image path escapes recording directory")
        with Image.open(image_path) as source:
            if source.size != (320, 240):
                raise ValueError(f"Expected 320x240 recording, got {source.size}")
            view = player_view(source, 1)
            view.save(output / "p1" / row["image"])
            images.append(pixels(view))
        targets.append(future_actions(rows, i))
        frames.append(row["frame"])
        end_frames.append(future[-1]["frame"])
        source_steps.append(i)
        poll_masks.append([r["input_polled"] for r in future])
        sample_rows.append({"source_step": i, "image": "p1/" + row["image"],
                            "observation_frame": row["frame"],
                            "target_start_frame": future[0]["frame"],
                            "target_end_frame": future[-1]["frame"]})
    frames, end_frames = np.array(frames), np.array(end_frames)
    train, validation, boundary = chronological_split(frames, end_frames)
    x, y, polls = np.stack(images), np.stack(targets), np.array(poll_masks, dtype=np.uint8)
    np.savez_compressed(output / "dataset.npz", images=x, actions=y,
                        frames=frames, target_end_frames=end_frames,
                        source_steps=np.array(source_steps), input_polled=polls,
                        train_indices=train, validation_indices=validation)
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sample_rows[0].keys())
        writer.writeheader(); writer.writerows(sample_rows)
    events = []
    for i, row in enumerate(rows):
        if start_step <= i <= end_step and row["z"] and (i == 0 or not rows[i-1]["z"]):
            events.append({"step": i, "frame": row["frame"],
                           "covered_by_target": bool(np.any((frames < row["frame"]) & (end_frames >= row["frame"])))})
    summary = {"source_csv": str(csv_path.resolve()),
               "source_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
               "source_view": "2p_vs_top_half",
               "selected_steps": [start_step, end_step], "samples": len(x),
               "train_samples": len(train), "validation_samples": len(validation),
               "gap_samples": len(x) - len(train) - len(validation),
               "validation_boundary_frame": boundary, "minimum_gap_frames": 60,
               "model_image_shape": list(x.shape[1:]), "horizon_frames": HORIZON,
               "action_names": list(ACTION_NAMES), "excluded": excluded,
               "item_press_events": events,
               "train_item_examples": int(np.any(y[train, :, 4] > 0, axis=1).sum()),
               "validation_item_examples": int(np.any(y[validation, :, 4] > 0, axis=1).sum()),
               "notes": ["Manual range selection; no automatic menu or crash detection.",
                         "A within-recording chronological holdout is not independent-race evaluation.",
                         "Each image precedes all six target frames; short item taps are retained."]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--end-step", type=int)
    args = parser.parse_args()
    prepare(args.csv, args.output, args.start_step, args.end_step)
