import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from color_hex.data import ColorDataset
from color_hex.logging_utils import badge, kv, setup_logging
from color_hex.model import ColorMLP


DEFAULT_DATA_DIR = Path("artifacts/color_hex")
DEFAULT_CHECKPOINT_PATH = Path("artifacts/color_hex/checkpoints/latest.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained color classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but torch.cuda.is_available() is false.")
    return requested


def main() -> None:
    setup_logging()
    args = parse_args()
    log = logging.getLogger("eval")

    metadata = json.loads((args.data_dir / "metadata.json").read_text())
    checkpoint = torch.load(args.checkpoint, map_location=choose_device(args.device), weights_only=False)
    device = choose_device(args.device)
    model = ColorMLP(
        num_classes=metadata["unique_rgb_label_count"],
        hidden_size=checkpoint["hidden_size"],
        num_hidden_layers=checkpoint["hidden_layers"],
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = ColorDataset(args.data_dir, args.split)
    correct = 0
    total = 0
    confusion = np.zeros(
        (metadata["unique_rgb_label_count"], metadata["unique_rgb_label_count"]),
        dtype=np.int64,
    )

    log.info("%s evaluating %s", badge("EVAL", "yellow"), args.split)
    with torch.no_grad():
        for start in range(0, len(dataset), args.batch_size):
            end = min(start + args.batch_size, len(dataset))
            rgb_np = np.asarray(dataset.rgb[start:end], dtype=np.float32) / 255.0
            labels_np = np.asarray(dataset.labels[start:end], dtype=np.int64)
            rgb = torch.from_numpy(rgb_np).to(device)
            logits = model(rgb)
            predictions = logits.argmax(dim=1).cpu().numpy()
            correct += int((predictions == labels_np).sum())
            total += len(labels_np)
            for expected, predicted in zip(labels_np, predictions, strict=True):
                confusion[int(expected), int(predicted)] += 1

    accuracy = correct / total
    log.info(
        "%s %s",
        badge("RESULT", "green"),
        " ".join(
            [
                kv("correct", f"{correct:,}"),
                kv("total", f"{total:,}"),
                kv("accuracy", f"{accuracy * 100:.2f}%"),
            ]
        ),
    )

    label_names = metadata["label_names"]
    errors = []
    for expected_idx in range(confusion.shape[0]):
        row = confusion[expected_idx].copy()
        row[expected_idx] = 0
        predicted_idx = int(row.argmax())
        count = int(row[predicted_idx])
        if count:
            errors.append((count, label_names[expected_idx], label_names[predicted_idx]))
    for count, expected, predicted in sorted(errors, reverse=True)[:10]:
        log.info(
            "%s expected=%s predicted=%s count=%s",
            badge("CONFUSE", "red"),
            expected,
            predicted,
            count,
        )


if __name__ == "__main__":
    main()
