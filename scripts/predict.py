import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from color_hex.css_colors import hex_to_rgb, rgb_to_hex
from color_hex.model import ColorMLP


DEFAULT_DATA_DIR = Path("artifacts/color_hex")
DEFAULT_CHECKPOINT_PATH = Path("artifacts/color_hex/checkpoints/latest.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict nearest CSS color for hex inputs.")
    parser.add_argument("hex_codes", nargs="+")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but torch.cuda.is_available() is false.")
    return requested


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    metadata = json.loads((args.data_dir / "metadata.json").read_text())
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ColorMLP(
        num_classes=metadata["unique_rgb_label_count"],
        hidden_size=checkpoint["hidden_size"],
        num_hidden_layers=checkpoint["hidden_layers"],
        dropout=checkpoint["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    label_names = metadata["label_names"]
    palette_rgb = np.array(metadata["palette_rgb"], dtype=np.uint8)
    rgb_rows = np.array([hex_to_rgb(code) for code in args.hex_codes], dtype=np.float32)
    rgb_tensor = torch.from_numpy(rgb_rows / 255.0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(rgb_tensor), dim=1).cpu().numpy()

    for code, rgb, row in zip(args.hex_codes, rgb_rows.astype(np.uint8), probs, strict=True):
        order = row.argsort()[::-1][: args.top_k]
        print(f"{code} ({rgb_to_hex(rgb)})")
        for rank, idx in enumerate(order, start=1):
            css_hex = rgb_to_hex(palette_rgb[idx])
            print(f"  {rank}. {label_names[idx]} {css_hex} confidence={row[idx]:.4f}")


if __name__ == "__main__":
    main()
