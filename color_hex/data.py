from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from color_hex.css_colors import CSS_COLORS, canonical_palette, nearest_palette_indices


def save_metadata(output_dir: Path, *, seed: int, sizes: dict[str, int]) -> Path:
    names, palette_rgb, aliases = canonical_palette()
    metadata = {
        "task": "hex_to_nearest_css_color",
        "label_rule": "nearest canonical CSS named color by squared RGB Euclidean distance",
        "seed": seed,
        "sizes": sizes,
        "css_keyword_count": len(CSS_COLORS),
        "unique_rgb_label_count": len(names),
        "label_names": names,
        "palette_rgb": palette_rgb.astype(int).tolist(),
        "aliases": aliases,
    }
    path = output_dir / "metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return path


def generate_split(
    *,
    output_dir: Path,
    name: str,
    size: int,
    seed: int,
    chunk_size: int,
) -> tuple[Path, Path]:
    _, palette_rgb, _ = canonical_palette()
    rng = np.random.default_rng(seed)
    rgb_path = output_dir / f"{name}_rgb.npy"
    label_path = output_dir / f"{name}_labels.npy"

    rgb_mem = np.lib.format.open_memmap(
        rgb_path,
        mode="w+",
        dtype=np.uint8,
        shape=(size, 3),
    )
    label_mem = np.lib.format.open_memmap(
        label_path,
        mode="w+",
        dtype=np.uint8,
        shape=(size,),
    )

    for start in range(0, size, chunk_size):
        end = min(start + chunk_size, size)
        rgb = rng.integers(0, 256, size=(end - start, 3), dtype=np.uint8)
        labels = nearest_palette_indices(rgb, palette_rgb)
        rgb_mem[start:end] = rgb
        label_mem[start:end] = labels

    rgb_mem.flush()
    label_mem.flush()
    return rgb_path, label_path


class ColorDataset:
    def __init__(self, data_dir: Path, split: str) -> None:
        self.rgb = np.load(data_dir / f"{split}_rgb.npy", mmap_mode="r")
        self.labels = np.load(data_dir / f"{split}_labels.npy", mmap_mode="r")
        if len(self.rgb) != len(self.labels):
            raise ValueError(f"Mismatched {split} RGB and label rows.")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def sample(self, batch_size: int, device: str):
        import torch

        rows = np.random.randint(0, len(self), size=batch_size)
        rgb = np.asarray(self.rgb[rows], dtype=np.float32) / 255.0
        labels = np.asarray(self.labels[rows], dtype=np.int64)
        return torch.from_numpy(rgb).to(device), torch.from_numpy(labels).to(device)

