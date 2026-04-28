import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from color_hex.data import generate_split, save_metadata
from color_hex.logging_utils import badge, kv, setup_logging


DEFAULT_OUTPUT_DIR = Path("artifacts/color_hex")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate random hex colors labeled by nearest CSS named color."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-size", type=int, default=900_000)
    parser.add_argument("--val-size", type=int, default=50_000)
    parser.add_argument("--test-size", type=int, default=50_000)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    log = logging.getLogger("prepare_dataset")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sizes = {
        "train": args.train_size,
        "val": args.val_size,
        "test": args.test_size,
    }
    metadata_path = save_metadata(args.output_dir, seed=args.seed, sizes=sizes)

    log.info("%s Step 1/3: saved metadata: %s", badge("META", "blue"), metadata_path)
    log.info(
        "%s %s",
        badge("PLAN", "cyan"),
        " ".join(
            [
                kv("train", f"{args.train_size:,}"),
                kv("val", f"{args.val_size:,}"),
                kv("test", f"{args.test_size:,}"),
                kv("chunk_size", f"{args.chunk_size:,}"),
            ]
        ),
    )

    log.info("%s Step 2/3: generate RGB arrays and nearest-color labels", badge("DATA", "cyan"))
    for offset, (split, size) in enumerate(sizes.items()):
        rgb_path, label_path = generate_split(
            output_dir=args.output_dir,
            name=split,
            size=size,
            seed=args.seed + offset,
            chunk_size=args.chunk_size,
        )
        total_mib = (rgb_path.stat().st_size + label_path.stat().st_size) / 1024 / 1024
        log.info(
            "%s %s",
            badge("SAVE", "green"),
            " ".join(
                [
                    kv("split", split),
                    kv("rgb", rgb_path),
                    kv("labels", label_path),
                    kv("mib", f"{total_mib:.2f}"),
                ]
            ),
        )

    log.info("%s Step 3/3: dataset ready", badge("DONE", "green"))


if __name__ == "__main__":
    main()
