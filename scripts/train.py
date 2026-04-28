import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from color_hex.data import ColorDataset
from color_hex.logging_utils import badge, kv, setup_logging
from color_hex.model import ColorMLP


DEFAULT_DATA_DIR = Path("artifacts/color_hex")
DEFAULT_CHECKPOINT_DIR = Path("artifacts/color_hex/checkpoints")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RGB-to-CSS-color classifier.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def choose_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but torch.cuda.is_available() is false.")
    return requested


@torch.no_grad()
def estimate_accuracy(
    model: ColorMLP,
    dataset: ColorDataset,
    *,
    batch_size: int,
    batches: int,
    device: str,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    correct = 0
    total = 0
    for _ in range(batches):
        rgb, labels = dataset.sample(batch_size, device)
        logits = model(rgb)
        loss = F.cross_entropy(logits, labels)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += int(labels.numel())
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses), correct / total


def save_checkpoint(
    *,
    model: ColorMLP,
    optimizer: torch.optim.Optimizer,
    checkpoint_dir: Path,
    step: int,
    metadata: dict,
    args: argparse.Namespace,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "latest.pt"
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metadata": metadata,
            "hidden_size": args.hidden_size,
            "hidden_layers": args.hidden_layers,
            "dropout": args.dropout,
        },
        path,
    )
    return path


def main() -> None:
    setup_logging()
    args = parse_args()
    log = logging.getLogger("train")

    metadata_path = args.data_dir / "metadata.json"
    if not metadata_path.exists():
        raise SystemExit("Dataset not found. Run: python scripts/prepare_dataset.py")
    metadata = json.loads(metadata_path.read_text())

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    train_data = ColorDataset(args.data_dir, "train")
    val_data = ColorDataset(args.data_dir, "val")

    model = ColorMLP(
        num_classes=metadata["unique_rgb_label_count"],
        hidden_size=args.hidden_size,
        num_hidden_layers=args.hidden_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    log.info("%s Step 1/4: loaded dataset", badge("DATA", "cyan"))
    log.info(
        "%s %s",
        badge("SPLITS", "cyan"),
        " ".join(
            [
                kv("train", f"{len(train_data):,}"),
                kv("val", f"{len(val_data):,}"),
                kv("classes", metadata["unique_rgb_label_count"]),
            ]
        ),
    )
    log.info("%s Step 2/4: initialized model", badge("MODEL", "magenta"))
    log.info(
        "%s %s",
        badge("ARCH", "magenta"),
        " ".join(
            [
                kv("hidden_size", args.hidden_size),
                kv("hidden_layers", args.hidden_layers),
                kv("params", f"{model.num_parameters():,}"),
                kv("device", device),
            ]
        ),
    )

    start_time = time.time()
    log.info("%s Step 3/4: training", badge("TRAIN", "blue"))
    for step in range(1, args.max_steps + 1):
        rgb, labels = train_data.sample(args.batch_size, device)
        logits = model(rgb)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % 50 == 0:
            elapsed = time.time() - start_time
            log.info(
                "%s %s",
                badge("STEP", "blue"),
                " ".join(
                    [
                        kv("step", f"{step}/{args.max_steps}"),
                        kv("loss", f"{loss.item():.4f}"),
                        kv("elapsed_s", f"{elapsed:.1f}"),
                    ]
                ),
            )

        if step == 1 or step % args.eval_every == 0:
            val_loss, val_acc = estimate_accuracy(
                model,
                val_data,
                batch_size=args.batch_size,
                batches=args.eval_batches,
                device=device,
            )
            log.info(
                "%s %s",
                badge("EVAL", "yellow"),
                " ".join(
                    [
                        kv("step", step),
                        kv("val_loss", f"{val_loss:.4f}"),
                        kv("val_acc", f"{val_acc * 100:.2f}%"),
                    ]
                ),
            )

        if step == args.max_steps or step % args.checkpoint_every == 0:
            path = save_checkpoint(
                model=model,
                optimizer=optimizer,
                checkpoint_dir=args.checkpoint_dir,
                step=step,
                metadata=metadata,
                args=args,
            )
            log.info("%s saved checkpoint: %s", badge("CKPT", "green"), path)

    log.info("%s Step 4/4: training complete", badge("DONE", "green"))


if __name__ == "__main__":
    main()
