"""Command-line entry point: ``qia <command>``"""

import argparse
import logging
from pathlib import Path

from qia.data.cifar10 import Cifar10Loader
from qia.evaluation.metrics import top1_accuracy
from qia.models.registry import available, build
from qia.models.train import TrainConfig, save_checkpoint, select_device, train

logger = logging.getLogger("qia")


def _train_command(args: argparse.Namespace) -> None:
    data = Cifar10Loader(args.data_dir, seed=args.seed)
    config = TrainConfig(epochs=args.epochs, seed=args.seed)
    device = select_device()
    model = build(args.model, data.num_classes)
    logger.info("Training %s on %s for %d epochs", args.model, device, config.epochs)

    train(model, data.train_set(), config, device)
    accuracy = top1_accuracy(model, data.test_set(), device=device)
    digest = save_checkpoint(
        model,
        args.out,
        model_name=args.model,
        metadata={
            "epochs": config.epochs,
            "seed": config.seed,
            "test_accuracy": accuracy,
            "trained_on": str(device),
        },
    )
    logger.info("Test accuracy %.2f%%", 100 * accuracy)
    logger.info("Saved %s (sha256 %s)", args.out, digest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qia", description="Quantization Impact Analyzer.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train a built-in model on CIFAR-10.")
    train_parser.add_argument("--model", choices=available(), required=True)
    train_parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.set_defaults(handler=_train_command)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    args.handler(args)
