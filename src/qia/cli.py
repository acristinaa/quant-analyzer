import argparse
import logging
import statistics
from dataclasses import replace
from pathlib import Path

from qia.analysis.plots import write_figures
from qia.analysis.significance import compare, write_comparisons
from qia.analysis.summary import summarize, write_csv
from qia.analysis.weights import layer_spreads, write_spreads
from qia.data.base import DatasetLoader, FirstImages
from qia.data.cifar10 import Cifar10Loader
from qia.data.imagefolder import ImageFolderLoader
from qia.environment import collect_run_info
from qia.evaluation.harness import FP32, BenchmarkSpec, run_benchmark
from qia.evaluation.metrics import top1_accuracy
from qia.models.loader import load_built_in, resolve_model
from qia.models.registry import available, build
from qia.models.train import TrainConfig, save_checkpoint, select_device, train
from qia.quantize.configs import CONFIGS
from qia.storage.store import ResultStore

logger = logging.getLogger("qia")


DEMO_CONFIG = "static_per_channel"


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


def _run_command(args: argparse.Namespace) -> None:
    data = _dataset(args.dataset, args.data_dir, args.seed)
    if args.limit is not None:
        data = FirstImages(data, args.limit)
    channels, height, width = data.test_set()[0][0].shape
    info = collect_run_info(args.seed)
    logger.info(
        "commit %s on %s, %d physical cores", info.git_commit, info.cpu_model, info.physical_cores
    )

    models = [
        resolve_model(
            source,
            args.workdir,
            image_shape=(channels, height, width),
            num_classes=data.num_classes,
            architecture=args.architecture,
        )
        for source in args.model
    ]
    if args.limit is not None:
        # the checkpoint's reference accuracy covers the full test set, not the first n images
        models = [replace(model, reference_accuracy=None) for model in models]
        logger.warning("export check skipped: --limit changes the test set the reference used")
    spec = BenchmarkSpec(
        models=models,
        configs=[CONFIGS[name] for name in args.configs],
        targets=args.targets,
        repeats=args.repeats,
        seed=args.seed,
        threads=info.physical_cores,  # fixed to physical cores (docs/PROTOCOL.md)
    )
    with ResultStore(args.db) as store:
        run_id = store.start_run(info)
        run_benchmark(spec, data, args.workdir, store, run_id)
    logger.info("run %d stored in %s", run_id, args.db)


def _report_command(args: argparse.Namespace) -> None:
    with _existing_results(args.db) as store:
        run_id = args.run if args.run is not None else store.latest_run_id()
        summaries = summarize(store.measurements(run_id))
    write_csv(summaries, args.out / "summary.csv")
    write_figures(summaries, args.figures)
    logger.info(
        "%d summaries of run %d written to %s, charts to %s",
        len(summaries),
        run_id,
        args.out,
        args.figures,
    )


def _weights_command(args: argparse.Namespace) -> None:
    name, model = load_built_in(args.model, args.num_classes, args.architecture)
    spreads = layer_spreads(model)
    path = args.out / f"weights_{name}.csv"
    write_spreads(spreads, path)
    for depthwise in (False, True):
        layers = [s for s in spreads if s.depthwise == depthwise]
        if not layers:
            continue
        logger.info(
            "%s, %s convolutions: %d, largest range ratio %.1f, "
            "median sqnr per-tensor %.1f dB, per-channel %.1f dB",
            name,
            "depthwise" if depthwise else "regular",
            len(layers),
            max(s.range_ratio for s in layers),
            statistics.median(s.sqnr_per_tensor_db for s in layers),
            statistics.median(s.sqnr_per_channel_db for s in layers),
        )
    logger.info("layer table written to %s", path)


def _compare_command(args: argparse.Namespace) -> None:
    with _existing_results(args.db) as store:
        run_id = args.run if args.run is not None else store.latest_run_id()
        correct = store.correctness(run_id)
    if not correct:
        msg = f"run {run_id} has no per-image results: it was recorded before qia compare existed"
        raise ValueError(msg)

    measured = {config for _, config, _ in correct}
    configs = [config for config in CONFIGS.values() if config.name in measured]
    comparisons = compare(correct, configs, FP32)
    path = args.out / "significance.csv"
    write_comparisons(comparisons, path)
    for c in comparisons:
        logger.info(
            "%s %s, %s vs %s: %.2f%% vs %.2f%%, only one correct on %d vs %d images, "
            "p %.4f, corrected %.4f",
            c.model,
            c.target,
            c.first,
            c.second,
            100 * c.accuracy_first,
            100 * c.accuracy_second,
            c.only_first,
            c.only_second,
            c.p_value,
            c.p_holm,
        )
    logger.info("%d comparisons of run %d written to %s", len(comparisons), run_id, path)


def _demo_command(args: argparse.Namespace) -> None:
    data = FirstImages(_dataset(args.dataset, args.data_dir, 0), args.images)
    channels, height, width = data.test_set()[0][0].shape
    info = collect_run_info(0)
    workdir = args.out / "work"
    model = resolve_model(
        args.model,
        workdir,
        image_shape=(channels, height, width),
        num_classes=data.num_classes,
        architecture=args.architecture,
    )
    spec = BenchmarkSpec(
        # the checkpoint's reference accuracy covers the full test set, not the demo's images
        models=[replace(model, reference_accuracy=None)],
        configs=[CONFIGS[DEMO_CONFIG]],
        targets=["cpu"],
        repeats=1,
        threads=info.physical_cores,
    )
    with ResultStore(args.out / "demo.db") as store:
        run_id = store.start_run(info)
        run_benchmark(spec, data, workdir, store, run_id)
        summaries = summarize(store.measurements(run_id))
    if {s.config for s in summaries} != {FP32, DEMO_CONFIG}:
        msg = "the demo produced no valid result for every configuration, the log above says why"
        raise RuntimeError(msg)

    paths = write_figures(summaries, args.out)
    fp32 = next(s for s in summaries if s.config == FP32)
    for s in summaries:
        logger.info(
            "%s %s: accuracy %.1f%%, latency %.2f ms, %.1f times as fast as fp32, %.1f MB",
            s.model,
            s.config,
            100 * s.accuracy,
            s.latency_p50_ms,
            fp32.latency_p50_ms / s.latency_p50_ms,
            s.size_mb,
        )
    logger.info("charts written to %s", ", ".join(str(path) for path in paths))


def _existing_results(db: Path) -> ResultStore:
    if not db.is_file():
        msg = f"Results database not found: {db}"
        raise FileNotFoundError(msg)
    return ResultStore(db)


def _dataset(name: str, data_dir: Path, seed: int) -> DatasetLoader:
    """cifar10, or a labelled image directory with one subfolder per class"""
    if name == "cifar10":
        return Cifar10Loader(data_dir, seed=seed)
    return ImageFolderLoader(Path(name), seed=seed)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qia", description="Quantization Impact Analyzer")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train a built-in model on CIFAR-10")
    train_parser.add_argument("--model", choices=available(), required=True)
    train_parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.set_defaults(handler=_train_command)

    run_parser = commands.add_parser(
        "run", help="benchmark models across quantization configurations and targets"
    )
    run_parser.add_argument(
        "--model",
        type=Path,
        action="append",
        required=True,
        help="checkpoint or onnx file, repeat for several models",
    )
    run_parser.add_argument(
        "--architecture", choices=available(), help="built-in architecture of a bare weights file"
    )
    run_parser.add_argument(
        "--dataset", default="cifar10", help="cifar10, or a directory with one subfolder per class"
    )
    run_parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    run_parser.add_argument("--targets", nargs="+", choices=["cpu", "gpu"], default=["cpu", "gpu"])
    run_parser.add_argument("--repeats", type=int, default=3)
    run_parser.add_argument(
        "--limit", type=int, help="use only the first n calibration and test images"
    )
    run_parser.add_argument("--seed", type=int, default=0)
    run_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    run_parser.add_argument("--workdir", type=Path, default=Path("work"))
    run_parser.add_argument("--db", type=Path, default=Path("results/results.db"))
    run_parser.set_defaults(handler=_run_command)

    report_parser = commands.add_parser("report", help="summarize a run into csv and charts")
    report_parser.add_argument("--db", type=Path, default=Path("results/results.db"))
    report_parser.add_argument("--run", type=int, help="run id, the latest run by default")
    report_parser.add_argument("--out", type=Path, default=Path("results"))
    report_parser.add_argument("--figures", type=Path, default=Path("figures"))
    report_parser.set_defaults(handler=_report_command)

    weights_parser = commands.add_parser(
        "weights", help="compare per-tensor and per-channel weight quantization layer by layer"
    )
    weights_parser.add_argument("--model", type=Path, required=True)
    weights_parser.add_argument("--architecture", choices=available())
    weights_parser.add_argument("--num-classes", type=int, default=10)
    weights_parser.add_argument("--out", type=Path, default=Path("results"))
    weights_parser.set_defaults(handler=_weights_command)

    compare_parser = commands.add_parser(
        "compare", help="test whether accuracy differences between configurations are real"
    )
    compare_parser.add_argument("--db", type=Path, default=Path("results/results.db"))
    compare_parser.add_argument("--run", type=int, help="run id, the latest run by default")
    compare_parser.add_argument("--out", type=Path, default=Path("results"))
    compare_parser.set_defaults(handler=_compare_command)

    demo_parser = commands.add_parser(
        "demo", help="fp32 against int8 on the cpu with a few images, in under two minutes"
    )
    demo_parser.add_argument("--model", type=Path, required=True)
    demo_parser.add_argument(
        "--architecture", choices=available(), help="built-in architecture of a bare weights file"
    )
    demo_parser.add_argument(
        "--dataset", default="cifar10", help="cifar10, or a directory with one subfolder per class"
    )
    demo_parser.add_argument("--images", type=int, default=200)
    demo_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    demo_parser.add_argument("--out", type=Path, default=Path("demo"))
    demo_parser.set_defaults(handler=_demo_command)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    args.handler(args)
