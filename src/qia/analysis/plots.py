from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

from qia.analysis.summary import Summary, pareto_front

# validated categorical palette, colour follows the model in every chart, never its position
_SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
_BUILT_IN = ["resnet18", "mobilenet_v2"]
_MODEL_NAMES = {"resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}
_TARGET_NAMES = {"cpu": "CPU", "gpu": "GPU"}
_CONFIG_ORDER = [
    "fp32",
    "dynamic",
    "static_per_tensor",
    "static_per_channel",
    "static_per_tensor_entropy",
    "static_per_channel_entropy",
]
_CONFIG_LABELS = {
    "fp32": "FP32",
    "dynamic": "dynamic",
    "static_per_tensor": "per-tensor",
    "static_per_channel": "per-channel",
    "static_per_tensor_entropy": "per-tensor, entropy",
    "static_per_channel_entropy": "per-channel, entropy",
}

_LATENCY_TICKS = [0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30]
_SPEEDUP_TICKS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4]
_MIN_SLOTS = 4  # bars keep a readable width when only a few configurations are shown
_LABEL_CROWDING = 0.005  # frontier points closer in accuracy than this get labels on both sides

_TIMES = "\u00d7"  # the multiplication sign in speedup labels

_SURFACE = "#fcfcfb"
_TEXT = "#0b0b0b"
_TEXT_SECONDARY = "#52514e"
_GRID = "#e6e5e1"
_AXIS = "#c9c8c2"

Speedup = Callable[[Summary, Summary], float]


def write_figures(summaries: Sequence[Summary], out_dir: Path) -> list[Path]:
    """the three result charts as png files, built from the summaries alone"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / "accuracy_vs_latency.png",
        out_dir / "speedup.png",
        out_dir / "size.png",
    ]
    _accuracy_vs_latency(summaries).savefig(paths[0], dpi=200)
    _speedup(summaries).savefig(paths[1], dpi=200)
    _size(summaries).savefig(paths[2], dpi=200)
    return paths


def _accuracy_vs_latency(summaries: Sequence[Summary]) -> Figure:
    models, targets = _models(summaries), _targets(summaries)
    colors = _colors(models)
    figure = _figure(width=7.5, height=3.0 * len(models))
    axes = figure.subplots(len(models), len(targets), squeeze=False)
    frontier_drawn = False
    for row, model in enumerate(models):
        for col, target in enumerate(targets):
            ax: Axes = axes[row][col]
            cells = [s for s in summaries if s.model == model and s.target == target]
            _style(ax)
            if not cells:
                ax.set_axis_off()
                continue
            front = pareto_front(cells)
            frontier_drawn = frontier_drawn or len(front) > 1
            ax.plot(
                [s.latency_p50_ms for s in front],
                [100 * s.accuracy for s in front],
                color=_TEXT_SECONDARY,
                linewidth=1,
                linestyle="--",
                zorder=1,
            )
            for cell in cells:
                ax.errorbar(
                    cell.latency_p50_ms,
                    100 * cell.accuracy,
                    xerr=[
                        [cell.latency_p50_ms - cell.latency_p50_min_ms],
                        [cell.latency_p50_max_ms - cell.latency_p50_ms],
                    ],
                    color=colors[model],
                    elinewidth=1,
                    capsize=0,
                    zorder=2,
                    **_marker(cell.config, colors[model]),
                )
            _label_points(ax, cells, front)
            fp32 = next((s for s in cells if s.config == "fp32"), cells[0])
            lowest = min(100 * s.accuracy for s in cells)
            # at least 1.5 points below fp32 so sub-point differences do not look large, and
            # lower when needed so no point is cut off
            ax.set_ylim(min(100 * fp32.accuracy - 1.5, lowest - 0.4), 100 * fp32.accuracy + 0.6)
            ax.yaxis.set_major_locator(MultipleLocator(0.5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
            ax.set_xscale("log")
            ax.set_xlim(
                # room on the left for the frontier labels
                min(s.latency_p50_min_ms for s in cells) / 3,
                max(s.latency_p50_max_ms for s in cells) * 1.3,
            )
            ax.xaxis.set_major_locator(FixedLocator(_LATENCY_TICKS))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_title(f"{_name(model)} · {_TARGET_NAMES[target]}", **_title())
            if row == len(models) - 1:
                ax.set_xlabel("latency at batch size 1 (ms, log scale)", **_label())
            if col == 0:
                ax.set_ylabel("top-1 accuracy (%)", **_label())
    _legend(figure, _legend_handles({s.config for s in summaries}, frontier=frontier_drawn))
    return figure


def _legend_handles(configs: set[str], *, frontier: bool) -> list[Line2D | Patch]:
    """legend entries for the marker kinds and the frontier, only those the chart shows"""
    kinds = {_kind(config) for config in configs}
    entries = [
        ("fp32", "fp32", "FP32"),
        ("static", "static_per_channel", "static, min-max"),
        ("entropy", "static_per_channel_entropy", "static, entropy"),
        ("dynamic", "dynamic", "dynamic"),
    ]
    handles: list[Line2D | Patch] = [
        _legend_marker(config, label) for kind, config, label in entries if kind in kinds
    ]
    if frontier:
        handles.append(
            Line2D(
                [], [], color=_TEXT_SECONDARY, linewidth=1, linestyle="--", label="Pareto frontier"
            )
        )
    return handles


def _kind(config: str) -> str:
    """which marker a configuration is drawn with, as in _marker"""
    if config in ("fp32", "dynamic"):
        return config
    return "entropy" if config.endswith("_entropy") else "static"


def _label_points(ax: Axes, cells: Sequence[Summary], front: Sequence[Summary]) -> None:
    """name fp32 below right and frontier points to their left, above a close lower one"""
    labelled = [s for s in front if s.config != "fp32"]
    for cell in labelled:
        # a point just below would sit where the label goes, so this label moves above it
        crowded = any(0 < cell.accuracy - other.accuracy <= _LABEL_CROWDING for other in cells)
        ax.annotate(
            _CONFIG_LABELS.get(cell.config, cell.config),
            (cell.latency_p50_ms, 100 * cell.accuracy),
            xytext=(-7, 7 if crowded else -12),
            textcoords="offset points",
            ha="right",
            fontsize=7.5,
            color=_TEXT_SECONDARY,
        )
    for cell in cells:
        if cell.config == "fp32":
            ax.annotate(
                "FP32",
                (cell.latency_p50_ms, 100 * cell.accuracy),
                xytext=(7, -12),
                textcoords="offset points",
                fontsize=7.5,
                color=_TEXT_SECONDARY,
            )


def _speedup(summaries: Sequence[Summary]) -> Figure:
    models, targets = _models(summaries), _targets(summaries)
    colors = _colors(models)
    metrics: list[tuple[str, Speedup]] = [
        ("Latency at batch size 1", lambda int8, fp32: fp32.latency_p50_ms / int8.latency_p50_ms),
        (
            "Throughput at batch size 64",
            lambda int8, fp32: int8.throughput_ips / fp32.throughput_ips,
        ),
    ]
    figure = _figure(width=7.5, height=6.0)
    axes = figure.subplots(len(metrics), len(targets), squeeze=False)
    width = 0.8 / len(models)
    lowest = 1.0
    for row, (metric, speedup) in enumerate(metrics):
        for col, target in enumerate(targets):
            ax: Axes = axes[row][col]
            _style(ax)
            configs = [c for c in _ordered_configs(summaries, target) if c != "fp32"]
            for index, model in enumerate(models):
                fp32 = _find(summaries, model, "fp32", target)
                if fp32 is None:
                    continue
                for position, config in enumerate(configs):
                    int8 = _find(summaries, model, config, target)
                    if int8 is None:
                        continue
                    value = speedup(int8, fp32)
                    lowest = min(lowest, value)
                    x = position - 0.4 + width * (index + 0.5)
                    ax.bar(
                        x,
                        value - 1,
                        bottom=1,
                        width=width * 0.92,
                        color=colors[model],
                        zorder=2,
                    )
                    _label_bar(ax, x, value, width, left_of_pair=index < len(models) / 2)
            ax.axhline(1, color=_TEXT_SECONDARY, linewidth=1, zorder=3)
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(_SPEEDUP_TICKS))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}{_TIMES}"))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(range(len(configs)))
            ax.set_xticklabels([_short(c) for c in configs], fontsize=7.5)
            ax.set_xlim(*_centred(len(configs)))
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{metric} · {_TARGET_NAMES[target]}", **_title())
            if col == 0:
                ax.set_ylabel("speedup over FP32 (log scale)", **_label())
    # the slowdown range is shown only when some configuration is slower than fp32
    for ax in axes.flat:
        ax.set_ylim(0.025 if lowest < 1 else 0.8, 8)
    _legend(figure, [Patch(color=colors[m], label=_name(m)) for m in models])
    return figure


def _size(summaries: Sequence[Summary]) -> Figure:
    models, targets = _models(summaries), _targets(summaries)
    colors = _colors(models)
    figure = _figure(width=7.5, height=3.4)
    axes = figure.subplots(1, len(targets), squeeze=False)
    height = 0.8 / len(models)
    artifact = {"cpu": "ONNX file", "gpu": "TensorRT engine"}
    for col, target in enumerate(targets):
        ax: Axes = axes[0][col]
        _style(ax)
        configs = _ordered_configs(summaries, target)
        for index, model in enumerate(models):
            for position, config in enumerate(configs):
                cell = _find(summaries, model, config, target)
                if cell is None:
                    continue
                y = position - 0.4 + height * (index + 0.5)
                ax.barh(y, cell.size_mb, height=height * 0.92, color=colors[model], zorder=2)
                ax.annotate(
                    f"{cell.size_mb:.1f}",
                    (cell.size_mb, y),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7,
                    color=_TEXT_SECONDARY,
                )
        ax.set_yticks(range(len(configs)))
        ax.set_yticklabels([_short(c) for c in configs], fontsize=7.5)
        ax.set_ylim(*_centred(len(configs)))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1.15 * max(s.size_mb for s in summaries))
        ax.set_title(f"{_TARGET_NAMES[target]} · {artifact[target]}", **_title())
        ax.set_xlabel("size (MB)", **_label())
    _legend(figure, [Patch(color=colors[m], label=_name(m)) for m in models])
    return figure


def _label_bar(ax: Axes, x: float, value: float, width: float, *, left_of_pair: bool) -> None:
    """label the end of a speedup bar, slowdown labels grow away from the neighbouring bar"""
    if value >= 1:
        anchor, ha, offset, va = x, "center", 3, "bottom"
    else:
        # bars below 1x can end lower than their neighbour, so the label must not cross it
        edge = width * 0.46
        anchor, ha = (x + edge, "right") if left_of_pair else (x - edge, "left")
        offset, va = -3, "top"
    ax.annotate(
        f"{value:.2g}{_TIMES}",
        (anchor, value),
        xytext=(0, offset),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=7,
        color=_TEXT_SECONDARY,
    )


def _centred(count: int) -> tuple[float, float]:
    """axis limits that centre count slots in the space of at least _MIN_SLOTS"""
    pad = max(_MIN_SLOTS - count, 0) / 2
    return -0.5 - pad, count - 0.5 + pad


def _figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), facecolor=_SURFACE, layout="constrained")


def _style(ax: Axes) -> None:
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
    ax.tick_params(colors=_TEXT_SECONDARY, labelsize=7.5, length=0)
    ax.grid(color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(figure: Figure, handles: Sequence[Line2D | Patch]) -> None:
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=8,
        labelcolor=_TEXT,
    )


def _marker(config: str, color: str) -> dict[str, Any]:
    shape = "^" if config == "dynamic" else "s" if config.endswith("_entropy") else "o"
    face = _SURFACE if config == "fp32" else color
    return {
        "marker": shape,
        "markersize": 6,
        "markerfacecolor": face,
        "markeredgecolor": color,
        "markeredgewidth": 1.5,
        "linestyle": "none",
    }


def _legend_marker(config: str, label: str) -> Line2D:
    return Line2D([], [], label=label, **_marker(config, _TEXT_SECONDARY))


def _title() -> dict[str, Any]:
    return {"fontsize": 9, "color": _TEXT, "loc": "left"}


def _label() -> dict[str, Any]:
    return {"fontsize": 8, "color": _TEXT_SECONDARY}


def _models(summaries: Sequence[Summary]) -> list[str]:
    present = {s.model for s in summaries}
    return [m for m in _BUILT_IN if m in present] + sorted(present - set(_BUILT_IN))


def _targets(summaries: Sequence[Summary]) -> list[str]:
    present = {s.target for s in summaries}
    return [t for t in ("cpu", "gpu") if t in present]


def _colors(models: Sequence[str]) -> dict[str, str]:
    colors = {m: _SLOTS[_BUILT_IN.index(m)] for m in models if m in _BUILT_IN}
    free = iter(_SLOTS[len(_BUILT_IN) :])
    for model in models:
        if model not in colors:
            colors[model] = next(free)
    return colors


def _ordered_configs(summaries: Sequence[Summary], target: str) -> list[str]:
    present = {s.config for s in summaries if s.target == target}
    return [c for c in _CONFIG_ORDER if c in present] + sorted(present - set(_CONFIG_ORDER))


def _find(summaries: Sequence[Summary], model: str, config: str, target: str) -> Summary | None:
    return next(
        (s for s in summaries if (s.model, s.config, s.target) == (model, config, target)), None
    )


def _name(model: str) -> str:
    return _MODEL_NAMES.get(model, model)


def _short(config: str) -> str:
    return _CONFIG_LABELS.get(config, config).replace(", ", "\n")
