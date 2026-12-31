import argparse
import json
import os
from typing import (
    Any,
    Dict,
    Tuple
)

import matplotlib.pyplot as plt

from benchmark import RESULTS_FOLDER
from dataset import Datasets
from engine import Engines
from metric import Metrics

Color = Tuple[float, float, float]
Results = Dict[Datasets, Dict[Engines, Dict[str, Any]]]

PLOTS_FOLDER = os.path.join(RESULTS_FOLDER, "plots")


def rgb_from_hex(x: str) -> Color:
    x = x.strip("# ")
    assert len(x) == 6
    return int(x[:2], 16) / 255, int(x[2:4], 16) / 255, int(x[4:], 16) / 255


GREY = rgb_from_hex("#3F3F3F")
BLUE = rgb_from_hex("#377DFF")

ENGINE_COLORS = {
    Engines.PICOVOICE_BAT: BLUE,
    Engines.SPEECHBRAIN: GREY,
}

ENGINE_PRINT_NAMES = {
    Engines.PICOVOICE_BAT: "Picovoice\nBat",
    Engines.SPEECHBRAIN: "SpeechBrain",
}


def _save_plot(fig: plt.Figure, plot_path: str, show: bool) -> None:
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    fig.savefig(plot_path, bbox_inches="tight")
    print(f"Saved plot to {plot_path}")

    if show:
        plt.show()

    plt.close(fig)


def _plot_metric(values: Dict[Engines, float], metric: Metrics, plot_path: str, show: bool) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for engine, value in values.items():
        percent = value * 100
        ax.bar(ENGINE_PRINT_NAMES[engine], percent, width=0.5, color=ENGINE_COLORS[engine], edgecolor="none")
        ax.text(
            ENGINE_PRINT_NAMES[engine],
            percent,
            f"{percent:.2f}%",
            ha="center",
            va="bottom",
            fontsize=12,
            color=ENGINE_COLORS[engine])

    ax.set_ylabel(f"{metric.value.capitalize()} (higher is better)", fontsize=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])

    _save_plot(fig, plot_path, show)


def _plot_cpu(results: Results, show: bool) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for engine in Engines:
        process_time = sum(results[dataset][engine]["process_time"] for dataset in Datasets)
        audio_time = sum(results[dataset][engine]["audio_time"] for dataset in Datasets)
        core_hour = process_time / audio_time * 100

        ax.barh(ENGINE_PRINT_NAMES[engine], core_hour, height=0.5, color=ENGINE_COLORS[engine], edgecolor="none")
        ax.text(
            core_hour + 0.75,
            ENGINE_PRINT_NAMES[engine],
            f"{core_hour:.1f}\nCore-hour" if core_hour >= 1 else f"{core_hour:.2f}\nCore-hour",
            ha="center",
            va="center",
            fontsize=12,
            color=ENGINE_COLORS[engine])

    for side in ("top", "bottom", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_title("Core-hour required to process 100 hours of audio (lower is better)", fontsize=12)

    _save_plot(fig, os.path.join(PLOTS_FOLDER, "cpu.png"), show)


def _plot_mem(results: Results, show: bool) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for engine in Engines:
        init_mb = sum(results[dataset][engine]["init_size_bytes"] for dataset in Datasets) / len(Datasets) / 1024 ** 2
        proc_mb = sum(results[dataset][engine]["proc_size_bytes"] for dataset in Datasets) / len(Datasets) / 1024 ** 2

        name = ENGINE_PRINT_NAMES[engine]
        color = ENGINE_COLORS[engine]
        ax.barh(name, init_mb, height=0.5, color=color, edgecolor="none")
        ax.barh(name, proc_mb, left=init_mb, height=0.5, color=color, alpha=0.5, edgecolor="none")
        ax.text(
            init_mb + proc_mb + 10,
            name,
            f"{init_mb:.2f}MB Init\n{proc_mb:.2f}MB Proc",
            ha="left",
            va="center",
            fontsize=12,
            color=color)

    for side in ("top", "bottom", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_title("Peak memory usage (lower is better)", fontsize=12)

    _save_plot(fig, os.path.join(PLOTS_FOLDER, "mem.png"), show)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    results: Results = {}
    for dataset in Datasets:
        results[dataset] = {}
        for engine in Engines:
            result_path = os.path.join(RESULTS_FOLDER, "data", dataset.value, f"{engine.value}.json")
            with open(result_path, "r", encoding="utf-8") as f:
                results[dataset][engine] = json.load(f)

    for metric in Metrics:
        plot_name = metric.value.replace(" ", "_") + ".png"

        for dataset in Datasets:
            values = {engine: results[dataset][engine][metric.value] for engine in Engines}
            _plot_metric(values, metric, os.path.join(PLOTS_FOLDER, dataset.value, plot_name), args.show)

        averages = {
            engine: sum(results[dataset][engine][metric.value] for dataset in Datasets) / len(Datasets)
            for engine in Engines}
        _plot_metric(averages, metric, os.path.join(PLOTS_FOLDER, plot_name), args.show)

    _plot_cpu(results, args.show)
    _plot_mem(results, args.show)


if __name__ == "__main__":
    main()
