import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import (
    Any,
    Dict,
    Optional,
    Tuple,
)

import numpy as np
import torch

from dataset import *
from engine import *
from metric import *

RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "results")

_WORKER_ENGINE: Optional[Engine] = None


def _init_worker(engine_type: Engines, engine_kwargs: Dict[str, Any]) -> None:
    global _WORKER_ENGINE
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _WORKER_ENGINE = Engine.create(engine=engine_type, **engine_kwargs)


def _process_sample(
        language: str,
        pcm: np.ndarray,
        sample_rate: int,
) -> Tuple[str, str, float, float]:
    assert _WORKER_ENGINE is not None
    probs, process_time = _WORKER_ENGINE.process(pcm)
    audio_time = len(pcm) / Dataset.sample_rate()
    prediction = max(probs, key=probs.get)
    return language, prediction, process_time, audio_time


def _engine_params_parser(args: argparse.Namespace) -> Dict[str, Any]:
    kwargs_engine = dict()
    engine = Engines(args.engine)
    if engine is Engines.PICOVOICE_BAT:
        if args.picovoice_access_key is None:
            raise ValueError(f"Engine {args.engine} requires --picovoice-access-key")
        kwargs_engine.update(access_key=args.picovoice_access_key)
        kwargs_engine.update(device=args.picovoice_device)
    elif engine is Engines.SPEECHBRAIN_52:
        if args.speechbrain_model_folder is None:
            raise ValueError(f"Engine {args.engine} requires --speechbrain-model-folder")
        kwargs_engine.update(model_folder=args.speechbrain_model_folder)
    elif engine is Engines.PV_SPEECHBRAIN:
        if args.picovoice_model_path is None:
            raise ValueError(f"Engine {args.engine} requires --picovoice-model-path")
        kwargs_engine.update(
            speechbrain_model_folder=args.speechbrain_model_folder,
            picovoice_model_path=args.picovoice_model_path,
            access_key=args.picovoice_access_key or "x",
            device=args.picovoice_device,
        )
    return kwargs_engine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=[x.value for x in Datasets],
        default=Datasets.VOX_LINGUA_107.value)
    parser.add_argument('--length-sec', type=float, default=None)
    parser.add_argument('--engine', choices=[x.value for x in Engines], required=True)
    parser.add_argument("--metric", choices=[x.value for x in Metrics], default=Metrics.ACCURACY.value)
    parser.add_argument("--speechbrain-model-folder")
    parser.add_argument("--picovoice-model-path")
    parser.add_argument("--picovoice-access-key")
    parser.add_argument("--picovoice-device", default="cpu:1")
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(1)

    metric_enum = Metrics(args.metric)
    dataset_enum = Datasets(args.dataset)
    engine_enum = Engines(args.engine)

    length_sample = int(Dataset.sample_rate() * args.length_sec) if args.length_sec is not None else None

    engine_kwargs = _engine_params_parser(args)

    engine = Engine.create(engine=engine_enum, **engine_kwargs)
    print(engine)

    dataset = Dataset.create(
        dataset=dataset_enum,
        length_sample=length_sample,
        languages=engine.supported_languages,
    )
    print(dataset)

    if args.picovoice_model_path:
        results_json_name = f"{args.engine}_{os.path.basename(args.picovoice_model_path).replace(".bin", "")}.json"
    else:
        results_json_name = f"{args.engine}.json"

    results_path = os.path.join(RESULTS_FOLDER, "data", args.dataset, results_json_name)
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            results = json.load(f)
    else:
        results = {}

    if metric_enum is Metrics.ACCURACY:
        metric = Metric.create(Metrics.ACCURACY)

        total_samples = sum(dataset.size(language) for language in dataset.languages)
        num_correct = 0
        num_wrong = 0
        processed = 0

        if args.num_workers <= 1:
            for language in dataset.languages:
                for i in range(dataset.size(language)):
                    pcm = dataset.get(language, i)
                    probs, _ = engine.process(pcm)
                    prediction = max(probs, key=probs.get)
                    if prediction == language:
                        num_correct += 1
                    else:
                        num_wrong += 1

                    processed += 1
                    running_acc = metric.compute(num_correct, num_wrong)
                    print(
                        f"\rEvaluating: {processed}/{total_samples} "
                        f"({(processed / total_samples) * 100:.1f}%) | "
                        f"lang={language} | {metric}={running_acc:.2f}",
                        end="",
                        flush=True,
                    )
        else:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=args.num_workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(engine_enum, engine_kwargs),
            ) as executor:
                futures = [
                    executor.submit(
                        _process_sample,
                        language,
                        dataset.get(language, i),
                        dataset.sample_rate,
                    )
                    for language in dataset.languages
                    for i in range(dataset.size(language))
                ]
                for future in as_completed(futures):
                    language, prediction, _, _ = future.result()
                    if prediction == language:
                        num_correct += 1
                    else:
                        num_wrong += 1

                    processed += 1
                    running_acc = metric.compute(num_correct, num_wrong)
                    print(
                        f"\rEvaluating: {processed}/{total_samples} "
                        f"({(processed / total_samples) * 100:.1f}%) | "
                        f"lang={language} | {metric}={running_acc:.2f}",
                        end="",
                        flush=True,
                    )
        print()
        accuracy = metric.compute(num_correct, num_wrong)
        print(f"{metric}: {accuracy:.2f}")
        results[Metrics.ACCURACY.value] = accuracy

    elif metric_enum is Metrics.RTF:
        metric = Metric.create(Metrics.RTF)

        languages = [lang for lang in dataset.languages if dataset.size(lang) > 0]
        total_samples = len(languages)
        total_process_time = 0.0
        total_audio_time = 0.0

        for idx, language in enumerate(languages, 1):
            pcm = dataset.get(language, 0)
            _, process_time = engine.process(pcm)
            audio_time = len(pcm) / Dataset.sample_rate()
            total_process_time += process_time
            total_audio_time += audio_time

            running_rtf = metric.compute(total_process_time, total_audio_time)
            print(
                f"\rMeasuring RTF: {idx}/{total_samples} "
                f"({(idx / total_samples) * 100:.1f}%) | "
                f"lang={language} | {metric}={running_rtf:.03f}",
                end="",
                flush=True,
            )
        print()

        rtf = metric.compute(total_process_time, total_audio_time)
        print(f"{metric}: {rtf:.03f}")
        results.update({
            Metrics.RTF.value: rtf,
            "process_time": total_process_time,
            "audio_time": total_audio_time,
        })

    elif metric_enum is Metrics.MEMORY:
        metric = Metric.create(Metrics.MEMORY)

        languages = [lang for lang in dataset.languages if dataset.size(lang) > 0]
        total_samples = len(languages)

        prepared_inputs = [
            engine.extract_features(dataset.get(language, 0))
            for language in languages
        ]

        with measure_peak_memory() as peak_memory_result:
            for idx, (language, features) in enumerate(zip(languages, prepared_inputs), 1):
                _, _ = engine.infer(features)
                print(
                    f"\rMeasuring memory: {idx}/{total_samples} "
                    f"({(idx / total_samples) * 100:.1f}%) | lang={language}",
                    end="",
                    flush=True,
                )
        print()

        peak_mem_mb = metric.compute(peak_memory_result["peak_mem"])
        print(f"{metric}: {peak_mem_mb:.2f} MB")
        results.update({
            "init_size_bytes": engine.size_bytes,
            "proc_size_bytes": peak_memory_result["peak_mem"],
        })

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
