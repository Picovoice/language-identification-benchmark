import argparse
import os
import json

from typing import (
    Any,
    Dict
)

import torch

from pvbat import BatLanguages
from dataset import *
from engine import *
from metric import *

RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "results")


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
        if args.speechbrain_model_folder is None:
            raise ValueError(f"Engine {args.engine} requires --speechbrain-model-folder")
        if args.picovoice_model_path is None:
            raise ValueError(f"Engine {args.engine} requires --picovoice-model-path")
        kwargs_engine.update(
            speechbrain_model_folder=args.speechbrain_model_folder,
            picovoice_model_folder=args.picovoice_model_path,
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
    parser.add_argument("--picovoice-access-key")
    parser.add_argument("--picovoice-device", default="cpu:1")
    args = parser.parse_args()

    torch.set_num_threads(1)

    dataset = Datasets(args.dataset)
    engine = Engines(args.engine)
    metric = Metrics(args.metric)

    length_sample = int(Dataset.sample_rate * args.length_sec) if args.length_sec is not None else None

    engine_kwargs = _engine_params_parser(args)

    engine = Engine.create(engine=engine, **engine_kwargs)
    print(engine)

    dataset = Dataset.create(
        dataset=dataset,
        length_sample=length_sample,
        allowed_languages=engine.supported_languages,
    )
    print(dataset)

    metric = Metric.create(metric)

    total_samples = sum(dataset.size(language) for language in BatLanguages)

    num_correct = 0
    num_wrong = 0
    total_process_time = 0.0
    total_audio_time = 0.0
    processed = 0
    for language in BatLanguages:
        for i in range(dataset.size(language)):
            probs, process_time = engine.process(dataset.get(language, i))
            audio_time = len(dataset.get(language, i)) / dataset.sample_rate
            prediction = max(probs, key=probs.get)
            if prediction == language:
                num_correct += 1
            else:
                num_wrong += 1
            total_process_time += process_time
            total_audio_time += audio_time

            processed += 1
            running_acc = metric.compute(num_correct, num_wrong)
            print(
                f"\rEvaluating: {processed}/{total_samples} "
                f"({(processed / total_samples) * 100:.1f}%) | "
                f"lang={language.value} | {metric}={running_acc:.2f}",
                end="",
                flush=True,
            )
    print()

    processed = 0
    with measure_peak_memory() as peak_memory_result:
        for language in BatLanguages:
            for i in range(dataset.size(language)):
                _, _ = engine.process(dataset.get(language, i))
                processed += 1
                print(
                    f"\rMeasuring memory: {processed}/{total_samples} "
                    f"({(processed / total_samples) * 100:.1f}%)",
                    end="",
                    flush=True,
                )
    print()

    accuracy = metric.compute(num_correct, num_wrong)
    rtf = total_process_time / total_audio_time

    print(f"{metric}: {accuracy:.2f}")
    print(f"🚀 RTF {rtf:.03f}")

    results_path = os.path.join(RESULTS_FOLDER, "data", args.dataset, f"{args.engine}.json")
    results = {
        args.metric: accuracy,
        "init_size_bytes": engine.size_bytes,
        "proc_size_bytes": peak_memory_result['peak_mem'],
        "process_time": total_process_time,
        "audio_time": total_audio_time,
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
