import argparse
import json
import os
from random import Random

import torch
from pvbat import BatLanguages

from dataset import (
    Dataset,
    Datasets
)
from engine import (
    Engine,
    Engines
)
from metric import (
    Metric,
    Metrics,
    measure_peak_memory
)

RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=[x.value for x in Datasets], required=True)
    parser.add_argument("--data-folder", required=True)
    parser.add_argument("--length-sec", type=float)
    parser.add_argument("--engine", choices=[x.value for x in Engines], required=True)
    parser.add_argument("--metric", choices=[x.value for x in Metrics], default=Metrics.ACCURACY.value)
    parser.add_argument("--picovoice-access-key")
    parser.add_argument("--picovoice-device", default="cpu:1")
    args = parser.parse_args()

    engine_type = Engines(args.engine)
    engine_params = dict()
    if engine_type is Engines.PICOVOICE_BAT:
        if args.picovoice_access_key is None:
            parser.error(f"Engine `{engine_type.value}` requires --picovoice-access-key")
        engine_params.update(access_key=args.picovoice_access_key, device=args.picovoice_device)

    torch.set_num_threads(1)

    length_sample = int(Dataset.sample_rate() * args.length_sec) if args.length_sec is not None else None
    dataset = Dataset.create(Datasets(args.dataset), data_folder=args.data_folder, length_sample=length_sample)

    metric = Metric.create(Metrics(args.metric))

    examples = [(language, i) for language in BatLanguages for i in range(dataset.size(language))]
    Random(666).shuffle(examples)

    engine = Engine.create(engine_type, **engine_params)

    num_correct = 0
    num_wrong = 0
    num_no_voice = 0
    process_time = 0.0
    audio_time = 0.0

    try:
        with measure_peak_memory() as memory:
            for language, i in examples:
                engine.process(dataset.get(language, i))

        for language, i in examples:
            pcm = dataset.get(language, i)
            scores, process_sec = engine.process(pcm)
            process_time += process_sec
            audio_time += len(pcm) / dataset.sample_rate()

            if scores is None:
                num_no_voice += 1
                num_wrong += 1
            elif max(scores, key=scores.get) is language:
                num_correct += 1
            else:
                num_wrong += 1
    finally:
        engine.release()

    accuracy = metric.compute(num_correct, num_wrong)

    print(f"{metric}: {accuracy * 100:.2f}% ({num_correct}/{len(examples)})")
    print(f"No voice detected: {num_no_voice}")
    print(f"RTF {process_time / audio_time:.4f}")

    results = {
        args.metric: accuracy,
        "init_size_bytes": engine.size_bytes,
        "proc_size_bytes": memory["peak_mem"],
        "process_time": process_time,
        "audio_time": audio_time,
    }

    results_folder = os.path.join(RESULTS_FOLDER, "data", args.dataset)
    os.makedirs(results_folder, exist_ok=True)
    results_path = os.path.join(results_folder, f"{engine_type.value}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")


if __name__ == "__main__":
    main()


__all__ = [
    "RESULTS_FOLDER",
]
