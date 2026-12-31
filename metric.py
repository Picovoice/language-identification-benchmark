import threading
from contextlib import contextmanager
from enum import Enum
from typing import (
    Dict,
    Generator
)

import psutil


class Metrics(Enum):
    ACCURACY = "accuracy"


class Metric(object):
    def compute(self, num_correct: int, num_wrong: int) -> float:
        raise NotImplementedError()

    def __str__(self) -> str:
        raise NotImplementedError()

    @classmethod
    def create(cls, metric: Metrics) -> "Metric":
        children = {
            Metrics.ACCURACY: AccuracyMetric,
        }

        if metric not in children:
            raise ValueError(f"Cannot create `{cls.__name__}` of type `{metric.value}`")

        return children[metric]()


class AccuracyMetric(Metric):
    def compute(self, num_correct: int, num_wrong: int) -> float:
        return num_correct / (num_correct + num_wrong)

    def __str__(self) -> str:
        return Metrics.ACCURACY.value


def process_memory_bytes() -> int:
    main_process = psutil.Process()

    total = 0
    for process in [main_process, *main_process.children(recursive=True)]:
        try:
            total += process.memory_full_info().pss
        except psutil.NoSuchProcess:
            pass

    return total


@contextmanager
def measure_peak_memory(interval_sec: float = 0.005) -> Generator[Dict[str, int], None, None]:
    initial_bytes = process_memory_bytes()
    peak_bytes = initial_bytes
    result = {"peak_mem": 0}
    stop_event = threading.Event()

    def measure() -> None:
        nonlocal peak_bytes
        while not stop_event.is_set():
            peak_bytes = max(peak_bytes, process_memory_bytes())
            stop_event.wait(interval_sec)

    thread = threading.Thread(target=measure)
    thread.start()

    try:
        yield result
    finally:
        stop_event.set()
        thread.join()
        result["peak_mem"] = peak_bytes - initial_bytes


__all__ = [
    "Metric",
    "Metrics",
    "measure_peak_memory",
    "process_memory_bytes",
]
