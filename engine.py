import time
from enum import Enum
from typing import (
    Any,
    Dict,
    Optional,
    Tuple
)

import numpy as np
import pvbat
import torch
from numpy.typing import NDArray
from pvbat import BatLanguages
from speechbrain.inference.classifiers import EncoderClassifier

from metric import process_memory_bytes

Scores = Dict[BatLanguages, float]


class Engines(Enum):
    PICOVOICE_BAT = "bat"
    SPEECHBRAIN = "speechbrain"


class Engine(object):
    def process(self, pcm: NDArray[np.int16]) -> Tuple[Optional[Scores], float]:
        raise NotImplementedError()

    def release(self) -> None:
        pass

    @property
    def size_bytes(self) -> int:
        raise NotImplementedError()

    def __str__(self) -> str:
        raise NotImplementedError()

    @classmethod
    def create(cls, engine: Engines, **kwargs: Any) -> "Engine":
        children = {
            Engines.PICOVOICE_BAT: BatEngine,
            Engines.SPEECHBRAIN: SpeechBrainEngine,
        }

        if engine not in children:
            raise ValueError(f"Cannot create `{cls.__name__}` of type `{engine.value}`")

        return children[engine](**kwargs)


class BatEngine(Engine):
    VOICE_THRESHOLD = 0.02

    def __init__(self, access_key: str, device: str) -> None:
        pre_bytes = process_memory_bytes()
        self._classifier = pvbat.create(
            access_key=access_key,
            device=device,
            voice_threshold=self.VOICE_THRESHOLD)
        self._size_bytes = process_memory_bytes() - pre_bytes

    def process(self, pcm: NDArray[np.int16]) -> Tuple[Optional[Scores], float]:
        start_time = time.perf_counter()

        frame_length = self._classifier.frame_length
        totals = {language: 0.0 for language in BatLanguages}
        num_results = 0

        for i in range(len(pcm) // frame_length):
            partial = self._classifier.process(pcm[i * frame_length:(i + 1) * frame_length])
            if partial is not None:
                for language, score in partial.items():
                    totals[language] += score
                num_results += 1

        scores = None
        if num_results > 0:
            scores = {language: total / num_results for language, total in totals.items()}

        return scores, time.perf_counter() - start_time

    def release(self) -> None:
        self._classifier.delete()

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def __str__(self) -> str:
        return Engines.PICOVOICE_BAT.value


class SpeechBrainEngine(Engine):
    NUM_LANGUAGES = 107

    def __init__(self) -> None:
        pre_bytes = process_memory_bytes()

        self._classifier = EncoderClassifier.from_hparams(
            source="speechbrain/lang-id-voxlingua107-ecapa",
            run_opts={"device": "cpu"})

        label_encoder = self._classifier.hparams.label_encoder
        label_encoder.expect_len(self.NUM_LANGUAGES)
        labels = label_encoder.decode_torch(torch.arange(self.NUM_LANGUAGES))
        self._languages = [self._to_language(str(label).split(":")[0].strip()) for label in labels]

        self._size_bytes = process_memory_bytes() - pre_bytes

    @staticmethod
    def _to_language(code: str) -> BatLanguages:
        try:
            return BatLanguages.from_str(code)
        except KeyError:
            return BatLanguages.UNKNOWN

    def process(self, pcm: NDArray[np.int16]) -> Tuple[Optional[Scores], float]:
        start_time = time.perf_counter()

        audio = torch.from_numpy(pcm.astype(np.float32) / 32768.0)
        log_probs = self._classifier.classify_batch(audio.unsqueeze(0))[0][0]

        probs = torch.softmax(log_probs, dim=0).tolist()
        scores = {language: 0.0 for language in BatLanguages}
        for language, prob in zip(self._languages, probs):
            scores[language] += prob

        return scores, time.perf_counter() - start_time

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def __str__(self) -> str:
        return Engines.SPEECHBRAIN.value


__all__ = [
    "Engine",
    "Engines",
]
