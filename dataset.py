import os
from enum import Enum
from random import Random
from typing import (
    Dict,
    List,
    Optional
)

import numpy as np
import soundfile
from numpy.typing import NDArray
from pvbat import BatLanguages


class Datasets(Enum):
    VOX_LINGUA_107 = "VoxLingua107"


class Dataset(object):
    def get(self, language: BatLanguages, index: int) -> NDArray[np.int16]:
        raise NotImplementedError()

    def size(self, language: BatLanguages) -> int:
        raise NotImplementedError()

    def __str__(self) -> str:
        raise NotImplementedError()

    @staticmethod
    def sample_rate() -> int:
        return 16000

    @classmethod
    def create(
            cls,
            dataset: Datasets,
            data_folder: str,
            length_sample: Optional[int] = None,
            seed: int = 666) -> "Dataset":
        children = {
            Datasets.VOX_LINGUA_107: VoxLingua107Dataset,
        }

        if dataset not in children:
            raise ValueError(f"Cannot create `{cls.__name__}` of type `{dataset.value}`")

        return children[dataset](data_folder=data_folder, length_sample=length_sample, seed=seed)


class VoxLingua107Dataset(Dataset):
    AUDIO_EXTENSIONS = (".flac", ".wav")
    MIN_NUM_SAMPLES = 2

    def __init__(self, data_folder: str, length_sample: Optional[int], seed: int) -> None:
        random = Random(seed)

        # Expected layout: {data_folder}/{language}/*.wav
        paths: Dict[BatLanguages, List[str]] = {language: [] for language in BatLanguages}
        supported = {str(language): language for language in BatLanguages}
        for name in sorted(os.listdir(data_folder)):
            folder = os.path.join(data_folder, name)
            if os.path.isdir(folder):
                language = supported.get(name, BatLanguages.UNKNOWN)
                paths[language].extend(
                    os.path.join(folder, x) for x in sorted(os.listdir(folder))
                    if x.lower().endswith(self.AUDIO_EXTENSIONS))

        for language in BatLanguages:
            if len(paths[language]) < self.MIN_NUM_SAMPLES:
                print(f"[WARN] skipping `{language}`: found {len(paths[language])} audio files")
                paths.pop(language)

        if len(paths) == 0:
            raise ValueError(f"No audio files found in `{data_folder}`")

        num_samples = min(len(x) for x in paths.values())
        selected = {language: random.sample(x, num_samples) for language, x in paths.items()}

        self._audios: Dict[BatLanguages, List[NDArray[np.int16]]] = {}
        for language, language_paths in selected.items():
            self._audios[language] = []
            for path in language_paths:
                pcm, sample_rate = soundfile.read(path, dtype="int16")
                if sample_rate != self.sample_rate():
                    raise ValueError(f"Expected a sample rate of {self.sample_rate()}, got {sample_rate} for `{path}`")

                if length_sample is not None:
                    offset = random.randint(0, max(0, len(pcm) - length_sample))
                    pcm = pcm[offset:offset + length_sample]
                self._audios[language].append(pcm)

    def get(self, language: BatLanguages, index: int) -> NDArray[np.int16]:
        return self._audios[language][index]

    def size(self, language: BatLanguages) -> int:
        return len(self._audios.get(language, []))

    def __str__(self) -> str:
        return Datasets.VOX_LINGUA_107.value


__all__ = [
    "Dataset",
    "Datasets",
]
