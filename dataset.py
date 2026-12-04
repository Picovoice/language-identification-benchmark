import os.path
from enum import Enum
from random import Random
from typing import List, Optional, Set

import numpy as np
import soundfile
from numpy.typing import NDArray

from pvbat import BatLanguages


class Datasets(Enum):
    VOX_LINGUA_107 = "VoxLingua107"
    VOX_LINGUA_52 = "VoxLingua52"


class Dataset(object):
    def __init__(self, length_sample: Optional[int], seed: Optional[int]) -> None:
        self._length_sample = length_sample
        self._r = Random(seed)

    def get(self, language: str, index: int) -> NDArray[np.single]:
        raise NotImplementedError()

    def size(self, language: str) -> int:
        raise NotImplementedError()

    @property
    def languages(self) -> List[str]:
        raise NotImplementedError()

    @staticmethod
    def sample_rate() -> int:
        return 16000

    def __str__(self) -> str:
        raise NotImplementedError()

    @classmethod
    def create(
            cls,
            dataset: Datasets,
            length_sample: Optional[int],
            languages: Set[str],
            seed: Optional[int] = 666,
    ) -> 'Dataset':
        children = {
            Datasets.VOX_LINGUA_107: VoxLingua107Dataset,
            Datasets.VOX_LINGUA_52: VoxLingua52Dataset,
        }

        if dataset not in children:
            raise ValueError(f"Cannot create {cls.__name__} of type {dataset.value}")

        return children[dataset](
            length_sample=length_sample,
            languages=languages,
            seed=seed,
        )


class VoxLingua107Dataset(Dataset):
    def __init__(
            self,
            length_sample: Optional[int],
            languages: Set[str],
            seed: Optional[int],
            min_num_samples: int = 2,
    ) -> None:
        super().__init__(length_sample=length_sample, seed=seed)

        unknown_key = str(BatLanguages.UNKNOWN)
        root_folder = os.path.join(os.path.dirname(__file__), "audio", "voxlingua107")

        paths = dict()
        for language in sorted(languages):
            paths[language] = list()
            if language == unknown_key:
                for x in sorted(os.listdir(root_folder)):
                    if x in languages:
                        continue
                    language_folder = os.path.join(root_folder, x)
                    if os.path.isdir(language_folder):
                        for xx in sorted(os.listdir(language_folder)):
                            paths[language].append(os.path.join(language_folder, xx))
                if len(paths[language]) < min_num_samples:
                    paths.pop(language)
            else:
                language_folder = os.path.join(root_folder, language)
                if os.path.isdir(language_folder):
                    for x in sorted(os.listdir(language_folder)):
                        paths[language].append(os.path.join(language_folder, x))
                    if len(paths[language]) < min_num_samples:
                        paths.pop(language)
                else:
                    paths.pop(language)

        if not paths:
            raise ValueError(f"No matching language folders found in '{root_folder}'.")

        for k in list(paths.keys()):
            paths[k] = self._r.sample(paths[k], min(len(paths[k]), 15))

        self._audios = dict()
        for k in paths.keys():
            self._audios[k] = list()
            for p in paths[k]:
                pcm = soundfile.read(p, dtype='int16')[0]
                if self._length_sample is not None and len(pcm) > self._length_sample:
                    offset = self._r.randint(0, len(pcm) - self._length_sample)
                    self._audios[k].append(pcm[offset:offset + self._length_sample])
                else:
                    self._audios[k].append(pcm)

    def get(self, language: str, index: int) -> NDArray[np.single]:
        return self._audios[language][index]

    def size(self, language: str) -> int:
        return len(self._audios[language]) if language in self._audios else 0

    @property
    def languages(self) -> List[str]:
        return list(self._audios.keys())

    def __str__(self) -> str:
        return f"{self.__class__.__bases__[0].__name__}[{Datasets.VOX_LINGUA_107.value}, {len(self._audios)} langs]"


class VoxLingua52Dataset(Dataset):
    def __init__(
            self,
            length_sample: Optional[int],
            languages: Set[str],
            seed: Optional[int],
            min_num_samples: int = 2,
    ) -> None:
        super().__init__(length_sample=length_sample, seed=seed)

        unknown_key = str(BatLanguages.UNKNOWN)
        root_folder = ""

        paths = dict()
        for language in sorted(languages):
            paths[language] = list()
            if language == unknown_key:
                for x in sorted(os.listdir(root_folder)):
                    if x in languages:
                        continue
                    language_folder = os.path.join(root_folder, x)
                    if os.path.isdir(language_folder):
                        for xx in sorted(os.listdir(language_folder)):
                            paths[language].append(os.path.join(language_folder, xx))
                if len(paths[language]) < min_num_samples:
                    paths.pop(language)
            else:
                language_folder = os.path.join(root_folder, language)
                if os.path.isdir(language_folder):
                    for x in sorted(os.listdir(language_folder)):
                        paths[language].append(os.path.join(language_folder, x))
                    if len(paths[language]) < min_num_samples:
                        paths.pop(language)
                else:
                    paths.pop(language)

        if not paths:
            raise ValueError(f"No matching language folders found in '{root_folder}'.")

        for k in list(paths.keys()):
            paths[k] = self._r.sample(paths[k], min(len(paths[k]), 15))

        self._audios = dict()
        for k in paths.keys():
            self._audios[k] = list()
            for p in paths[k]:
                pcm = soundfile.read(p, dtype='int16')[0]
                if self._length_sample is not None and len(pcm) > self._length_sample:
                    offset = self._r.randint(0, len(pcm) - self._length_sample)
                    self._audios[k].append(pcm[offset:offset + self._length_sample])
                else:
                    self._audios[k].append(pcm)

    def get(self, language: str, index: int) -> NDArray[np.single]:
        return self._audios[language][index]

    def size(self, language: str) -> int:
        return len(self._audios[language]) if language in self._audios else 0

    @property
    def languages(self) -> List[str]:
        return list(self._audios.keys())

    def __str__(self) -> str:
        return f"{self.__class__.__bases__[0].__name__}[{Datasets.VOX_LINGUA_52.value}, {len(self._audios)} langs]"


__all__ = [
    "Dataset",
    "Datasets",
]