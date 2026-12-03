import time
import os
from enum import Enum
from typing import (
    Any,
    Dict,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import psutil
import numpy as np
import sys
import torch

from speechbrain.inference.classifiers import EncoderClassifier

sys.path.append(os.environ["PICOINFERENCE_DIR"])
import picoinference

import pvbat
from pvbat import BatLanguages


class Engines(Enum):
    PICOVOICE_BAT = "bat"
    SPEECHBRAIN = "speechbrain"
    SPEECHBRAIN_52 = "speechbrain52"
    PV_SPEECHBRAIN = "pv_speechbrain"

def _map_probs_to_bat_languages(
        labels: Sequence[str],
        probs: Sequence[float],
) -> Dict[BatLanguages, float]:
    result: Dict[BatLanguages, float] = {
        BatLanguages.DE: 0.0,
        BatLanguages.EN: 0.0,
        BatLanguages.ES: 0.0,
        BatLanguages.FR: 0.0,
        BatLanguages.IT: 0.0,
        BatLanguages.JA: 0.0,
        BatLanguages.KO: 0.0,
        BatLanguages.PT: 0.0,
        BatLanguages.UNKNOWN: 0.0,
    }

    for label, prob in zip(labels, probs):
        try:
            lang = BatLanguages.from_str(str(label))
        except KeyError:
            lang = BatLanguages.UNKNOWN
        result[lang] += float(prob)

    return result


class Engine(object):
    def process(self, pcm: Sequence[int]) -> Tuple[Dict[BatLanguages, float], float]:
        raise NotImplementedError()

    @property
    def size_bytes(self) -> int:
        raise NotImplementedError

    @property
    def supported_languages(self) -> Optional[Set[str]]:
        return None

    def __str__(self) -> str:
        raise NotImplementedError()

    @classmethod
    def create(cls, engine: Engines, **kwargs: Any) -> 'Engine':
        children = {
            Engines.PICOVOICE_BAT: BatEngine,
            Engines.SPEECHBRAIN: SpeechBrainEngine,
            Engines.SPEECHBRAIN_52: SpeechBrainEngine,
            Engines.PV_SPEECHBRAIN: PvSpeechBrainEngine,
        }

        if engine not in children:
            raise ValueError(f"Cannot create {cls.__name__} of type {engine.value}")

        return children[engine](**kwargs)


class BatEngine(Engine):
    def __init__(self, access_key: str, device: str) -> None:
        pre_bytes = psutil.Process(os.getpid()).memory_info().rss

        self._classifier = pvbat.create(access_key=access_key, device=device, voice_threshold=.02)

        post_bytes = psutil.Process(os.getpid()).memory_info().rss
        self._size_bytes = post_bytes - pre_bytes

    def process(self, pcm: Sequence[int]) -> Tuple[Dict[BatLanguages, float], float]:
        start_time = time.perf_counter()

        i = 0
        result = None
        for i in range(len(pcm) // self._classifier.frame_length):
            partial = self._classifier.process(pcm[i * self._classifier.frame_length:(i + 1) * self._classifier.frame_length])
            if result is None:
                result = partial
                if result is not None:
                    i = 1
            elif partial is not None:
                for k, v in partial.items():
                    result[k] += v
                i += 1

        if result is not None:
            for k in result.keys():
                result[k] /= i

        end_time = time.perf_counter()
        return result, end_time - start_time

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def __str__(self) -> str:
        return f"{self.__class__.__bases__[0].__name__}[{Engines.PICOVOICE_BAT.value}]"


class SpeechBrainEngine(Engine):
    def __init__(self, model_folder: Optional[str] = None) -> None:
        pre_bytes = psutil.Process(os.getpid()).memory_info().rss

        if model_folder is not None:
            model_folder = os.path.abspath(model_folder)
            self._classifier = EncoderClassifier.from_hparams(
                source=model_folder,
                savedir=model_folder,
                overrides={"pretrained_path": model_folder},
                run_opts={"device": "cpu"},
            )
            self._engine_type = Engines.SPEECHBRAIN_52
        else:
            self._classifier = EncoderClassifier.from_hparams(
                source="speechbrain/lang-id-voxlingua107-ecapa",
                run_opts={"device": "cpu"},
            )
            self._classifier.hparams.label_encoder.expect_len(107)
            self._engine_type = Engines.SPEECHBRAIN

        self._classifier.eval()

        post_bytes = psutil.Process(os.getpid()).memory_info().rss
        self._size_bytes = post_bytes - pre_bytes

    @property
    def supported_languages(self) -> Optional[Set[str]]:
        if self._engine_type is not Engines.SPEECHBRAIN_52:
            return None
        label_encoder = self._classifier.hparams.label_encoder
        return {
            label_encoder.decode_ndim(i).split(":")[0].strip()
            for i in range(len(label_encoder))
        }

    def process(self, pcm: Sequence[int]) -> Tuple[Dict[BatLanguages, float], float]:
        start_time = time.perf_counter()

        audio = np.array(pcm, dtype=np.single) / 32768.0
        probs = self._classifier.classify_batch(torch.from_numpy(audio).unsqueeze(0))[0][0]

        indices = torch.arange(probs.numel(), device=probs.device)
        labels = self._classifier.hparams.label_encoder.decode_torch(indices)
        labels = [x.split(":")[0].strip() for x in labels]

        result = _map_probs_to_bat_languages(labels, probs.tolist())

        end_time = time.perf_counter()
        return result, end_time - start_time

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def __str__(self) -> str:
        return f"{self.__class__.__bases__[0].__name__}[{self._engine_type.value}]"


class PvSpeechBrainEngine(Engine):
    def __init__(
            self,
            speechbrain_model_folder: str,
            picovoice_model_path: str,
            access_key: str = "x",
            device: str = "cpu:1",
    ) -> None:
        pre_bytes = psutil.Process(os.getpid()).memory_info().rss

        speechbrain_model_folder = os.path.abspath(speechbrain_model_folder)
        picovoice_model_path = os.path.abspath(picovoice_model_path)

        self._classifier = EncoderClassifier.from_hparams(
            source=speechbrain_model_folder,
            savedir=speechbrain_model_folder,
            overrides={"pretrained_path": speechbrain_model_folder},
            run_opts={"device": "cpu"},
        )
        self._classifier.eval()

        label_encoder = self._classifier.hparams.label_encoder
        self._num_classes = len(label_encoder)
        self._labels = [
            label_encoder.decode_ndim(i).split(":")[0].strip()
            for i in range(self._num_classes)
        ]

        self._binding = picoinference.create(
            access_key=access_key,
            model_path=picovoice_model_path,
            interface=["init", "cleanup", "process"],
            device=device,
        )
        self._binding.run("init", [], [])

        post_bytes = psutil.Process(os.getpid()).memory_info().rss
        self._size_bytes = post_bytes - pre_bytes

    @property
    def supported_languages(self) -> Optional[Set[str]]:
        return set(self._labels)

    def process(self, pcm: Sequence[int]) -> Tuple[Dict[BatLanguages, float], float]:
        start_time = time.perf_counter()

        audio = np.array(pcm, dtype=np.single) / 32768.0
        waveform = torch.from_numpy(audio).unsqueeze(0)

        with torch.no_grad(), torch.inference_mode():
            wav_lens = torch.tensor([1.0], dtype=torch.float32)
            feats = self._classifier.mods.compute_features(waveform)
            feats = self._classifier.mods.mean_var_norm(feats, wav_lens)
            feats = feats.contiguous()

            inputs = [
                feats,
                torch.tensor(feats.size(1)),
            ]
            output_buffer = bytearray(1 * 1 * self._num_classes * 4)

            self._binding.run(
                "process",
                [output_buffer],
                [x.detach().cpu().numpy().tobytes() for x in inputs],
            )

            log_probs = torch.frombuffer(output_buffer, dtype=torch.float32)
            probs = torch.exp(log_probs).tolist()

        result = _map_probs_to_bat_languages(self._labels, probs)

        end_time = time.perf_counter()
        return result, end_time - start_time

    @property
    def size_bytes(self) -> int:
        return self._size_bytes

    def __del__(self) -> None:
        if hasattr(self, "_binding") and self._binding is not None:
            self._binding.run("cleanup", [], [])
            self._binding = None

    def __str__(self) -> str:
        return f"{self.__class__.__bases__[0].__name__}[{Engines.PV_SPEECHBRAIN.value}]"


__all__ = [
    "Engine",
    "Engines",
]
