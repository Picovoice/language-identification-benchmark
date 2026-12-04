import time
import os
import sys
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
import re
import torch

from speechbrain.dataio.encoder import CategoricalEncoder
from speechbrain.lobes.features import Fbank
from speechbrain.processing.features import InputNormalization
from speechbrain.utils.fetching import fetch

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


class Engine(object):
    def process(self, pcm: Sequence[int]) -> Tuple[Dict[str, float], float]:
        raise NotImplementedError()

    def extract_features(self, pcm: Sequence[int]) -> Any:
        return pcm

    def infer(self, features: Any) -> Tuple[Dict[str, float], float]:
        return self.process(features)

    @property
    def size_bytes(self) -> int:
        raise NotImplementedError()

    @property
    def supported_languages(self) -> Set[str]:
        raise NotImplementedError()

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
        self._supported_languages = {str(lang) for lang in BatLanguages}

        post_bytes = psutil.Process(os.getpid()).memory_info().rss
        self._size_bytes = post_bytes - pre_bytes

    def process(self, pcm: Sequence[int]) -> Tuple[Dict[str, float], float]:
        start_time = time.perf_counter()

        count = 0
        result = None
        for idx in range(len(pcm) // self._classifier.frame_length):
            frame = pcm[idx * self._classifier.frame_length:(idx + 1) * self._classifier.frame_length]
            partial = self._classifier.process(frame)
            if result is None:
                result = partial
                if result is not None:
                    count = 1
            elif partial is not None:
                for k, v in partial.items():
                    result[k] += v
                count += 1

        if result is not None:
            str_result = {str(k): v / count for k, v in result.items()}
        else:
            str_result = {lang: 0.0 for lang in self._supported_languages}

        end_time = time.perf_counter()
        return str_result, end_time - start_time

    @property
    def supported_languages(self) -> Set[str]:
        return self._supported_languages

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

        label_encoder = self._classifier.hparams.label_encoder
        self._labels = [
            label_encoder.decode_ndim(i).split(":")[0].strip()
            for i in range(len(label_encoder))
        ]
        self._supported_languages = set(self._labels)

        post_bytes = psutil.Process(os.getpid()).memory_info().rss
        self._size_bytes = post_bytes - pre_bytes

    @property
    def supported_languages(self) -> Set[str]:
        return self._supported_languages

    def extract_features(self, pcm: Sequence[int]) -> torch.Tensor:
        audio = np.array(pcm, dtype=np.single) / 32768.0
        waveform = torch.from_numpy(audio).unsqueeze(0)
        with torch.no_grad(), torch.inference_mode():
            wav_lens = torch.tensor([1.0], dtype=torch.float32)
            feats = self._classifier.mods.compute_features(waveform)
            feats = self._classifier.mods.mean_var_norm(feats, wav_lens)
            return feats.contiguous()

    def infer(self, features: torch.Tensor) -> Tuple[Dict[str, float], float]:
        start_time = time.perf_counter()
        with torch.no_grad(), torch.inference_mode():
            embeddings = self._classifier.mods.embedding_model(features)
            log_probs = self._classifier.mods.classifier(embeddings)
            probs = torch.exp(log_probs).squeeze().tolist()
        result = {label: float(prob) for label, prob in zip(self._labels, probs)}
        end_time = time.perf_counter()
        return result, end_time - start_time

    def process(self, pcm: Sequence[int]) -> Tuple[Dict[str, float], float]:
        start_time = time.perf_counter()
        features = self.extract_features(pcm)
        result, _ = self.infer(features)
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

        picovoice_model_path = os.path.abspath(picovoice_model_path)

        source = (
            os.path.abspath(speechbrain_model_folder)
            if speechbrain_model_folder is not None
            else "speechbrain/lang-id-voxlingua107-ecapa"
        )

        hparams_path = str(fetch("hyperparams.yaml", source=source))
        label_encoder_path = str(fetch("label_encoder.txt", source=source))

        n_mels = 60
        if os.path.exists(hparams_path):
            with open(hparams_path, "r") as f:
                match = re.search(r"^\s*n_mels:\s*(\d+)", f.read(), re.MULTILINE)
                if match:
                    n_mels = int(match.group(1))

        self._compute_features = Fbank(n_mels=n_mels)
        self._mean_var_norm = InputNormalization(norm_type="sentence", std_norm=False)

        label_encoder = CategoricalEncoder()
        label_encoder.load(label_encoder_path)
        self._num_classes = len(label_encoder)
        self._labels = [
            label_encoder.decode_ndim(i).split(":")[0].strip()
            for i in range(self._num_classes)
        ]
        self._supported_languages = set(self._labels)

        pre_bytes = psutil.Process(os.getpid()).memory_info().rss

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
    def supported_languages(self) -> Set[str]:
        return self._supported_languages

    def extract_features(self, pcm: Sequence[int]) -> Sequence[bytes]:
        audio = np.array(pcm, dtype=np.single) / 32768.0
        waveform = torch.from_numpy(audio).unsqueeze(0)

        with torch.no_grad(), torch.inference_mode():
            wav_lens = torch.tensor([1.0], dtype=torch.float32)
            feats = self._compute_features(waveform)
            feats = self._mean_var_norm(feats, wav_lens)
            feats = feats.contiguous()

            inputs = [
                feats,
                torch.tensor(feats.size(1)),
            ]
            return [x.detach().cpu().numpy().tobytes() for x in inputs]

    def infer(self, features: Sequence[bytes]) -> Tuple[Dict[str, float], float]:
        start_time = time.perf_counter()

        output_buffer = bytearray(1 * 1 * self._num_classes * 4)
        self._binding.run("process", [output_buffer], features)

        log_probs = np.frombuffer(output_buffer, dtype=np.float32)
        probs = np.exp(log_probs).tolist()
        result = {label: float(prob) for label, prob in zip(self._labels, probs)}

        end_time = time.perf_counter()
        return result, end_time - start_time

    def process(self, pcm: Sequence[int]) -> Tuple[Dict[str, float], float]:
        start_time = time.perf_counter()
        features = self.extract_features(pcm)
        result, _ = self.infer(features)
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