# Language Identification Benchmark

Made in Vancouver, Canada by [Picovoice](https://picovoice.ai)

This repository serves as a minimalist and extensible framework designed for benchmarking various language
identification engines in the context of streaming audio.

## Table of Contents

- [Data](#data)
- [Methodology](#methodology)
- [Metrics](#metrics)
- [Engines](#engines)
- [Usage](#usage)
- [Results](#results)

## Data

This benchmark uses the development set of
[VoxLingua107](https://cs.taltech.ee/staff/tanel.alumae/data/voxlingua107/) (Jörgen Valk and Tanel Alumäe,
"VoxLingua107: a Dataset for Spoken Language Recognition", Proc. IEEE SLT Workshop, 2021). Download `dev.zip` from the
dataset page and extract it. It should contain one folder per language:

```
${DATA_FOLDER}/
├── de/
├── en/
└── ...
```

The authors distribute the dataset under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/). The copyright
remains with the original owners of the videos. The audio is not included in this repository.

## Methodology

For this benchmark, audio from various languages is fed into the engine and the highest scored language is compared to
the truth. For unsupported languages, if the engine returns "unknown" it is counted as a success. The same number of
audio files is used for each supported language and for "unknown".

## Metrics

### Accuracy Percentage

The **Accuracy** metric is determined by taking the simple percentage of correct identifications over the total
identifications:

$$
ACCURACY = \frac{CORRECT}{INCORRECT + CORRECT}
$$

### Core-Hour

We define **Core-Hour** as the number of CPU core hours it takes to process 100 hours of audio. This is calculated by
taking the sum of the time spent processing audio over the sum of the audio duration processed, multiplied by 100. All
engines run on a single CPU thread.

### Peak Memory (RAM) Usage

**Peak Memory (RAM) Usage** is gathered in two places:

- `init` memory is a measure of the memory used when the engine "initializes" (loads the model, prepares internal state,
  etc.).
- `proc` memory is a measure of the additional memory used while "processing" audio and producing language identification
  scores.

When combined, these two values represent **Peak Memory (RAM) Usage**, or the total memory required to run the engine
and produce language identification scores from audio.

### Model Size

We define **Model Size** as the file size of the binary files needed to run language identification, excluding common
Python packages like PyTorch. For example, if a model is to be downloaded from Hugging Face, then we only count the
binary files there (which can be `.safetensors`, `.bin`, `.gguf`, `.pt`, `.pth`, `.onnx`, etc.).

## Engines

- [Picovoice Bat](https://github.com/Picovoice/bat)
- [SpeechBrain](https://github.com/speechbrain/speechbrain)
  ([model](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa))

## Usage

This benchmark has been developed and tested on `Ubuntu 22.04` using `Python 3.12`.

1. Download the [data](#data).
2. Install the requirements:

```console
pip3 install -r requirements.txt
```

In the following commands, replace `${DATA_FOLDER}` with the path to the folder that contains the language folders.

### Picovoice Bat Instructions

Replace `${PICOVOICE_ACCESS_KEY}` with your AccessKey obtained from
[Picovoice Console](https://console.picovoice.ai/).

```console
python3 benchmark.py \
--engine bat \
--dataset ${DATASET} \
--data-folder ${DATA_FOLDER} \
--picovoice-access-key ${PICOVOICE_ACCESS_KEY}
```

### SpeechBrain Instructions

```console
python3 benchmark.py \
--engine speechbrain \
--dataset ${DATASET} \
--data-folder ${DATA_FOLDER}
```

### Plotting the Results

After running both engines, save the plots to `results/plots`:

```console
python3 plot_results.py
```

## Results

The results below were measured on `Ubuntu 22.04`, using `Python 3.12`, and a consumer-grade AMD CPU
(`AMD Ryzen 9 5900X (12) @ 3.70GHz`).

### Accuracy

|    Engine     | Accuracy |
|:-------------:|:--------:|
| Picovoice Bat |  93.20%  |
|  SpeechBrain  |  93.20%  |

![](./results/plots/accuracy.png)

### CPU

|    Engine     | Core-Hour |
|:-------------:|:---------:|
| Picovoice Bat |   0.46    |
|  SpeechBrain  |   3.76    |

![](./results/plots/cpu.png)

### Memory

|    Engine     |                Peak Memory                |
|:-------------:|:-----------------------------------------:|
| Picovoice Bat |     6.67MB (5.10MB init + 1.57MB proc)    |
|  SpeechBrain  | 537.08MB (113.42MB init + 423.66MB proc)  |

![](./results/plots/mem.png)

### Model Size

|    Engine     | Model Size |
|:-------------:|:----------:|
| Picovoice Bat |   4.3MB    |
|  SpeechBrain  |   84.5MB   |
