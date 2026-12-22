# Human Activity Recognition: BiLSTM vs Transformer

This project compares two models on the UCI HAR dataset (phone sensor data
for 6 activities: walking, walking upstairs, walking downstairs, sitting,
standing, laying):

- a stacked BiLSTM in TensorFlow/Keras (`models/bilstm.py`)
- a patch Transformer in PyTorch (`models/supervised_transformer.py`)

Both models use the same prepared data: 128-step windows, 9 sensor channels
(body acceleration XYZ, body gyroscope XYZ, total acceleration XYZ), the
official UCI HAR test split, and a subject-disjoint validation split taken
from the official training subjects. Normalization is fitted on training
subjects only (`data.py`).

## Saved results — read this first

The saved full-training results in `results/full_training/` are:

| Model | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Transformer (PyTorch, CPU) | 92.81% | 92.65% |
| BiLSTM (PyTorch, CUDA) | 89.65% | 89.66% |

These are single-seed (seed 42) results. Important: the saved BiLSTM run used
a PyTorch implementation (`results/full_training/bilstm/config.json` records
`"backend": "torch"`), and that PyTorch BiLSTM code is **not in this
repository**. The BiLSTM code here is the TensorFlow/Keras version, so
re-running training from this repo will not exactly reproduce the saved
BiLSTM number. See `results/full_training/README.md` for the full protocol
(5,551 train / 1,801 validation / 2,947 test windows).

## Models

| Model | Architecture | Framework |
| --- | --- | --- |
| BiLSTM | Bidirectional LSTM(128) → Bidirectional LSTM(64) → Dense(128) → Dense(64) → 6 classes, with dropout; L2 penalty on the first dense layer only | TensorFlow/Keras |
| Transformer | 16-step patches → 128-dim embeddings → 4 encoder blocks, 4 heads → average pooling → 6 classes | PyTorch |

## Setup

```sh
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements-tested.txt` lists the direct dependency versions recorded for
local validation (Python 3.13.9 on Windows). Note that both TensorFlow and
PyTorch are installed, which is a large download.

## Prepare data

Download and extract the UCI HAR dataset yourself — no dataset is bundled.
Point `--dataset` at the folder containing `train` and `test`:

```sh
python data.py --dataset "path/to/UCI HAR Dataset"
```

This writes `data/processed/dataset.npz` and `data/processed/manifest.json`.

## Train, evaluate, compare

```sh
python train.py --model bilstm --output runs/bilstm
python train.py --model transformer --output runs/transformer
python evaluate.py --run runs/bilstm
python evaluate.py --run runs/transformer
python compare.py runs/bilstm runs/transformer
```

Defaults: up to 100 epochs, batch size 64, Adam at learning rate 0.001,
seed 42, early stopping after 15 epochs without improvement in validation
macro F1. The best checkpoint (by validation macro F1) is saved in the run
folder with `config.json` and `history.csv`. Training refuses to overwrite a
non-empty output folder. `--device` applies to the PyTorch Transformer only;
the TensorFlow BiLSTM uses whatever device TensorFlow finds.

Evaluation uses the official held-out test split and writes accuracy, macro
F1, a per-class report, confusion matrix (CSV/PNG), and predictions to
`runs/<model>/evaluation/`. A dataset SHA-256 check stops evaluation against
different prepared data. `compare.py` writes `runs/comparison.csv`.

For a quick pipeline check only, add `--epochs 1`. That is not a benchmark.

## Hardware reference

`docs/HARDWARE_SETUP_GUIDE.md` explains ESP32 / Arduino Uno/Nano + MPU-6050
wiring and calibration, and the firmware sketches are in `hardware/firmware/`.
The boards stream sensor data to a PC. Live inference from a real sensor is
**not** implemented: there is no serial receiver or host preprocessing code,
and no on-device inference. No physical-sensor accuracy is claimed.

## Tests

```sh
python -m unittest discover -s tests -v
```

## Repository structure

```text
.
├── data.py               # UCI HAR preparation (subject-disjoint split)
├── train.py              # train BiLSTM (TensorFlow) or Transformer (PyTorch)
├── evaluate.py           # evaluate a run on the official test split
├── compare.py            # compare evaluated runs
├── metrics.py            # shared accuracy / macro-F1 / report writing
├── models/               # bilstm.py + Transformer components
├── hardware/firmware/    # ESP32 and Arduino MPU-6050 sketches
├── docs/                 # hardware setup guide
├── results/full_training/  # saved full-training results (see note above)
├── tests/                # pipeline tests
├── requirements.txt
├── requirements-tested.txt
├── SOURCES.md            # component credits and licensing notes
└── LICENSE
```

Raw data, processed arrays, environments, weights, and generated runs are
excluded by `.gitignore`.

## Licensing note

See `SOURCES.md`: the MIT notice in `LICENSE` covers the Transformer
components; no license grant is included for the BiLSTM or firmware
components. The UCI HAR dataset is not redistributed; obtain and cite it
under its own terms.

## Limitations

- Single-seed results; no statistical comparison across seeds.
- The two saved runs used different devices (CUDA vs CPU) and the saved
  BiLSTM run used code that is not in this repo (see above).
- No live-sensor or on-device inference, and no accuracy claim for real
  sensor recordings.
