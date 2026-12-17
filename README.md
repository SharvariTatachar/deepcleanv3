# deepcleanv3
Machine learning experiments for gravitational-wave detector noise subtraction, building off of the original [DeepClean](https://github.com/ML4GW/deepcleanv2) model. 

This repository contains research code for training and evaluating neural network and transformer models that predict noise in gravitational-wave strain data from witness channels. The goal is to explore architectures that improve the scalability and flexibility of DeepClean-style denoising, especially when working with changing auxiliary channel sets, frequency bands, or cleaning problems.

## Overview

DeepClean is a machine learning framework for subtracting instrumental and environmental noise from gravitational-wave detector data. This repository builds on that idea by experimenting with:

- per-channel convolutional feature extraction
- channel aggregation strategies
- transformer-based cross-channel interaction modeling

The main training entry point for the new model is:

```bash
python3 dc-transform-train.py
```
The training entry point for the original DeepClean model is: 

```bash
python3 dc-train.py
```

## Channel aggregation

DC-T combines the witness-channel features into one vector per downsampled time step before the decoder. The method is set with `aggregation` (and the related keys below) in the `[config]` section of the `.ini`, or on the command line:

| Option | Values | Meaning |
| --- | --- | --- |
| `--aggregation` | `mean` (default), `attn`, `cls` | `mean`: fixed average over channels (original DC-T). `attn`: learned, input-dependent weighted mean over channels; starts as exactly mean pooling. `cls`: a CLS token (initialised from the channel mean) plus a small transformer encoder over the channels. |
| `--agg-time-layers` | int, default `0` | Transformer layers over downsampled time after channel pooling, so each step's aggregate can use the rest of the window. `0` turns it off. |
| `--agg-nhead` | int, default `4` | Attention heads for aggregation. |
| `--agg-layers` | int, default `1` | Encoder layers for `cls` pooling. |

The defaults reproduce the original model, and old checkpoints still load. For `attn` and `cls`, `model.last_channel_weights` holds the per-channel weights `(B, Tds, C)` from the last forward pass. `scripts/agg_ablation.sh` runs all six variants over three seeds. The code is in `deepcleanhybrid/model/aggregation.py`.

## Repository Structure 
```
deepcleanv3/
│── channelconfigs           ← channel sets
│── configs                  ← training configs 
│── deepclean                ← DeepClean implementation
│── deepcleanhybrid          ← DeepClean-Transform implementation
│── figures                  ← experiment results, analysis, etc.
│── scripts                  ← scripts for analysis, dataset creation, etc.
│── dc-train.py              ← DeepClean training script
│── dc-transform-train.py    ← DeepClean-Transform training script
│── requirements.txt         ← virtual env requirements 

```

## Tests

Unit tests live in `tests/` and run on CPU with small synthetic signals, so no detector data or GPU is needed.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest                      # all tests
pytest tests/test_models.py # one file
ruff check . && black --check tests
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same lint checks, import and config checks, and unit tests on every pull request and on pushes to `main`.
