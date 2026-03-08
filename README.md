# MemTrace: White-box Membership Inference Attacks against LLMs based on Activation Trajectory Determinism

## Overview

MemTrace is a white-box membership inference attack (MIA) framework for large language models (LLMs). The core insight is that when an LLM generates a trained text sequence, its internal neural activations follow a highly **deterministic**, smooth trajectory ("memory reproduction"), whereas generating unseen text induces stochastic fluctuations ("creative reasoning"). MemTrace exploits this distinction to infer membership.

The framework operates through a **three-stage pipeline**:

1. **Stage 1 – Generation-based Activation Trajectory Acquisition**: Selectively records FFN activations from intermediate layers (⌊L/3⌋ to ⌊2L/3⌋) during token-by-token generation.
2. **Stage 2 – Memory Parameter Identification**: Uses multi-dimensional determinism metrics (temporal smoothness, prediction consistency, pattern repetitiveness) to isolate Top-K memory-bearing neurons.
3. **Stage 3 – Membership Inference via Trajectory Feature Fusion**: Constructs a heterogeneous feature space (intrinsic determinism, extrinsic similarity, computational efficiency, generation fluency) and trains a logistic regression classifier.

## Requirements

```
Python >= 3.9
PyTorch >= 2.0
transformers >= 4.35
datasets >= 2.14
scikit-learn >= 1.3
numpy >= 1.24
scipy >= 1.11
fastdtw >= 0.3.4
tqdm >= 4.66
pyyaml >= 6.0
accelerate >= 0.24
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
memtrace/
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml               # Global configuration
├── data/
│   └── data_loader.py            # Dataset loading utilities
├── memtrace/
│   ├── __init__.py
│   ├── trajectory_acquisition.py # Stage 1: activation trajectory recording
│   ├── memory_identification.py  # Stage 2: memory parameter identification
│   ├── feature_extraction.py     # Stage 3: heterogeneous feature construction
│   └── classifier.py             # MIA logistic regression classifier
├── utils/
│   ├── __init__.py
│   ├── dtw_utils.py              # DTW distance computation
│   └── metrics.py                # Evaluation metrics (AUC, TPR@FPR, etc.)
├── scripts/
│   └── download_datasets.py      # Dataset preparation script
├── experiments/
│   └── run_experiment.py         # Full experiment driver
├── train.py                      # Train / identify memory parameters + classifier
└── evaluate.py                   # Evaluate a trained MemTrace instance
```

## Supported Models

| Model | HuggingFace ID | # Layers |
|---|---|---|
| GPT-2 Medium | `gpt2-medium` | 24 |
| Pythia-2.8B | `EleutherAI/pythia-2.8b` | 32 |
| LLaMA-7B | `meta-llama/Llama-2-7b-hf` | 32 |
| OPT-6.7B | `facebook/opt-6.7b` | 32 |

## Supported Datasets

| Dataset | Description |
|---|---|
| WikiMIA | Wikipedia-based MIA benchmark with document timestamps |
| MIMIR | Multi-domain benchmark (ArXiv, GitHub code, etc.) |
| The Pile | 800GB diverse English text corpus benchmark |
| BookMIA | Books3-derived benchmark for long-form literary text |

## Quick Start

### 1. Prepare Data

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_datasets.py --dataset wikimia --output_dir ./data/raw
```

### 2. Run Full Pipeline (Train + Evaluate)

```bash
python train.py \
    --model gpt2-medium \
    --dataset wikimia \
    --output_dir ./checkpoints/gpt2-wikimia \
    --top_k 1000 \
    --device cuda
```

### 3. Evaluate

```bash
python evaluate.py \
    --model gpt2-medium \
    --dataset wikimia \
    --checkpoint_dir ./checkpoints/gpt2-wikimia \
    --test_data_dir ./data/raw/wikimia \
    --device cuda
```

### 4. Run All Experiments

```bash
python experiments/run_experiment.py --config config/config.yaml
```

## Configuration

Edit `config/config.yaml` to adjust hyperparameters. Key settings:

```yaml
memtrace:
  top_k: 1000            # Number of memory-bearing neurons to select
  lambda1: 0.33          # Weight for temporal smoothness
  lambda2: 0.33          # Weight for prediction consistency
  lambda3: 0.34          # Weight for pattern repetitiveness
  threshold: 0.5         # Membership decision threshold
  aux_samples: 500       # Auxiliary samples per class for classifier training
```

## Experimental Results

Expected performance (AUC) on WikiMIA benchmark:

| Model | AUC |
|---|---|
| GPT-2 Medium | 0.89 |
| Pythia-2.8B | 0.85 |
| LLaMA-7B | 0.84 |
| OPT-6.7B | 0.83 |

## Notes

- The **Memory Parameter Identification** phase is a one-time cost per model. The resulting `Theta_mem` (memory parameter set) can be cached and reused for all subsequent inference queries.
- For LLaMA-2 models, a HuggingFace access token may be required. Set it via `--hf_token YOUR_TOKEN` or the `HUGGINGFACE_TOKEN` environment variable.
- Quantized inference (int8 / int4 via `bitsandbytes`) is supported through the `--quantization` flag.
