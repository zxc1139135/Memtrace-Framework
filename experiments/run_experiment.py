"""
experiments/run_experiment.py – Full Experiment Driver.

Iterates over all model × dataset combinations defined in config.yaml
and runs the complete MemTrace pipeline (train + evaluate) for each.
Aggregates results into a summary table at the end.

Usage
-----
    python experiments/run_experiment.py --config config/config.yaml
    python experiments/run_experiment.py --config config/config.yaml \
        --models gpt2-medium pythia-2.8b \
        --datasets wikimia bookmia
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("memtrace.experiment")

# Default experiment grid
DEFAULT_MODELS = ["gpt2-medium", "pythia-2.8b", "llama-7b", "opt-6.7b"]
DEFAULT_DATASETS = ["wikimia", "mimir", "the_pile", "bookmia"]


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_train(
    model: str,
    dataset: str,
    output_dir: str,
    config: dict,
    device: str,
    extra_args: List[str],
) -> bool:
    """Invoke train.py as a subprocess."""
    mc = config.get("memtrace", {})
    cmd = [
        sys.executable, "train.py",
        "--model", model,
        "--dataset", dataset,
        "--output_dir", output_dir,
        "--top_k", str(mc.get("top_k", 1000)),
        "--lambda1", str(mc.get("lambda1", 0.33)),
        "--lambda2", str(mc.get("lambda2", 0.33)),
        "--dtw_ref_samples", str(mc.get("dtw_ref_samples", 50)),
        "--aux_samples", str(mc.get("aux_samples_per_class", 500)),
        "--threshold", str(mc.get("threshold", 0.5)),
        "--max_length", str(config.get("training", {}).get("max_length", 256)),
        "--device", device,
        "--seed", str(config.get("training", {}).get("seed", 42)),
    ] + extra_args

    logger.info(f"[TRAIN] {model} × {dataset}")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent.parent))
    if result.returncode != 0:
        logger.error(f"Training failed for {model} × {dataset}")
        return False
    return True


def run_eval(
    model: str,
    dataset: str,
    output_dir: str,
    config: dict,
    device: str,
    extra_args: List[str],
) -> Optional[Dict]:
    """Invoke evaluate.py as a subprocess and parse results."""
    cmd = [
        sys.executable, "evaluate.py",
        "--model", model,
        "--dataset", dataset,
        "--checkpoint_dir", output_dir,
        "--max_length", str(config.get("training", {}).get("max_length", 256)),
        "--device", device,
        "--seed", str(config.get("training", {}).get("seed", 42)),
    ] + extra_args

    logger.info(f"[EVAL]  {model} × {dataset}")
    result = subprocess.run(cmd, cwd=str(Path(__file__).parent.parent))
    if result.returncode != 0:
        logger.error(f"Evaluation failed for {model} × {dataset}")
        return None

    results_path = os.path.join(output_dir, "eval_results.json")
    if not os.path.exists(results_path):
        return None

    with open(results_path) as f:
        return json.load(f)


def print_summary_table(all_results: List[Dict]) -> None:
    """Print a markdown-style results table."""
    header = (
        f"{'Model':<16} {'Dataset':<12} "
        f"{'AUC':>6} {'Acc':>7} {'F1':>7} {'TPR@1%':>8}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for r in all_results:
        tpr1 = r.get("tpr@1.0%fpr", r.get("tpr@1%fpr", 0.0))
        print(
            f"{r.get('model',''):<16} {r.get('dataset',''):<12} "
            f"{r.get('auc',0):.4f} "
            f"{r.get('accuracy',0):>6.1f}% "
            f"{r.get('f1',0):>6.1f}% "
            f"{tpr1:>7.1f}%"
        )
    print(sep + "\n")


def main(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    device = args.device or config.get("training", {}).get("device", "cuda")
    out_base = args.output_base or config.get("output", {}).get("checkpoint_dir", "./checkpoints")

    models = args.models or DEFAULT_MODELS
    datasets = args.datasets or DEFAULT_DATASETS

    # Extra passthrough args (e.g. --hf_token, --cache_dir)
    extra = []
    if args.hf_token:
        extra += ["--hf_token", args.hf_token]
    if args.cache_dir:
        extra += ["--cache_dir", args.cache_dir]
    if args.quantization:
        extra += ["--quantization", args.quantization]

    all_results = []
    for model in models:
        for dataset in datasets:
            run_id = f"{model}_{dataset}"
            out_dir = os.path.join(out_base, run_id)

            ok = run_train(model, dataset, out_dir, config, device, extra)
            if not ok:
                continue

            result = run_eval(model, dataset, out_dir, config, device, extra)
            if result:
                all_results.append(result)

    # Save aggregate results
    os.makedirs(out_base, exist_ok=True)
    agg_path = os.path.join(out_base, "all_results.json")
    with open(agg_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"All results saved to {agg_path}")

    if all_results:
        print_summary_table(all_results)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MemTrace – Full Experiment Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--models", nargs="+",
                   help="Subset of models to run (default: all four).")
    p.add_argument("--datasets", nargs="+",
                   help="Subset of datasets to run (default: all four).")
    p.add_argument("--output_base", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--quantization", default=None,
                   choices=[None, "float16", "int8", "int4"])
    p.add_argument("--hf_token", default=None)
    p.add_argument("--cache_dir", default=None)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
