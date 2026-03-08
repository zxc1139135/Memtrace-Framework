"""
evaluate.py – MemTrace Evaluation Pipeline.

Loads a trained MemTrace checkpoint (memory_params + classifier) and
evaluates membership inference performance on the held-out test set.

Reports: AUC, Accuracy, F1, and TPR @ {10%, 1%, 0.1%, 0.01%} FPR.

Usage
-----
    python evaluate.py \
        --model gpt2-medium \
        --dataset wikimia \
        --checkpoint_dir ./checkpoints/gpt2-wikimia \
        --device cuda
"""

import argparse
import json
import logging
import os
import pickle
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))

from data.data_loader import load_dataset_splits, split_by_label
from data.model_loader import load_model_and_tokenizer
from memtrace.trajectory_acquisition import TrajectoryAcquisition
from memtrace.feature_extraction import FeatureExtractor
from memtrace.classifier import MIAClassifier
from utils.metrics import compute_metrics, format_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("memtrace.evaluate")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def acquire_trajectories(
    acquirer: TrajectoryAcquisition,
    texts: list,
    max_length: int,
    desc: str = "Acquiring",
) -> list:
    results = []
    for text in tqdm(texts, desc=desc, leave=False):
        try:
            traj, conf = acquirer.acquire(text, max_length=max_length)
            if traj:
                results.append((
                    {l: h.numpy() for l, h in traj.items()},
                    conf.numpy(),
                ))
        except Exception as e:
            logger.debug(f"Skipping sample: {e}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    device = torch.device(args.device)

    # ---- Load artefacts ----
    ckpt = args.checkpoint_dir
    params_path = os.path.join(ckpt, "memory_params.pkl")
    proto_path = os.path.join(ckpt, "prototypes.pkl")
    clf_path = os.path.join(ckpt, "classifier.pkl")

    for p in [params_path, proto_path, clf_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Checkpoint file not found: {p}. "
                "Run train.py first."
            )

    with open(params_path, "rb") as f:
        memory_params = pickle.load(f)
    with open(proto_path, "rb") as f:
        prototypes = pickle.load(f)
    classifier = MIAClassifier.load(clf_path)

    logger.info(f"Loaded {len(memory_params)} memory parameters from {ckpt}")

    # ---- Load model ----
    model, tokenizer, model_cfg = load_model_and_tokenizer(
        model_key=args.model,
        device=device,
        quantization=args.quantization,
        hf_token=args.hf_token,
        cache_dir=args.cache_dir,
    )

    # ---- Load test data ----
    logger.info(f"Loading test data: {args.dataset}")
    _, test_samples = load_dataset_splits(
        dataset_name=args.dataset,
        max_samples_per_class=args.max_eval_samples,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )
    test_members, test_nonmembers = split_by_label(test_samples)
    test_members = test_members[:args.max_eval_samples]
    test_nonmembers = test_nonmembers[:args.max_eval_samples]
    logger.info(
        f"Test set: {len(test_members)} members, "
        f"{len(test_nonmembers)} non-members"
    )

    # ---- Stage 1 on test samples ----
    acquirer = TrajectoryAcquisition(
        model=model,
        tokenizer=tokenizer,
        ffn_type=model_cfg["ffn_type"],
        num_layers=model_cfg["num_layers"],
        device=device,
    )

    t0 = time.time()
    member_trajs = acquire_trajectories(
        acquirer, test_members, args.max_length, "Test members"
    )
    nonmember_trajs = acquire_trajectories(
        acquirer, test_nonmembers, args.max_length, "Test non-members"
    )
    logger.info(f"Test trajectory acquisition: {time.time()-t0:.1f}s")

    # ---- Feature extraction ----
    extractor = FeatureExtractor(
        model=model,
        tokenizer=tokenizer,
        memory_params=memory_params,
        member_proto=prototypes["member"],
        nonmember_proto=prototypes["nonmember"],
        device=device,
        max_length=args.max_length,
    )

    features, labels = [], []
    for traj, conf in member_trajs:
        features.append(extractor.extract(traj, conf))
        labels.append(1)
    for traj, conf in nonmember_trajs:
        features.append(extractor.extract(traj, conf))
        labels.append(0)

    if not features:
        logger.error("No valid features extracted. Aborting.")
        return

    X_test = np.stack(features, axis=0)
    y_test = np.array(labels, dtype=int)

    # ---- Evaluate ----
    proba = classifier.predict_proba(X_test)
    metrics = compute_metrics(y_test, proba, threshold=classifier.threshold)

    logger.info("=" * 60)
    logger.info(f"Model  : {args.model}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Results: {format_metrics(metrics)}")
    logger.info("=" * 60)

    # Save results
    results_path = os.path.join(ckpt, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(
            {"model": args.model, "dataset": args.dataset, **metrics},
            f, indent=2,
        )
    logger.info(f"Results saved to {results_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MemTrace – Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True,
                   choices=["gpt2-medium", "pythia-2.8b", "llama-7b", "opt-6.7b"])
    p.add_argument("--dataset", required=True,
                   choices=["wikimia", "mimir", "the_pile", "bookmia"])
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--max_eval_samples", type=int, default=1000)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--quantization", default=None,
                   choices=[None, "float16", "int8", "int4"])
    p.add_argument("--hf_token", default=None)
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
