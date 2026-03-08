"""
train.py – MemTrace Training Pipeline.

Executes all three stages end-to-end:
  1. Acquire activation trajectories for auxiliary data (Stage 1)
  2. Identify Top-K memory-bearing neurons (Stage 2)
  3. Extract heterogeneous features and fit the MIA classifier (Stage 3)

All artefacts (memory_params, prototypes, classifier) are saved to
--output_dir for subsequent evaluation via evaluate.py.

Usage
-----
    python train.py \
        --model gpt2-medium \
        --dataset wikimia \
        --output_dir ./checkpoints/gpt2-wikimia \
        --top_k 1000 \
        --aux_samples 500 \
        --device cuda
"""

import argparse
import json
import logging
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

# Make project root importable
sys.path.insert(0, os.path.dirname(__file__))

from data.data_loader import load_dataset_splits, split_by_label
from data.model_loader import load_model_and_tokenizer
from memtrace.trajectory_acquisition import TrajectoryAcquisition
from memtrace.memory_identification import MemoryParameterIdentifier
from memtrace.feature_extraction import FeatureExtractor
from memtrace.classifier import MIAClassifier
from utils.metrics import compute_metrics, format_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("memtrace.train")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def acquire_trajectories(
    acquirer: TrajectoryAcquisition,
    texts: list,
    max_length: int,
    desc: str = "Acquiring trajectories",
) -> list:
    """Run Stage 1 acquisition over a list of texts."""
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
            logger.debug(f"Skipping sample due to error: {e}")
    return results


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    # ------------------------------------------------------------------ #
    # 0. Load model & dataset                                             #
    # ------------------------------------------------------------------ #
    model, tokenizer, model_cfg = load_model_and_tokenizer(
        model_key=args.model,
        device=device,
        quantization=args.quantization,
        hf_token=args.hf_token,
        cache_dir=args.cache_dir,
    )

    logger.info(f"Loading dataset: {args.dataset}")
    aux_samples, test_samples = load_dataset_splits(
        dataset_name=args.dataset,
        max_samples_per_class=args.aux_samples * 2,  # oversample, then trim
        seed=args.seed,
        cache_dir=args.cache_dir,
    )

    # Split auxiliary data into member / non-member pools
    aux_members, aux_nonmembers = split_by_label(aux_samples)
    aux_members = aux_members[:args.aux_samples]
    aux_nonmembers = aux_nonmembers[:args.aux_samples]

    logger.info(
        f"Auxiliary pool: {len(aux_members)} members, "
        f"{len(aux_nonmembers)} non-members"
    )

    # ------------------------------------------------------------------ #
    # Stage 1 – Activation Trajectory Acquisition                        #
    # ------------------------------------------------------------------ #
    logger.info("=== Stage 1: Activation Trajectory Acquisition ===")
    t0 = time.time()
    acquirer = TrajectoryAcquisition(
        model=model,
        tokenizer=tokenizer,
        ffn_type=model_cfg["ffn_type"],
        num_layers=model_cfg["num_layers"],
        device=device,
    )

    logger.info("Acquiring member trajectories …")
    member_trajs = acquire_trajectories(
        acquirer, aux_members, args.max_length, "Members"
    )

    logger.info("Acquiring non-member trajectories …")
    nonmember_trajs = acquire_trajectories(
        acquirer, aux_nonmembers, args.max_length, "Non-members"
    )

    logger.info(
        f"Stage 1 done in {time.time()-t0:.1f}s | "
        f"{len(member_trajs)} member, {len(nonmember_trajs)} non-member trajectories"
    )

    # ------------------------------------------------------------------ #
    # Stage 2 – Memory Parameter Identification                           #
    # ------------------------------------------------------------------ #
    logger.info("=== Stage 2: Memory Parameter Identification ===")
    t1 = time.time()
    identifier = MemoryParameterIdentifier(
        top_k=args.top_k,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        lambda3=1.0 - args.lambda1 - args.lambda2,
        dtw_ref_samples=args.dtw_ref_samples,
    )
    memory_params = identifier.identify(member_trajs, nonmember_trajs)
    logger.info(f"Stage 2 done in {time.time()-t1:.1f}s | {len(memory_params)} memory neurons")

    # Save memory params
    params_path = os.path.join(args.output_dir, "memory_params.pkl")
    with open(params_path, "wb") as f:
        pickle.dump(memory_params, f)
    logger.info(f"Memory parameters saved to {params_path}")

    # ------------------------------------------------------------------ #
    # Stage 3a – Build Prototypes                                         #
    # ------------------------------------------------------------------ #
    logger.info("=== Stage 3a: Building Activation Prototypes ===")
    params_by_layer = {}
    for l, n in memory_params:
        params_by_layer.setdefault(l, []).append(n)

    member_proto = FeatureExtractor.build_prototype(
        [t for t, _ in member_trajs], params_by_layer
    )
    nonmember_proto = FeatureExtractor.build_prototype(
        [t for t, _ in nonmember_trajs], params_by_layer
    )

    # Save prototypes
    proto_path = os.path.join(args.output_dir, "prototypes.pkl")
    with open(proto_path, "wb") as f:
        pickle.dump({"member": member_proto, "nonmember": nonmember_proto}, f)

    # ------------------------------------------------------------------ #
    # Stage 3b – Feature Extraction & Classifier Training                #
    # ------------------------------------------------------------------ #
    logger.info("=== Stage 3b: Feature Extraction & Classifier Training ===")
    extractor = FeatureExtractor(
        model=model,
        tokenizer=tokenizer,
        memory_params=memory_params,
        member_proto=member_proto,
        nonmember_proto=nonmember_proto,
        device=device,
        max_length=args.max_length,
    )

    all_features, all_labels = [], []

    for traj_dict, conf in member_trajs:
        feat = extractor.extract(traj_dict, conf)
        all_features.append(feat)
        all_labels.append(1)

    for traj_dict, conf in nonmember_trajs:
        feat = extractor.extract(traj_dict, conf)
        all_features.append(feat)
        all_labels.append(0)

    X = np.stack(all_features, axis=0)
    y = np.array(all_labels, dtype=int)

    # Shuffle before training
    perm = np.random.permutation(len(y))
    X, y = X[perm], y[perm]

    classifier = MIAClassifier(C=args.clf_C, threshold=args.threshold)
    classifier.fit(X, y)

    clf_path = os.path.join(args.output_dir, "classifier.pkl")
    classifier.save(clf_path)

    # ------------------------------------------------------------------ #
    # Quick sanity-check on auxiliary data                               #
    # ------------------------------------------------------------------ #
    train_proba = classifier.predict_proba(X)
    train_metrics = compute_metrics(y, train_proba, threshold=args.threshold)
    logger.info(f"Train-set metrics: {format_metrics(train_metrics)}")

    # Save run config
    config_out = {
        "model": args.model,
        "dataset": args.dataset,
        "top_k": args.top_k,
        "lambda1": args.lambda1,
        "lambda2": args.lambda2,
        "lambda3": 1.0 - args.lambda1 - args.lambda2,
        "aux_samples": args.aux_samples,
        "threshold": args.threshold,
        "train_metrics": train_metrics,
    }
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(config_out, f, indent=2)

    logger.info(f"Training complete. Artefacts saved to {args.output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MemTrace – Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True,
                   choices=["gpt2-medium", "pythia-2.8b", "llama-7b", "opt-6.7b"],
                   help="Target LLM identifier.")
    p.add_argument("--dataset", required=True,
                   choices=["wikimia", "mimir", "the_pile", "bookmia"],
                   help="Evaluation dataset.")
    p.add_argument("--output_dir", required=True,
                   help="Directory to save checkpoints and artefacts.")

    # Stage 2 hyperparameters
    p.add_argument("--top_k", type=int, default=1000,
                   help="Number of memory-bearing neurons to select.")
    p.add_argument("--lambda1", type=float, default=0.33,
                   help="Weight for Temporal Smoothness metric.")
    p.add_argument("--lambda2", type=float, default=0.33,
                   help="Weight for Prediction Consistency metric.")
    p.add_argument("--dtw_ref_samples", type=int, default=50,
                   help="Reference member samples for DTW-based repetitiveness.")

    # Stage 3 hyperparameters
    p.add_argument("--aux_samples", type=int, default=500,
                   help="Auxiliary labeled samples per class for classifier training.")
    p.add_argument("--clf_C", type=float, default=1.0,
                   help="Inverse regularisation strength for logistic regression.")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision threshold for binary membership classification.")

    # Data / model options
    p.add_argument("--max_length", type=int, default=256,
                   help="Maximum token sequence length.")
    p.add_argument("--device", default="cuda",
                   help="Torch device ('cuda' or 'cpu').")
    p.add_argument("--quantization", default=None,
                   choices=[None, "float16", "int8", "int4"],
                   help="Optional model quantization precision.")
    p.add_argument("--hf_token", default=None,
                   help="HuggingFace access token for gated models.")
    p.add_argument("--cache_dir", default=None,
                   help="Local cache directory for models / datasets.")
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
