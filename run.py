"""
Main entry point for MemTrace experiments.
"""

import argparse
import json
import logging
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import time
from typing import Dict, List

import numpy as np

from baselines import BASELINE_REGISTRY
from config import DATASET_REGISTRY, MODEL_REGISTRY, ExperimentConfig, MemTraceConfig, paper_default_k
from data_utils import (
    load_creation_candidates,
    load_member_nonmember_data,
    load_public_pool,
    make_baseline_fit_and_eval_split,
    validate_dataset_config,
)
from evaluate import MIAMetrics, evaluate_all_methods, print_results_table, evaluate_mia
from finetune import finetune_model, load_finetuned_model
from memtrace import MemTrace
from models import load_model_and_tokenizer
from utils import ensure_dir, set_seed, setup_logging

logger = logging.getLogger(__name__)


def _run_selected_baselines(
    method: str,
    mt: MemTrace,
    fit_members: List[str],
    fit_nonmembers: List[str],
    eval_texts: List[str],
    model_max_length: int,
) -> Dict[str, np.ndarray]:
    scores: Dict[str, np.ndarray] = {}

    if method in {"loss_threshold", "all"}:
        logger.info("Running baseline: Loss Threshold")
        baseline = BASELINE_REGISTRY["loss_threshold"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        scores["Loss Threshold"] = baseline.score(eval_texts)

    if method in {"min_k_prob", "all"}:
        logger.info("Running baseline: Min-K%% Prob")
        baseline = BASELINE_REGISTRY["min_k_prob"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        scores["Min-K% Prob"] = baseline.score(eval_texts)

    if method in {"neighborhood", "all"}:
        logger.info("Running baseline: Neighborhood")
        baseline = BASELINE_REGISTRY["neighborhood"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        scores["Neighborhood"] = baseline.score(eval_texts)

    if method in {"zlib", "all"}:
        logger.info("Running baseline: Zlib")
        baseline = BASELINE_REGISTRY["zlib"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        scores["Zlib"] = baseline.score(eval_texts)

    if method in {"parsing", "all"}:
        logger.info("Running baseline: PARSING")
        baseline = BASELINE_REGISTRY["parsing"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        baseline.fit(fit_members, fit_nonmembers)
        scores["PARSING"] = baseline.score(eval_texts)

    if method in {"probe", "all"}:
        logger.info("Running baseline: Probe")
        baseline = BASELINE_REGISTRY["probe"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        baseline.train_probes(
            fit_members,
            fit_nonmembers,
            num_layers=mt.config.model_config.num_layers,
        )
        scores["Probe"] = baseline.score(eval_texts)

    if method in {"nart", "all"}:
        logger.info("Running baseline: NART")
        baseline = BASELINE_REGISTRY["nart"](mt.model, mt.tokenizer, mt.device, max_length=model_max_length)
        baseline.fit(fit_members, fit_nonmembers)
        scores["NART"] = baseline.score(eval_texts)

    return scores


def run_memtrace_experiment(
    model_key: str,
    dataset_key: str,
    config: MemTraceConfig,
    output_dir: str = "./results",
    cache_dir: str = "./cache",
    method: str = "memtrace",
    skip_setup: bool = False,
    continuum_path: str = None,
    creation_candidates_path: str = None,
    finetuned_model_path: str = None,
    skip_finetune: bool = False,
) -> Dict[str, MIAMetrics]:
    exp_config = ExperimentConfig(
        model_key=model_key,
        dataset_key=dataset_key,
        memtrace=config,
        output_dir=output_dir,
        cache_dir=cache_dir,
    )

    validate_dataset_config(exp_config.dataset_config)

    logger.info("%s", "#" * 72)
    logger.info("# Experiment: %s x %s", exp_config.model_config.short_name, dataset_key)
    logger.info("%s", "#" * 72)

    members, nonmembers = load_member_nonmember_data(
        exp_config.dataset_config,
        num_members=config.finetune_member_size,
        num_nonmembers=config.finetune_nonmember_size,
        total_samples=config.total_dataset_samples,
        cache_dir=cache_dir,
        seed=config.seed,
        split_mode=config.split_mode,
    )

    fit_members, fit_nonmembers, eval_members, eval_nonmembers = make_baseline_fit_and_eval_split(
        members,
        nonmembers,
        fit_member_size=config.baseline_fit_member_size,
        fit_nonmember_size=config.baseline_fit_nonmember_size,
    )
    eval_texts = eval_members + eval_nonmembers
    eval_labels = np.array([1] * len(eval_members) + [0] * len(eval_nonmembers), dtype=int)

    if finetuned_model_path:
        logger.info("Loading pre-fine-tuned checkpoint from %s", finetuned_model_path)
        model, tokenizer = load_finetuned_model(
            finetuned_model_path,
            exp_config.model_config,
            cache_dir=cache_dir,
            device=config.device,
        )
    else:
        model, tokenizer = load_model_and_tokenizer(
            exp_config.model_config,
            cache_dir=cache_dir,
            device=config.device,
        )
        if not skip_finetune:
            model, tokenizer, saved_path = finetune_model(
                exp_config=exp_config,
                members=members,
                model=model,
                tokenizer=tokenizer,
                save_model=True,
            )
            if saved_path:
                logger.info("Fine-tuned checkpoint available at %s", saved_path)

    mt = MemTrace(exp_config, model=model, tokenizer=tokenizer)

    if skip_setup and continuum_path and os.path.exists(continuum_path):
        logger.info("Loading pre-built continuum from %s", continuum_path)
        mt.load_continuum(continuum_path)
    else:
        if not creation_candidates_path:
            raise ValueError(
                "Paper-aligned setup requires --creation_candidates_path pointing to the externally generated candidate pool."
            )

        logger.info("Loading D_pub from %s", ", ".join(config.public_pool_sources))
        public_pool = load_public_pool(
            sources=config.public_pool_sources,
            num_candidates=config.public_pool_size,
            cache_dir=cache_dir,
            seed=config.seed,
        )

        logger.info("Loading D_cand from %s", creation_candidates_path)
        creation_candidates = load_creation_candidates(
            creation_candidates_path,
            max_candidates=config.creation_candidate_size,
            seed=config.seed,
        )

        save_path = os.path.join(output_dir, "continuum", f"{model_key}_{dataset_key}_continuum.pt")
        mt.setup(public_pool=public_pool, creation_candidates=creation_candidates, save_path=save_path)

    all_scores: Dict[str, np.ndarray] = {}

    if method in {"memtrace", "all"}:
        logger.info("Running MemTrace inference...")
        t_start = time.time()
        result = mt.infer(eval_texts, show_progress=True)
        elapsed = time.time() - t_start
        logger.info("MemTrace inference time: %.2fs (%.4fs/sample)", elapsed, elapsed / len(eval_texts))
        all_scores["MemTrace"] = result["scores"].detach().cpu().numpy()
        raw_scores_np = result["raw_scores"].detach().cpu().numpy()
        all_scores["MemTrace_raw"] = raw_scores_np
        clipped_metrics = evaluate_mia(eval_labels, all_scores["MemTrace"])
        raw_metrics = evaluate_mia(eval_labels, raw_scores_np)
        logger.info("MemTrace score check: clipped AUC=%.4f, raw AUC=%.4f", clipped_metrics.auc, raw_metrics.auc)
    else:
        elapsed = 0.0

    all_scores.update(
        _run_selected_baselines(
            method=method,
            mt=mt,
            fit_members=fit_members,
            fit_nonmembers=fit_nonmembers,
            eval_texts=eval_texts,
            model_max_length=exp_config.model_config.max_seq_len,
        )
    )

    results = evaluate_all_methods(eval_labels, all_scores)
    print_results_table(results, dataset_name=dataset_key, model_name=exp_config.model_config.short_name)

    ensure_dir(output_dir)
    result_path = os.path.join(output_dir, f"{model_key}_{dataset_key}_results.json")
    serializable = {name: metrics.to_dict() for name, metrics in results.items()}
    serializable["_meta"] = {
        "model": model_key,
        "dataset": dataset_key,
        "dataset_source": exp_config.dataset_config.source,
        "dataset_split": exp_config.dataset_config.default_split,
        "text_column": exp_config.dataset_config.text_column,
        "split_mode": config.split_mode,
        "K": config.K,
        "num_members_total": len(members),
        "num_nonmembers_total": len(nonmembers),
        "num_eval_members": len(eval_members),
        "num_eval_nonmembers": len(eval_nonmembers),
        "baseline_fit_members": len(fit_members),
        "baseline_fit_nonmembers": len(fit_nonmembers),
        "skip_finetune": skip_finetune,
        "creation_candidates_path": creation_candidates_path,
        "inference_time_sec": elapsed,
        "memtrace_eval_score_mode": "clipped" if config.clamp_scores_for_evaluation else "raw",
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    logger.info("Results saved to %s", result_path)

    return results


def main():
    parser = argparse.ArgumentParser(description="MemTrace: membership inference against open-source LLMs")
    parser.add_argument("--model", type=str, default="gpt2-medium", choices=list(MODEL_REGISTRY.keys()) + ["all"])
    parser.add_argument("--dataset", type=str, default="wikimia", choices=list(DATASET_REGISTRY.keys()) + ["all"])
    parser.add_argument(
        "--method",
        type=str,
        default="memtrace",
        choices=["memtrace", "loss_threshold", "min_k_prob", "neighborhood", "zlib", "parsing", "probe", "nart", "all"],
    )
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log_level", type=str, default="INFO")

    parser.add_argument("--beta", type=float, default=0.90)
    parser.add_argument("--K", type=int, default=256)
    parser.add_argument("--k_exemplars", type=int, default=300)
    parser.add_argument("--l_exemplars", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "int8", "int4"])
    parser.add_argument("--load_continuum", type=str, default=None)
    parser.add_argument("--creation_candidates_path", type=str, default=None)
    parser.add_argument("--finetuned_model_path", type=str, default=None)
    parser.add_argument("--skip_finetune", action="store_true")
    parser.add_argument("--split_mode", type=str, default="random", choices=["auto", "dataset_labels", "random"])
    parser.add_argument("--no_clamp_eval_scores", action="store_true")

    parser.add_argument("--total_dataset_samples", type=int, default=2000)
    parser.add_argument("--finetune_member_size", type=int, default=1200)
    parser.add_argument("--finetune_nonmember_size", type=int, default=800)
    parser.add_argument("--public_pool_size", type=int, default=2000)
    parser.add_argument("--creation_candidate_size", type=int, default=2000)
    parser.add_argument("--baseline_fit_member_size", type=int, default=256)
    parser.add_argument("--baseline_fit_nonmember_size", type=int, default=256)

    args = parser.parse_args()

    setup_logging(args.log_level, log_file=os.path.join(args.output_dir, "experiment.log"))
    set_seed(args.seed)

    models = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
    datasets = list(DATASET_REGISTRY.keys()) if args.dataset == "all" else [args.dataset]

    if args.dtype != "float32":
        for mk in models:
            MODEL_REGISTRY[mk].dtype = args.dtype

    for model_key in models:
        for dataset_key in datasets:
            try:
                model_cfg = MODEL_REGISTRY[model_key]
                default_k = paper_default_k(model_cfg)
                mt_config = MemTraceConfig(
                    beta=args.beta,
                    K=args.K if args.K is not None else default_k,
                    k_exemplars=args.k_exemplars,
                    l_exemplars=args.l_exemplars,
                    membership_threshold=args.threshold,
                    total_dataset_samples=args.total_dataset_samples,
                    finetune_member_size=args.finetune_member_size,
                    finetune_nonmember_size=args.finetune_nonmember_size,
                    public_pool_size=args.public_pool_size,
                    creation_candidate_size=args.creation_candidate_size,
                    seed=args.seed,
                    device=args.device,
                    batch_size=args.batch_size,
                    split_mode=args.split_mode,
                    clamp_scores_for_evaluation=not args.no_clamp_eval_scores,
                    baseline_fit_member_size=args.baseline_fit_member_size,
                    baseline_fit_nonmember_size=args.baseline_fit_nonmember_size,
                )
                run_memtrace_experiment(
                    model_key=model_key,
                    dataset_key=dataset_key,
                    config=mt_config,
                    output_dir=args.output_dir,
                    cache_dir=args.cache_dir,
                    method=args.method,
                    skip_setup=args.load_continuum is not None,
                    continuum_path=args.load_continuum,
                    creation_candidates_path=args.creation_candidates_path,
                    finetuned_model_path=args.finetuned_model_path,
                    skip_finetune=args.skip_finetune,
                )
            except Exception as exc:
                logger.error("Failed on %s x %s: %s", model_key, dataset_key, exc, exc_info=True)

    logger.info("All experiments complete.")


if __name__ == "__main__":
    main()
