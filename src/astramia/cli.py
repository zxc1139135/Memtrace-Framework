from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import load_config
from .continuum import ContinuumModel
from .generation import IndependentGenerator
from .hf_backend import HFCausalLMBackend
from .io import read_jsonl, write_jsonl
from .metrics import evaluate
from .pythia_stream import export_pythia_checkpoint_stream
from .training_stream import export_hf_saved_stream
from .reproduction import (
    CheckpointSplitConfig,
    embed_rows,
    fit_and_score,
    prepare_checkpoint_split,
    select_endpoint_rows,
    write_metrics,
)


def _backend(config: dict) -> HFCausalLMBackend:
    model = config["model"]
    attack = config["attack"]
    return HFCausalLMBackend.from_pretrained(
        model_id=model["id"],
        revision=model.get("revision"),
        dtype=model.get("dtype", "auto"),
        device_map=model.get("device_map", "auto"),
        max_length=int(attack.get("max_length", 256)),
    )



def command_export_stream(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision, trust_remote_code=True)
    summary = export_hf_saved_stream(
        args.input,
        args.output,
        tokenizer,
        text_field=args.text_field,
        document_field=args.document_field,
        source_field=args.source_field,
        step_field=None if args.step_field == "none" else args.step_field,
        tokens_per_step=args.tokens_per_step,
        initial_token_position=args.initial_token_position,
    )
    print(json.dumps(summary, indent=2))


def command_export_pythia_stream(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision, trust_remote_code=True)
    sources = set(args.sources.split(",")) if args.sources else None
    summary = export_pythia_checkpoint_stream(
        args.input,
        args.output,
        tokenizer,
        checkpoint_step=args.checkpoint_step,
        guard_steps=args.guard_steps,
        region_steps=args.region_steps,
        sequences_per_step=args.sequences_per_step,
        packed_sequence_tokens=args.packed_sequence_tokens,
        window_tokens=args.window_tokens,
        candidates_per_class=args.candidates_per_class,
        seed=args.seed,
        metadata_path=args.metadata,
        sources=sources,
        require_metadata=args.require_metadata,
    )
    print(json.dumps(summary, indent=2))


def command_prepare(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    config = load_config(args.config)
    model = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model.get("revision"), trust_remote_code=True)
    split = CheckpointSplitConfig(
        checkpoint_step=args.checkpoint_step,
        guard_steps=args.guard_steps,
        region_steps=args.region_steps,
        max_records_per_class=args.max_per_class,
        window_tokens=int(config["attack"].get("max_length", 256)),
        near_duplicate_jaccard=args.near_duplicate_jaccard,
        near_duplicate_ngram=args.near_duplicate_ngram,
        seed=int(config.get("seed", 2026)),
    )
    sources = set(args.sources.split(",")) if args.sources else None
    rows = prepare_checkpoint_split(read_jsonl(args.input), tokenizer, split, sources=sources)
    write_jsonl(args.output, rows)


def command_generate_creation(args: argparse.Namespace) -> None:
    prompts = [row["text"] for row in read_jsonl(args.prompts)]
    generator = IndependentGenerator.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=args.dtype,
        device_map=args.device_map,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    write_jsonl(args.output, generator.generate(prompts, samples_per_prompt=args.samples_per_prompt, seed=args.seed))


def command_select_endpoints(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    backend = _backend(config)
    rows = select_endpoint_rows(
        backend,
        read_jsonl(args.recall_input),
        read_jsonl(args.creation_input),
        recall_count=int(config["attack"].get("recall_count", 1000)),
        creation_count=int(config["attack"].get("creation_count", 1000)),
    )
    write_jsonl(args.output, rows)


def command_embed(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    backend = _backend(config)
    beta = float(config["attack"].get("beta", 0.90))
    write_jsonl(args.output, embed_rows(backend, read_jsonl(args.input), beta=beta))


def command_fit(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    rows = list(read_jsonl(args.input))
    recall = np.asarray([row["embedding"] for row in rows if row["endpoint"] == "recall"], dtype=np.float32)
    creation = np.asarray([row["embedding"] for row in rows if row["endpoint"] == "creation"], dtype=np.float32)
    model = ContinuumModel.fit(recall, creation, kappa=float(config["attack"].get("kappa", 0.01)))
    model.save(args.output)


def command_score(args: argparse.Namespace) -> None:
    model = ContinuumModel.load(args.state)
    rows = []
    for row in read_jsonl(args.input):
        output = dict(row)
        output["score"] = model.score(np.asarray(row["embedding"], dtype=np.float32))
        rows.append(output)
    write_jsonl(args.output, rows)


def command_evaluate(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(args.input))
    metrics = evaluate(
        np.asarray([int(row["label"]) for row in rows], dtype=np.int64),
        np.asarray([float(row["score"]) for row in rows], dtype=np.float64),
    )
    write_metrics(args.output, metrics)


def command_run(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    backend = _backend(config)
    attack = config["attack"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    endpoint_rows = embed_rows(backend, read_jsonl(args.endpoints), beta=float(attack.get("beta", 0.90)))
    evaluation_rows = embed_rows(backend, read_jsonl(args.evaluation), beta=float(attack.get("beta", 0.90)))
    write_jsonl(output_dir / "endpoints.embeddings.jsonl", endpoint_rows)
    write_jsonl(output_dir / "evaluation.embeddings.jsonl", evaluation_rows)
    model, scored, metrics = fit_and_score(endpoint_rows, evaluation_rows, kappa=float(attack.get("kappa", 0.01)))
    model.save(output_dir / "continuum.npz")
    write_jsonl(output_dir / "scores.jsonl", scored)
    if metrics is not None:
        write_metrics(output_dir / "metrics.json", metrics)
    manifest = {
        "config": str(Path(args.config).resolve()),
        "endpoints": str(Path(args.endpoints).resolve()),
        "evaluation": str(Path(args.evaluation).resolve()),
        "model_id": config["model"]["id"],
        "revision": config["model"].get("revision"),
        "recall_combination": "unweighted_sum_of_component_z_scores",
    }
    (output_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AstraMIA experiment tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    stream = subparsers.add_parser("export-stream", help="Convert an ordered downloaded dataset into checkpoint-position JSONL")
    stream.add_argument("--input", required=True, help="Dataset saved with datasets.save_to_disk")
    stream.add_argument("--output", required=True)
    stream.add_argument("--tokenizer", required=True)
    stream.add_argument("--revision")
    stream.add_argument("--text-field", default="text")
    stream.add_argument("--document-field", default="document_id")
    stream.add_argument("--source-field", default="source")
    stream.add_argument("--step-field", default="step", help="Use 'none' to derive steps from cumulative tokens")
    stream.add_argument("--tokens-per-step", type=int)
    stream.add_argument("--initial-token-position", type=int, default=0)
    stream.set_defaults(func=command_export_stream)

    pythia_stream = subparsers.add_parser(
        "export-pythia-stream",
        help="Export exact packed sequences from the released Pythia mmap training stream",
    )
    pythia_stream.add_argument("--input", required=True, help="Directory or prefix containing document.idx and binary shards")
    pythia_stream.add_argument("--output", required=True)
    pythia_stream.add_argument("--tokenizer", required=True)
    pythia_stream.add_argument("--revision")
    pythia_stream.add_argument("--checkpoint-step", type=int, default=97000)
    pythia_stream.add_argument("--guard-steps", type=int, default=1000)
    pythia_stream.add_argument("--region-steps", type=int, default=1000)
    pythia_stream.add_argument("--sequences-per-step", type=int, default=1024)
    pythia_stream.add_argument("--packed-sequence-tokens", type=int, default=2049)
    pythia_stream.add_argument("--window-tokens", type=int, default=256)
    pythia_stream.add_argument("--candidates-per-class", type=int)
    pythia_stream.add_argument("--seed", type=int, default=2026)
    pythia_stream.add_argument("--metadata", help="Ordered or unordered JSONL keyed by sequence_index")
    pythia_stream.add_argument("--sources", help="Comma-separated source labels from the metadata sidecar")
    pythia_stream.add_argument("--require-metadata", action="store_true")
    pythia_stream.set_defaults(func=command_export_pythia_stream)

    prepare = subparsers.add_parser("prepare", help="Create a checkpoint-verified balanced split")
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--input", required=True, help="Training-stream JSONL with text, step, source, and document_id")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--checkpoint-step", type=int, required=True)
    prepare.add_argument("--guard-steps", type=int, default=1000)
    prepare.add_argument("--region-steps", type=int, default=1000)
    prepare.add_argument("--max-per-class", type=int, default=2000)
    prepare.add_argument("--near-duplicate-jaccard", type=float)
    prepare.add_argument("--near-duplicate-ngram", type=int, default=5)
    prepare.add_argument("--sources", help="Comma-separated source filter")
    prepare.set_defaults(func=command_prepare)

    generation = subparsers.add_parser("generate-creation", help="Build an independent creation pool")
    generation.add_argument("--prompts", required=True)
    generation.add_argument("--output", required=True)
    generation.add_argument("--model", required=True)
    generation.add_argument("--revision")
    generation.add_argument("--dtype", default="bfloat16")
    generation.add_argument("--device-map", default="auto")
    generation.add_argument("--max-new-tokens", type=int, required=True)
    generation.add_argument("--temperature", type=float, required=True)
    generation.add_argument("--top-p", type=float, required=True)
    generation.add_argument("--samples-per-prompt", type=int, default=1)
    generation.add_argument("--seed", type=int, default=2026)
    generation.set_defaults(func=command_generate_creation)

    endpoints = subparsers.add_parser("select-endpoints", help="Rank recall and creation candidates")
    endpoints.add_argument("--config", required=True)
    endpoints.add_argument("--recall-input", required=True)
    endpoints.add_argument("--creation-input", required=True)
    endpoints.add_argument("--output", required=True)
    endpoints.set_defaults(func=command_select_endpoints)

    embed = subparsers.add_parser("embed", help="Extract trajectory embeddings")
    embed.add_argument("--config", required=True)
    embed.add_argument("--input", required=True)
    embed.add_argument("--output", required=True)
    embed.set_defaults(func=command_embed)

    fit = subparsers.add_parser("fit", help="Fit the recall-creation continuum")
    fit.add_argument("--config", required=True)
    fit.add_argument("--input", required=True)
    fit.add_argument("--output", required=True)
    fit.set_defaults(func=command_fit)

    score = subparsers.add_parser("score", help="Score trajectory embeddings")
    score.add_argument("--state", required=True)
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(func=command_score)

    evaluation = subparsers.add_parser("evaluate", help="Compute the paper metrics")
    evaluation.add_argument("--input", required=True)
    evaluation.add_argument("--output", required=True)
    evaluation.set_defaults(func=command_evaluate)

    run = subparsers.add_parser("run", help="Run embedding, fitting, scoring, and evaluation")
    run.add_argument("--config", required=True)
    run.add_argument("--endpoints", required=True)
    run.add_argument("--evaluation", required=True)
    run.add_argument("--output-dir", required=True)
    run.set_defaults(func=command_run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
