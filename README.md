# AstraMIA

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[full,test]"
pytest -q
```

Large checkpoints require `accelerate`, sufficient GPU memory, and an experiment storage volume. Model inference follows the released precision; attack statistics are converted to FP32.

## Download

Review the plan before downloading:

```bash
PYTHONPATH=src python scripts/fetch_resources.py \
  --manifest configs/resources.yaml --output artifacts --dry-run
```

Download one checkpoint or corpus:

```bash
PYTHONPATH=src python scripts/fetch_resources.py \
  --manifest configs/resources.yaml --output artifacts \
  --name pythia_6_9b_step97000

PYTHONPATH=src python scripts/fetch_resources.py \
  --manifest configs/resources.yaml --output artifacts \
  --name pythia_training_stream
```

Every completed acquisition writes `artifacts/resources.lock.json` with the resolved repository revision. The Pythia mmap is about 602 GB, while the OLMo and K2 corpora are multi-terabyte resources. 

## Build checkpoint labels

The paper uses Pythia `step97000`, 1,024 packed sequences per training step, a 1,000-step guard interval, matched 1,000-step regions, exact 256-token windows, and at most 2,000 records per class. The released Pythia stream is not a `datasets.save_to_disk` directory. It is an mmap dataset with `document.idx` and 21 binary shards. Each packed training sample contains 2,049 token IDs: 2,048 inputs plus the next-token target.

Export checkpoint-adjacent candidates directly from the downloaded shards:

```bash
astramia export-pythia-stream \
  --input artifacts/datasets/pythia_training_stream \
  --output work/pythia-candidates.jsonl \
  --tokenizer artifacts/models/pythia_6_9b_step97000 \
  --checkpoint-step 97000 \
  --guard-steps 1000 --region-steps 1000 \
  --sequences-per-step 1024 --packed-sequence-tokens 2049 \
  --window-tokens 256 --candidates-per-class 10000
```

The reader works with the downloaded shards directly, so a second 602 GB merged copy is not required. It validates the mmap header, dtype, shard numbering, byte ranges, packed length, and requested checkpoint range.

```bash
astramia export-pythia-stream \
  --input artifacts/datasets/pythia_training_stream \
  --output work/code-candidates.jsonl \
  --tokenizer artifacts/models/pythia_6_9b_step97000 \
  --checkpoint-step 97000 --guard-steps 1000 --region-steps 1000 \
  --candidates-per-class 10000 \
  --metadata /secure/path/sequence-metadata.jsonl \
  --sources code --require-metadata
```

The sidecar schema is shown in `data/pythia_sequence_metadata.example.jsonl`. It must contain an integer `sequence_index`, a source label, and a stable `document_id`. The public mmap stores token IDs and order but does not contain the source and document fields needed for source stratification.

Create the final balanced split:

```bash
astramia prepare \
  --config configs/paper.yaml \
  --input work/pythia-candidates.jsonl \
  --output work/evaluation.jsonl \
  --checkpoint-step 97000 \
  --guard-steps 1000 --region-steps 1000 --max-per-class 2000 \
  --near-duplicate-jaccard <THRESHOLD_USED_BY_EXPERIMENT>
```

`prepare` preserves exported token IDs, removes exact duplicates symmetrically across classes, enforces document disjointness when document metadata is available, and samples both labels with the recorded seed.

The generic `export-stream` command remains available for OLMo, K2, or another ordered dataset that is actually stored with `datasets.save_to_disk`.

## Build endpoints and run the attack

The recall endpoint is selected from verified members. The creation endpoint must come from an independent generator.

```bash
astramia generate-creation \
  --prompts work/prompts.jsonl \
  --output work/creation.jsonl \
  --model <INDEPENDENT_GENERATOR> \
  --revision <REVISION> \
  --temperature <RECORDED_VALUE> --top-p <RECORDED_VALUE> \
  --max-new-tokens <RECORDED_VALUE>

astramia select-endpoints \
  --config configs/paper.yaml \
  --recall-input work/recall-candidates.jsonl \
  --creation-input work/creation.jsonl \
  --output work/endpoints.jsonl

astramia run \
  --config configs/paper.yaml \
  --endpoints work/endpoints.jsonl \
  --evaluation work/evaluation.jsonl \
  --output-dir outputs/pythia-6.9b-step97000
```

The run writes endpoint embeddings, evaluation embeddings, the fitted continuum, scores, metrics, and a run manifest.
