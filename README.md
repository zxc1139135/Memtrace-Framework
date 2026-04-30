# Smooth Traces Tell the Seen: Membership Inference against Open-Source LLMs via Activation Trajectory

## Files

```text
memtrace/
├── config.py
├── data_utils.py
├── models.py
├── trajectory.py
├── continuum.py
├── scoring.py
├── memtrace.py
├── baselines.py
├── evaluate.py
├── finetune.py
├── defense.py
├── analysis.py
├── run.py
├── utils.py
├── __init__.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

Optional for quantized loading:

```bash
pip install bitsandbytes
```

## Example

```bash
python run.py \
  --model gpt2-medium \
  --dataset wikimia \
  --method memtrace \
  --split_mode random \
  --creation_candidates_path ./data/gpt5_creation_candidates.jsonl
```
