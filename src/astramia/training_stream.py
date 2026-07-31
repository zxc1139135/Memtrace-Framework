from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _nested_value(row: dict[str, Any], key: str) -> Any:
    value: Any = row
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def export_training_stream(
    rows: Iterable[dict[str, Any]],
    output_path: str | Path,
    tokenizer: Any,
    text_field: str = "text",
    document_field: str = "document_id",
    source_field: str = "source",
    step_field: str | None = "step",
    tokens_per_step: int | None = None,
    initial_token_position: int = 0,
) -> dict[str, int]:
    if step_field is None and (tokens_per_step is None or tokens_per_step < 1):
        raise ValueError("tokens_per_step is required when the source has no explicit step field")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    token_position = int(initial_token_position)
    written = 0
    skipped = 0
    with output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            text = _nested_value(row, text_field)
            if not isinstance(text, str) or not text.strip():
                skipped += 1
                continue
            token_count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            explicit_step = _nested_value(row, step_field) if step_field else None
            if explicit_step is None:
                step = token_position // int(tokens_per_step)
            else:
                step = int(explicit_step)
            document_id = _nested_value(row, document_field)
            source = _nested_value(row, source_field)
            value = {
                "id": str(row.get("id", f"stream-{index}")),
                "document_id": str(document_id if document_id is not None else row.get("id", f"stream-{index}")),
                "source": str(source if source is not None else "unknown"),
                "step": int(step),
                "token_position": token_position,
                "token_count": token_count,
                "text": text.strip(),
            }
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
            token_position += token_count
            written += 1
    return {"written": written, "skipped": skipped, "final_token_position": token_position}


def export_hf_saved_stream(
    dataset_path: str | Path,
    output_path: str | Path,
    tokenizer: Any,
    **kwargs: Any,
) -> dict[str, int]:
    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise RuntimeError("Install datasets before loading a saved training stream") from exc
    dataset = load_from_disk(str(dataset_path))
    if hasattr(dataset, "keys") and not hasattr(dataset, "column_names"):
        raise ValueError("Select one ordered split before exporting the training stream")
    return export_training_stream(dataset, output_path, tokenizer, **kwargs)
