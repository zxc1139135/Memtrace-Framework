import json
from pathlib import Path

import pytest

from astramia.training_stream import export_training_stream


class Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_explicit_step_export(tmp_path: Path):
    path = tmp_path / "stream.jsonl"
    summary = export_training_stream(
        [{"id": "a", "text": "one two", "step": 4, "document_id": "d", "source": "code"}],
        path,
        Tokenizer(),
    )
    row = json.loads(path.read_text())
    assert row["step"] == 4
    assert summary["written"] == 1


def test_token_position_requires_explicit_tokens_per_step(tmp_path: Path):
    with pytest.raises(ValueError, match="tokens_per_step"):
        export_training_stream([], tmp_path / "x", Tokenizer(), step_field=None)


def test_token_position_mapping(tmp_path: Path):
    path = tmp_path / "stream.jsonl"
    export_training_stream(
        [{"text": "a b c", "id": "a"}, {"text": "d e f", "id": "b"}],
        path,
        Tokenizer(),
        step_field=None,
        tokens_per_step=2,
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 1]
