import json
import struct
from pathlib import Path

import numpy as np
import pytest

from astramia.pythia_stream import PythiaPackedStream, export_pythia_checkpoint_stream


class Tokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(value) for value in ids)


def write_stream(directory: Path, rows: list[list[int]], split_at: int | None = None) -> Path:
    directory.mkdir()
    prefix = directory / "document"
    dtype = np.dtype(np.uint16)
    sizes = np.asarray([len(row) for row in rows], dtype=np.int32)
    pointers = np.zeros(len(rows), dtype=np.int64)
    if len(rows) > 1:
        pointers[1:] = np.cumsum(sizes[:-1], dtype=np.int64) * dtype.itemsize
    with prefix.with_suffix(".idx").open("wb") as handle:
        handle.write(b"MMIDIDX\x00\x00")
        handle.write(struct.pack("<Q", 1))
        handle.write(struct.pack("<B", 8))
        handle.write(struct.pack("<Q", len(rows)))
        handle.write(struct.pack("<Q", len(rows) + 1))
        handle.write(sizes.tobytes())
        handle.write(pointers.tobytes())
        handle.write(np.arange(len(rows) + 1, dtype=np.int64).tobytes())
    data = np.asarray([value for row in rows for value in row], dtype=dtype).tobytes()
    if split_at is None:
        prefix.with_suffix(".bin").write_bytes(data)
    else:
        (directory / "document-00000-of-00001.bin").write_bytes(data[:split_at])
        (directory / "document-00001-of-00001.bin").write_bytes(data[split_at:])
    return prefix


def test_reads_across_binary_shards(tmp_path: Path):
    prefix = write_stream(tmp_path / "data", [[1, 2, 3], [4, 5, 6]], split_at=8)
    with PythiaPackedStream(prefix.parent) as stream:
        assert stream[0].tolist() == [1, 2, 3]
        assert stream[1].tolist() == [4, 5, 6]


def test_rejects_incomplete_shards(tmp_path: Path):
    prefix = write_stream(tmp_path / "data", [[1, 2, 3]], split_at=2)
    (prefix.parent / "document-00001-of-00001.bin").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        PythiaPackedStream(prefix.parent)


def test_exports_checkpoint_regions_and_metadata(tmp_path: Path):
    rows = [[index, index + 1, index + 2, index + 3, index + 4] for index in range(12)]
    prefix = write_stream(tmp_path / "data", rows, split_at=31)
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text(
        "\n".join(
            json.dumps({"sequence_index": index, "source": "code", "document_id": f"d{index}"})
            for index in range(12)
        )
        + "\n"
    )
    output = tmp_path / "stream.jsonl"
    summary = export_pythia_checkpoint_stream(
        prefix.parent,
        output,
        Tokenizer(),
        checkpoint_step=3,
        guard_steps=1,
        region_steps=1,
        sequences_per_step=2,
        packed_sequence_tokens=5,
        window_tokens=4,
        candidates_per_class=2,
        seed=7,
        metadata_path=metadata,
        sources={"code"},
        require_metadata=True,
    )
    exported = [json.loads(line) for line in output.read_text().splitlines()]
    assert summary == {
        "members": 2,
        "nonmembers": 2,
        "member_step_start": 1,
        "member_step_stop": 2,
        "nonmember_step_start": 4,
        "nonmember_step_stop": 5,
    }
    assert {row["step"] for row in exported if row["label"] == 1} == {1}
    assert {row["step"] for row in exported if row["label"] == 0} == {4}
    assert all(len(row["token_ids"]) == 4 for row in exported)
    assert all(row["source"] == "code" for row in exported)


def test_source_filter_requires_metadata(tmp_path: Path):
    prefix = write_stream(tmp_path / "data", [[1, 2, 3]] * 10)
    with pytest.raises(ValueError, match="metadata"):
        export_pythia_checkpoint_stream(
            prefix,
            tmp_path / "out.jsonl",
            Tokenizer(),
            checkpoint_step=2,
            guard_steps=0,
            region_steps=1,
            sequences_per_step=2,
            packed_sequence_tokens=3,
            window_tokens=2,
            sources={"books"},
        )
