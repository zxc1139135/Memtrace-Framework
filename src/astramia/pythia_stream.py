from __future__ import annotations

import bisect
import hashlib
import json
import random
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

_DTYPE_CODES: dict[int, np.dtype[Any]] = {
    1: np.dtype(np.uint8),
    2: np.dtype(np.int8),
    3: np.dtype(np.int16),
    4: np.dtype(np.int32),
    5: np.dtype(np.int64),
    6: np.dtype(np.float32),
    7: np.dtype(np.float64),
    8: np.dtype(np.uint16),
}


@dataclass(frozen=True)
class PackedStreamIndex:
    dtype: np.dtype[Any]
    sizes: np.ndarray
    pointers: np.ndarray
    document_index: np.ndarray

    @classmethod
    def load(cls, path: str | Path) -> "PackedStreamIndex":
        index_path = Path(path)
        with index_path.open("rb") as stream:
            if stream.read(9) != b"MMIDIDX\x00\x00":
                raise ValueError(f"Unsupported mmap index header: {index_path}")
            version = struct.unpack("<Q", stream.read(8))[0]
            if version != 1:
                raise ValueError(f"Unsupported mmap index version: {version}")
            dtype_code = struct.unpack("<B", stream.read(1))[0]
            try:
                dtype = _DTYPE_CODES[dtype_code]
            except KeyError as exc:
                raise ValueError(f"Unsupported mmap dtype code: {dtype_code}") from exc
            item_count = struct.unpack("<Q", stream.read(8))[0]
            document_count = struct.unpack("<Q", stream.read(8))[0]
            sizes = np.fromfile(stream, dtype=np.int32, count=item_count)
            pointers = np.fromfile(stream, dtype=np.int64, count=item_count)
            document_index = np.fromfile(stream, dtype=np.int64, count=document_count)
        if len(sizes) != item_count or len(pointers) != item_count:
            raise ValueError(f"Truncated mmap index: {index_path}")
        if len(document_index) != document_count:
            raise ValueError(f"Truncated document index: {index_path}")
        return cls(dtype=dtype, sizes=sizes, pointers=pointers, document_index=document_index)


class ShardedBinaryReader:
    def __init__(self, paths: Iterable[str | Path], max_open_files: int = 8):
        self.paths = tuple(Path(path) for path in paths)
        if not self.paths:
            raise ValueError("At least one binary data file is required")
        self.sizes = tuple(path.stat().st_size for path in self.paths)
        self.ends: list[int] = []
        total = 0
        for size in self.sizes:
            total += size
            self.ends.append(total)
        self.total_bytes = total
        self.max_open_files = max(1, int(max_open_files))
        self._handles: OrderedDict[int, Any] = OrderedDict()

    def _handle(self, shard_index: int):
        handle = self._handles.pop(shard_index, None)
        if handle is None:
            handle = self.paths[shard_index].open("rb")
        self._handles[shard_index] = handle
        while len(self._handles) > self.max_open_files:
            _, stale = self._handles.popitem(last=False)
            stale.close()
        return handle

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.total_bytes:
            raise IndexError("Requested byte range is outside the binary data")
        output = bytearray(length)
        target = memoryview(output)
        written = 0
        position = offset
        while written < length:
            shard_index = bisect.bisect_right(self.ends, position)
            shard_start = 0 if shard_index == 0 else self.ends[shard_index - 1]
            local_offset = position - shard_start
            available = self.sizes[shard_index] - local_offset
            take = min(length - written, available)
            handle = self._handle(shard_index)
            handle.seek(local_offset)
            chunk = handle.read(take)
            if len(chunk) != take:
                raise OSError(f"Short read from {self.paths[shard_index]}")
            target[written : written + take] = chunk
            written += take
            position += take
        return bytes(output)

    def close(self) -> None:
        while self._handles:
            _, handle = self._handles.popitem(last=False)
            handle.close()

    def __enter__(self) -> "ShardedBinaryReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


class PythiaPackedStream:
    def __init__(self, path: str | Path):
        prefix = _resolve_prefix(path)
        self.prefix = prefix
        self.index = PackedStreamIndex.load(prefix.with_suffix(".idx"))
        self.binary_paths = _resolve_binary_paths(prefix)
        self.binary = ShardedBinaryReader(self.binary_paths)
        if len(self.index.sizes):
            required = int(self.index.pointers[-1]) + int(self.index.sizes[-1]) * self.index.dtype.itemsize
            if required > self.binary.total_bytes:
                raise ValueError("Binary shards are shorter than the mmap index requires")

    def __len__(self) -> int:
        return len(self.index.sizes)

    def __getitem__(self, item: int) -> np.ndarray:
        index = int(item)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("Packed sequence index is out of range")
        size = int(self.index.sizes[index])
        pointer = int(self.index.pointers[index])
        data = self.binary.read(pointer, size * self.index.dtype.itemsize)
        return np.frombuffer(data, dtype=self.index.dtype, count=size).copy()

    def close(self) -> None:
        self.binary.close()

    def __enter__(self) -> "PythiaPackedStream":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def _resolve_prefix(path: str | Path) -> Path:
    value = Path(path)
    if value.is_dir():
        indices = sorted(value.glob("*.idx"))
        if len(indices) != 1:
            raise ValueError(f"Expected exactly one .idx file in {value}, found {len(indices)}")
        return indices[0].with_suffix("")
    if value.suffix in {".idx", ".bin"}:
        return value.with_suffix("")
    return value


def _resolve_binary_paths(prefix: Path) -> tuple[Path, ...]:
    merged = prefix.with_suffix(".bin")
    if merged.exists():
        return (merged,)
    shards = sorted(prefix.parent.glob(f"{prefix.name}-*-of-*.bin"))
    if not shards:
        raise FileNotFoundError(f"No merged or sharded binary data found for {prefix}")
    expected = list(range(len(shards)))
    observed: list[int] = []
    totals: set[int] = set()
    for shard in shards:
        stem = shard.name[: -len(".bin")]
        suffix = stem.rsplit("-", 3)
        if len(suffix) != 4 or suffix[-2] != "of":
            raise ValueError(f"Unexpected shard name: {shard.name}")
        observed.append(int(suffix[-3]))
        totals.add(int(suffix[-1]))
    if observed != expected or totals != {len(shards) - 1}:
        raise ValueError("Binary shards are incomplete or not consecutively numbered")
    return tuple(shards)


def _metadata_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Metadata line {line_number} is not an object")
            yield value


def _load_metadata(
    path: str | Path,
    ranges: tuple[range, ...],
    sources: set[str] | None,
) -> dict[int, dict[str, Any]]:
    metadata: dict[int, dict[str, Any]] = {}
    lows = tuple(value.start for value in ranges)
    highs = tuple(value.stop for value in ranges)
    for row in _metadata_rows(path):
        raw_index = row.get("sequence_index")
        if not isinstance(raw_index, int):
            raise ValueError("Every metadata row must contain an integer sequence_index")
        in_range = any(low <= raw_index < high for low, high in zip(lows, highs))
        if not in_range:
            continue
        source = str(row.get("source", "unknown"))
        if sources and source not in sources:
            continue
        if raw_index in metadata:
            raise ValueError(f"Duplicate metadata for sequence_index {raw_index}")
        metadata[raw_index] = row
    return metadata


def _sample_indices(
    candidates: range | list[int],
    limit: int | None,
    rng: random.Random,
) -> list[int]:
    if limit is None or limit >= len(candidates):
        output = list(candidates)
        rng.shuffle(output)
        return output
    return rng.sample(candidates, limit)


def export_pythia_checkpoint_stream(
    dataset_path: str | Path,
    output_path: str | Path,
    tokenizer: Any,
    checkpoint_step: int,
    guard_steps: int,
    region_steps: int,
    sequences_per_step: int = 1024,
    packed_sequence_tokens: int = 2049,
    window_tokens: int = 256,
    candidates_per_class: int | None = None,
    seed: int = 2026,
    metadata_path: str | Path | None = None,
    sources: set[str] | None = None,
    require_metadata: bool = False,
) -> dict[str, int]:
    if checkpoint_step < 1 or guard_steps < 0 or region_steps < 1:
        raise ValueError("Invalid checkpoint region")
    if sequences_per_step < 1 or packed_sequence_tokens < 2 or window_tokens < 2:
        raise ValueError("Sequence settings must be positive")
    if window_tokens >= packed_sequence_tokens:
        raise ValueError("window_tokens must exclude the final next-token target")
    if candidates_per_class is not None and candidates_per_class < 1:
        raise ValueError("candidates_per_class must be positive")
    if require_metadata and metadata_path is None:
        raise ValueError("Metadata is required for source-stratified or document-level experiments")
    if sources and metadata_path is None:
        raise ValueError("Source filtering requires a sequence metadata sidecar")

    member_steps = range(checkpoint_step - guard_steps - region_steps, checkpoint_step - guard_steps)
    nonmember_steps = range(checkpoint_step + guard_steps, checkpoint_step + guard_steps + region_steps)
    if member_steps.start < 0:
        raise ValueError("Member region starts before the training stream")
    member_indices = range(member_steps.start * sequences_per_step, member_steps.stop * sequences_per_step)
    nonmember_indices = range(nonmember_steps.start * sequences_per_step, nonmember_steps.stop * sequences_per_step)

    metadata = (
        _load_metadata(metadata_path, (member_indices, nonmember_indices), sources)
        if metadata_path is not None
        else {}
    )
    rng = random.Random(seed)
    if metadata_path is None:
        member_candidates: range | list[int] = member_indices
        nonmember_candidates: range | list[int] = nonmember_indices
    else:
        member_candidates = sorted(index for index in metadata if index in member_indices)
        nonmember_candidates = sorted(index for index in metadata if index in nonmember_indices)
    chosen = {
        1: _sample_indices(member_candidates, candidates_per_class, rng),
        0: _sample_indices(nonmember_candidates, candidates_per_class, rng),
    }
    if not chosen[0] or not chosen[1]:
        raise ValueError("No balanced candidates were found in the checkpoint regions")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = {0: 0, 1: 0}
    with PythiaPackedStream(dataset_path) as stream, output.open("w", encoding="utf-8") as handle:
        largest = max(max(chosen[0]), max(chosen[1]))
        if largest >= len(stream):
            raise ValueError(
                f"The selected region needs sequence {largest}, but the stream has only {len(stream)} sequences"
            )
        for label in (1, 0):
            for sequence_index in chosen[label]:
                token_ids = stream[sequence_index]
                if len(token_ids) != packed_sequence_tokens:
                    raise ValueError(
                        f"Sequence {sequence_index} has {len(token_ids)} tokens; expected {packed_sequence_tokens}"
                    )
                window = [int(value) for value in token_ids[:window_tokens]]
                meta = metadata.get(sequence_index, {})
                source = str(meta.get("source", "unknown"))
                document_id = str(meta.get("document_id", f"sequence-{sequence_index}"))
                digest = hashlib.sha256(np.asarray(window, dtype=np.int64).tobytes()).hexdigest()
                row = {
                    "id": f"pythia-{sequence_index}",
                    "sequence_index": sequence_index,
                    "document_id": document_id,
                    "source": source,
                    "step": sequence_index // sequences_per_step,
                    "token_position": sequence_index * (packed_sequence_tokens - 1),
                    "token_count": window_tokens,
                    "token_sha256": digest,
                    "token_ids": window,
                    "text": tokenizer.decode(window, skip_special_tokens=True),
                    "label": label,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written[label] += 1
    return {
        "members": written[1],
        "nonmembers": written[0],
        "member_step_start": member_steps.start,
        "member_step_stop": member_steps.stop,
        "nonmember_step_start": nonmember_steps.start,
        "nonmember_step_stop": nonmember_steps.stop,
    }
