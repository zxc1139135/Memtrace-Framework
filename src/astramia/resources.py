from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ResourceSpec:
    name: str
    kind: str
    repo_id: str | None = None
    url: str | None = None
    revision: str | None = None
    config: str | None = None
    split: str | None = None
    mode: str = "snapshot"
    access: str = "public"
    required: bool = True
    notes: str | None = None
    sha256: str | None = None
    filename: str | None = None

    @classmethod
    def from_mapping(cls, name: str, kind: str, raw: dict[str, Any]) -> "ResourceSpec":
        repo_id = raw.get("repo_id")
        url = raw.get("url")
        if kind in {"model", "dataset"}:
            if not isinstance(repo_id, str) or not repo_id.strip():
                raise ValueError(f"Resource {name!r} is missing repo_id")
        elif kind == "file":
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"File resource {name!r} is missing url")
        return cls(
            name=name,
            kind=kind,
            repo_id=repo_id,
            url=url,
            revision=raw.get("revision"),
            config=raw.get("config"),
            split=raw.get("split"),
            mode=str(raw.get("mode", "snapshot")),
            access=str(raw.get("access", "public")),
            required=bool(raw.get("required", True)),
            notes=raw.get("notes"),
            sha256=raw.get("sha256"),
            filename=raw.get("filename"),
        )


def load_manifest(path: str | Path) -> list[ResourceSpec]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("Resource manifest root must be a mapping")

    resources: list[ResourceSpec] = []
    for section, kind in (("models", "model"), ("datasets", "dataset"), ("files", "file")):
        raw_section = data.get(section, {})
        if not isinstance(raw_section, dict):
            raise ValueError(f"Manifest section {section!r} must be a mapping")
        for name, raw in raw_section.items():
            if not isinstance(raw, dict):
                raise ValueError(f"Resource {name!r} must be a mapping")
            resources.append(ResourceSpec.from_mapping(str(name), kind, raw))
    return resources


def select_resources(
    resources: Iterable[ResourceSpec],
    names: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
    include_optional: bool = False,
) -> list[ResourceSpec]:
    name_filter = set(names or [])
    kind_filter = set(kinds or [])
    selected = [
        item
        for item in resources
        if (not name_filter or item.name in name_filter)
        and (not kind_filter or item.kind in kind_filter)
        and (name_filter or include_optional or item.required)
    ]
    if name_filter:
        found = {item.name for item in selected}
        missing = sorted(name_filter - found)
        if missing:
            raise KeyError(f"Unknown resources: {', '.join(missing)}")
    return selected


def _safe_name(value: str) -> str:
    return _SAFE_NAME.sub("__", value).strip("_")


def _require_access(spec: ResourceSpec, token: str | None) -> None:
    if spec.access in {"gated", "restricted"} and not token:
        raise RuntimeError(
            f"{spec.name} requires approved access and an HF token. "
            "Accept the resource terms first, then set HF_TOKEN or pass --token."
        )
    if spec.mode == "manual":
        message = spec.notes or "This resource must be obtained from its official provider."
        raise RuntimeError(f"{spec.name} is a manual resource: {message}")


def _repo_sha(spec: ResourceSpec, token: str | None) -> str | None:
    if spec.kind == "file":
        return None
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Install the resource dependencies before downloading") from exc

    api = HfApi(token=token)
    if spec.kind == "model":
        info = api.model_info(spec.repo_id, revision=spec.revision)
    else:
        info = api.dataset_info(spec.repo_id, revision=spec.revision)
    return getattr(info, "sha", None)


def _download_snapshot(spec: ResourceSpec, target: Path, token: str | None) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface-hub before downloading") from exc

    path = snapshot_download(
        repo_id=spec.repo_id,
        repo_type=spec.kind,
        revision=spec.revision,
        local_dir=target,
        token=token,
    )
    return Path(path)


def _download_dataset(spec: ResourceSpec, target: Path, token: str | None, cache_dir: Path) -> Path:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before downloading benchmark data") from exc

    dataset = load_dataset(
        spec.repo_id,
        name=spec.config,
        split=spec.split,
        revision=spec.revision,
        token=token,
        cache_dir=str(cache_dir),
        trust_remote_code=True,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(target))
    return target


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(spec: ResourceSpec, target: Path) -> tuple[Path, str]:
    target.mkdir(parents=True, exist_ok=True)
    filename = spec.filename or Path(str(spec.url).split("?", 1)[0]).name or "resource.bin"
    output = target / filename
    temporary = output.with_suffix(output.suffix + ".part")
    request = urllib.request.Request(str(spec.url), headers={"User-Agent": "reproducibility-resource-fetcher/1.0"})
    try:
        with urllib.request.urlopen(request) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        digest = _file_digest(temporary)
        if spec.sha256 and digest.lower() != spec.sha256.lower():
            raise RuntimeError(f"Checksum mismatch for {spec.name}: expected {spec.sha256}, got {digest}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output, digest


def download_resources(
    resources: Iterable[ResourceSpec],
    output_root: str | Path,
    token: str | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> list[dict[str, Any]]:
    root = Path(output_root)
    token = token or os.getenv("HF_TOKEN")
    records: list[dict[str, Any]] = []

    for spec in resources:
        category = {"model": "models", "dataset": "datasets", "file": "files"}[spec.kind]
        target = root / category / _safe_name(spec.name)
        record = asdict(spec)
        record["path"] = str(target.resolve())

        if dry_run:
            record["status"] = "planned"
            records.append(record)
            continue

        _require_access(spec, token)
        present = target.exists() and (target.is_file() or any(target.iterdir()))
        if present and not force:
            record["status"] = "present"
            if spec.kind == "file":
                files = [item for item in target.iterdir() if item.is_file()]
                if len(files) == 1:
                    record["resolved_sha256"] = _file_digest(files[0])
                    record["path"] = str(files[0].resolve())
            else:
                record["resolved_revision"] = _repo_sha(spec, token)
            records.append(record)
            continue

        if force and target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        target.mkdir(parents=True, exist_ok=True)
        if spec.kind == "dataset" and spec.mode == "load_dataset":
            resolved = _download_dataset(spec, target, token, root / ".cache")
            record["resolved_revision"] = _repo_sha(spec, token)
        elif spec.kind == "file":
            resolved, digest = _download_file(spec, target)
            record["resolved_sha256"] = digest
        else:
            resolved = _download_snapshot(spec, target, token)
            record["resolved_revision"] = _repo_sha(spec, token)

        record["path"] = str(resolved.resolve())
        record["status"] = "downloaded"
        records.append(record)

    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
        lock_path = root / "resources.lock.json"
        merged: dict[tuple[str, str], dict[str, Any]] = {}
        if lock_path.exists():
            try:
                existing = json.loads(lock_path.read_text(encoding="utf-8"))
                for item in existing.get("resources", []):
                    if isinstance(item, dict) and "kind" in item and "name" in item:
                        merged[(str(item["kind"]), str(item["name"]))] = item
            except (json.JSONDecodeError, OSError):
                merged = {}
        for item in records:
            merged[(str(item["kind"]), str(item["name"]))] = item
        locked = [merged[key] for key in sorted(merged)]
        with lock_path.open("w", encoding="utf-8") as handle:
            json.dump({"resources": locked}, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return records


def format_plan(records: Iterable[dict[str, Any]]) -> str:
    lines = []
    for record in records:
        revision = record.get("revision") or "main"
        source = record.get("repo_id") or record.get("url")
        lines.append(f"{record['name']}: {record['kind']} {source}@{revision} [{record['status']}]")
    return "\n".join(lines)
