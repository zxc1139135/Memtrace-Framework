from pathlib import Path

import pytest

from astramia.resources import ResourceSpec, download_resources, load_manifest, select_resources


def test_manifest_loads_models_datasets_and_files(tmp_path: Path) -> None:
    path = tmp_path / "resources.yaml"
    path.write_text(
        "models:\n  tiny:\n    repo_id: org/model\n"
        "datasets:\n  data:\n    repo_id: org/data\n    mode: load_dataset\n"
        "files:\n  archive:\n    url: https://example.invalid/archive.zip\n",
        encoding="utf-8",
    )
    resources = load_manifest(path)
    assert [(item.name, item.kind) for item in resources] == [
        ("tiny", "model"),
        ("data", "dataset"),
        ("archive", "file"),
    ]


def test_select_resources_checks_unknown_names() -> None:
    resources = [ResourceSpec(name="one", kind="model", repo_id="org/model")]
    assert select_resources(resources, names=["one"])[0].name == "one"
    with pytest.raises(KeyError):
        select_resources(resources, names=["missing"])


def test_file_resource_requires_url() -> None:
    with pytest.raises(ValueError):
        ResourceSpec.from_mapping("bad", "file", {})


def test_optional_resources_are_explicit():
    resources = [
        ResourceSpec(name="required", kind="model", repo_id="org/required"),
        ResourceSpec(name="optional", kind="model", repo_id="org/optional", required=False),
    ]
    assert [item.name for item in select_resources(resources)] == ["required"]
    assert [item.name for item in select_resources(resources, include_optional=True)] == ["required", "optional"]
    assert [item.name for item in select_resources(resources, names=["optional"])] == ["optional"]


def test_resource_lock_merges_separate_fetches(tmp_path: Path):
    first_source = tmp_path / "first.bin"
    second_source = tmp_path / "second.bin"
    first_source.write_bytes(b"first")
    second_source.write_bytes(b"second")
    output = tmp_path / "artifacts"
    download_resources([ResourceSpec(name="first", kind="file", url=first_source.as_uri())], output)
    download_resources([ResourceSpec(name="second", kind="file", url=second_source.as_uri())], output)
    import json
    lock = json.loads((output / "resources.lock.json").read_text(encoding="utf-8"))
    assert {item["name"] for item in lock["resources"]} == {"first", "second"}
