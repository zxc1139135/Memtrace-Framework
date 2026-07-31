#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from astramia.resources import download_resources, format_plan, load_manifest, select_resources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download paper experiment resources")
    parser.add_argument("--manifest", default="configs/resources.yaml")
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--name", action="append", default=[])
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--datasets", action="store_true")
    parser.add_argument("--token", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--include-optional", action="store_true", help="Include resources marked required: false when no --name filter is used")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    kinds = []
    if args.models:
        kinds.append("model")
    if args.datasets:
        kinds.append("dataset")
    resources = select_resources(load_manifest(args.manifest), args.name, kinds, include_optional=args.include_optional)
    records = download_resources(
        resources,
        output_root=Path(args.output),
        token=args.token,
        dry_run=args.dry_run,
        force=args.force,
    )
    print(format_plan(records))


if __name__ == "__main__":
    main()
