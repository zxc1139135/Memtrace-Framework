"""
scripts/download_datasets.py – Dataset Preparation.

Downloads and caches the datasets used in MemTrace experiments:
  - WikiMIA  (swj0419/WikiMIA)
  - MIMIR    (iamgroot/mimir)
  - BookMIA  (swj0419/BookMIA)
  - The Pile (EleutherAI/the_pile_deduplicated) – streaming only

Usage
-----
    python scripts/download_datasets.py --dataset wikimia --output_dir ./data/raw
    python scripts/download_datasets.py --dataset all     --output_dir ./data/raw
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def download_wikimia(cache_dir: str) -> None:
    from datasets import load_dataset
    logger.info("Downloading WikiMIA …")
    ds = load_dataset("swj0419/WikiMIA", cache_dir=cache_dir)
    logger.info(f"WikiMIA splits: {list(ds.keys())}")


def download_mimir(cache_dir: str) -> None:
    from datasets import load_dataset
    logger.info("Downloading MIMIR (arxiv domain) …")
    ds = load_dataset("iamgroot/mimir", "arxiv", cache_dir=cache_dir)
    logger.info(f"MIMIR splits: {list(ds.keys())}")


def download_bookmia(cache_dir: str) -> None:
    from datasets import load_dataset
    logger.info("Downloading BookMIA …")
    ds = load_dataset("swj0419/BookMIA", cache_dir=cache_dir)
    logger.info(f"BookMIA splits: {list(ds.keys())}")


def download_pile(cache_dir: str) -> None:
    # The Pile is large; we just verify the streaming API works
    from datasets import load_dataset
    logger.info("Verifying The Pile streaming access …")
    ds = load_dataset(
        "EleutherAI/the_pile_deduplicated",
        split="train",
        streaming=True,
        cache_dir=cache_dir,
    )
    row = next(iter(ds))
    logger.info(f"The Pile streaming OK. Sample keys: {list(row.keys())}")


DOWNLOADERS = {
    "wikimia": download_wikimia,
    "mimir": download_mimir,
    "bookmia": download_bookmia,
    "the_pile": download_pile,
}


def main(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    targets = list(DOWNLOADERS.keys()) if args.dataset == "all" else [args.dataset]

    for name in targets:
        try:
            DOWNLOADERS[name](args.output_dir)
        except Exception as e:
            logger.error(f"Failed to download {name}: {e}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemTrace dataset downloader")
    p.add_argument("--dataset", default="all",
                   choices=["all"] + list(DOWNLOADERS.keys()))
    p.add_argument("--output_dir", default="./data/raw")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
