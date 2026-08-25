from __future__ import annotations

import argparse
from pathlib import Path

from stylograph.hub import (
    DEFAULT_STYLOGRAPH_FILENAME,
    DEFAULT_STYLOGRAPH_REPO,
    ensure_checkpoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Stylograph weights from Hugging Face into the local checkpoints/ cache"
    )
    parser.add_argument(
        "--repo",
        default=DEFAULT_STYLOGRAPH_REPO,
        help=f"HF model repo (default: {DEFAULT_STYLOGRAPH_REPO})",
    )
    parser.add_argument(
        "--filename",
        default=DEFAULT_STYLOGRAPH_FILENAME,
        help=f"File inside the repo (default: {DEFAULT_STYLOGRAPH_FILENAME})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/best.pt"),
        help="Local destination path (default: checkpoints/best.pt)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the local file already exists",
    )
    args = parser.parse_args()

    path = ensure_checkpoint(
        args.output,
        hf_repo=args.repo,
        hf_filename=args.filename,
        force=args.force,
    )
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Checkpoint ready: {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
