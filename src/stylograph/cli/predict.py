from __future__ import annotations

import argparse
import json
from pathlib import Path

from stylograph.aggregation.bbox import BBox
from stylograph.hub import DEFAULT_STYLOGRAPH_FILENAME, DEFAULT_STYLOGRAPH_REPO
from stylograph.inference.predict import predict_and_aggregate


def _parse_bboxes(raw: str) -> list[BBox]:
    data = json.loads(raw)
    return [BBox(**item) for item in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stylograph inference on a page image")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best.pt"),
        help="Local checkpoint path (downloaded from HF if missing)",
    )
    parser.add_argument(
        "--hf-repo",
        default=DEFAULT_STYLOGRAPH_REPO,
        help=f"Hugging Face repo if local checkpoint is missing (default: {DEFAULT_STYLOGRAPH_REPO})",
    )
    parser.add_argument(
        "--hf-filename",
        default=DEFAULT_STYLOGRAPH_FILENAME,
        help=f"Filename inside the HF repo (default: {DEFAULT_STYLOGRAPH_FILENAME})",
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--bboxes",
        type=str,
        default="[]",
        help='JSON list, e.g. [{"x0":10,"y0":20,"x1":100,"y1":40}]',
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    bboxes = _parse_bboxes(args.bboxes)
    results = predict_and_aggregate(
        args.checkpoint,
        args.image,
        bboxes,
        device=args.device,
        hf_repo=args.hf_repo,
        hf_filename=args.hf_filename,
    )

    payload = [
        {
            "bbox": {"x0": r["bbox"].x0, "y0": r["bbox"].y0, "x1": r["bbox"].x1, "y1": r["bbox"].y1},
            "style_code": r["style_code"],
            "channels": r["channels"],
        }
        for r in results
    ]

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
