from __future__ import annotations

import os
import shutil
from pathlib import Path

DEFAULT_STYLOGRAPH_REPO = "ros42/stylograph"
DEFAULT_STYLOGRAPH_FILENAME = "pytorch_model.pt"


def ensure_checkpoint(
    local_path: str | Path,
    *,
    hf_repo: str | None = None,
    hf_filename: str | None = None,
    force: bool = False,
) -> Path:
    """
    Resolve a local checkpoint path.

    If the file is missing and ``hf_repo`` (or ``STYLOGRAPH_HF_REPO``) is set,
    download weights from Hugging Face Hub into ``local_path``.
    """
    path = Path(local_path)
    repo = (hf_repo if hf_repo is not None else os.environ.get("STYLOGRAPH_HF_REPO", "")).strip()
    filename = (
        hf_filename
        if hf_filename is not None
        else os.environ.get("STYLOGRAPH_HF_FILENAME", DEFAULT_STYLOGRAPH_FILENAME)
    ).strip() or DEFAULT_STYLOGRAPH_FILENAME

    if path.is_file() and not force:
        return path

    if not repo:
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Place weights locally or set model.hf_repo / STYLOGRAPH_HF_REPO "
            f"(default public weights: {DEFAULT_STYLOGRAPH_REPO})."
        )

    from huggingface_hub import hf_hub_download

    path.parent.mkdir(parents=True, exist_ok=True)
    cached = Path(hf_hub_download(repo_id=repo, filename=filename))
    if cached.resolve() != path.resolve():
        shutil.copy2(cached, path)
    return path
