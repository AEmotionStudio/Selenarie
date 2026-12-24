"""Download one model file from Hugging Face and print where it is.

    <python> scripts/fetch.py <repo> <file> <revision> <sha256>

The version is always named, and the contents have to be the ones this studio was tested
with. A file that is already downloaded is not fetched again.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(repo: str, file: str, revision: str, expected: str) -> str:
    from huggingface_hub import hf_hub_download

    got = hf_hub_download(repo, file, revision=revision)
    if sha256(Path(got)) != expected:
        raise SystemExit(f"{file} from {repo} is not the file Selenarie was tested with, or it is damaged. Delete {Path(got).resolve()} and try again.")
    return got


def link(got: str | Path, target: Path) -> None:
    """Give a downloaded file its name, as a link that still works when the whole folder is moved."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    source, folder, models = Path(got).parent.resolve() / Path(got).name, target.parent.resolve(), (ROOT / "models").resolve()
    inside = source.is_relative_to(models) and folder.is_relative_to(models)
    target.symlink_to(os.path.relpath(source, folder) if inside else source)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    print(get(*sys.argv[1:]))
