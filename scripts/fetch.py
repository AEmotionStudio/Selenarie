"""Download one model file and print where it is.

    <python> scripts/fetch.py <repo> <file> <revision> <sha256>

It comes from our mirror, which stages/mirror.json lists by contents, and from the repository named here when
the mirror does not have it or cannot be used. Either way the contents have to be the ones this studio was tested
with. A file that is already downloaded, from either place, is not fetched again.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(repo: str, file: str, revision: str, expected: str) -> str:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    here = try_to_load_from_cache(repo, file, revision=revision)  # downloaded from its publisher before
    if isinstance(here, str) and sha256(Path(here)) == expected:
        return here
    mirror = json.loads((ROOT / "stages" / "mirror.json").read_text())
    copy = next((f["path"] for f in mirror["files"] if f["sha256"] == expected), None)
    if copy:
        try:
            got = hf_hub_download(mirror["repo"], copy, revision=mirror["revision"])
            if sha256(Path(got)) == expected:
                return got
            Path(got).resolve().unlink()
            reason = "the file arrived damaged"
        except Exception as error:  # gone or unreachable
            reason = (str(error).strip().splitlines() or [type(error).__name__])[0][:150]
        print(f"our mirror could not be used ({reason}); fetching {file} from {repo}", file=sys.stderr, flush=True)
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
