"""Download one model from stages/models.toml. Started by the page's Models window and by `studio models`.

    stages/core/.venv/bin/python scripts/get-model.py <model id>

Refuses a non-commercial model whose licence has not been accepted (models/accepted.json,
written by the two above). Files that are already in one of the ComfyUI model
folders are not fetched again, and a stopped download goes on where it was.
scripts/fetch.py does the downloading.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "stages")]
from fetch import get, link  # noqa: E402
from modelfiles import OWN as MODELS, find_model_path  # noqa: E402


def there(folder_and_name: str) -> bool:
    return find_model_path(*folder_and_name.split("/", 1)) is not None


def fetch(item: dict) -> None:
    name = Path(item["file"]).name
    other = item.get("instead_of")
    if there(f"{item['to']}/{name}") or other and all(there(o) for o in other):
        print(f"already there: {name}", flush=True)
        return
    print(f"{item['repo']}: {name}", flush=True)
    got = get(item["repo"], item["file"], item["revision"], item["sha256"])
    link(got, MODELS / item["to"] / name)  # only a dead link can be there: a file would have been found above


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    wanted = sys.argv[1]
    listed = {m["id"]: m for m in tomllib.loads((ROOT / "stages" / "models.toml").read_text())["model"]}
    if wanted not in listed:
        sys.exit(f"no model {wanted!r} in stages/models.toml")
    record = ROOT / "models" / "accepted.json"
    accepted = json.loads(record.read_text()).get("accepted", {}) if record.is_file() else {}
    missing = [m for m in (wanted, *listed[wanted].get("needs", []))
               if listed[m]["terms"] == "noncommercial" and accepted.get(m, {}).get("licence") != listed[m]["licence"]]
    if missing:
        sys.exit(f"the licence of {', '.join(listed[m]['title'] for m in missing)} has not been accepted; do that under Models in the page, or with `scripts/studio.sh models`")
    for item in listed[wanted].get("downloads", []):
        fetch(item)
    for command in listed[wanted].get("run", []):
        code = subprocess.call(shlex.split(command), cwd=ROOT)
        if code:
            sys.exit(f"{command} stopped with code {code}")


if __name__ == "__main__":
    main()
