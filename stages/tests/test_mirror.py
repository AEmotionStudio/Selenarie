"""Downloads come from our mirror first (stages/mirror.json), and from the publisher when that fails."""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GOOD, SUM = b"the right file", hashlib.sha256(b"the right file").hexdigest()
OURS, THEIRS = "https://huggingface.co/us/mirror/resolve/abc/a/b.bin", "https://publisher/b.bin"


def listed() -> list[dict]:
    return json.loads((ROOT / "stages" / "mirror.json").read_text())["files"]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_model_file_is_in_the_mirror():
    """But for SMPL-X and FLAME (people, face), and a file a ComfyUI may have (sharp)."""
    ours = {f["sha256"] for f in listed()}
    elsewhere = {"people.sh": 14, "face.sh": 2, "sharp.sh": 1}
    for path in (ROOT / "scripts" / "setup").glob("*.sh"):
        missing = set(re.findall(r"\b[0-9a-f]{64}\b", path.read_text())) - ours
        assert len(missing) == elsewhere.get(path.name, 0), f"{path.name}: {missing}"
    for model in tomllib.loads((ROOT / "stages" / "models.toml").read_text())["model"]:
        assert {d["sha256"] for d in model.get("downloads", [])} <= ours, model["id"]


def test_what_may_not_be_passed_on_is_not_in_the_mirror():
    kept = {Path(name).name for *_, names in script("make-mirror").ARCHIVE for name in names}
    assert not kept & {Path(f["path"]).name for f in listed()}


def shell(folder: Path, ours: bytes | None, theirs: bytes | None, start: bytes = b""):
    """`get` from scripts/common.sh with a curl that serves these two; returns its outcome and the addresses it asked."""
    (folder / "stages").mkdir()
    entry = json.dumps({"sha256": SUM, "size": 14, "path": "a/b.bin"})
    (folder / "stages/mirror.json").write_text(f'{{\n"repo": "us/mirror",\n"revision": "abc",\n"files": [\n{entry}\n]\n}}\n')
    for name, content in (("ours", ours), ("theirs", theirs), ("out.part", start or None)):
        if content is not None:
            (folder / name).write_bytes(content)
    common = (ROOT / "scripts/common.sh").read_text().replace('source "$ROOT/scripts/programs.sh"', "")
    done = subprocess.run(["bash", "-c", f"""set -euo pipefail
ROOT=$PWD
{common}
curl() {{ # goes on after what is there, like the real one
  local to from=${{*: -1}} source=theirs have=0
  while [ $# -gt 1 ]; do if [ "$1" = -o ]; then to=$2; fi; shift; done
  echo "$from" >> asked
  case $from in *us/mirror*) source=ours ;; esac
  if [ ! -e "$source" ]; then return 22; fi
  if [ -e "$to" ]; then have=$(stat -c %s "$to"); fi
  tail -c "+$((have + 1))" "$source" >> "$to"
}}
get {SUM} {THEIRS} out"""], cwd=folder, capture_output=True, text=True)
    return done, (folder / "asked").read_text().split() if (folder / "asked").exists() else []


@pytest.mark.parametrize("ours, theirs, start, asked", [
    (GOOD, None, b"", [OURS]),
    (None, GOOD, b"", [OURS, THEIRS]),
    (b"something else", GOOD, b"", [OURS, THEIRS]),
    (GOOD, None, GOOD[:5], [OURS]),
    (None, GOOD, GOOD[:5], [OURS, THEIRS]),
    (None, None, GOOD, []),
])
def test_the_setups_take_the_mirror_first(tmp_path, ours, theirs, start, asked):
    done, tried = shell(tmp_path, ours, theirs, start)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out").read_bytes() == GOOD and tried == asked and not (tmp_path / "out.part").exists()


@pytest.mark.parametrize("theirs", [None, b"something else"])
def test_a_wrong_or_missing_file_stops_a_setup(tmp_path, theirs):
    done, _ = shell(tmp_path, None, theirs)
    assert done.returncode != 0 and THEIRS in done.stderr and not (tmp_path / "out").exists()


@pytest.mark.parametrize("ours, cached, asked", [(GOOD, False, ["us"]), (None, False, ["us", "them"]), (b"other", False, ["us", "them"]), (GOOD, True, [])])
def test_the_page_takes_the_mirror_first(tmp_path, monkeypatch, ours, cached, asked):
    fetch, tried = script("fetch"), []
    (tmp_path / "stages").mkdir()
    (tmp_path / "stages/mirror.json").write_text(json.dumps({"repo": "us", "revision": "abc", "files": [{"sha256": SUM, "size": 14, "path": "a/b.bin"}]}))
    monkeypatch.setattr(fetch, "ROOT", tmp_path)

    def download(repo, file, revision):
        tried.append(repo)
        content = ours if repo == "us" else GOOD
        if content is None:
            raise OSError("not there")
        (tmp_path / repo).write_bytes(content)
        return str(tmp_path / repo)

    (tmp_path / "before").write_bytes(GOOD)
    hub = types.SimpleNamespace(hf_hub_download=download, try_to_load_from_cache=lambda *_, **__: str(tmp_path / "before") if cached else None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert Path(fetch.get("them", "b.bin", "v1", SUM)).read_bytes() == GOOD
    assert tried == asked
