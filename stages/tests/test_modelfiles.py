import tomllib

import pytest

import modelfiles


@pytest.fixture
def two(tmp_path, monkeypatch):
    """Our own folder, and a ComfyUI's that is on the list."""
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    for base in (ours, theirs):
        (base / "vae").mkdir(parents=True)
    listed = tmp_path / "folders.txt"
    listed.write_text(f"# a note\nloras: {theirs}/vae\nvae: {theirs}/vae\ndiffusion_models: {theirs}/unet: old\n")
    monkeypatch.setattr(modelfiles, "LIST", listed)
    monkeypatch.setattr(modelfiles, "OWN", ours)
    return ours, theirs


def test_ours_comes_first(two):
    for base in two:
        (base / "vae/a.safetensors").write_text("x")
    assert modelfiles.find_model_path("vae", "a.safetensors") == two[0] / "vae/a.safetensors"
    assert modelfiles.find_model_path("vae", "b.safetensors") is None


def test_a_file_may_sit_in_a_folder_of_its_own_or_in_a_linked_one(two, tmp_path):
    ours, theirs = two
    (theirs / "vae/mine").mkdir()
    (theirs / "vae/mine/a.safetensors").write_text("x")
    assert modelfiles.find_model("vae", "a.safetensors") == "mine/a.safetensors"
    elsewhere = tmp_path / "other disk"
    elsewhere.mkdir()
    (elsewhere / "b.safetensors").write_text("x")
    (theirs / "vae/linked").symlink_to(elsewhere)
    (theirs / "vae/round").symlink_to(theirs / "vae")  # a link to a folder above must not go on for ever
    assert modelfiles.find_model("vae", "b.safetensors") == "linked/b.safetensors"
    assert modelfiles.find_model("vae", "c.safetensors") is None


def test_each_kind_has_folders_of_its_own(two):
    ours, theirs = two
    assert modelfiles.places("vae") == [ours / "vae", theirs / "vae"]
    assert modelfiles.places("diffusion_models") == [ours / "diffusion_models", theirs / "unet: old"]
    assert modelfiles.places("text_encoders") == [ours / "text_encoders"]


def test_without_a_list_only_our_folder_is_searched(two, tmp_path, monkeypatch):
    monkeypatch.setattr(modelfiles, "LIST", tmp_path / "none.txt")
    assert modelfiles.places("vae") == [two[0] / "vae"]


def test_a_file_is_found_under_its_other_name(two):
    folder = two[0] / "clip_vision"
    folder.mkdir()
    (folder / "dino_v3_vit_h_bf16.safetensors").write_text("x")
    assert modelfiles.find_model("clip_vision", "dino_v3_vit_h.safetensors") == "dino_v3_vit_h_bf16.safetensors"
    (folder / "dino_v3_vit_h.safetensors").write_text("x")
    assert modelfiles.find_model("clip_vision", "dino_v3_vit_h.safetensors") == "dino_v3_vit_h.safetensors"


def test_the_list_of_models_and_the_search_agree():
    listed = tomllib.loads((modelfiles.ROOT / "stages/models.toml").read_text())["model"]
    entries = [entry for model in listed for entry in model.get("files", [])]
    items = [item.strip() for entry in entries for way in entry.split(" | ") for item in way.split(" + ")]
    assert {item.removeprefix("comfy:").rsplit("/", 1)[0] for item in items if item.startswith("comfy:")} <= set(modelfiles.KINDS)
    for name, others in modelfiles.OTHER_NAMES.items():
        named = [entry for entry in entries if entry.startswith("comfy:") and f"/{name}" in entry]
        assert named and all(f"/{other}" in entry for entry in named for other in others)


def test_a_missing_file_is_named(two):
    with pytest.raises(SystemExit, match="splat: a.safetensors was not found in any vae folder. It is part of Idol"):
        modelfiles.need_path("splat", "vae", "a.safetensors", "Idol")
