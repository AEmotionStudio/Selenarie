import pytest

import modelfiles


@pytest.fixture
def places(tmp_path, monkeypatch):
    """Our own folder and a ComfyUI's, both on the list."""
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    for base in (ours, theirs):
        (base / "vae").mkdir(parents=True)
    listed = tmp_path / "folders.txt"
    listed.write_text(f"# a note\n{ours}\n{theirs}\n")
    monkeypatch.setattr(modelfiles, "LIST", listed)
    monkeypatch.setattr(modelfiles, "OWN", ours)
    return ours, theirs


def test_ours_comes_first(places):
    for base in places:
        (base / "vae/a.safetensors").write_text("x")
    assert modelfiles.find_model_path("vae", "a.safetensors") == places[0] / "vae/a.safetensors"
    assert modelfiles.find_model_path("vae", "b.safetensors") is None


def test_a_file_may_sit_in_a_folder_of_its_own_or_in_a_linked_one(places, tmp_path):
    ours, theirs = places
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


def test_the_older_names_of_comfyui_count_too(places):
    (places[1] / "unet").mkdir()
    (places[1] / "unet/a.safetensors").write_text("x")
    assert modelfiles.need_model("splat", "diffusion_models", "a.safetensors", "Idol") == "a.safetensors"


def test_without_a_list_only_our_folder_is_searched(places, tmp_path, monkeypatch):
    monkeypatch.setattr(modelfiles, "LIST", tmp_path / "none.txt")
    assert modelfiles.bases() == [places[0]]


def test_a_missing_file_is_named(places):
    with pytest.raises(SystemExit, match="splat: a.safetensors was not found in any vae folder. It is part of Idol"):
        modelfiles.need_path("splat", "vae", "a.safetensors", "Idol")
