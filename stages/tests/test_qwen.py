"""Qwen-Image 2.1 as Selenarie runs it, with small networks and made-up numbers: the real ones need a graphics card."""

import json

import pytest
from conftest import load, made_up, wave
from PIL import Image

import picturelib
import qwenlib

torch = pytest.importorskip("torch")
from native import flux2, qwen  # noqa: E402


@pytest.fixture
def small(monkeypatch):
    for name, value in {"WIDTH": 256, "HEADS": 2, "INNER": 768, "BLOCKS": 2, "READ": 64, "READ_INNER": 96, "READ_LAYERS": 2}.items():
        monkeypatch.setattr(qwen, name, value)


def test_the_networks_are_comfyuis(small, monkeypatch):
    # The numbers were made with ComfyUI 0.48.2's own classes, filled the same way; ours differed by less than a ten thousandth.
    with torch.inference_mode():
        network, text = made_up(qwen.Qwen()), wave(1, 20, 64, k=0.9)
        words = network.words(text)
        other = network.words(torch.cat([text[:, :12], -text[:, 12:]], dim=1))
        for one, two in zip(words[1], other[1]):
            assert torch.allclose(one[:, :, :12], two[:, :, :12], atol=1e-5) and not torch.allclose(one[:, :, 12:], two[:, :, 12:], atol=1e-2), "a word knows only those before it"
        for size, first in ((8, 6), [-1.26784, -1.26547, -1.25355, 1.27852]), ((5, 7), [1.30946, 1.2862, 1.28478, 1.30011]):
            for at_once in (1024, 10):
                monkeypatch.setattr(qwen, "AT_ONCE", at_once)
                way = network(wave(1, 64, *size, k=0.7), words, 0.7)
                assert way.shape == (1, 64, *size) and way.flatten()[:4].tolist() == pytest.approx(first, abs=1e-3)
        ids = torch.randint(0, 50, (1, 150), generator=torch.Generator().manual_seed(1))
        x, mask = wave(50, 64, k=0.33)[ids], torch.ones(150, 150, dtype=torch.bool).tril()
        for _ in range(2):
            x = made_up(flux2.ReaderLayer(64, 96))(x, *flux2.reader_places(150, qwen.READ_THETA, x), mask)
        assert x[0, -1, :4].tolist() == pytest.approx([-0.99095, -0.612, -0.26331, -0.0469], abs=1e-3)


def test_the_network_is_told_where_and_how_much_noise(small, monkeypatch):
    spots, levels = [], []
    places, waves = qwen.places, qwen.level_waves
    monkeypatch.setattr(qwen, "places", lambda ids, *rest: (spots.append(ids), places(ids, *rest))[1])
    monkeypatch.setattr(qwen, "level_waves", lambda level, device: (levels.append(level), waves(level, device))[1])
    with torch.inference_mode():
        network = made_up(qwen.Qwen()).to(torch.bfloat16)
        network(wave(1, 64, 5, 8, k=0.7), network.words(wave(1, 20, 64, k=0.9)), 0.978453)
    assert spots[0][[0, 7]].tolist() == [[0, 0, 0], [7, 7, 7]]
    assert spots[1][[0, 1, 8, -1]].tolist() == [[20, -3, -4], [20, -3, -3], [20, -2, -4], [20, 1, 3]], "after the words, the middle at 0"
    assert levels == [0, 0.98046875], "rounded twice, as in training: 978.453 -> 980, and 0.98 -> this"


def test_the_picture_is_comfyuis(monkeypatch):
    # Made in the same way. In 64 bits the two agreed to ten places.
    decoder = made_up(qwen.Decoder(4)).double()
    with torch.inference_mode():
        whole = decoder(wave(1, 64, 6, 4, k=0.3).double())
        assert whole.shape == (1, 3, 96, 64) and whole.flatten()[:4].tolist() == pytest.approx([13.96475, 11.3957, -2.87731, -4.73754], abs=1e-3)
        monkeypatch.setattr(qwen, "STRIP", 2000)
        assert torch.allclose(decoder(wave(1, 64, 6, 4, k=0.3).double()), whole, atol=1e-8), "in strips it is the same"


def test_numbers_become_colours():
    made = torch.tensor([[[-1.0, 0.0]], [[1.0, 3.0]], [[-5.0, 0.5]]])[None]  # red, green and blue of one row
    picture = picturelib.picture(made)
    assert picture.size == (2, 1) and [picture.getpixel((x, 0)) for x in (0, 1)] == [(0, 255, 0), (128, 255, 191)]


@pytest.fixture
def where(small, monkeypatch, tmp_path):
    """Files of the right names with small networks in them, and the place for time that the file of the VAE has."""
    pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    decoder = qwen.Decoder
    monkeypatch.setattr(qwen, "Decoder", lambda: decoder(4))
    layers = {f"model.layers.{i}.{k}": v.clone() for i in range(2) for k, v in made_up(flux2.ReaderLayer(64, 96)).state_dict().items()}
    layers = {k: v * 0.5 if k.startswith("model.layers.1.") else v for k, v in layers.items()}  # no two alike
    save_file({"model.embed_tokens.weight": wave(151936, 64, k=0.33), **layers}, tmp_path / "clip")
    save_file({k: v.clone() for k, v in made_up(qwen.Qwen()).state_dict().items()}, tmp_path / "unet")
    timed = {k: v.unsqueeze(2) if v.dim() == 4 and ".middle.1." not in k else v.unsqueeze(1) if k.endswith("gamma") and ".middle.1." not in k else v
             for k, v in made_up(decoder(4)).state_dict().items()}
    save_file({**{k: v.contiguous() for k, v in timed.items()}, "encoder.conv1.bias": torch.ones(3)}, tmp_path / "vae")
    return {key: tmp_path / key for key in qwenlib.FILES}


def test_the_whole_way(where, monkeypatch):
    seen, told, shown = [], [], []
    painter = qwenlib.Qwen("concept", ["an owl", "a fox"], where, device="cpu")
    forward, kept = painter.network.forward, dict(painter.words)

    def watched(now, words, level):
        seen.append((level, now.clone(), words))
        return forward(now, words, level) * 0 + 1

    monkeypatch.setattr(painter.network, "forward", watched)
    decode = painter.decoder.forward
    monkeypatch.setattr(painter.decoder, "forward", lambda x: (shown.append(x), decode(x))[1])
    picture = painter("a fox", 7, 64, lambda word, share: told.append(share), last=True)
    assert picture.size == (64, 64) and picture.mode == "RGB" and told == sorted(told)
    noise = torch.randn(1, 64, 4, 4, generator=torch.Generator().manual_seed(7))
    assert [level for level, *_ in seen] == [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568] and torch.equal(seen[0][1], noise)
    assert torch.allclose(shown[0], noise - 1, atol=1e-5), "from all noise to none, along the way the network says"
    assert all(words is kept["a fox"] for *_, words in seen) and painter.network is None
    # What the task says of itself is read but not passed on: im_start, user, line end, a, fox, im_end, line end, im_start, assistant, line end.
    assert [words[0][0].shape[2] for words in kept.values()] == [10, 10]


def test_the_task_is_read_first(where, monkeypatch):
    """The words that are passed on were read after the task, each knowing only those before it."""
    heard = []
    words = qwen.Qwen.words
    monkeypatch.setattr(qwen.Qwen, "words", lambda self, text: (heard.append(text), words(self, text))[1])
    qwenlib.Qwen("concept", ["a fox", "a fox sleeps"], where, device="cpu")
    assert torch.allclose(heard[0][:, :5], heard[1][:, :5], atol=1e-5) and not torch.allclose(heard[0][:, 5:7], heard[1][:, 5:7], atol=1e-2)
    monkeypatch.setattr(qwenlib, "TASK", "<|im_start|>system\nSing.<|im_end|>\n")
    qwenlib.Qwen("concept", ["a fox"], where, device="cpu")
    # How it was when the real reader agreed with ComfyUI's to 0.03 %.
    assert heard[0][0, 0, :4].tolist() == pytest.approx([-0.16081, 0.05044, 0.21968, 0.58652], abs=1e-3)
    assert heard[0][0, -1, :4].tolist() == pytest.approx([-0.25433, -0.30157, -0.47483, -0.79653], abs=1e-3)
    assert heard[2].shape == heard[0].shape and not torch.allclose(heard[2], heard[0], atol=1e-2)


def test_a_wrong_file_is_named(where):
    where["vae"].write_bytes(b"nothing")
    with pytest.raises(SystemExit, match="vae is not the file this model needs"):
        qwenlib.Qwen("concept", ["a fox"], where, device="cpu")


def test_large_pictures_and_long_descriptions_ask_for_more():
    pytest.importorskip("tokenizers")
    assert qwenlib.needs(512) < qwenlib.needs(1024) < qwenlib.needs(2048) < 12000
    assert qwenlib.needs(1024, "एक सुंदर लोमड़ी " * 100) > qwenlib.needs(1024, "a beautiful fox " * 100) > qwenlib.needs(1024) + 100


def test_a_description_becomes_a_picture(tmp_path, monkeypatch):
    class Fake:
        def __init__(self, stage_name, texts, where, report):
            assert texts[0].startswith("an owl. ")

        def __call__(self, text, seed, size, report, last):
            assert (seed, size, last) == (3, 512, True)
            return Image.new("RGB", (size, size), "red")

    concept = load("concept")
    monkeypatch.setattr(qwenlib, "Qwen", Fake)
    monkeypatch.setattr(qwenlib, "files", lambda _: {"unet": tmp_path / "qwen.safetensors"})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    (tmp_path / "concept").mkdir()
    (tmp_path / "concept/params.json").write_text(json.dumps({"enabled": True, "prompt": "an owl", "model": "qwen-image", "resolution": 512, "seed": 3}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    concept.main()
    made = json.loads((tmp_path / "concept/result.json").read_text())
    assert Image.open(tmp_path / made["outputs"]["image"]).size == (512, 512)
    assert made["metrics"]["model"] == "qwen-image" and made["metrics"]["models"] == {"unet": "qwen.safetensors"}
