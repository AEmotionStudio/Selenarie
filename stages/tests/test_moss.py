"""MOSS-Image as Selenarie runs it, with small networks and made-up numbers: the real ones need a graphics card."""

import json
import weakref

import pytest
from conftest import load, made_up, wave
from PIL import Image

import mosslib

torch = pytest.importorskip("torch")
from native import moss, packed, words  # noqa: E402


def test_the_steps_are_comfyuis():
    # Made with ComfyUI 0.48.2: simple_scheduler(ModelSamplingDiscreteFlow(shift 5), 25 steps)
    levels = mosslib.sigmas()
    assert len(levels) == 26 and levels[0] == 1.0 and levels[-1] == 0.0
    assert levels[1] == pytest.approx(5 * 0.96 / (1 + 4 * 0.96)) and levels[24] == pytest.approx(5 * 0.04 / (1 + 4 * 0.04))


def test_the_solver_is_comfyuis():
    # Made with sample_er_sde of ComfyUI 0.48.2 in the same way; ours differed by less than a ten thousandth.
    x, dice = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(3)), torch.Generator().manual_seed(9)
    seen = []

    def clean(now, level):
        seen.append(level)
        return torch.tanh(now * 2) * (1 - level) + 0.3 * torch.sin(3 * now)

    out = mosslib.solve(clean, x, [1.0, 0.8, 0.5, 0.2], lambda: torch.randn(x.shape, generator=dice))
    assert out.flatten()[:4].tolist() == pytest.approx([-0.60459, -0.64689, 0.39098, -0.39658], abs=1e-4)
    assert seen == [pytest.approx(0.99998, abs=1e-5), 0.8, 0.5]
    assert mosslib.solve(lambda now, level: now * 0 + level, x, [0.5, 0.0], None).unique().tolist() == [0.5]


def test_the_networks_are_comfyuis(monkeypatch):
    # The numbers were made with ComfyUI 0.48.2's own classes, filled the same way; ours differed by less than a ten thousandth.
    for name, value in {"WIDTH": 256, "HEADS": 2, "INNER": 384, "READ": 64, "READ_INNER": 96}.items():
        monkeypatch.setattr(moss, name, value)
    with torch.inference_mode():
        draws, x, text = made_up(moss.Moss(8, 3)), wave(1, 8, 4, 6, k=0.7), wave(1, 7, 64, k=0.9)
        whole, less = draws(x, text, 0.9081), draws(x, text, 0.9081, (1,))
        assert whole.shape == x.shape
        assert whole.flatten()[:4].tolist() == pytest.approx([-1.81784, 0.21049, 2.16202, 4.05211], abs=1e-3)
        assert less.flatten()[:4].tolist() == pytest.approx([-1.83636, 0.18064, 2.13705, 4.03183], abs=1e-3)
        read = wave(50, 64, k=0.33)[torch.randint(0, 50, (1, 90), generator=torch.Generator().manual_seed(1))]
        for i in range(4):
            read = made_up(moss.ReaderLayer(i))(read)
        norm = moss.Norm(64)
        norm.load_state_dict({"weight": wave(64, k=0.2)})
        assert norm(read)[0, -1, :4].tolist() == pytest.approx([-0.03969, 0.17725, -1.17413, -0.87576], abs=1e-3)


def test_words_become_qwens_tokens():
    pytest.importorskip("tokenizers")
    cut = words.qwen35()
    # Made with transformers' Qwen2Tokenizer and ComfyUI's files, which agreed on 3010 texts but for accents on their own.
    assert cut.get_vocab_size() == 248077 and cut.token_to_id("<|im_start|>") == 248045
    assert cut.encode(mosslib.ASKED.format("a red fox, 42")).ids == [248045, 846, 198, 64, 2438, 37550, 11, 220, 19, 17, 248046, 198, 248045, 74455, 198, 248068, 198]
    assert len(cut.encode("हिन्दी").ids) < 4  # its vowel signs belong to the word
    for text in ("Ein Mädchen läuft", "狐狸 🦊", " two  spaces\n"):
        assert cut.decode(cut.encode(text).ids) == text


def test_turned_eight_bits_are_unpacked(tmp_path):
    from safetensors.torch import save_file

    plain = torch.randn(6, 512, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(packed.turned(packed.turned(plain)), plain, atol=1e-5)
    one = torch.zeros(1, 256)
    one[0, 1] = 1
    assert (packed.turned(one)[0, 8:16] * 16).tolist() == [1, 1, -1, 1, -1, -1, 1, -1]  # from the second row of comfy_kitchen's matrix
    stored = packed.turned(plain)
    scale = stored.abs().amax(1, keepdim=True) / 127
    about = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    note = torch.tensor(list(json.dumps(about).encode()), dtype=torch.uint8)
    save_file({"part.weight": (stored / scale).round().to(torch.int8), "part.weight_scale": scale, "part.comfy_quant": note}, tmp_path / "a.safetensors")
    x = torch.randn(3, 4, 512, generator=torch.Generator().manual_seed(2))
    for dtype in (torch.bfloat16, torch.float16, torch.float32):  # the first is what draws; it multiplies in another way
        file = packed.File("concept", tmp_path / "a.safetensors", "cpu", dtype)
        layer = file.part(lambda: torch.nn.ModuleDict({"part": torch.nn.Linear(512, 6, bias=False)}))["part"]
        assert layer.weight.dtype == torch.int8
        assert (layer(x.to(dtype)).float() - x @ plain.T).std() < 0.02 * (x @ plain.T).std()
    assert torch.allclose(file.rows("part", [4, 0, 4]), plain[[4, 0, 4]], atol=0.05)


def test_only_a_layer_at_a_time_is_read(tmp_path, monkeypatch):
    """The whole way from words to a picture, with files of the right names and small networks."""
    pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    for name, value in {"WIDTH": 256, "HEADS": 2, "INNER": 64, "READ": 64, "READ_INNER": 96, "READ_LAYERS": 4}.items():
        monkeypatch.setattr(moss, name, value)
    whole = moss.Moss
    monkeypatch.setattr(moss, "Moss", lambda: whole(128, 24))
    parts = {f"model.language_model.layers.{i}.{k}": v for i in range(4) for k, v in made_up(moss.ReaderLayer(i)).state_dict().items()}
    save_file({**parts, "model.language_model.norm.weight": torch.zeros(64), "model.language_model.embed_tokens.weight": wave(248320, 64, k=0.33)}, tmp_path / "clip")
    small = {k: v * 0.1 for k, v in made_up(whole(128, 24)).state_dict().items()}
    save_file(small, tmp_path / "unet")
    monkeypatch.setattr(mosslib.picturelib, "vae", lambda *_: lambda now: now[:, :3])
    heard, left_out, alive, together, part = [], [], weakref.WeakSet(), [], packed.File.part

    def counted(self, *how):
        made = part(self, *how)
        alive.add(made)
        together.append(len(alive))
        return made

    monkeypatch.setattr(packed.File, "part", counted)
    draw = mosslib.Moss("concept", ["an owl"], {key: tmp_path / key for key in ("clip", "unet", "vae")}, lambda word, share: heard.append(share), "cpu")
    assert set(draw.read) == {"an owl", mosslib.FAULTS}
    assert together == [1] * 6  # four layers, the norm and the network that draws
    inside = draw.network.forward

    def forward(now, text, level, without=()):
        left_out.append(without)
        return inside(now, text, level, without)

    monkeypatch.setattr(draw.network, "forward", forward)
    one = draw("an owl", 7, 64, lambda word, share: heard.append(1 + share))
    assert one.size == (4, 4) and heard == sorted(heard)
    # Faults are drawn without layer 22 in the first half: 13 of the 25 steps begin there.
    assert left_out[::2] == [()] * 25 and left_out[1::2] == [(22,)] * 13 + [()] * 12
    draw("an owl", 7, 64, last=True)
    assert draw.network is None


def test_the_picture_is_pushed_away_from_the_faults(monkeypatch):
    draw = object.__new__(mosslib.Moss)
    draw.stage_name, draw.device, draw.read = "concept", "cpu", {"an owl": 3.0, mosslib.FAULTS: 1.0}
    draw.network, draw.decoder = lambda now, text, level, without=(): now * 0 + text, lambda now: now

    def solve(clean, now, levels, noise):
        assert torch.allclose(clean(now, 0.5), now - 0.5 * 6.0)  # 1 + (3 - 1) * 2.5
        return torch.stack([now, noise(), noise()])

    monkeypatch.setattr(mosslib, "solve", solve)
    monkeypatch.setattr(mosslib.picturelib, "picture", lambda made: made)
    dice = torch.Generator().manual_seed(7)
    first, second = (torch.randn(1, 128, 4, 4, generator=dice) for _ in range(2))
    assert torch.equal(draw("an owl", 7, 64), torch.stack([first, first, second]))


def test_a_description_becomes_a_picture(tmp_path, monkeypatch):
    class Fake:
        def __init__(self, stage_name, texts, where, report):
            assert texts[0].startswith("an owl. ")

        def __call__(self, text, seed, size, report, last):
            assert (seed, size, last) == (3, 512, True)
            return Image.new("RGB", (size, size), "red")

    concept = load("concept")
    monkeypatch.setattr(mosslib, "Moss", Fake)
    monkeypatch.setattr(mosslib, "files", lambda _: {"unet": tmp_path / "moss.safetensors"})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    (tmp_path / "concept").mkdir()
    (tmp_path / "concept/params.json").write_text(json.dumps({"enabled": True, "prompt": "an owl", "model": "moss-image", "resolution": 512, "seed": 3}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    concept.main()
    made = json.loads((tmp_path / "concept/result.json").read_text())
    assert Image.open(tmp_path / made["outputs"]["image"]).size == (512, 512)
    assert made["metrics"]["model"] == "moss-image" and made["metrics"]["models"] == {"unet": "moss.safetensors"}
