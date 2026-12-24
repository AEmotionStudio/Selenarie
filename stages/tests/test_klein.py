"""FLUX.2 klein as Selenarie runs it, with small networks and made-up numbers: the real ones need a graphics card."""

import json
import math

import pytest
from conftest import load
from PIL import Image

import kleinlib

torch = pytest.importorskip("torch")
from native import flux2, packed, triposplat  # noqa: E402


def test_the_steps_are_comfyuis():
    # Made with ComfyUI 0.48.2: Flux2Scheduler(4 steps, 1024 x 1024)
    assert kleinlib.sigmas(1024) == pytest.approx([1.0, 0.9674, 0.9081, 0.7672, 0.0], abs=1e-4)
    assert kleinlib.sigmas(2048)[1] > kleinlib.sigmas(1024)[1] > kleinlib.sigmas(512)[1]


def test_four_bits_are_unpacked():
    """Each number of the file is put where NVIDIA's order wants it, and has to come back at its place."""
    rows, columns = 256, 128  # two tiles down and two across
    codes = (torch.arange(rows * columns) * 7 % 16).reshape(rows, columns)
    scales = 2.0 ** (torch.arange(rows * columns // 16) % 9 - 4).reshape(rows, columns // 16)
    stored = torch.empty_like(scales).flatten()
    for r in range(rows):
        for c in range(columns // 16):
            tile = r // 128 * (columns // 64) + c // 4
            stored[tile * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4] = scales[r, c]
    two = (codes[:, ::2] * 16 + codes[:, 1::2]).to(torch.uint8)
    layer = packed.Packed(packed.NVFP4, two, torch.tensor(0.5), stored.reshape(rows, -1).to(torch.float8_e4m3fn))
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    wanted = values[codes] * scales.repeat_interleave(16, dim=1)
    assert torch.equal(layer.unpacked(torch.float32), wanted) and torch.equal(layer.unpacked(torch.bfloat16).float(), wanted)
    x = torch.randn(3, columns, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(layer(x), x @ wanted.T * 0.5, rtol=1e-4, atol=1e-3)


class Two(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.one, self.two = flux2.linear(4, 2), flux2.linear(2, 3)


def saved(path, listed: bool, kind=packed.FP8, **more):
    from safetensors.torch import save_file

    tensors = {"one.weight": torch.tensor([[1.0, 2, -3, 4], [0.5, 0, 1, 8]]).to(torch.float8_e4m3fn), "one.weight_scale": torch.tensor(0.25),
               "two.weight": torch.ones(3, 2, dtype=torch.bfloat16), "other.weight": torch.ones(1), **more}
    about = {"format": kind}
    if not listed:
        tensors["one.comfy_quant"] = torch.tensor(list(json.dumps(about).encode()), dtype=torch.uint8)
    save_file(tensors, path, {"_quantization_metadata": json.dumps({"layers": {"one": about}})} if listed else None)
    return path


@pytest.mark.parametrize("listed", [True, False])
def test_a_packed_file_is_read(tmp_path, listed):
    network = packed.load("concept", Two, saved(tmp_path / "a.safetensors", listed), "cpu", torch.float32)
    assert isinstance(network.one, packed.Packed) and network.one.weight.dtype == torch.float8_e4m3fn
    assert network.one(torch.eye(4)).T.tolist() == [[0.25, 0.5, -0.75, 1.0], [0.125, 0, 0.25, 2.0]]
    assert network.two.weight.dtype == torch.float32


def test_a_file_that_does_not_fit_is_named(tmp_path):
    (tmp_path / "broken.safetensors").write_bytes(b"not a model")
    saved(tmp_path / "kind.safetensors", True, "int8")
    saved(tmp_path / "shape.safetensors", True, **{"one.weight": torch.ones(2, 5).to(torch.float8_e4m3fn)})
    saved(tmp_path / "plain.safetensors", True, **{"two.weight": torch.ones(3, 5)})
    for name in ("broken", "kind", "shape", "plain", "missing"):
        with pytest.raises(SystemExit, match=f"concept: .*{name}.safetensors is not the file this model needs"):
            packed.load("concept", Two, tmp_path / f"{name}.safetensors", "cpu", torch.float32)

    class Three(Two):
        def __init__(self):
            super().__init__()
            self.three = flux2.linear(1, 1)

    with pytest.raises(SystemExit, match="three.weight"):
        packed.load("concept", Three, saved(tmp_path / "less.safetensors", True), "cpu", torch.float32)


def test_words_become_qwens_tokens():
    pytest.importorskip("tokenizers")
    cut = flux2.tokenizer(kleinlib.MERGES)
    # Made with transformers' Qwen2Tokenizer and ComfyUI's files, which agreed on 3010 texts.
    assert cut.get_vocab_size() == 151669 and cut.token_to_id("<|endoftext|>") == kleinlib.FILL
    assert cut.encode(kleinlib.ASKED.format("a red fox, 42")).ids == [151644, 872, 198, 64, 2518, 38835, 11, 220, 19, 17, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
    for text in ("Ein Mädchen läuft", "狐狸 🦊", " two  spaces\n"):
        assert cut.decode(cut.encode(text).ids) == text


def made_up(network):
    """The same numbers for the same names, on every computer."""
    out = {}
    for i, (name, value) in enumerate(sorted(network.state_dict().items())):
        wave = torch.sin(torch.arange(value.numel(), dtype=torch.float64) * (1.7 + i * 0.01) + i).float().reshape(value.shape)
        out[name] = wave + 1 if value.dim() == 1 else wave * (3.5 / math.sqrt(value.shape[-1]))
    network.load_state_dict(out)
    return network


def wave(*shape, k):
    return torch.sin(torch.arange(math.prod(shape)) * k).reshape(shape)


def test_the_networks_are_comfyuis(monkeypatch):
    # The numbers were made with ComfyUI 0.48.2's own classes, filled the same way; ours differed by less than a ten thousandth.
    for name, value in {"WIDTH": 256, "HEADS": 2, "READ": 32, "READ_AT": (1, 2, 3)}.items():
        monkeypatch.setattr(flux2, name, value)
    with torch.inference_mode():
        draws, x, text = made_up(flux2.Klein(8, 2, 2)), wave(1, 8, 4, 4, k=0.7), wave(1, 7, 96, k=0.9)
        alone, after = draws([x], text, 0.9081), draws([x, wave(1, 8, 4, 6, k=0.3)], text, 0.9081)
        assert alone.shape == x.shape
        assert alone.flatten()[:4].tolist() == pytest.approx([-0.00386, -0.12055, -0.29184, -0.26385], abs=1e-4)
        assert after.flatten()[:4].tolist() == pytest.approx([-0.00397, -0.12184, -0.29162, -0.26844], abs=1e-4)
        reads = made_up(flux2.Reader(words=50))
        thoughts = reads(torch.tensor([[5, 7, 9, 11, 3, 3, 3]]), 4)
        assert thoughts.shape == (1, 7, 96)
        assert thoughts[0, -1, :4].tolist() == pytest.approx([-1.5123, -0.60812, -0.96023, -1.30907], abs=1e-3)


def test_strips_change_nothing(monkeypatch):
    conv = torch.nn.Conv2d(3, 5, 3, 1, 1)
    x = torch.randn(1, 3, 13, 6)
    with torch.inference_mode():
        for pixels in (1, 24, 78, 1000):
            monkeypatch.setattr(flux2, "STRIP", pixels)
            assert torch.allclose(flux2.in_strips(conv, x), conv(x), atol=1e-6)


def test_both_ways_to_name_the_picture_maker_are_known():
    with torch.device("meta"):
        ours = flux2.Decoder().state_dict()
    levels = {f"decoder.up_blocks.{i}": f"decoder.up.{3 - i}" for i in range(4)}
    seen = {}
    for name, value in ours.items():  # to the names in ComfyUI's flux2-vae.safetensors
        theirs = name
        for a, b in {**levels, "resnets": "block", "upsamplers.0": "upsample", "conv_shortcut": "nin_shortcut", "conv_norm_out": "norm_out",
                     "mid_block.block.0": "mid.block_1", "mid_block.block.1": "mid.block_2", "mid_block.attentions.0": "mid.attn_1",
                     "group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "proj_out"}.items():
            theirs = theirs.replace(a, b)
        theirs = theirs.replace("post_quant_conv", "decoder.post_quant_conv")
        four = value[:, :, None, None] if "attn_1" in theirs and value.dim() == 2 else value
        for given, kept in ((theirs, four), (name, value)):
            known, shaped = triposplat.diffusers_name(given, kept)
            assert (known, shaped.shape) == (name, value.shape)
        seen[theirs] = name
    assert seen["decoder.up.0.block.0.nin_shortcut.weight"] == "decoder.up_blocks.3.resnets.0.conv_shortcut.weight"
    assert len(seen) == len(ours) == 143  # as many as in the file


class Fake:
    """Draws one colour, and remembers what it was asked."""

    asked: list = []

    def __init__(self, stage_name, texts, where, report=lambda *_: None):
        Fake.asked, self.texts = [], texts
        report("Loading the text encoder", 0.0)

    def __call__(self, text, seed, size, after=None, report=lambda *_: None, last=False):
        assert text in self.texts
        report("step 1/4", 0.0)
        Fake.asked.append((text, seed, size, after))
        out = Image.new("RGB", (size, size), "white")
        out.putpixel((0, 0), (len(Fake.asked), 0, 0))
        return out

    def close(self):
        pass


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(kleinlib, "Klein", Fake)
    monkeypatch.setattr(kleinlib, "files", lambda _: {"unet": kleinlib.MERGES})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    return Fake


def test_a_description_becomes_a_picture(tmp_path, monkeypatch, fake):
    concept = load("concept")
    (tmp_path / "concept").mkdir()
    (tmp_path / "concept/params.json").write_text(json.dumps({"enabled": True, "prompt": "an owl", "model": "flux-klein-4b", "resolution": 512, "seed": 3}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    concept.main()
    made = json.loads((tmp_path / "concept/result.json").read_text())
    (text, seed, size, after), = fake.asked
    assert text.startswith("an owl. ") and (seed, size, after) == (3, 512, None)
    assert Image.open(tmp_path / made["outputs"]["image"]).size == (512, 512)
    assert made["metrics"]["prompt"] == text and made["metrics"]["models"] == {"unet": "qwen_merges.txt"}


def test_the_sides_are_drawn_from_one_another(tmp_path, monkeypatch, fake, capsys):
    turnaround = load("turnaround")
    (tmp_path / "turnaround").mkdir()
    (tmp_path / "turnaround/params.json").write_text(json.dumps({"sides": "around"}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    stage = turnaround.Stage(turnaround.STAGE_DIR)
    photo = Image.new("RGB", (1024, 1024), "blue")
    drawn = turnaround.draw(stage, photo, ["left", "back", "right"])
    assert list(drawn) == ["left", "back", "right"]
    front, left, back, right = fake.asked
    assert front[3] is photo and left[3].getpixel((0, 0)) == back[3].getpixel((0, 0)) == (1, 0, 0)
    assert right[3].getpixel((1023, 0)) == (1, 0, 0) and drawn["right"].getpixel((1023, 0)) == (4, 0, 0)  # shown mirrored, and mirrored back
    assert left[0] == right[0] != back[0]
    shares = [json.loads(line)["fraction"] for line in capsys.readouterr().out.splitlines()]
    assert shares == sorted(shares) and shares[-1] < turnaround.DRAWN

    stage.params["timeout_minutes"] = 0
    with pytest.raises(SystemExit, match="gave up after 0 minutes"):
        turnaround.draw(stage, photo, ["back"])


def test_what_is_wrong_is_what_is_named(tmp_path, monkeypatch):
    class Any(torch.nn.Module):
        def forward(self, tokens, real):
            return tokens

    monkeypatch.setattr(packed, "load", lambda *_: Any())
    (tmp_path / "vae.safetensors").write_bytes(b"cut short")
    where = {"clip": tmp_path, "unet": tmp_path, "vae": tmp_path / "vae.safetensors"}
    with pytest.raises(SystemExit, match="concept: .*vae.safetensors is not the file this model needs"):
        kleinlib.Klein("concept", [], where, device="cpu")

    def broken():
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "init", broken)
    with pytest.raises(SystemExit, match="the graphics card could not be started: No CUDA"):
        kleinlib.Klein("concept", [], where)
