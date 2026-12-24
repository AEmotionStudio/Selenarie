"""Wan 2.2 as Selenarie runs it, with small networks and made-up numbers: the real ones need a graphics card."""

import struct

import pytest
from conftest import made_up, wave
from PIL import Image

import wanlib

torch = pytest.importorskip("torch")
from native import packed, wan, words  # noqa: E402

SMALL = {"WIDTH": 128, "HEADS": 2, "INNER": 192, "READ": 64, "READ_HEADS": 4, "READ_INNER": 96}


@pytest.fixture
def small(monkeypatch):
    for name, value in SMALL.items():
        monkeypatch.setattr(wan, name, value)


def test_the_steps_are_comfyuis():
    # Made with ComfyUI 0.48.2: calculate_sigmas(ModelSamplingDiscreteFlow(shift 5), "simple", 4)
    assert wanlib.sigmas() == pytest.approx([1.0, 0.9375, 0.83333, 0.625, 0.0], abs=1e-4)


def test_the_networks_are_comfyuis(small):
    # The numbers were made with ComfyUI 0.48.2's own classes, filled the same way; ours differed by less than a ten thousandth.
    with torch.inference_mode():
        ends, blocks = made_up(wan.Ends(12, 4)), [made_up(wan.Block()) for _ in range(2)]
        way = ends(wave(1, 12, 3, 8, 6, k=0.7), wave(1, 20, 64, k=0.9), 0.7, iter(blocks))
        assert way.shape == (1, 4, 3, 8, 6)
        assert way.flatten()[:4].tolist() == pytest.approx([13.49332, 5.44805, 14.15022, 4.82304], abs=2e-3)
        ids = torch.randint(0, 50, (1, 200), generator=torch.Generator().manual_seed(1))
        x = wave(50, 64, k=0.33)[ids[:, :150]]
        for _ in range(2):
            x = made_up(wan.ReaderBlock())(x)
        x = torch.nn.functional.rms_norm(x, (64,), 1 + wave(64, k=0.2), 1e-6)
        assert x[0, -1, :4].tolist() == pytest.approx([-1.14325, 0.40294, 0.32857, -1.53793], abs=1e-3)


def test_the_vae_is_comfyuis():
    # Made in the same way. In 64 bits the two agreed to ten places.
    with torch.inference_mode():
        there, back = made_up(wan.Encoder(8)), made_up(wan.Decoder(8))
        for frames, seen, shown in ((1, [-338.991, 35.4527, -18.8740, -2.2545], [11.4501, 7.8883, 2.2655, 1.0964]),
                                    (17, [-318.893, -1.3091, -10.7955, 4.206], [6.0011, -3.5935, 20.4956, 8.1104])):
            made = there(wave(1, 3, frames, 32, 48, k=0.7))
            assert made.shape == (1, 16, (frames + 3) // 4, 4, 6)
            assert made.flatten()[:4].tolist() == pytest.approx(seen, abs=0.02)
            pieces = list(back(wave(*made.shape, k=0.3)))
            assert [p.shape[2] for p in pieces] == [1] + [4] * (frames // 4)
            assert torch.cat(pieces, dim=2).flatten()[:4].tolist() == pytest.approx(shown, abs=0.05)
        assert not any(getattr(part, "past", None) is not None for part in [*there.modules(), *back.modules()]), "nothing is left for the next film"


def message(*fields) -> bytes:
    """A protobuf message, of texts, numbers with a fraction, and whole numbers."""
    out = b""
    for number, value in fields:
        if isinstance(value, bytes):
            out += bytes([number << 3 | 2]) + (bytes([len(value)]) if len(value) < 128 else bytes([len(value) & 127 | 128, len(value) >> 7])) + value
        else:
            out += bytes([number << 3 | 5]) + struct.pack("<f", value) if isinstance(value, float) else bytes([number << 3, value])
    return out


PIECES = [("<pad>", 0.0, 3), ("</s>", 0.0, 3), ("<s>", 0.0, 3), ("<unk>", 0.0, 2), ("▁", -2.0, 1), ("▁a", -2.5, 1), ("▁fox", -4.0, 1), ("▁f", -3.0, 1),
          ("ox", -3.5, 1), ("[web]", 0.0, 4), *((f"<0x{i:02X}>", 0.0, 6) for i in range(256))]
MODEL = b"".join(message((1, message((1, piece.encode()), (2, score), (3, kind)))) for piece, score, kind in PIECES)


def test_words_become_the_readers_tokens():
    pytest.importorskip("tokenizers")
    cut = words.umt5(MODEL)
    # With the real list, 2304 of 2308 texts came out as sentencepiece makes them; the others were ties and a typed "</s>".
    assert cut.encode("a fox").ids == [5, 6, 1]
    assert cut.encode("a  fox ").ids == [5, 4, 6, 4, 1], "spaces are kept"
    assert cut.encode("é").ids == [4, 10 + 0xC3, 10 + 0xA9, 1], "what it does not know, byte by byte"
    assert cut.encode("").ids == [1]


def test_older_eight_bits_are_unpacked(tmp_path):
    from safetensors.torch import save_file

    plain, bias = wave(6, 32, k=0.7), wave(6, k=0.3)
    small, scale = (plain * 400).to(torch.float8_e4m3fn), torch.tensor(1 / 400)
    save_file({"a.weight": small, "a.scale_weight": scale, "a.scale_input": scale.clone(), "a.bias": bias.half(), "scaled_fp8": torch.zeros(0)}, tmp_path / "a")
    x = wave(3, 32, k=0.2)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        layer = packed.File("drive", tmp_path / "a", "cpu", dtype).part(lambda: torch.nn.ModuleDict({"a": torch.nn.Linear(32, 6)}))["a"]
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert torch.allclose(layer(x.to(dtype)).float(), x @ plain.T + bias, atol=0.3)
    # In 16 bits the sums of the unscaled numbers would not fit.
    save_file({"a.weight": torch.full((6, 512), 448.0).to(torch.float8_e4m3fn), "a.scale_weight": scale}, tmp_path / "b")
    layer = packed.File("drive", tmp_path / "b", "cpu", torch.float16).part(lambda: torch.nn.ModuleDict({"a": torch.nn.Linear(512, 6, bias=False)}))["a"]
    assert torch.allclose(layer(torch.ones(1, 512).half()).float(), torch.full((1, 6), 512 * 448 / 400), rtol=0.01)


def test_only_what_draws_rounds_its_input():
    """In 32 bits, in which the readers work, the numbers are exact: one large one must not wipe out the others."""
    weight = torch.randint(-127, 128, (32, 256), generator=torch.Generator().manual_seed(1), dtype=torch.int8)
    layer, x = packed.Packed(packed.INT8, weight, torch.full((32, 1), 0.01)), wave(4, 256, k=0.7)
    x[:, 5] = 3000.0
    exact = x @ weight.float().T * 0.01
    assert torch.allclose(layer(x), exact, rtol=1e-4, atol=1e-3)
    assert not torch.allclose(layer(x.bfloat16()).float(), exact, rtol=1e-4, atol=1e-3)


@pytest.fixture
def model(small, monkeypatch, tmp_path):
    """Files of the right names with small networks in them."""
    pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    monkeypatch.setattr(wan, "BLOCKS", 3)
    monkeypatch.setattr(wan, "READ_BLOCKS", 2)
    monkeypatch.setattr(wan, "WORDS", 20)
    encoder, decoder = wan.Encoder, wan.Decoder
    monkeypatch.setattr(wan, "Encoder", lambda: encoder(8))
    monkeypatch.setattr(wan, "Decoder", lambda: decoder(8))

    def named(network, before: str, share: float = 1.0) -> dict:
        return {before + name: (value * share).clone() for name, value in made_up(network).state_dict().items()}

    save_file({**named(wan.ReaderBlock(), "encoder.block.0."), **named(wan.ReaderBlock(), "encoder.block.1."), "encoder.final_layer_norm.weight": torch.ones(64),
               "shared.weight": wave(len(PIECES), 64, k=0.33), "spiece_model": torch.tensor(list(MODEL), dtype=torch.uint8)}, tmp_path / "clip")
    save_file({**named(encoder(8), ""), **named(decoder(8), "")}, tmp_path / "vae")
    for which in ("coarse", "fine"):
        save_file({**named(wan.Ends(), "", 0.1), **{k: v for i in range(3) for k, v in named(wan.Block(), f"blocks.{i}.", 0.1).items()}}, tmp_path / which)
        changes = {}
        for i in range(3):
            for name, layer in wan.Block().named_modules():
                if isinstance(layer, torch.nn.Linear):
                    at = f"diffusion_model.blocks.{i}.{name}."
                    changes |= {f"{at}lora_down.weight": wave(4, layer.in_features, k=0.3), f"{at}lora_up.weight": wave(layer.out_features, 4, k=0.4) * 0.01,
                                f"{at}alpha": torch.tensor(2)}
        save_file(changes, tmp_path / f"{which}_change")
    return wanlib.Wan("drive", {key: tmp_path / key for key in wanlib.FILES}, "cpu")


def test_a_change_works_beside_the_matrix(model):
    from safetensors import safe_open

    _, read = model.network("fine")
    with safe_open(str(model.where["fine"]), "pt") as whole, safe_open(str(model.where["fine_change"]), "pt") as change:
        down, up = (change.get_tensor(f"diffusion_model.blocks.1.ffn.0.lora_{way}.weight") for way in ("down", "up"))
        mixed = whole.get_tensor("blocks.1.ffn.0.weight") + up @ down * (2 / 4)
        bias = whole.get_tensor("blocks.1.ffn.0.bias")
    x = wave(2, 128, k=0.6)
    assert torch.allclose(read(1).ffn[0](x), x @ mixed.T + bias, atol=1e-4)


def test_a_film_from_words_and_a_picture(model, monkeypatch):
    seen, heard, network = [], [], model.network

    def watched(which):
        ends, read = network(which)
        inside = ends.forward

        def forward(film, text, level, blocks):
            seen.append((which, level, film, text))
            return inside(film, text, level, blocks) * 0 + 1

        monkeypatch.setattr(ends, "forward", forward)
        return ends, lambda i: (seen.append(i), read(i))[1]

    monkeypatch.setattr(model, "network", watched)
    end, half, freed = [], model.half_of_vae, []

    def decode(now):
        """Five frames, each lighter than the one before, in two pieces."""
        end.append(now)
        film = torch.linspace(-1, 1, 5).view(1, 1, 5, 1, 1).expand(1, 3, 5, 32, 32)
        yield film[:, :, :1]
        yield film[:, :, 1:]
        freed.clear()

    monkeypatch.setattr(model, "half_of_vae", lambda kind: half(kind) if kind is wan.Encoder else decode)
    monkeypatch.setattr(packed, "free", lambda: freed.append(True))
    frames = model("a fox", Image.new("RGB", (32, 32), "red"), 7, 5, lambda word, share: heard.append(share))
    assert [f.getpixel((9, 9))[0] for f in frames] == pytest.approx([0, 64, 128, 191, 255], abs=1) and heard == sorted(heard)
    assert freed, "the card is given back for what comes next"
    steps = [s for s in seen if isinstance(s, tuple)]
    assert [(s[0], round(s[1], 4)) for s in steps] == [("coarse", 1.0), ("coarse", 0.9375), ("fine", 0.8333), ("fine", 0.625)]
    assert [s for s in seen if isinstance(s, int)] == [0, 1, 2] * 4
    first, noise = steps[0][2], torch.randn(1, 16, 2, 4, 4, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first[:, :16], noise) and first.shape[1] == 36
    assert first[0, 16:20, 0].eq(1).all() and first[0, 16:20, 1].eq(0).all(), "only the first frame is given"
    film = torch.zeros(1, 3, 5, 32, 32)
    film[:, :, 0] = torch.tensor([1.0, -1, -1]).view(1, 3, 1, 1)
    with torch.inference_mode():
        assert torch.allclose(first[:, 20:], half(wan.Encoder)(film), atol=1e-3), "the picture, then grey"
    assert steps[0][3].shape == (1, 20, 64) and steps[0][3][0, 3:].eq(0).all() and steps[0][3][0, :3].abs().sum(1).gt(0).all()
    assert torch.allclose(end[0], noise - 1, atol=1e-5), "from all noise to none, along the way the network says"


def test_the_whole_way_with_small_networks(model):
    frames = model("a fox", Image.new("RGB", (32, 32), "red"), 7, 5)
    assert [f.size for f in frames] == [(32, 32)] * 5


def test_blocks_are_read_ahead_and_a_failure_ends_the_reading():
    read, closed = [], []

    def block(i):
        read.append(i)
        return torch.nn.Identity()

    with wanlib.contextlib.closing(wanlib.one_by_one(block, range(50), "cpu")) as blocks:
        next(blocks)
        closed.append(len(read))
    assert len(read) <= 1 + wanlib.AHEAD
    with pytest.raises(SystemExit, match="damaged"):
        list(wanlib.one_by_one(lambda i: exec("raise SystemExit('damaged')"), range(3), "cpu"))
