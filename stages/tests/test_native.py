"""The networks that Selenarie runs itself, with small ones and random numbers: the real ones need a graphics card."""

import subprocess
import sys

import numpy as np
import pytest
from conftest import STAGES

import idollib

torch = pytest.importorskip("torch")
from native import triposplat  # noqa: E402


def test_the_steps_are_comfyuis():
    # Made with ComfyUI 0.48.2: calculate_sigmas(ModelSamplingDiscreteFlow(shift 3), "simple", steps)
    assert idollib.sigmas(4) == pytest.approx([1.0, 0.9, 0.75, 0.5, 0.0])
    thirty = idollib.sigmas(30)
    assert len(thirty) == 31 and thirty[0] == 1.0 and thirty[-1] == 0.0
    level = 1 - 33 / 1000  # not 1/30: the table has a thousand entries
    assert thirty[1] == pytest.approx(3 * level / (1 + 2 * level))
    assert all(a > b for a, b in zip(thirty, thirty[1:]))


def test_every_draw_lands_in_a_box_that_can_have_it():
    chances = torch.tensor([[[0.5, 0.5, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1.0], [0.0] * 8]])
    counts = torch.tensor([[10, 3, 0]])
    out = triposplat.sample_probs(chances, counts, torch.Generator().manual_seed(1))
    assert out.sum(-1).tolist() == [[10, 3, 0]]
    assert out[0, 0].tolist() == [5, 5, 0, 0, 0, 0, 0, 0] and out[0, 1, 7] == 3


class Network:
    """Always says: go this way; the other way when it sees nothing."""

    q_token_length, in_channels, cam_channels, device = 6, 2, 5, "cpu"

    def __call__(self, now, t, seen):
        way = 1.0 if seen["feature1"].any() else 0.5
        return {key: torch.full_like(value, way) for key, value in now.items()}


def test_noise_becomes_a_shape():
    seen = {"feature1": torch.ones(1, 2, 3)}
    heard = []
    made = idollib.shape(Network(), seen, 7, 4, 3.0, lambda word, share: heard.append((word, share)))
    dice = torch.Generator().manual_seed(7)
    noise, camera = torch.randn(1, 6, 2, generator=dice), torch.randn(1, 1, 5, generator=dice)
    way = 0.5 + (1.0 - 0.5) * 3.0
    assert torch.allclose(made["latent"], noise - way, atol=1e-6) and torch.allclose(made["camera"], camera - way, atol=1e-6)
    assert heard[0] == ("step 1/4", 0.0) and len(heard) == 4


def small_decoder():
    torch.manual_seed(0)
    narrow = dict(model_channels=128, num_blocks=1, num_heads=2)
    return triposplat.OctreeGaussianDecoder({**idollib.OCTREE, **narrow}, {**idollib.SPLATS, **narrow}).eval()


def test_splats_are_whole_and_the_same_for_a_seed():
    decoder, latent = small_decoder(), torch.randn(1, 20, 16, generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        one, two, other = (idollib.splats_of(decoder, latent, 320, seed) for seed in (5, 5, 6))
    assert len(one) == 320 and one.is_whole() and np.isfinite(one.rows).all()
    assert np.array_equal(one.rows, two.rows) and not np.array_equal(one.rows, other.rows)
    turn = np.stack([one.column(f"rot_{i}") for i in range(4)], axis=1)
    assert np.allclose(np.linalg.norm(turn, axis=1), 1, atol=1e-5) and (turn[:, 0] >= 0).all()
    assert abs(one.points()).max() < 0.6


def test_both_ways_to_name_the_picture_reader_are_known(tmp_path):
    from safetensors.torch import save_file

    small = triposplat.Flux2VAEEncoder()
    ours = small.state_dict()
    names = {"group_norm": "norm", "to_q": "q", "to_k": "k", "to_v": "v", "to_out.0": "proj_out"}

    def theirs(name):  # as in ComfyUI's flux2-vae.safetensors
        name = name.replace("conv_norm_out", "norm_out").replace("encoder.mid_resnets.0", "encoder.mid.block_1").replace("encoder.mid_resnets.1", "encoder.mid.block_2")
        for a, b in names.items():
            name = name.replace(f"mid_attn.{a}", f"mid.attn_1.{b}")
        for i in range(4):
            name = name.replace(f"down_{i}_resnets", f"down.{i}.block").replace(f"down_{i}_sampler", f"down.{i}.downsample")
        name = name.replace("conv_shortcut", "nin_shortcut")
        return name.replace("quant_conv", "encoder.quant_conv") if name.startswith("quant_conv") else name

    file = {theirs(k): (v[:, :, None, None] if "mid_attn.to_" in k and v.dim() == 2 else v).contiguous().clone() for k, v in ours.items()}
    save_file({**file, "decoder.conv_in.weight": torch.zeros(1)}, tmp_path / "vae.safetensors")
    other = triposplat.Flux2VAEEncoder()
    other.load_safetensors(str(tmp_path / "vae.safetensors"))
    assert all(torch.equal(v, ours[k]) for k, v in other.state_dict().items())


def test_another_file_is_refused_with_its_name(tmp_path):
    from safetensors.torch import save_file

    save_file({"encoder.something": torch.zeros(1)}, tmp_path / "flux2-vae.safetensors")
    with pytest.raises(SystemExit, match="flux2-vae.safetensors is not the file this model needs"):
        idollib._load(triposplat.Flux2VAEEncoder, tmp_path / "flux2-vae.safetensors", "cpu", torch.float32)


def test_a_damaged_file_is_named(tmp_path):
    import cutlib

    pytest.importorskip("torchvision")
    (tmp_path / "broken.safetensors").write_bytes(b"not a model at all, whatever its name says")
    with pytest.raises(SystemExit, match="broken.safetensors is not the file"):
        idollib._load(triposplat.Flux2VAEEncoder, tmp_path / "broken.safetensors", "cpu", torch.float32)
    with pytest.raises(SystemExit, match="broken.safetensors is not the BiRefNet"):
        cutlib.birefnet(tmp_path / "broken.safetensors", "cutout", device="cpu")


def test_birefnet_fits_its_file(tmp_path):
    pytest.importorskip("torchvision")
    from safetensors.torch import save_file

    import cutlib
    from native.birefnet import BiRefNet

    network = BiRefNet(operations=torch.nn)
    assert len(network.state_dict()) == 754  # as many as in birefnet.safetensors
    save_file({k: v.contiguous().clone() for k, v in network.state_dict().items()}, tmp_path / "birefnet.safetensors")
    model = cutlib.birefnet(tmp_path / "birefnet.safetensors", "cutout", device="cpu")
    assert model.state_dict()["bb.patch_embed.proj.weight"].equal(network.state_dict()["bb.patch_embed.proj.weight"])


def test_nothing_here_loads_comfyui():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import cutlib, idollib, kleinlib, modelfiles, mosslib, picturelib, qwenlib, wanlib, native.flux2, native.moss, native.packed, native.qwen, native.triposplat, native.wan, native.words\n"
            "print([m for m in sys.modules if m.split('.')[0] in ('comfy', 'comfy_kitchen', 'comfy_aimdo')])")
    out = subprocess.run([sys.executable, "-c", code, str(STAGES)], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
