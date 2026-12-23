import importlib.util

import pytest
from conftest import STAGES

torch = pytest.importorskip("torch")


def test_points_only_see_their_own_stretch():
    spec = importlib.util.spec_from_file_location("flash_attn_stand_in", STAGES / "people" / "stand-ins" / "flash_attn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    qkv, cuts = torch.randn(26, 3, 4, 8), [0, 8, 16, 24, 26]
    made = module.flash_attn_varlen_qkvpacked_func(qkv, torch.tensor(cuts), softmax_scale=8**-0.5)
    for a, b in zip(cuts, cuts[1:]):
        q, k, v = (qkv[a:b, i].transpose(0, 1) for i in range(3))
        plain = (((q @ k.transpose(-2, -1)) * 8**-0.5).softmax(-1) @ v).transpose(0, 1)
        assert torch.allclose(made[a:b], plain, atol=1e-5)
