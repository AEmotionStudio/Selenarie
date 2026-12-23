"""Writes motion clips with Kimodo, NVIDIA's text-to-motion model. Started by run.py in a process of its own, so that
the graphics memory is free again when it ends.

    kimodo_motion.py <request.json>

The request lists the clips (description, frames, seed), the steps and the guidance, and the folder to write to. Each
clip comes out as an .npz file with, for the 22 joints the stage works with:

    world     [frames, 22, 3, 3]  each joint's rotation in the world, away from a T-pose that faces the viewer
    at        [frames, 22, 3]     each joint's position in metres, with the floor at height 0
    rest      [22, 3]             the joints of that T-pose, pelvis at the origin
    sole      the height of the ground under that T-pose

Kimodo was trained on descriptions read by an 8-billion-parameter text model, which needs 17 GB of graphics memory.
Here a small one stands in for it: Qwen3-Embedding-0.6B with an adapter that was taught to give the same numbers
(ubaada/kimodo-qwen3-0.6b-adapter). Together they need about 2.5 GB of graphics memory.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # everything is on disk already; a job never downloads

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE / "vendor" / "kimodo"
WEIGHTS = HERE.parent.parent / "models" / "body"
MODEL = "Kimodo-SOMA-RP-v1.2"

# Kimodo's joint for each joint of the standard skeleton, in run.py's order.
JOINTS = ["Hips", "LeftLeg", "RightLeg", "Spine1", "LeftShin", "RightShin", "Spine2", "LeftFoot", "RightFoot", "Chest",
          "LeftToeBase", "RightToeBase", "Neck1", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
          "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
SOLE = 0.02  # metres from the lowest joint of the foot to the ground, as Kimodo's own foot correction has it


class Reader:
    """Turns a description into the 4096 numbers Kimodo was trained on."""

    def __init__(self, base: Path, adapter: Path, device: str) -> None:
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        config = json.loads((adapter / "config.json").read_text())
        given = load_file(str(adapter / "adapter.safetensors"))
        self.longest = config["max_length"]
        self.tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
        self.model = AutoModel.from_pretrained(base, dtype=torch.bfloat16)

        # The adapter is a small change to each of the model's layers (LoRA): work it into the weights once.
        scale = config["lora"]["lora_alpha"] / config["lora"]["r"]
        downs = {k: v for k, v in given.items() if k.startswith("lora.") and ".lora_A" in k}
        layers = dict(self.model.named_modules())
        for name, down in downs.items():
            up = given[name.replace(".lora_A", ".lora_B")]
            layer = layers[name.removeprefix("lora.").removeprefix("base_model.model.").split(".lora_A")[0]]
            change = (up.float() @ down.float()) * scale
            layer.weight.data = (layer.weight.data.float() + change).to(layer.weight.dtype)
        if len(downs) != len(config["lora"]["target_modules"]) * self.model.config.num_hidden_layers:
            raise SystemExit("animate: the text adapter does not fit its model")

        size = config["projector"]
        wide, out = size["hidden_dim"], size["out_dim"]
        self.project = torch.nn.Sequential(
            torch.nn.Linear(size["in_dim"], wide), torch.nn.LayerNorm(wide), torch.nn.GELU(), torch.nn.Identity(),
            torch.nn.Linear(wide, wide), torch.nn.LayerNorm(wide), torch.nn.GELU(), torch.nn.Identity(),
            torch.nn.Linear(wide, out))
        self.project.load_state_dict({k.removeprefix("projector.net."): v.float() for k, v in given.items()
                                      if k.startswith("projector.")})
        self.device = device
        self.model.to(device).eval()
        self.project.to(device).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str] | str):
        alone = isinstance(texts, str)
        out = []
        for text in [texts] if alone else texts:
            if not text.strip():
                out.append(torch.zeros(self.project[-1].out_features, device=self.device))
                continue
            tokens = self.tokenizer(text, truncation=True, max_length=self.longest, return_tensors="pt").to(self.device)
            last = self.model(**tokens).last_hidden_state[0, -1].float()
            out.append(self.project(torch.nn.functional.normalize(last, dim=-1)))
        numbers = torch.stack(out)[:, None]
        return (numbers[0], 1) if alone else (numbers, [1] * len(numbers))

    def to(self, _device):
        return self

    def eval(self):
        return self


def load(device: str):
    sys.path.insert(0, str(CODE))
    # Its usual text model is not used, and its code wants another version of transformers.
    unused = types.ModuleType("kimodo.model.llm2vec")
    unused.LLM2VecEncoder = None
    sys.modules["kimodo.model.llm2vec"] = unused
    os.environ["CHECKPOINT_DIR"] = str(WEIGHTS)
    from kimodo.model.load_model import load_model

    reader = Reader(WEIGHTS / "Qwen3-Embedding-0.6B", WEIGHTS / "text-adapter", device)
    return load_model(MODEL, device=device, text_encoder=reader)


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request["out"])
    print(json.dumps({"done": 0}), flush=True)
    model = load("cuda")
    skeleton = model.output_skeleton
    pick = [skeleton.bone_order_names.index(name) for name in JOINTS]
    rest = skeleton.neutral_joints.cpu().numpy().astype(np.float64)
    for i, clip in enumerate(request["clips"]):
        torch.manual_seed(clip["seed"])
        made = model([clip["prompt"]], [clip["frames"]], num_denoising_steps=request["steps"], num_samples=1,
                     cfg_type="separated", cfg_weight=[request["guidance"], 2.0], multi_prompt=True,
                     post_processing=False,  # the stage holds the feet itself, on the character's own legs
                     return_numpy=True, progress_bar=lambda x, **_: x)
        np.savez(out / f"clip{i:02d}.npz", world=made["global_rot_mats"][0][:, pick], at=made["posed_joints"][0][:, pick],
                 rest=rest[pick], sole=rest[:, 1].min() - SOLE)
        print(json.dumps({"done": i + 1}), flush=True)
    print(json.dumps({"peak_mib": round(torch.cuda.max_memory_reserved() / 2**20)}), flush=True)


if __name__ == "__main__":
    main()
