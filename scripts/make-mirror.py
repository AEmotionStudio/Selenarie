"""Copy the models Selenarie uses to Hugging Face repositories of our own, and list them in stages/mirror.json.

    scripts/capped.sh stages/core/.venv/bin/python scripts/make-mirror.py AEmotionStudio [folder]...

For the maintainer, not for users; it needs a sign-in with `hf auth login`. The files are copied inside Hugging Face, at
the versions the setup scripts name, so only the few that come from elsewhere are uploaded from this computer. Safe to
run again: what is there already stays. Afterwards every copy is compared with its original. With folders named, only
those are filled, and the archive is left as it is.

    <account>/selenarie-models    public: what the setups download first (stages/mirror.json lists it)
    <account>/selenarie-archive   private: SMPL-X, FLAME and what was made from them. Their licence forbids passing them
                                  on and allows one copy for the archive. The setups fetch these from their publishers.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGES, MODELS = ROOT / "stages", ROOT / "models"

# Licence texts. They are taken from the code the setups fetched, from a model's own page, or from our mirror for Anazurie.
ANAZURIE = ("AEmotionStudio/anazurie-models", "main")
APACHE = (*ANAZURIE, "t5-base/LICENSE")
DINOV2 = (*ANAZURIE, "dinov2-large/LICENSE")
DINOV3 = (*ANAZURIE, "dinov3/LICENSE.md")
CC_BY_NC = STAGES / "people/vendor/LHM-plusplus/LICENSE_WEIGHT"
UIKA_TEXTS = STAGES / "face/vendor/UIKA"
VGGT = UIKA_TEXTS / "LICENSES/VGGT-LICENSE.txt"

QWEN = ("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b")
KLEIN = ("Comfy-Org/Flux-2-Klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965")
MOSS = ("Comfy-Org/MOSS-Image", "2929efe3cdd506c0a430bcfca70a9a8d805cc095")
IDOL = ("Comfy-Org/Idol", "e907d8dca6c465735eaf4ce9b3a3c2c6401d5705")
TRIPO = ("VAST-AI/TripoSplat", "56a96e603204ec410c4da60c13ea4fa09a2169a9")
WAN = ("Comfy-Org/Wan-2.2", "5df3a4a3ed0628002308022198249dbbbd045d09")
WAN_5B = ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635")
SAM = ("apozz/sam-3d-objects-safetensors", "cbb995af47eae6c30d2f2a087f5195be2365a2e2")
SAM_SETTINGS = ("tuandao-zenai/sam-3d-objects", "a3dc36e24bcbc71deabea8fd507ff070ff2c558a")
UIKA = ("Yuukki/UIKA", "8ee9cb54a4b444845d389046e7c459b8e3ad0f2b")
VOICE = ("3DAIGC/LAM_audio2exp", "0fe5f4dbb283ec7d9c01688681e6e4b6ac314858")
KOKORO = ("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987")
KIMODO = ("nvidia/Kimodo-SOMA-RP-v1.2", "0e3c89024d896064b6851201373f7834784a386b")
EMBEDDING = ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")
ADAPTER = ("ubaada/kimodo-qwen3-0.6b-adapter", "96a6b9eb31a396d2c3600e874cada0a82a0ea94d")
GEMX = ("nvidia/GEM-X", "b111f2dcf3ebcf57965fd53499cb645dfa5ba25c")
SOMA = ("nvidia/SOMA-X", "d281db2d01553f7230c56e764cec00fe27ef23f7")
RECON = ("Stable-X/trellis-vggt-v0-2", "647659a5ad5fbf67e22793e7b5e2cee4b30c5d13")
RECON_VGGT = ("Stable-X/vggt-object-v0-1", "aac569c280b52ccda1c84a81cd0e27e947bc2cf5")
SHARP = ("apple/Sharp", "50753d96c1f7ad0bae4184ddfb6aa98bca975f29")
ZIPSPLAT = ("veichta/zipsplat", "35733db63a77d6b2b88389a5979383a3403abd84")
# The same file as in imlixinyang/FlashWorld (SHA-256 610a09a1...), where it is stored in an older way that cannot be copied.
FLASHWORLD = ("camenduru/FlashWorld", "498569de7fae0e25d45276055404fe900f31c865")
NEOVERSE = ("Yuppie1204/NeoVerse", "d6d6990358b088c960175243a33a45ba38ecf1de")
FILMED = ("AntResearch/4DAnyone", "4c80e87b805a5f8461cf339cdbe2fb4249e585aa")
ACTION = ("facebook/ActionMeshV2", "72506f48bfa2f7179dd31c2f8cca6eafd29d113c")
DINO_LARGE = ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c")
PRIOR = ("3DAIGC/LHMPP-Prior", "b683c8f68bede4f318b0bb539730b8e6711d30a0")
LAM = ("3DAIGC/LAM-assets", "284d3198e8a89cefba386ef83cb5f19034ff3910")

VOICES = ("af_bella", "af_heart", "af_nicole", "am_fenrir", "am_michael", "am_puck", "bf_emma", "bf_isabella", "bm_fable", "bm_george")
RECON_PARTS = ("slat_dec_gs_swin8_B_64l8gs32_fp16", "slat_flow_img_dit_L_64l8p2_fp16", "slat_vggt_cond", "ss_dec_conv3d_16l8_fp16", "ss_flow_img_dit_L_16l8_fp16", "ss_vggt_cond")

# folder: (title, licence, non-commercial, original page, what is copied [(repository, version, files)], what is uploaded
#          {name: (file here, its SHA-256)}, licence texts {name: file here or (repository, version, file)}, notice)
# A file that several models use is kept once.
FOLDERS: dict[str, tuple] = {
    "qwen-image": ("Qwen-Image 2.1", "Qwen Research License", True, "Qwen/Qwen-Image-2.1",
                   [(*QWEN, ["diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "vae/qwen_image_2.1_vae_bf16.safetensors"])], {},
                   {"LICENSE": (*ANAZURIE, "qwen-image/LICENSE")},
                   "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved.\n\n"
                   "These files were MODIFIED by Comfy-Org: reduced to INT8 and repackaged for ComfyUI. NON-COMMERCIAL USE ONLY."),
    "flux-klein-4b": ("FLUX.2 klein 4B, with the picture reader that Idol, TripoSplat and MOSS-Image use too", "Apache-2.0", False, "black-forest-labs/FLUX.2-klein-4B",
                      [("black-forest-labs/FLUX.2-klein-4b-fp8", "5b4408e59397a4a37ccb46afe426d8ed86379441", ["flux-2-klein-4b-fp8.safetensors"]),
                       (*KLEIN, ["split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors", "split_files/vae/flux2-vae.safetensors"])], {},
                      {"LICENSE.md": (*ANAZURIE, "flux-klein-4b/LICENSE.md")}, ""),
    "moss-image": ("MOSS-Image (its picture reader is in flux-klein-4b)", "Apache-2.0", False, "OpenMOSS-Team/MOSS-Image-SFT",
                   [(*MOSS, ["diffusion_models/moss_image_sft_int8_convrot.safetensors", "text_encoders/qwen3.5_9b_int8_convrot.safetensors"])], {},
                   {"LICENSE": (*ANAZURIE, "moss-image/LICENSE")}, ""),
    "ben3": ("BEN3", "MIT; it contains DINOv3, under the DINOv3 License", False, "PramaLLC/BEN3",
             [("PramaLLC/BEN3", "65375e59851e9ce58ca5033bfa44f4ff75aa00d5", ["ben3.safetensors"])], {},
             {"LICENSE-DINOv3.md": DINOV3, "NOTICE": (*ANAZURIE, "ben3/NOTICE")}, ""),
    "birefnet": ("BiRefNet", "MIT", False, "ZhengPeng7/BiRefNet",
                 [("Comfy-Org/BiRefNet", "884af709e9b795d89dafbf97f29c8d6a2386f5c6", ["background_removal/birefnet.safetensors"])], {}, {"LICENSE": (*ANAZURIE, "birefnet/LICENSE")}, ""),
    "dinov3": ("DINOv3 ViT-H+/16", "DINOv3 License", False, "facebookresearch/dinov3", [(*TRIPO, ["clip_vision/dino_v3_vit_h.safetensors"])], {}, {"LICENSE.md": DINOV3}, ""),
    "idol": ("Idol", "Apache-2.0", False, "Comfy-Org/Idol", [(*IDOL, ["diffusion_models/idol_fp16.safetensors", "vae/idol_decoder_fp16.safetensors"])], {}, {"LICENSE": APACHE}, ""),
    "triposplat": ("TripoSplat", "MIT", False, "VAST-AI/TripoSplat",
                   [(*TRIPO, ["diffusion_models/triposplat_fp16.safetensors", "vae/triposplat_vae_decoder_fp16.safetensors", "vae/triposplat_vae_encoder_fp16.safetensors", "vae/flux2-vae.safetensors"])], {},
                   {"LICENSE": STAGES / "motion/vendor/actionmeshv2/third_party/TripoSplat/LICENSE"}, ""),
    "sam3d": ("SAM 3D Objects, with MoGe and DINOv2", "SAM License; MoGe MIT; DINOv2 Apache-2.0", False, "facebook/sam-3d-objects",
              [(*SAM, [f"{n}.safetensors" for n in ("moge_vitl", "ss_generator", "slat_generator", "ss_decoder", "slat_decoder_gs")]),
               (*SAM_SETTINGS, [f"checkpoints/{n}.yaml" for n in ("pipeline", "ss_generator", "slat_generator", "ss_decoder", "slat_decoder_gs")])], {},
              {"LICENSE": (*SAM_SETTINGS, "LICENSE"), "LICENSE-MoGe": STAGES / "sam3d/vendor/MoGe/LICENSE", "LICENSE-DINOv2": DINOV2},
              "SAM 3D Objects, by Meta, is licensed under the SAM License (LICENSE). The weights are unchanged copies of https://huggingface.co/apozz/sam-3d-objects-safetensors, which holds them as safetensors, "
              "and the settings of https://huggingface.co/tuandao-zenai/sam-3d-objects."),
    "lhmpp": ("LHM++ 700M", "Apache-2.0 on its page; CC BY-NC 4.0 in its code repository, so take it as non-commercial", True,
              "[Damo_XR_Lab/LHMPP-700M-PixelShuffle](https://www.modelscope.cn/models/Damo_XR_Lab/LHMPP-700M-PixelShuffle)", [],
              {"model.safetensors": (MODELS / "people/LHMPP-700M-PixelShuffle/model.safetensors", "aa0750e7632352c50421c0e041f1e543277ce73a3af7ff26e446399394cac21e"),
               "config.json": (MODELS / "people/LHMPP-700M-PixelShuffle/config.json", "c365a99f917e21e42ef7ee1b7b15b71e4a76e815efeded095e4b5657b2bc8cee")},
              {"LICENSE": STAGES / "people/vendor/LHM-plusplus/LICENSE", "LICENSE-WEIGHTS": CC_BY_NC},
              "LHM++, by its authors at Alibaba, from https://github.com/aigc3d/LHM-plusplus. These files are unchanged. Its page on ModelScope names Apache-2.0; its code repository has a separate licence for the weights, CC BY-NC 4.0 "
              "(LICENSE-WEIGHTS). It cannot run without the body models SMPL-X and FLAME, which are NOT here: https://smpl-x.is.tue.mpg.de and https://flame.is.tue.mpg.de."),
    "uika": ("UIKA", "MIT; parts built on DINOv3 and VGGT, under their licences", True, "Yuukki/UIKA", [(*UIKA, ["uika.safetensors"])], {},
             {"LICENSE": UIKA_TEXTS / "LICENSE", "THIRD_PARTY_LICENSES.md": UIKA_TEXTS / "LICENSES/THIRD_PARTY_LICENSES.md", "LICENSE-DINOv3.md": UIKA_TEXTS / "LICENSES/DINOv3-LICENSE.md",
              "LICENSE-VGGT.txt": VGGT, "LICENSE-Apache-2.0.txt": UIKA_TEXTS / "LICENSES/Apache-2.0.txt"},
             "This file is unchanged. UIKA cannot run without the head model FLAME, for non-commercial research only, which is NOT here: https://flame.is.tue.mpg.de."),
    "audio2expression": ("LAM Audio2Expression", "Apache-2.0", False, "3DAIGC/LAM_audio2exp", [(*VOICE, ["LAM_audio2exp_streaming.tar"])], {}, {"LICENSE": APACHE}, ""),
    "kokoro": ("Kokoro-82M, with ten voices", "Apache-2.0", False, "hexgrad/Kokoro-82M", [(*KOKORO, ["config.json", "kokoro-v1_0.pth", *(f"voices/{v}.pt" for v in VOICES)])], {}, {"LICENSE": APACHE}, ""),
    "face-landmarker": ("MediaPipe Face Landmarker", "Apache-2.0", False, "[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)", [],
                        {"face_landmarker.task": (MODELS / "face/face_landmarker.task", "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")}, {"LICENSE": APACHE}, ""),
    "kimodo": ("Kimodo-SOMA-RP v1.2", "NVIDIA Open Model License", False, "nvidia/Kimodo-SOMA-RP-v1.2",
               [(*KIMODO, ["LICENSE", "config.yaml", "model.safetensors", *(f"stats/motion/{p}/{n}.npy" for p in ("body", "global_root", "local_root") for n in ("mean", "std"))])], {}, {},
               "Licensed by NVIDIA Corporation under the NVIDIA Open Model License"),
    "kimodo-text-encoder": ("A small text encoder for Kimodo (Qwen3-Embedding-0.6B with an adapter)", "Apache-2.0", False, "Qwen/Qwen3-Embedding-0.6B and ubaada/kimodo-qwen3-0.6b-adapter",
                            [(*EMBEDDING, [f"{n}=base/{n}" for n in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors")]),
                             (*ADAPTER, ["config.json=adapter/config.json", "adapter.safetensors=adapter/adapter.safetensors"])], {}, {"LICENSE": APACHE}, ""),
    "gemx": ("GEM-X, with the body SOMA-X and YOLOX-m", "Apache-2.0", False, "nvidia/GEM-X, nvidia/SOMA-X and [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)",
             [(*GEMX, ["LICENSE", "body_s240000.ckpt", "vitpose.pth", "motion_native77_e774_s292175.ckpt", "motion_stats_raw.npz"]),
              (*SOMA, [f"{n}=soma/{n}" for n in ("SOMA_neutral.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda")])],
             {"yolox_m.onnx": (MODELS / "body/GEM-X/people.onnx", "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f")}, {}, ""),
    "reconviagen": ("ReconViaGen, with DINOv2", "MIT; vggt-object is built on Meta's VGGT, for non-commercial use; DINOv2 Apache-2.0", True, "Stable-X/trellis-vggt-v0-2 and Stable-X/vggt-object-v0-1",
                    [(*RECON, ["pipeline.json", *(f"ckpts/{n}.{e}" for n in RECON_PARTS for e in ("json", "safetensors"))]),
                     (*RECON_VGGT, ["model.safetensors=vggt-object/model.safetensors"]),
                     (*ANAZURIE, ["lato2/dinov2/dinov2_vitl14_reg4_pretrain.pth=dinov2_vitl14_reg4_pretrain.pth"])], {},
                    {"LICENSE": STAGES / "recon/vendor/ReconViaGen/LICENSE", "LICENSE-VGGT.txt": VGGT, "LICENSE-DINOv2": DINOV2},
                    "These files are unchanged. vggt-object/model.safetensors comes from https://huggingface.co/Stable-X/vggt-object-v0-1, whose page states no licence of its own and names Meta's VGGT as its base. "
                    "Take it as under VGGT's terms (LICENSE-VGGT.txt) and those of facebook/VGGT-1B, CC BY-NC 4.0. NON-COMMERCIAL USE ONLY."),
    "sharp": ("SHARP", "Apple Machine Learning Research Model License: research only", True, "apple/Sharp", [(*SHARP, ["LICENSE", "sharp_2572gikvuh.pt"])], {}, {},
              "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. This file is unchanged. FOR RESEARCH PURPOSES ONLY."),
    "zipsplat": ("ZipSplat", "CC BY-NC 4.0", True, "veichta/zipsplat", [(*ZIPSPLAT, ["zipsplat-da3g-504.tar"])], {}, {"LICENSE": CC_BY_NC},
                 "ZipSplat, from https://github.com/cvg/ZipSplat and https://huggingface.co/veichta/zipsplat. This file is unchanged. NON-COMMERCIAL USE ONLY."),
    "flashworld": ("FlashWorld", "CC BY-NC-SA 4.0", True, "imlixinyang/FlashWorld", [(*FLASHWORLD, ["model.ckpt"])], {}, {"LICENSE.md": (*FILMED, "licenses/CC-BY-NC-SA-4.0.md")},
                   "FlashWorld, from https://github.com/imlixinyang/FlashWorld and https://huggingface.co/imlixinyang/FlashWorld. This file is unchanged. NON-COMMERCIAL USE ONLY."),
    "wan22-5b": ("The picture model of Wan 2.2 5B, which FlashWorld uses", "Apache-2.0", False, "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                 [(*WAN_5B, ["vae/config.json", "vae/diffusion_pytorch_model.safetensors", "transformer/config.json"])], {}, {"LICENSE": APACHE}, ""),
    "neoverse": ("NeoVerse, its reconstructor", "Apache-2.0; see NOTICE", False, "Yuppie1204/NeoVerse", [(*NEOVERSE, ["LICENSE.txt", "reconstructor.ckpt"])], {}, {},
                 "This file is unchanged. Its makers publish it under Apache-2.0. It was trained further from Tencent's WorldMirror, whose own licence does not apply in the European Union, the United Kingdom and South Korea; "
                 "whether that matters for your use is for you to check."),
    "4danyone": ("4DAnyone, with its four-step part and Wan 2.2's film coder", "Apache-2.0; the four-step part (Turbo) CC BY-NC-SA 4.0", True, "AntResearch/4DAnyone",
                 [(*FILMED, ["LICENSE.md", "licenses/APACHE-2.0.txt", "licenses/CC-BY-NC-SA-4.0.md", *(f"4danyone/{n}={n}" for n in
                             ("model.safetensors", "Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors", "Wan2.2_VAE.pth", "prompt_context.safetensors"))])], {}, {},
                 "These files are unchanged. LICENSE.md is the original page's list and names files that are not here."),
    "taehv": ("TAEHV, the decoder taew2_2", "MIT", False, "[madebyollin/taehv](https://github.com/madebyollin/taehv)", [],
              {"taew2_2.safetensors": (STAGES / "place/vendor/taehv/safetensors/taew2_2.safetensors", None)}, {"LICENSE": STAGES / "place/vendor/taehv/LICENSE"}, ""),
    "actionmesh": ("ActionMeshV2", "FAIR Noncommercial Research License", True, "facebook/ActionMeshV2",
                   [(*ACTION, ["LICENSE.txt", "config.json", *(f"{p}/{n}" for p in ("motion_diffusion_model", "gaussians/decoupler", "gaussians/coupler") for n in ("config.json", "model.safetensors"))])], {}, {},
                   "These files are unchanged. FOR NON-COMMERCIAL RESEARCH ONLY, what is made with them included."),
    "dinov2-large": ("DINOv2 ViT-L/14", "Apache-2.0", False, "facebook/dinov2-large", [(*DINO_LARGE, ["config.json", "preprocessor_config.json", "model.safetensors"])], {}, {"LICENSE": DINOV2}, ""),
    "wan22-i2v": ("Wan 2.2 14B, image to video, with the four-step LoRAs", "Apache-2.0", False, "Wan-AI/Wan2.2-I2V-A14B",
                  [(*WAN, [f"split_files/{n}.safetensors" for n in ("vae/wan_2.1_vae", "text_encoders/umt5_xxl_int8_convrot", "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise",
                                                                  "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise", "diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled",
                                                                  "diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled")])], {}, {"LICENSE": APACHE}, ""),
}

# The private archive: (repository, version, files). Not for passing on.
BODY = "human_model_files"
ARCHIVE = [
    (*PRIOR, ["arcface_resnet18.pth", "dense_sample_points/1_160000.ply", "voxel_grid/human_prior_constrain.npz", "voxel_grid/cano_1_volume.npz", "voxel_grid/voxel_192.pth",
              *(f"{BODY}/smplx/{n}" for n in ("SMPLX_NEUTRAL.npz", "SMPLX_FEMALE.npz", "SMPLX_MALE.npz", "SMPL-X__FLAME_vertex_ids.npy", "MANO_SMPLX_vertex_ids.pkl")),
              *(f"{BODY}/flame/{n}" for n in ("FLAME_NEUTRAL.pkl", "flame_static_embedding.pkl", "flame_dynamic_embedding.npy", "2019/generic_model.pkl"))]),
    (*LAM, ["LAM_human_model.tar"]),
    (*UIKA, ["human_parametric_models.tar"]),
]

CARD = """---
license: other
license_name: several-see-each-folder
license_link: https://huggingface.co/{repo}/blob/main/LICENSES.md
tags:
- mirror
- 3d
- gaussian-splatting
---

# Selenarie model mirror

Copies of the models that [Selenarie](https://github.com/AEmotionStudio/Selenarie) uses. Selenarie downloads them from here, so that it goes on working when an original moves or disappears. We did not make these models, and their makers do not endorse this copy. The original pages are linked below.

**Each folder has its own licence, and you have to keep to it.** These are for non-commercial use only: {noncommercial}. `LICENSES.md` has the same list.

{table}

The body and head models SMPL-X and FLAME, which LHM++ and UIKA need, are not here, because their licence does not allow passing them on.

The files are unchanged copies of the versions Selenarie was tested with; where a folder has a `NOTICE`, read it too. If you hold the rights to something here and want it removed, open a discussion on this page.
"""
ARCHIVE_CARD = """---
license: other
---

# Archive, not for passing on

One archive copy of the SMPL-X and FLAME files that LHM++ and UIKA need, and of what was made from them. Their licence is for non-commercial research and forbids passing them on. **Keep this repository private.** `scripts/make-mirror.py` in Selenarie fills it.
"""


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fill(api, repo: str, private: bool, copies: list, uploads: dict, texts: dict[str, bytes], message: str) -> dict:
    """Add what is missing to `repo` and compare every copy with its original. `copies` is [(repository, version, file, name here)]."""
    from huggingface_hub import CommitOperationAdd, CommitOperationCopy

    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    if api.model_info(repo).private != private:
        sys.exit(f"{repo} should be {'private' if private else 'public'}, but is not")
    have = {s.rfilename for s in api.model_info(repo).siblings}
    todo = [CommitOperationCopy(file, name, src_revision=version, src_repo_id=source, src_repo_type="model") for source, version, file, name in copies if name not in have]
    for name, (path, expected) in uploads.items():
        if name not in have:
            if expected and digest(path) != expected:
                sys.exit(f"{path} is not the file Selenarie was tested with")
            todo.append(CommitOperationAdd(name, str(path)))
    todo += [CommitOperationAdd(name, text) for name, text in texts.items()]
    if todo:
        api.create_commit(repo, todo, commit_message=message)
    return {s.rfilename: s for s in api.model_info(repo, files_metadata=True).siblings}


def main() -> None:
    only = sys.argv[2:]
    if len(sys.argv) < 2 or sys.argv[1].startswith("-") or not set(only) <= set(FOLDERS):
        sys.exit(__doc__)
    from huggingface_hub import HfApi, hf_hub_download

    account = sys.argv[1]
    api = HfApi()
    originals: dict[tuple[str, str], dict] = {}

    def original(source: str, version: str, file: str):
        if (source, version) not in originals:
            originals[source, version] = {s.rfilename: s for s in api.model_info(source, revision=version, files_metadata=True).siblings}
        if file not in originals[source, version]:
            sys.exit(f"{source} has no {file}")
        return originals[source, version][file]

    def check(repo: str, there: dict, copies: list) -> None:
        for source, version, file, name in copies:
            a, b = original(source, version, file), there.get(name)
            if b is None or a.size != b.size or (a.lfs.sha256 if a.lfs else a.blob_id) != (b.lfs.sha256 if b.lfs else b.blob_id):
                sys.exit(f"{repo}: {name} is not the same as {file} in {source}")

    def read(text) -> bytes:
        return text.read_bytes() if isinstance(text, Path) else Path(hf_hub_download(text[0], text[2], revision=text[1])).read_bytes()

    repo = f"{account}/selenarie-models"
    listed: set[str] = set()
    for folder, (title, _, _, _, copies, uploads, licences, notice) in FOLDERS.items():
        plan = [(source, version, item.partition("=")[0], f"{folder}/{item.partition('=')[2] or item.partition('=')[0]}") for source, version, files in copies for item in files]
        listed.update([name for *_, name in plan], [f"{folder}/{n}" for n in uploads])
        if only and folder not in only:
            continue
        for source, version, file, _ in plan:
            original(source, version, file)
        texts = {f"{folder}/{name}": read(text) for name, text in licences.items()}
        if notice:
            texts[f"{folder}/NOTICE"] = (notice + "\n").encode()
        there = fill(api, repo, False, plan, {f"{folder}/{n}": u for n, u in uploads.items()}, texts, f"Add {title}")
        check(repo, there, plan)
        print(f"{folder}: {len(plan) + len(uploads)} files", flush=True)

    rows = ["| Folder | Model | Licence | Original |", "|---|---|---|---|",
            *(f"| `{f}` | {title} | {licence} | {page} |" for f, (title, licence, _, page, *_) in FOLDERS.items())]
    fill(api, repo, False, [], {}, {
        "README.md": CARD.format(repo=repo, noncommercial=", ".join(f"`{f}`" for f, entry in FOLDERS.items() if entry[2]), table="\n".join(rows)).encode(),
        "LICENSES.md": "\n".join(["# Licences", "", *rows, ""]).encode()}, "Describe the mirror")

    info = api.model_info(repo, files_metadata=True)
    files = []
    for s in sorted(info.siblings, key=lambda s: s.rfilename):
        if s.rfilename in listed:
            sha = s.lfs.sha256 if s.lfs else digest(Path(hf_hub_download(repo, s.rfilename, revision=info.sha)))
            files.append({"sha256": sha, "size": s.size, "path": s.rfilename})
    for folder, entry in FOLDERS.items():
        for name, (_, expected) in entry[5].items():
            if expected and any(f["path"] == f"{folder}/{name}" and f["sha256"] != expected for f in files):
                sys.exit(f"{repo}: {folder}/{name} arrived damaged")
    # One file a line: scripts/common.sh reads this without a program for JSON.
    (STAGES / "mirror.json").write_text(f'{{\n"repo": "{repo}",\n"revision": "{info.sha}",\n"files": [\n' + ",\n".join(json.dumps(f) for f in files) + "\n]\n}\n")
    print(f"{repo}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB; wrote stages/mirror.json", flush=True)
    if missing := sorted(listed - {f["path"] for f in files}):
        print("not there yet:", *missing, sep="\n  ", flush=True)
    if only:
        return

    archive = f"{account}/selenarie-archive"
    plan = [(source, version, file, f"{source.split('/')[1]}/{file}") for source, version, names in ARCHIVE for file in names]
    there = fill(api, archive, True, plan, {}, {"README.md": ARCHIVE_CARD.encode()}, "Keep one archive copy")
    check(archive, there, plan)
    print(f"{archive} (private): {len(plan)} files, {sum(there[p[3]].size for p in plan) / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
