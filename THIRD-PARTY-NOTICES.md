# Third-party notices

Selenarie itself is under the GNU General Public License, version 3 ([LICENSE](LICENSE)). This file lists the work of others that is included in this repository or built into the program, and points to what is downloaded when you set it up.

## Included in this repository

| What | Where | Licence |
|---|---|---|
| [gsplat](https://github.com/nerfstudio-project/gsplat) 1.6.0, by the Nerfstudio Team and contributors, with parts by NVIDIA. Compiled from commit `512d366b67073d77ca099ede742683c165dfc23b` without changes to its code, and without the parts Selenarie does not use; `scripts/build-wheels.sh` does it again. It contains [GLM](https://github.com/g-truc/glm) (MIT) by G-Truc Creation. | `vendor/wheels` | Apache-2.0, see [gsplat-LICENSE](vendor/wheels/gsplat-LICENSE) |
| YuNet, a face finder by Shiqi Yu, from [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | `stages/assets` | MIT, see [face_detection_yunet.LICENSE](stages/assets/face_detection_yunet.LICENSE) |
| The networks of [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat), by VAST, which Idol shares. With changes, named at the top of the file. | `stages/native/triposplat.py` | MIT, see [triposplat.LICENSE](stages/native/triposplat.LICENSE) |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), by Peng Zheng and others, as written for [ComfyUI](https://github.com/comfyanonymous/ComfyUI). With changes, named at the top of the file. | `stages/native/birefnet.py` | GPL-3.0 (ComfyUI) and MIT, see [birefnet.LICENSE](stages/native/birefnet.LICENSE) |
| The networks of [FLUX.2](https://github.com/black-forest-labs/flux2) klein, by Black Forest Labs, and of Qwen3, from [transformers](https://github.com/huggingface/transformers) by Hugging Face, written after [ComfyUI](https://github.com/comfyanonymous/ComfyUI). With changes, named at the top of the file. | `stages/native/flux2.py` | GPL-3.0 (ComfyUI) and Apache-2.0, see [flux2.LICENSE](stages/native/flux2.LICENSE) |
| The networks of [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), by the OpenMOSS Team, and of Qwen3.5, from [transformers](https://github.com/huggingface/transformers) by Hugging Face, written after [ComfyUI](https://github.com/comfyanonymous/ComfyUI). With changes, named at the top of the file. | `stages/native/moss.py` | GPL-3.0 (ComfyUI) and Apache-2.0, see [flux2.LICENSE](stages/native/flux2.LICENSE) |
| The networks of [Wan 2.2](https://github.com/Wan-Video/Wan2.2), by the Alibaba Wan Team, and of UMT5, written after [ComfyUI](https://github.com/comfyanonymous/ComfyUI). With changes, named at the top of the file. | `stages/native/wan.py` | GPL-3.0 (ComfyUI) and Apache-2.0, see [flux2.LICENSE](stages/native/flux2.LICENSE) |
| The networks of [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), by the Qwen-Image Team, from [diffusers](https://github.com/huggingface/diffusers) by Hugging Face, and of the VAE of [Wan 2.2](https://github.com/Wan-Video/Wan2.2), by the Alibaba Wan Team, written after [ComfyUI](https://github.com/comfyanonymous/ComfyUI). With changes, named at the top of the file. The model itself is not included and has a licence of its own. | `stages/native/qwen.py` | GPL-3.0 (ComfyUI) and Apache-2.0, see [flux2.LICENSE](stages/native/flux2.LICENSE) |
| How [Qwen3](https://huggingface.co/Qwen/Qwen3-4B) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B) split text into tokens, by Alibaba Cloud. The lists of Qwen3.5 are put in one packed file. | `stages/assets/qwen_merges.txt`, `stages/assets/qwen35_words.txt.xz` | Apache-2.0, see [qwen_merges.LICENSE](stages/assets/qwen_merges.LICENSE) |
| How ComfyUI gets from noise to a splat or a picture: its steps, its random draws and its limits | `stages/idollib.py`, `stages/kleinlib.py`, `stages/mosslib.py`, `stages/qwenlib.py`, `stages/wanlib.py`, `stages/picturelib.py`, `stages/native/triposplat.py`, `stages/native/packed.py` | GPL-3.0 |

## Built into the page

[three.js](https://github.com/mrdoob/three.js), [Svelte](https://github.com/sveltejs/svelte) and [Spark](https://github.com/sparkjsdev/spark) are fetched when the page is built. They are also in every *Web page that moves* you export, so keep their notices with it when you pass it on. All three are under this licence:

```
MIT License

Copyright © 2010-2026 three.js authors
Copyright (c) 2016-2026 Svelte Contributors
Copyright © 2025 WORLD LABS TECHNOLOGIES, INC. (Spark)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## In the documentation

The pictures and films of the README are not in the repository. They are files of the release [assets-v1](https://github.com/AEmotionStudio/Selenarie/releases/tag/assets-v1).

[selenarie-place.jpg](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-place.jpg) is made from the video [Easton Lodge Walled Kitchen Garden box hedge path walk](https://commons.wikimedia.org/wiki/File:Easton_Lodge_Walled_Kitchen_Garden_box_hedge_path_walk_Little_Easton_Essex,_England.webm) by Acabashi, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The picture shows one frame of it, and views of a splat and a point cloud made from it. It is under the same licence, not under the GPL.

[selenarie-moving.webp](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-moving.webp) and the film, [selenarie-showcase.mp4](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-showcase.mp4) with its short version [selenarie-showcase.webp](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-showcase.webp), show splats made with LHM++ (which uses SMPL-X and FLAME) and ActionMeshV2. They are for non-commercial use only, and not under the GPL.

The castle in the film is made from the video [Sobrevuelo Castillo de Chapultepec](https://commons.wikimedia.org/wiki/File:Sobrevuelo_Castillo_de_Chapultepec.webm) by ProtoplasmaKid, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The music was made for the film.

## Built into the server

The Rust crates named in `app/server/Cargo.lock`, under MIT, Apache-2.0, BSD and similar permissive licences. Whoever passes on a built copy has to include their notices with it.

## Downloaded when you set Selenarie up

None of this is part of the repository. Each item is downloaded to your computer and stays under its own licence.

| Program | Licence |
|---|---|
| [splat-transform](https://github.com/playcanvas/splat-transform) and PlayCanvas | MIT |
| [COLMAP](https://github.com/colmap/colmap), as pycolmap | BSD-3-Clause |
| Python packages, among them PyTorch and NVIDIA's CUDA libraries | those of their publishers |

The code and the weights of the models are listed in `stages/models.toml` with their licences and sources. The page shows each before it is downloaded, and the top of every `scripts/setup/*.sh` names what that script fetches and under which terms.

Copies of the models are kept in a separate repository, [selenarie-models](https://huggingface.co/AEmotionStudio/selenarie-models), with each model's licence and notices beside it. SMPL-X and FLAME are not among them, because their licence does not allow passing them on.
