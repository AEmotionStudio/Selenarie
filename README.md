<div align="center">

<img src="app/ui/src/lib/logo.svg" alt="" width="120">

# Selenarie

**Photo to Gaussian splat, on your own computer.**

[![Licence: GPL-3.0](https://img.shields.io/badge/License-GPLv3-red?style=for-the-badge)](LICENSE)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux-blue?style=for-the-badge&logo=linux&logoColor=white)](#what-you-need)
[![Graphics card: NVIDIA RTX](https://img.shields.io/badge/GPU-NVIDIA_RTX-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#what-you-need)
[![Splats: PLY, SPZ, SOG, GLB](https://img.shields.io/badge/Splats-PLY_·_SPZ_·_SOG_·_GLB-8b83d9?style=for-the-badge)](docs/guide.md#using-the-results)
[![Runs locally](https://img.shields.io/badge/Runs-100%25_locally-brightgreen?style=for-the-badge)](#start)
[![Server: Rust](https://img.shields.io/badge/Server-Rust-555555?style=for-the-badge&logo=rust&logoColor=white)](app/server)
[![Page: Svelte](https://img.shields.io/badge/Page-Svelte-FF3E00?style=for-the-badge&logo=svelte&logoColor=white)](app/ui)

[![Tests](https://img.shields.io/github/actions/workflow/status/AEmotionStudio/Selenarie/tests.yml?branch=main&style=for-the-badge&label=Tests)](https://github.com/AEmotionStudio/Selenarie/actions/workflows/tests.yml)
[![Last commit](https://img.shields.io/github/last-commit/AEmotionStudio/Selenarie?style=for-the-badge&label=Last%20Update&color=orange)](https://github.com/AEmotionStudio/Selenarie/commits)
[![Activity](https://img.shields.io/github/commit-activity/m/AEmotionStudio/Selenarie?style=for-the-badge&label=Activity&color=yellow)](https://github.com/AEmotionStudio/Selenarie/commits)

<!-- The pictures and films shown here live in the "README media" release, tag assets-v1, so the repository stays small.
     To replace one: gh release upload assets-v1 FILE --clobber -->

[![Watch the film: pictures become splats, a ship forms out of its points, and a castle is flown through](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-showcase.webp)](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-showcase.mp4)

[▶ Watch the film with sound](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-showcase.mp4)

*Every splat in it was made with Selenarie and nothing was touched up; only the waiting times are left out. Castle filmed by [ProtoplasmaKid](https://commons.wikimedia.org/wiki/File:Sobrevuelo_Castillo_de_Chapultepec.webm), CC0.*

[What it makes](#what-it-makes) • [The page](#the-page) • [What you need](#what-you-need) • [Start](#start) • [Models and licences](#models-and-what-you-may-do-with-the-results) • [Guide](docs/guide.md)

</div>

---

Drop in a photo, or describe something, and get a splat: a 3D picture made of soft, coloured points that you can look at from every side. Clean it up, make it move, film it, and use it on the web, in a game engine or in Blender. Nothing leaves your computer.

![Four splats turning round, each beside the one picture it was made from](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-hero.webp)

*Each made from the one picture beside it, with the standard settings, as it came out. The pictures were drawn from a description by FLUX.2 klein 4B; the splats are by Idol. The sides the picture does not show are the model's guess.*

**This is an early version**, built and tested on one computer with an RTX 4070. The name is from *selenite*, a pale crystal named after the moon, and *reverie*. Its sister [Anazurie](https://github.com/AEmotionStudio/Anazurie) makes textured 3D models.

## What it makes

| | From | More |
|---|---|---|
| **Objects and animals** | one photo, a description, or two to eight photos of the same thing | [What happens](docs/guide.md#from-a-photo-to-a-splat), [good photos](docs/guide.md#good-photos), [several photos](docs/guide.md#several-photos-of-one-object) |
| **People** | one to eight photos, a description, or a video | [People](docs/guide.md#people) |
| **Heads that talk** | one to eight photos or a description, then your words, a recording or a video of a face | [Heads that talk](docs/guide.md#heads-that-talk) |
| **Places** | a video of walking through, many photos, a few, or just one | [Places](docs/guide.md#places) |
| **Scenes that move** | a few seconds of video | [Scenes that move](docs/guide.md#a-scene-that-moves) |

### Make it move

![A splat of a person in a field jacket raising a hand to wave, and a splat of a small yellow robot waving its arms](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-moving.webp)

*"A person raises the right hand and waves", and "the robot waves both arms up and down and tilts its head from side to side". Say it in a sentence, or give a video to follow. The person was made by LHM++ from one picture and moved by Kimodo; the robot follows a video that Wan 2.2 made, by way of ActionMeshV2. This picture is for non-commercial use only.* [How it works](docs/guide.md#making-it-move)

### Walk through a place

![Above, a frame of a garden video, the splat made from it and the same view as coloured points; below, three views further along the path in the splat](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-place.jpg)

*Half a minute of video became a garden you can walk through. Above: a frame of the video, the splat from the same spot, and its point cloud. Below: further along the path. Everything in it was in the video; what the camera did not see, such as the upper sky, stays empty. Video: [Easton Lodge walled kitchen garden](https://commons.wikimedia.org/wiki/File:Easton_Lodge_Walled_Kitchen_Garden_box_hedge_path_walk_Little_Easton_Essex,_England.webm) by Acabashi, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); this picture is under the same licence.* [How it works](docs/guide.md#places)

## The page

![The page: settings on the left, the splat in the viewer, the job and its steps on the right](https://github.com/AEmotionStudio/Selenarie/releases/download/assets-v1/selenarie-page.jpg)

1. **Drop a photo** on the left, or choose *Words*, *Video* or *Splat* to start from a description, a film or a splat you already have.
2. **Press the button** and watch the steps: the background is cut out, the splat is made, cleaned, turned to face you and filmed. On an RTX 4070 a splat from one photo takes about two minutes.
3. **Look at it from every side.** Cut parts away with a lasso or a box, compare two splats side by side, or save camera positions for a film of your own.
4. **Download it:** PLY, SPZ, SOG, a web page in a single file and an MP4 film are made by themselves. Under *Other file types settings* and *Video settings* you can also have GLB, and films as WebM, ProRes or PNG with a transparent background. Places come with a point cloud. [Where to use them](docs/guide.md#using-the-results)

You can also open a splat you already have (PLY, SPZ, SOG, SPLAT or KSPLAT) to clean, film and export it.

## What you need

- **Linux**, 64-bit, as new as Ubuntu 22.04 or newer. It does not run on Windows or macOS.
- **An NVIDIA graphics card**, with NVIDIA's driver 580 or newer. AMD and Intel cards do not work. It was built and tested on an RTX 4070 with 12 GB; making a splat from a photo needs about 5 GB free, and drawing with FLUX.2 klein 4B about 6.5 GB at the usual picture size, with MOSS-Image about 7 GB and with Qwen-Image 2.1 about 8.5 GB.

  | Card | What works |
  |---|---|
  | RTX 40 with 12 GB or more | Everything; tested on an RTX 4070 |
  | RTX 20 and 30 with 12 GB or more | Meant to work, not tried yet |
  | Any of these with 8 GB | Not tried yet. Splats from photos, and drawing with FLUX.2 klein 4B or MOSS-Image, should work when little else uses the card. Qwen-Image 2.1, people, making objects move and scenes that move need more and will stop. Places from many photos, and heads from one to three, should fit |
  | 6 GB or less, so every GTX 16 | Most jobs will stop |
  | RTX 50 | Not tried yet. LHM++ (people), UIKA (heads), SAM 3D Objects and ReconViaGen (several photos of one object) cannot run, because their programs are older than the card; the page marks them |
  | GTX 10 and older | Nothing |

- **Memory:** 32 GB is advised. 16 GB should be enough for photos and for drawing from a description.
- **Disk space:** about 10 GB for the small start, which makes splats from photos. Each further thing takes between 6 and 57 GB; see [the list](docs/guide.md#disk-space).
- **Nothing else.** The installer gets the programs Selenarie is built and run with (uv, Node.js, pnpm, Rust and ffmpeg) into Selenarie's own folder, about 1.4 GB, unless your computer has them already. Only when git, curl, a C compiler, xz or the Vulkan loader is missing does it ask for your password, to install those with your system's package manager (apt, dnf, pacman or zypper).

## Start

Paste this line into a terminal:

```sh
curl -fsSL https://raw.githubusercontent.com/AEmotionStudio/Selenarie/main/install.sh | bash
```

It puts Selenarie into the folder `Selenarie` in your home folder and into your applications menu, and opens the page in your browser. From then on, start it from the menu. To read the script first, or to choose the folder yourself, get the folder and run it there:

```sh
git clone https://github.com/AEmotionStudio/Selenarie.git
cd Selenarie
./install.sh
```

The page works only on this computer, not from others on your network. The first time, it asks which models you want. **Small start** is already ticked; it is enough for splats from photos and has no licence to accept. Press **Save and download**, wait, then drop in a photo. Descriptions, people, heads, places and movement need more models, which you can add at any time under **Models**. Do you use ComfyUI? Selenarie also uses the model files you have there; see [the guide](docs/guide.md#models-you-already-have-in-comfyui). To stop Selenarie, close its terminal window or press Ctrl-C in it.

Or work in the terminal, in that folder:

```sh
scripts/studio.sh models                      # choose and download models; do this first
scripts/studio.sh run photo.png               # works with the small start
scripts/studio.sh run --prompt "a brass owl"  # needs a model that draws, such as FLUX.2 klein 4B
scripts/studio.sh run --place walk.mp4        # needs COLMAP and gsplat
scripts/studio.sh run --splat scan.ply --set render.move=swing   # a splat you already have
scripts/studio.sh --help
```

## Models and what you may do with the results

Selenarie comes without models. You choose them in the page. **Each has a licence of its own, and some also limit what you may do with the results.** Models for commercial use have nothing to accept; for the others you accept the licence before the download. Every job lists the models that made it.

They are downloaded from [our copies on Hugging Face](https://huggingface.co/AEmotionStudio/selenarie-models), or from their publishers when those cannot be reached, and every file is checked to be the one Selenarie was tested with. The body and head files SMPL-X and FLAME, for people and heads, always come from where the makers of LHM++, UIKA and LAM publish them.

| For | Commercial use allowed (* within limits) | Non-commercial or research only |
|---|---|---|
| Drawing from a description | FLUX.2 klein 4B, MOSS-Image | Qwen-Image 2.1 |
| Cutting out | BiRefNet, BEN3* | |
| Objects and animals | Idol*, TripoSplat*, SAM 3D Objects* | ReconViaGen (several photos) |
| People and heads | | LHM++, UIKA |
| Movement | | ActionMeshV2, and what makes heads talk; Kimodo, GEM-X and Wan 2.2 are open but work only together with a model from this column |
| Places | COLMAP and gsplat | ZipSplat, SHARP, FlashWorld |
| Scenes that move | NeoVerse | 4DAnyone |

**A splat that you make move is always for non-commercial use.** Wan 2.2 draws a video that ActionMeshV2 then follows, and Kimodo and GEM-X move people made by LHM++. The still splats of objects are not affected, nor are scenes that NeoVerse makes.

\* BEN3, Idol and TripoSplat use Meta's DINOv3, and SAM 3D Objects has Meta's SAM licence; both forbid some uses, such as military ones. NeoVerse is Apache-2.0, but was trained further from Tencent's WorldMirror, whose own licence leaves out the EU, the UK and South Korea.

The page and `stages/models.toml` have the details; the publisher's own page is what counts.

## Updating, moving and removing

- **Update:** run the line above again, or `git pull` and `./install.sh` in the folder. When newer programs belong to your models, the page offers them under **Models**.
- **Move:** stop it, move the whole folder, then start it once with `scripts/studio.sh` in its new place, which also corrects the entry in the menu.
- **Remove:** everything is in this one folder: your splats in `jobs`, the models in `models`. Take it out of the menu with `scripts/menu.sh remove`, delete the folder, and it is gone. Only uv, pnpm and Rust keep copies of what they downloaded in your home folder, which other projects may use too. `uv cache clean` deletes uv's, by far the largest.

## Working on it

- `app/server` (Rust) keeps the queue and serves the page, `app/ui` (Svelte) is the page.
- `stages/<name>` holds one step each: `stage.toml` describes its settings, inputs and results, `run.py` does the work. The page and the command line are built from those descriptions.
- `stages/models.toml` lists the models, with pinned versions and checksums. `scripts/setup` has one script for each family of models; the page runs it when you choose such a model, so nobody has to run them by hand.

```sh
(cd app/server && cargo test && cargo clippy --all-targets -- -D warnings)
(cd app/ui && pnpm check)
uv pip install --python stages/core/.venv/bin/python pytest
stages/core/.venv/bin/python -m pytest stages/tests     # the small start makes this environment
```

gsplat, which fits places and moving splats, has no ready-made release for this version of PyTorch. The one in `vendor/wheels` is for the GTX 16 and RTX 20 to 50 series. Where it does not work the setup builds one, which needs NVIDIA's CUDA toolkit 13; `scripts/build-wheels.sh` makes it anew.

## Licence

GPL-3.0 (see [LICENSE](LICENSE)). The models and the converter are separate works under their own licences and are not included. What is included of others is listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

---

<div align="center">

**Developed by [Æmotion Studio](https://aemotionstudio.org/)**

[![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://www.youtube.com/@aemotionstudio/videos)
[![Discord](https://img.shields.io/badge/Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white)](https://discord.gg/UzC9353mfp)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-F16061?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/aemotionstudio)

</div>
