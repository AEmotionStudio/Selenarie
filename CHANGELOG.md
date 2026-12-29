# Changelog

What changed in Selenarie, newest first. 0.1.0 is the first release, an early one; what came before it is grouped by day. The number behind an entry is its commit. How to use each part, and what it needs, is in the [guide](docs/guide.md).

Models marked *non-commercial* are not for commercial use, and mostly neither is what they make. The page shows each licence before you download a model.

## 0.1.1, 2026-12-29

### Added

- **Our own copies of the models**, [AEmotionStudio/selenarie-models](https://huggingface.co/AEmotionStudio/selenarie-models) on Hugging Face, each with its licence. Selenarie downloads from there first and from the publishers when that fails, so it goes on working when an original moves or disappears. Only the SMPL-X and FLAME files still come from elsewhere, because their licence does not allow passing them on.

### Changed

- **The film is on [YouTube](https://youtu.be/Q-PhNwvfxQY)**, and the README links to it there.

## 0.1.0, 2026-12-28

### Added

- **Selenarie installs with one line.** `install.sh` gets the programs it needs (uv, Node.js, pnpm, Rust, ffmpeg) into Selenarie's own folder, builds it, puts it into the applications menu and opens the page. Before, you had to install each of them yourself. What the computer has already is used.
- **`scripts/studio.sh serve --open`** opens the page in the browser. When Selenarie runs already, it only opens the page.

### Changed

- **The setup scripts of the models are in `scripts/setup`** and without `setup-` in their names. The page runs them, as before; nobody has to run them by hand. After an update from an older version, press Update under Models once.
- **The end of the film** says that nothing was touched up.

## 2026-12-24

### Added

- **A guide** ([docs/guide.md](docs/guide.md)) with the chapters that were in the README, which is now short and shows what Selenarie makes. (`aec6186`)
- **Your ComfyUI's models are used from wherever it is.** Name its folder under Models on the page, or with `scripts/studio.sh models folder`. The folders in its `extra_model_paths.yaml` count too, and a ComfyUI in a usual place is still found by itself. Selenarie only reads there. (`ad733cb`)
- **A film** of what Selenarie does, badges, and links to the maker in the README. (`8e6b6f6`)

### Changed

- **Splats and cut-outs no longer need ComfyUI.** Idol, TripoSplat and BiRefNet now run in Selenarie itself. The same photo and seed give nearly the same splat as before, in about the same time, and a splat asks for 5 GB on the graphics card instead of 7. The small start no longer downloads ComfyUI and takes about 10 GB. What still used a private ComfyUI then: drawing, and movements in words. (`8c987b6`)
- **FLUX.2 klein 4B no longer needs ComfyUI** either. It draws from a description in about 11 seconds instead of 21, and the other sides of a person, with nearly the same pictures for a seed. At the usual picture size it asks for 6.5 GB on the graphics card instead of 9.5. (`dca3900`)
- **MOSS-Image no longer needs ComfyUI** either. Pictures for a seed are nearly the same, and at the usual size it asks for 7 GB on the graphics card instead of 9.5. It is slower than before: about 60 seconds for a picture instead of 40. (`7e12b51`)
- **Movements in words (Wan 2.2) no longer need ComfyUI** either. Five seconds take about 95 seconds, a little longer than before. The video asks for about 4 GB on the graphics card instead of 7; finding the movement in it needs more, as before. For the same seed the movement is much the same, not every frame. (`21b3012`)
- **Qwen-Image 2.1 no longer needs ComfyUI, and with it nothing does.** It draws in about 25 seconds instead of 44, with nearly the same picture for a seed, and asks for 8.5 GB on the graphics card instead of 9.5. The 7 GB of programs that came with it are gone; if you have them, you can delete the folder `stages/comfy`. The larger version of the model with its Turbo LoRA is no longer taken instead of the Turbo file. (`679a23c`)
- **Selenarie has a Python environment of its own**, apart from ComfyUI's. After an update, press Update under Models once. (`8c987b6`)
- **Models you already have are found more often:** in ComfyUI's older folder names (`unet`, `clip`), in linked folders and in subfolders. The search runs at every start, and whenever you open Models. (`8c987b6`)
- **The film's camera goes along with a person who really walks** (*Walking* set to *travels*), so they fill the picture. It used to show the whole way, with a small person in it. A camera move planned by hand stays where you put it. (`3c2c5bf`)
- **The README's pictures and film are no longer in the repository** but in the release [assets-v1](https://github.com/AEmotionStudio/Selenarie/releases/tag/assets-v1), which makes the download smaller. (`8e6b6f6`)

### Fixed

- **Selenarie did not start** after its folder was moved, when only the small start was installed. (`8c987b6`)
- **A models folder on a disk that is not connected** no longer stops the start without a word; there is a warning now. (`8c987b6`)
- **MOSS-Image misread some words of a description** in the first version without ComfyUI (`7e12b51`), because numbers were rounded too early. (`21b3012`)
- **A damaged model file is named**, instead of a long error from the program that read it. (`8c987b6`)
- **A job started in the terminal could wait for ever** after it had finished, when its last message came before the queue was empty. (`e37aa91`)
- **Places that came out bent or could not be made.** COLMAP begins with two pictures picked partly by chance, and an unlucky pair spoiled the whole place. It now begins again when the pictures fit badly, up to five times, and keeps the best attempt. (`e37aa91`)
- **Films of places had ragged, empty edges**, most of all at the start of a walk. The camera now never shows more than the pictures cover, also when they were held tilted down, were zoomed in or were taken with a long lens, and in a film wider than they are. (`33d123f`)
- **Films of places have the shape of your photos or video** unless you choose another. They were always wide before, also for upright pictures. (`33d123f`)
- **Crumbs hung in the air** between a hand and the leg it had rested on when a splat was made to move. (`33d123f`)
- **White fur burned out** when SAM 3D Objects made a splat from a dark photo. (`33d123f`)
- **Animals photographed from above fell over** with SAM 3D Objects. (`33d123f`)
- **A step could be run again before its splat existed**, which failed and ended a job that was waiting to be checked. This is refused now, and says what to do first. (`33d123f`)
- **The camera move "by hand" without saved positions** failed only after the splat had been made. It is now offered once there are positions. (`33d123f`)
- **A background colour that is none** is refused at once and no longer when the film is made. (`33d123f`)
- **Lists in the terminal** ended with an error when they were cut short, as in `studio stages | head`. (`33d123f`)

## 2026-12-23

### Added

- **Heads that talk** (UIKA, *non-commercial*). One to eight photos of a face become a head that says typed words in English (Kokoro), follows a voice recording (Audio2Expression) or copies a face in a video (Face Landmarker). The page lists these three together, also as *non-commercial*. The sound is in the film, the viewer and the exported web page. (`ad31991`)
- **People move by their joints**, fingers included: as described in words (Kimodo) or as someone in a video does (GEM-X). (`ad31991`)
- **Places** from many photos or a video of walking through (COLMAP and gsplat). In the viewer you can walk inside; the film and the web page follow the way the pictures were taken. (`15ec973`)
- **Places from one photo:** as it is (SHARP, *non-commercial*), or with everything around it made up (FlashWorld, *non-commercial*). (`15ec973`)
- **Places from two to 48 photos at once** (ZipSplat, *non-commercial*). It is chosen automatically below eight photos, and copes with bare walls, where COLMAP finds no hold. (`8cb0dcc`)
- **Places as coloured points:** a *Points* view, and a point cloud (PLY) to download. (`e96f245`)
- **Scenes that move**, from up to ten seconds of video (NeoVerse). They play in the viewer, the film and the web page. (`2681113`)
- **A person just as filmed** (4DAnyone, *non-commercial*): five seconds of video become a splat whose hair and clothes move as they really did. (`458db62`)
- **SAM 3D Objects** as a second choice beside Idol, for real photos of everyday things. Its light and colours are fitted to the photo. (`707c4c6`)
- **A small start** among the models, enough to make a splat from a photo, which is now what the page suggests first. (`29b98c4`)
- **Notices for the work of others** that is included, in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md). (`29b98c4`)

### Changed

- **Jobs wait instead of failing** when the graphics card is busy, or memory or disk space is short. The page says what a job is waiting for. (`5ddaaa3`)
- **Installing on other computers.** gsplat comes ready made for the GTX 16 and RTX 20 to 50 series and for Ubuntu 22.04 or newer; elsewhere the setup builds it. Starting names every missing tool, and a card or driver that is too old. Only an RTX 4070 has been tried so far. (`29b98c4`)
- **The page marks models that cannot run on an RTX 50 card**, because their programs are older than the card, and counts the disk space needed while files are converted. (`29b98c4`)
- **Setups** fetch changed versions, take up downloads that were broken off, and survive moving the folder. (`29b98c4`)
- **Films of anything that moves are written about ten times faster**, and can have the shape of the video they were made from. (`2681113`)
- ***Free space* asks** before it deletes an earlier version of a splat. (`5ddaaa3`)

### Fixed

- **A crash or power cut in the middle of a rerun** no longer loses the earlier result; it is put back at the next start. (`5ddaaa3`)
- **Stopping the server stops the step that was running.** One that a crash left behind is stopped at the next start. (`5ddaaa3`)
- **Failed saves are shown** instead of passing unnoticed. (`5ddaaa3`)
- **Settings of one kind of job no longer reach another kind**, such as those for a place in a job for an object. (`5ddaaa3`)
- **Exports that hung for ever.** The splat converter very rarely gets stuck, and is now started again. (`c32c77d`)
- **Exports name the models that really made them**, and after a rerun a late reply no longer replaces newer news on the page. (`ad31991`)

## 2026-12-22

### Added

- **Selenarie itself**, begun from the code of its sister Anazurie. (`e8d80c3`)
  - **A splat from one photo or a description.** The background is cut out (BEN3 or BiRefNet), the splat is made (Idol or TripoSplat), cleaned, turned to the front and given a size. Pictures from a description are drawn by FLUX.2 klein 4B, MOSS-Image or Qwen-Image 2.1 (*non-commercial*).
  - **Movement** from words (Wan 2.2) or from a video, by way of ActionMeshV2 (*non-commercial*).
  - **A viewer** with a lasso and a box to cut parts away, two splats side by side, and camera positions for a film. Splats you already have can be opened too (PLY, SPZ, SOG, SPLAT, KSPLAT).
  - **Films** as MP4, or as WebM, ProRes or PNG with a transparent background.
  - **Files:** PLY, compressed PLY, SPZ, SOG, GLB, a web page in a single file and a collision mesh. A moving splat becomes a web page that plays it, or one file for every frame.
  - **A page and a command line**, with a queue, and a list of models that shows each licence.
- **People from one to eight photos** (LHM++, *non-commercial*). Long dresses stay whole. (`e924363`)
- **Sharper faces:** in a full-length picture the head is made again from a close-up and joined to the body. (`e924363`)
- **The other sides of a person drawn from one photo** (FLUX.2 klein 4B), before the splat is made from all four. (`2effbf1`)
- **One object from two to eight photos** (ReconViaGen, *non-commercial*). (`d237b9b`)
- **How to use the files** in Blender 5.3 (`e03d13b`) and in Unity 6 (`ddbb092`), as tested there.

### Changed

- **Several photos in the terminal now mean one object** seen from several sides, unless the person model is chosen. (`d237b9b`)

### Fixed

- **SPZ files opened upside down** in Blender. They are now written and read with y pointing up, as the rules of SPZ say. (`e03d13b`)
- **The 3D view lay over the movement panel** in a short window; the middle column now scrolls. (`9ba41b4`)
- **The page fits phone-sized windows.** (`d237b9b`)
