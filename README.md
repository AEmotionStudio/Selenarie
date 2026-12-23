# Selenarie

Photo to Gaussian splat, on your own computer. Drop in a photo, or describe something, and get a splat you can look at from every side, clean up, set in motion, film, and use on the web, in a game engine or in Blender.

Selenarie is *selenite*, a pale crystal named after the moon, and *reverie*. It is the sister of Anazurie, which makes textured 3D models.

**This is an early version.** It makes objects, animals and people from one photo or up to eight, and can make them move. It also makes places, such as a room or a garden, from many photos or a video.

## What it does

1. **Cuts the object out** of its background (BEN3 or BiRefNet).
2. **Draws the other sides** of a person, when you have only one photo (FLUX.2 klein 4B).
3. **Makes the splat** (Idol or TripoSplat). The sides the photo does not show are the model's guess; another seed gives another guess. With **two to eight photos of the same object** ReconViaGen makes the splat, and shows the sides as they are. **People** have a model of their own, LHM++, which can use several photos. Without it, in a full-length picture of a person or character the face is only a small patch, so the head is made again from a close-up and put on the body (**Sharper face**).
4. **Cleans and places it:** removes loose specks, turns the side in the photo to the front, and gives it a size in metres.
5. **Makes it move**, if you like: as you describe in a sentence, or as in a video of yours. Your splat keeps its detail; only its parts move.
6. **Films it:** a turntable, a swing, a rise, a push in, or a path through camera positions you save in the viewer. MP4, or WebM, ProRes and PNG with a transparent background.
7. **Writes other file types:** SPZ, SOG, a web page in a single file, GLB, compressed PLY and a collision mesh. A moving splat becomes a web page that plays it, or one numbered file for every frame.

In the viewer you can cut parts away with a lasso or a box, and compare two splats side by side. You can also open a splat you already have (PLY, SPZ, SOG, SPLAT or KSPLAT) and use everything from step 4 on. Only making it move needs models.

## What you need

- Linux and an NVIDIA graphics card. It was built and tested on an RTX 4070 with 12 GB; making a splat needs about 7 GB free.
- 16 GB of memory should be enough for photos; drawing from a description needs more.
- About 7 GB of disk space for the programs and 4 GB for the smallest set of models.
- For moving splats, 32 GB of memory and about 20 GB more disk space (14 GB of models and 6 GB of programs), and another 37 GB to describe the movement in words. The graphics card should be free of other work.
- For people, 14 GB more disk space (8 GB of models and 6 GB of programs).
- For places, 6 GB more disk space for programs, and 3 GB for the model that makes one from a single photo, or 14 GB to have its surroundings made up as well (39 GB while it is set up).
- `git`, `uv`, `node`, `pnpm`, `ffmpeg` and Rust.

## Start

```sh
scripts/setup-comfy.sh    # a private copy of ComfyUI, which runs the models
scripts/setup-tools.sh    # the splat converter
scripts/studio.sh         # builds the page and the server, and prints the address to open
```

The page asks which models you want and downloads them. Everything runs on your computer, and the page answers only to it.

From a terminal:

```sh
scripts/studio.sh run photo.png
scripts/studio.sh run --prompt "a brass owl with green glass eyes"
scripts/studio.sh run --splat scan.ply --set render.move=swing
```

## Making it move

Under **How it moves**, choose *words* and write one movement in a sentence ("it raises its right arm and waves"), or choose *video* and give a video of yours. You can also start a new splat from a video: its first frame, or the moment you choose, is then the photo.

- The video has to start in the pose of the splat, with the whole subject in view all the time. A still camera works best.
- After the driving video is made, the job waits, so that you can look at it before the splat follows.
- **ActionMeshV2, which finds the movement, is for non-commercial use only, and so are the moving splats it makes.** The still splat and films of it are not affected.
- `scripts/setup-motion.sh` needs a ready-made part that fits RTX 40 cards on a recent Linux. On other computers it builds that part, which needs NVIDIA's CUDA toolkit 13 and takes about three hours.

```sh
scripts/studio.sh run --video clip.mp4                    # splat and movement from one video
scripts/studio.sh run photo.png --video clip.mp4
scripts/studio.sh animate <job> --words "it nods slowly"  # a splat you already made
```

## Several photos of one object

Drop two to eight photos on the page and choose **One object, several sides**. Four photos, one from each side, already make a big difference; you need not say where they were taken from. Keep the object the same way up, whole in every photo, and in the same light. The first photo becomes the front.

- It needs about 5.5 GB free on the graphics card and takes about 40 seconds.
- Small lettering can come out garbled.
- **One of its parts is built on Meta's VGGT, which is for non-commercial use**, so the Models page lists it as such.

```sh
scripts/studio.sh run front.png left.png back.png right.png
```

## People

Choose **Person** on the page and give one to eight photos of the same person in the same clothes. One is enough: the page then draws the left side, the back and the right side from it first, which takes just under a minute, and makes the splat from all four. If you have real photos from other sides, add them; they are better than drawn ones. Tick the check box to see the drawn sides before the splat is made, and to draw them again if one is wrong. The pose in the photos does not matter, because LHM++ stands the person up in a pose of its own.

- It needs about 8.5 GB free on the graphics card and takes about half a minute.
- It is made for people and human-like characters. Animals come out with human faces and limbs; use *Object or animal* for them.
- Long dresses stay whole when the person stands *relaxed*. Choose *apart* under **Splat settings** when arms and legs are to move a lot.
- The person cannot follow a video that starts in another pose. Say the movement in words instead.
- **LHM++ needs the body models SMPL-X and FLAME, which are for non-commercial research only, and so are the people made with it.** Its support files come as pickle files, which can run code when opened. The setup reads only the numbers in them and turns them into safetensors; nothing else is opened.

```sh
scripts/studio.sh run front.png side.png back.png --set splat.model=lhmpp  # several photos of one person
scripts/studio.sh run photo.png --set splat.model=lhmpp --set turnaround.sides=around  # one photo
```

## Places

Choose **Place** on the page and give 50 to 150 photos of a room, a garden or a street, or a video of walking through it. COLMAP finds where each picture was taken and gsplat fits the splat to them, so everything in it was in your pictures; nothing is made up. In the viewer you stand inside: drag to look around, walk with W A S D or the arrows, or press **Walk through** to follow the way your pictures were taken. The video follows it too.

- Move sideways and let each picture show at least half of what the one before shows. Only turning where you stand gives no depth.
- Film in one take, without cuts, fades or quick turns. Pictures that do not fit the others are left out, and the page says how many.
- Photos do not tell how large a place is. It is assumed that you held the camera 1.5 m above the floor; you can set the size under **Clean up and place**.
- It needs about 2 GB on the graphics card. Finding the cameras runs on the processor and takes most of the time: about 5 to 10 minutes in all for 100 pictures.
- **Measure the result** holds some pictures back and tells how well the place shows them.

**From a single photo** there are three ways:

- **As it is:** what the photo shows, with its depth, in a few seconds (SHARP). The sharpest, and good for a small camera move; when you go further you see holes.
- **All around:** everything beside and behind the photo is made up to fit it, so that you can turn all the way round (FlashWorld). It takes about a minute. Things from the photo sometimes turn up twice; another seed makes up another place.
- **Walk ahead:** the same, along a way into the photo.

They need about 6 GB on the graphics card. Hold the camera level or let some floor be in the picture: it is found and used to set the place upright. **SHARP is for non-commercial research only and FlashWorld for non-commercial use, and so are the places made with them.**

```sh
scripts/studio.sh run --place holiday/garden           # a folder of photos
scripts/studio.sh run --place walk.mp4 --set place.quality=fine
scripts/studio.sh run --place one.jpg --set place.one_photo="all around"
```

## Good photos

One whole object, sharp, in even light, with nothing in front of it. Light and shadow in the photo stay on the splat. Clear glass comes out foggy.

If feet, heads or tips are missing or foggy, check that **Room around the object** is *roomy*, or try another seed.

For people and characters a large photo helps: the face is taken from it at full size, and a face of a few dozen pixels stays vague.

## Using the results

- **Blender 5.3 or newer:** the SPZ or the GLB; no add-on is needed and it stands upright. For the PLY, set *Forward* to -Z and *Up* to -Y when you import it.
- **Unity 6:** the SPZ, with the free [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) 2.0 or newer. Set the scale of the object to 1, 1, -1, or it is mirrored; its front then faces -Z. The PLY needs a turn of 180 degrees around Z as well.
- **SuperSplat:** the PLY. **Unreal:** the SPZ, with a splat plug-in. **Web:** the SOG, or send the web page as it is.
- **A movement in Blender:** export *Splat for every frame* as *spz*. The `about.txt` in the zip tells how to play it.
- The PLY has y pointing down, as most splat files do. Half a turn around z puts it upright, with the front facing you. In the SPZ y points up, as its rules say. An SPZ from a program that ignores them opens upside down here: set *Tilt* to 180.
- Each model has a licence of its own. The page shows it before you download, and every job on the page lists the models that made it.

## Working on it

- `app/server` (Rust) keeps the queue and serves the page, `app/ui` (Svelte) is the page.
- `stages/<name>` holds one step each: `stage.toml` describes its settings, inputs and results, `run.py` does the work. The page and the command line are built from those descriptions.
- `stages/models.toml` lists the models, with pinned versions and checksums.

```sh
(cd app/server && cargo test && cargo clippy --all-targets -- -D warnings)
(cd app/ui && pnpm check)
stages/comfy/.venv/bin/python -m pytest stages/tests     # needs: uv pip install pytest
```

## Licence

GPL-3.0 (see `LICENSE`). The models, ComfyUI and the converter are separate works under their own licences and are not included. The face finder in `stages/assets` is YuNet by Shiqi Yu, under the MIT licence.
