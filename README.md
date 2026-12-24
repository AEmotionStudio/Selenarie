# Selenarie

Photo to Gaussian splat, on your own computer. Drop in a photo, or describe something, and get a splat you can look at from every side, clean up, set in motion, film, and use on the web, in a game engine or in Blender.

Selenarie is *selenite*, a pale crystal named after the moon, and *reverie*. It is the sister of Anazurie, which makes textured 3D models.

**This is an early version.** It makes objects, animals and people from one photo or up to eight, and can make them move. It also makes places, such as a room or a garden, from many photos or a video, and moving scenes from a few seconds of video.

## What it does

1. **Cuts the object out** of its background (BEN3 or BiRefNet).
2. **Draws the other sides** of a person, when you have only one photo (FLUX.2 klein 4B).
3. **Makes the splat** (Idol or TripoSplat). The sides the photo does not show are the model's guess; another seed gives another guess. **SAM 3D Objects** is a second choice for real photos of everyday things, such as cars, animals and furniture: its hidden sides are often cleaner, but its patterns less exact, and drawings and figures come out better with Idol. With **two to eight photos of the same object** ReconViaGen makes the splat, and shows the sides as they are. **People** have a model of their own, LHM++, which can use several photos. Without it, in a full-length picture of a person or character the face is only a small patch, so the head is made again from a close-up and put on the body (**Sharper face**).
4. **Cleans and places it:** removes loose specks, turns the side in the photo to the front, and gives it a size in metres.
5. **Makes it move**, if you like: as you describe in a sentence, or as in a video of yours. Your splat keeps its detail; only its parts move.
6. **Films it:** a turntable, a swing, a rise, a push in, or a path through camera positions you save in the viewer. MP4, or WebM, ProRes and PNG with a transparent background.
7. **Writes other file types:** SPZ, SOG, a web page in a single file, GLB, compressed PLY and a collision mesh. A moving splat becomes a web page that plays it, or one numbered file for every frame.

In the viewer you can cut parts away with a lasso or a box, and compare two splats side by side. You can also open a splat you already have (PLY, SPZ, SOG, SPLAT or KSPLAT) and use everything from step 4 on. Only making it move needs models.

## What you need

- **Linux**, 64-bit, as new as Ubuntu 22.04 or newer. It does not run on Windows or macOS.
- **An NVIDIA graphics card**, with NVIDIA's driver 580 or newer. AMD and Intel cards do not work. It was built and tested on an RTX 4070 with 12 GB; making a splat needs about 7 GB free.

  | Card | What works |
  |---|---|
  | RTX 40 | Everything; this is what it was tested on |
  | RTX 20 and 30, GTX 16 | Meant to work, not tried yet; mind the graphics memory |
  | RTX 50 | Not tried yet. LHM++ (people), UIKA (heads), SAM 3D Objects and ReconViaGen (several photos of one object) cannot run, because their programs are older than the card; the page marks them |
  | GTX 10 and older | Nothing |

- **Memory:** 32 GB is advised. 16 GB should be enough for photos; drawing from a description needs more.
- **Disk space:** about 11 GB for the small start, which makes splats from photos: 7 GB of programs and 4 GB of models. The page shows what your choice takes before it downloads anything.

  | For | More disk space | While it is set up |
  |---|---|---|
  | Drawing from a description | 8 to 17 GB | |
  | Several photos of one object | 15 GB | |
  | People | 14 GB | |
  | Moving people: by words, from a video | 8 GB, and 8 GB more | |
  | Heads that talk | 18 GB, 6 of them shared with people | |
  | Moving splats | 20 GB, and 37 GB for movements in words | |
  | Places | 6 GB of programs, which the next five need too | |
  | – from a few photos | 3 GB | 9 GB |
  | – from a single photo | 3 GB | 6 GB |
  | – with made-up surroundings | 14 GB | 39 GB |
  | – scenes that move | 4 GB | 11 GB |
  | – people just as filmed | 13 GB, and what finds the movement in a video | 28 GB |

- **These programs:**

  | Program | Version | Where from |
  |---|---|---|
  | git, curl, ffmpeg, a C compiler (gcc) | any | your system's package manager |
  | [uv](https://docs.astral.sh/uv) | any recent one | its website; it also gets the right Python |
  | [Node.js](https://nodejs.org) | 22.12 or newer | its website; Ubuntu 24.04's own is too old |
  | [pnpm](https://pnpm.io) | 12 or newer | `npm install --global pnpm` |
  | [Rust](https://rustup.rs) | 1.89 or newer | rustup; Ubuntu 24.04's own is too old |

## Start

```sh
git clone https://github.com/AEmotionStudio/Selenarie.git
cd Selenarie
scripts/studio.sh         # builds the page and the server, and prints the address to open
```

When something is missing, it says what. The page asks which models you want and downloads them, with the programs that run them; the first time that takes a while. Everything runs on your computer, and the page answers only to it.

When another program is using the graphics card or the memory, a job waits until there is room, for up to 12 hours, and the jobs behind it wait too. Nothing begins with less than 4 GB free on the disk. You can change both with `STUDIO_WAIT_MINUTES` and `STUDIO_MIN_FREE_DISK_GB`.

Each step may use up to 20 GB of memory, and always leaves 3 GB to your other programs. `STUDIO_MEM_MAX=12G` lowers that.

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
- People made with LHM++ move in a better and faster way; see **People**.
- **ActionMeshV2, which finds the movement, is for non-commercial use only, and so are the moving splats it makes.** The still splat and films of it are not affected.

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
- It is made for people and human-like characters. Animals come out with human faces and limbs; use *Object* for them.
- Long dresses stay whole when the person stands *relaxed*. Choose *apart* under **Splat settings** when arms and legs are to move a lot.
- **Make it move** turns the person's joints, so limbs and face keep their shape. Say what the person does ("a person walks forward and waves"), which takes half a minute (Kimodo), or choose a video: the person then moves as whoever is in it, fingers included, in a minute or two (GEM-X). It can show anyone in any pose; the whole body should be in view.
- Or choose **Video** and **Person** to make the person and the movement from the same video.
- Clothes and hair go along stiffly, and a long skirt parts between the legs at large steps. The face does not move. **Just as filmed**, below, has both, but only the movement of the video.
- *Walking* says whether the person walks on the spot or really goes somewhere.
- **LHM++ needs the body models SMPL-X and FLAME, which are for non-commercial research only, and so are the people made with it.** Its support files come as pickle files, which can run code when opened. The setup reads only the numbers in them and turns them into safetensors; nothing else is opened.

```sh
scripts/studio.sh run front.png side.png back.png --set splat.model=lhmpp  # several photos of one person
scripts/studio.sh run photo.png --set splat.model=lhmpp --set turnaround.sides=around  # one photo
scripts/studio.sh animate <job> --words "a person jumps for joy"                       # moved by the skeleton
scripts/studio.sh run --video dance.mp4 --set splat.model=lhmpp                        # person and movement from one video
```

### Just as filmed

Choose **Video**, **Person** and **Just as filmed**: five seconds of a person become a splat that you can look at from all sides, with hair that swings and clothes that crease as they did (4DAnyone). Each moment has splats of its own, so the person cannot be given another movement afterwards.

- **It takes about 45 minutes** and needs about 8 GB free on the graphics card and 12 GB of memory. Most of that is spent making up what twelve cameras around the person would have filmed. Another **Quality** afterwards takes only the last third of the time, as long as those views are kept.
- One person, from head to foot and large in the picture, with a camera that stands still. Room around the arms helps. Choose where the five seconds begin under Settings; a shorter video, from two seconds on, makes a shorter splat.
- What the video does not show, such as the back, is made up. Another seed makes up another back.
- Very fast hands blur, as they do in the video.
- **Its four-step part is for non-commercial use, and so are the people made with it.** The rest of it is open.

```sh
scripts/studio.sh run --place dance.mp4 --set place.moving=true --set place.filmed=person --set place.clip_start=12
```

## Heads that talk

Choose **Head** on the page and give one to eight photos of the same person (UIKA). One from the front is enough; a few more from both sides give a better likeness. When the head is made, choose **Make it move**:

- **Say these words:** you type, a computer voice speaks in English (Kokoro, ten voices), and the face moves with it.
- **Follow a voice:** a recording of up to 90 seconds, in any language. One voice without music works best.
- **Follow a face:** the head does what a face in a video does, for up to 20 seconds, with the eyes, the brows and the turns of the head. It can be anyone's face, large in the picture and mostly from the front.

The film, the viewer and **Web page that moves** have the sound in them; beside a **Splat for every frame** it is a file of its own. In the viewer press Play to hear it.

- It needs about 7 to 9 GB free on the graphics card and takes about 20 seconds. Making it talk takes about 20 seconds more, and filming it one to three minutes.
- Eyes, nose and mouth have to be in sight in every photo.
- It is a head with neck and shoulders. It is not joined to a **Person**, whose face does not move.
- From words or a voice the face speaks, blinks and sways a little, but shows no feelings of its own; a video does.
- Use photos and voices only of people who agree to it.
- **UIKA needs the head model FLAME, which is for non-commercial research only, and so are the heads made with it.** All its files are turned into safetensors before anything opens them.

```sh
scripts/studio.sh run front.jpg left.jpg right.jpg --set splat.model=uika                    # a head
scripts/studio.sh animate <job> --words "Hello, how are you?" --set drive.speaker=emma        # it says this
scripts/studio.sh animate <job> --voice speech.wav                                           # it says what is said here
scripts/studio.sh animate <job> --video face.mp4 --set drive.seconds=20                      # it does what this face does
```

## Places

Choose **Place** on the page and give 50 to 150 photos of a room, a garden or a street, or a video of walking through it. Fewer will do as well, see below. COLMAP finds where each picture was taken and gsplat fits the splat to them, so everything in it was in your pictures; nothing is made up. In the viewer you stand inside: drag to look around, walk with W A S D or the arrows, or press **Walk through** to follow the way your pictures were taken. The video follows it too.

- Move sideways and let each picture show at least half of what the one before shows. Only turning where you stand gives no depth.
- Film in one take, without cuts, fades or quick turns. Pictures that do not fit the others are left out, and the page says how many.
- Photos do not tell how large a place is. It is assumed that you held the camera 1.5 m above the floor; you can set the size under **Clean up and place**.
- It needs about 2 GB on the graphics card. Finding the cameras runs on the processor and takes most of the time: about 5 to 10 minutes in all for 100 pictures.
- **Measure the result** holds some pictures back and tells how well the place shows them.

**From only a few photos.** With two to seven photos, or when you choose **At once** with up to 48, ZipSplat looks at all of them together and makes the place in under a minute; the film and the files take about two more. It works out the cameras by itself and copes with bare walls, where COLMAP often finds no hold: from 32 photos of a living room COLMAP could use 19, ZipSplat all. It is a little softer, and what no photo shows stays blurred. Outdoors, with 30 photos or more that overlap well, **Fitted** is sharper. It is meant for one room or garden: a long walk comes out as a blur. It needs 5 to 9 GB on the graphics card, the more photos the more. **ZipSplat is for non-commercial use, and so are the places made with it.**

**As points.** Every place made from what is in your pictures also comes as a cloud of up to 1.5 million coloured points that lie on its surfaces. Press **Points** in the viewer to see them in place of the splat, and **Size** to make them larger. **Point cloud (PLY)** under the viewer downloads them, in metres and with z up, for Blender, CloudCompare, MeshLab and other 3D programs. Only what several pictures agree on becomes a point, so glass, mirrors and the sky are mostly left out. From a single photo there are no others to ask, so its far parts are less sure. What you remove from the splat goes from the points too. Scenes that move and places whose surroundings were made up have no points: their distances are not good enough. A place made before this has none either; run it again to get them.

**A scene that moves.** Give a video and choose **The moment, moving**: up to ten seconds of people walking, a dance or a pot on the boil become a scene that you can look at from a little to the side while it happens (NeoVerse). What stands still is gathered from the whole clip once; what moves gets splats of its own for every frame.

- Stay near where it was filmed: one camera sees one side of things. What it never saw is filled in from beside it for a hand's breadth, and is empty beyond that.
- Very fast hands and feet blur or double, as they do in the video.
- About 10, 7 or 3 seconds fit on the graphics card in *draft*, *standard* and *fine* at 16 moments per second; a longer clip is made less sharp.
- It needs about 9 GB free on the graphics card and takes about a minute.
- The files that hold no movement (SPZ, SOG, GLB) show the scene as it begins. **Web page that moves** and **Splat for every frame** hold all of it.

**From a single photo** there are three ways:

- **As it is:** what the photo shows, with its depth, in a few seconds (SHARP). The sharpest, and good for a small camera move; when you go further you see holes.
- **All around:** everything beside and behind the photo is made up to fit it, so that you can turn all the way round (FlashWorld). It takes about a minute. Things from the photo sometimes turn up twice; another seed makes up another place.
- **Walk ahead:** the same, along a way into the photo.

They need about 6 GB on the graphics card. Hold the camera level or let some floor be in the picture: it is found and used to set the place upright. **SHARP is for non-commercial research only and FlashWorld for non-commercial use, and so are the places made with them.**

```sh
scripts/studio.sh run --place holiday/garden           # a folder of photos
scripts/studio.sh run --place holiday/kitchen --set place.method="at once"   # up to 48 photos
scripts/studio.sh run --place walk.mp4 --set place.quality=fine
scripts/studio.sh run --place one.jpg --set place.one_photo="all around"
scripts/studio.sh run --place dance.mp4 --set place.moving=true --set place.clip_start=12 --set place.clip_seconds=4
```

## Good photos

One whole object, sharp, in even light, with nothing in front of it. Light and shadow in the photo stay on the splat. Clear glass comes out foggy.

If feet, heads or tips are missing or foggy, check that **Room around the object** is *roomy*, or try another seed.

For people and characters a large photo helps: the face is taken from it at full size, and a face of a few dozen pixels stays vague.

## Using the results

- **Blender 5.3 or newer:** the SPZ or the GLB; no add-on is needed and it stands upright. For the PLY, set *Forward* to -Z and *Up* to -Y when you import it.
- **Unity 6:** the SPZ, with the free [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) 2.0 or newer. Set the scale of the object to 1, 1, -1, or it is mirrored; its front then faces -Z. The PLY needs a turn of 180 degrees around Z as well.
- **Points in Blender:** import *Point cloud (PLY)* as it is. To see the colours, turn the mesh into points with a *Mesh to Points* node and give them a material that reads the colour attribute *Col*.
- **SuperSplat:** the PLY. **Unreal:** the SPZ, with a splat plug-in. **Web:** the SOG, or send the web page as it is.
- **A movement in Blender:** export *Splat for every frame* as *spz*. The `about.txt` in the zip tells how to play it.
- The PLY has y pointing down, as most splat files do. Half a turn around z puts it upright, with the front facing you. In the SPZ y points up, as its rules say. An SPZ from a program that ignores them opens upside down here: set *Tilt* to 180.
- Each model has a licence of its own. The page shows it before you download, and every job on the page lists the models that made it.

## Updating, moving and removing

- **Update:** `git pull`, then start it again. When newer programs belong to your models, the page offers them under **Models**.
- **Move:** stop it, move the whole folder, start it again.
- **Remove:** everything is in this one folder: your splats in `jobs`, the models in `models`. Delete the folder and it is gone. Only uv keeps copies of Python packages elsewhere, which other projects may use too; `uv cache clean` deletes them.

## Working on it

- `app/server` (Rust) keeps the queue and serves the page, `app/ui` (Svelte) is the page.
- `stages/<name>` holds one step each: `stage.toml` describes its settings, inputs and results, `run.py` does the work. The page and the command line are built from those descriptions.
- `stages/models.toml` lists the models, with pinned versions and checksums.

```sh
(cd app/server && cargo test && cargo clippy --all-targets -- -D warnings)
(cd app/ui && pnpm check)
stages/comfy/.venv/bin/python -m pytest stages/tests     # needs: uv pip install pytest
```

gsplat, which fits places and moving splats, has no ready-made release for this version of PyTorch. The one in `vendor/wheels` is for the GTX 16 and RTX 20 to 50 series. Where it does not work the setup builds one, which needs NVIDIA's CUDA toolkit 13; `scripts/build-wheels.sh` makes it anew.

## Licence

GPL-3.0 (see [LICENSE](LICENSE)). The models, ComfyUI and the converter are separate works under their own licences and are not included. What is included of others is listed in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
