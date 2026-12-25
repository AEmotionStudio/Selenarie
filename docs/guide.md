# Selenarie: the guide

What each way of making a splat needs, what it is good at and where it falls short. New here? Begin with the [README](../README.md).

- [From a photo to a splat](#from-a-photo-to-a-splat)
- [Making it move](#making-it-move)
- [Several photos of one object](#several-photos-of-one-object)
- [People](#people), and [just as filmed](#just-as-filmed)
- [Heads that talk](#heads-that-talk)
- [Places](#places): [from only a few photos](#from-only-a-few-photos), [as points](#as-points), [a scene that moves](#a-scene-that-moves), [from a single photo](#from-a-single-photo)
- [Good photos](#good-photos)
- [Using the results](#using-the-results)
- [Disk space](#disk-space)
- [Memory, disk and waiting](#memory-disk-and-waiting)

## From a photo to a splat

1. **Cuts the object out** of its background (BEN3 or BiRefNet).
2. **Draws the other sides** of a person, when you have only one photo (FLUX.2 klein 4B).
3. **Makes the splat** (Idol or TripoSplat). The sides the photo does not show are the model's guess; another **Seed** (a number under the settings that chance starts from) gives another guess. **SAM 3D Objects** is a second choice for real photos of everyday things, such as cars, animals and furniture: its hidden sides are often cleaner, but its patterns less exact, and drawings and figures come out better with Idol. With **two to eight photos of the same object** ReconViaGen makes the splat, and shows the sides as they are. **People** have a model of their own, LHM++, which can use several photos. Without it, in a full-length picture of a person or character the face is only a small patch, so the head is made again from a close-up and put on the body (**Sharper face**).
4. **Cleans and places it:** removes loose specks, turns the side in the photo to the front, and gives it a size in metres.
5. **Makes it move**, if you like: as you describe in a sentence, or as in a video of yours. Your splat keeps its detail; only its parts move.
6. **Films it:** a turntable, a swing, a rise, a push in, or a path through camera positions you save in the viewer. MP4, or WebM, ProRes and PNG with a transparent background.
7. **Writes other file types:** SPZ, SOG, a web page in a single file, GLB, compressed PLY and a collision mesh. A moving splat becomes a web page that plays it, or one numbered file for every frame.

In the viewer you can cut parts away with a lasso or a box, and compare two splats side by side. You can also open a splat you already have (PLY, SPZ, SOG, SPLAT or KSPLAT) and use everything from step 4 on. No model works on it unless you make it move, but the programs for it are installed only together with a first model, so choose at least the small start.

## Making it move

Under **How it moves**, choose *words* and write one movement in a sentence ("it raises its right arm and waves"), or choose *video* and give a video of yours. You can also start a new splat from a video: its first frame, or the moment you choose, is then the photo.

- The video has to start in the pose of the splat, with the whole subject in view all the time. A still camera works best.
- From words, a video of the movement is made first (Wan 2.2), which takes one to two minutes. On the page you can have the job wait there, so that you can look at it before the splat follows.
- It needs about 9.5 GB free on the graphics card. On the disk it takes 20 GB, and 37 GB more for movements in words.
- People made with LHM++ move in a better and faster way; see **People**.
- **ActionMeshV2, which finds the movement, is for non-commercial use only, and so are the moving splats it makes.** The still splat and films of it are not affected.

```sh
scripts/studio.sh run --video clip.mp4                    # splat and movement from one video
scripts/studio.sh run photo.png --video clip.mp4
scripts/studio.sh animate <job> --words "it nods slowly"  # a splat you already made
```

Put the name of the job's folder in `jobs` in place of `<job>`. `run` also prints it, in brackets, when it starts.

## Several photos of one object

Drop two to eight photos on the page and choose **One object, several sides**. Four photos, one from each side, already make a big difference; you need not say where they were taken from. Keep the object the same way up, whole in every photo, and in the same light. The first photo becomes the front.

- It needs about 6.5 GB free on the graphics card and takes about 40 seconds.
- Small lettering can come out garbled.
- **One of its parts is built on Meta's VGGT, which is for non-commercial use**, so the Models page lists it as such.

```sh
scripts/studio.sh run front.png left.png back.png right.png
```

## People

Choose **Person** on the page and give one to eight photos of the same person in the same clothes. One is enough: the page then draws the left side, the back and the right side from it first, which takes about 40 seconds, and makes the splat from all four. Drawing them needs FLUX.2 klein 4B (8 GB more on the disk) and about 6.5 GB free on the graphics card. Without it, untick **Draw the other sides first**; the model then guesses those sides. If you have real photos from other sides, add them; they are better than drawn ones. Tick the check box to see the drawn sides before the splat is made, and to draw them again if one is wrong. The pose in the photos does not matter, because LHM++ stands the person up in a pose of its own.

- It needs about 8.5 GB free on the graphics card and takes about half a minute.
- It is made for people and human-like characters. Animals come out with human faces and limbs; use *Object* for them.
- Long dresses stay whole when the person stands *relaxed*. Choose *apart* under **Splat settings** when arms and legs are to move a lot.
- **Make it move** turns the person's joints, so limbs and face keep their shape. Say what the person does ("a person walks forward and waves"), which takes half a minute (Kimodo), or choose a video: the person then moves as whoever is in it, fingers included, in a minute or two (GEM-X). It can show anyone in any pose; the whole body should be in view.
- Or choose **Video** and **Person** to make the person and the movement from the same video.
- Clothes and hair go along stiffly, and a long skirt parts between the legs at large steps. The face does not move. **Just as filmed**, below, has both, but only the movement of the video.
- *Walking* says whether the person walks on the spot or really goes somewhere. The camera of the film goes along with them; to see them cross the picture instead, plan the camera move by hand.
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
- It begins when about 6 GB are free on the graphics card. For 100 pictures, finding the cameras takes one to four minutes on the processor, and fitting the splats two to five. When the pictures do not fit well at first, it begins again by itself, which can take some minutes more.
- **Measure the result** holds some pictures back and tells how well the place shows them.

### From only a few photos

With two to seven photos, or when you choose **At once** with up to 48, ZipSplat looks at all of them together and makes the place in under a minute; the film and the files take about two more. It works out the cameras by itself and copes with bare walls, where COLMAP often finds no hold: from 32 photos of a living room COLMAP could use 19, ZipSplat all. It is a little softer, and what no photo shows stays blurred. Outdoors, with 30 photos or more that overlap well, **Fitted** is sharper. It is meant for one room or garden: a long walk comes out as a blur. It needs 5 to 9 GB on the graphics card, the more photos the more. **ZipSplat is for non-commercial use, and so are the places made with it.**

### As points

Every place made from what is in your pictures also comes as a cloud of up to 1.5 million coloured points that lie on its surfaces. Press **Points** in the viewer to see them in place of the splat, and **Size** to make them larger. **Point cloud (PLY)** under the viewer downloads them, in metres and with z up, for Blender, CloudCompare, MeshLab and other 3D programs. Only what several pictures agree on becomes a point, so glass, mirrors and the sky are mostly left out. From a single photo there are no others to ask, so its far parts are less sure. What you remove from the splat goes from the points too. Scenes that move and places whose surroundings were made up have no points: their distances are not good enough. A place made before this has none either; run it again to get them.

### A scene that moves

Give a video and choose **The moment, moving**: up to ten seconds of people walking, a dance or a pot on the boil become a scene that you can look at from a little to the side while it happens (NeoVerse). What stands still is gathered from the whole clip once; what moves gets splats of its own for every frame.

- Stay near where it was filmed: one camera sees one side of things. What it never saw is filled in from beside it for a hand's breadth, and is empty beyond that.
- Very fast hands and feet blur or double, as they do in the video.
- About 10, 7 or 3 seconds fit on the graphics card in *draft*, *standard* and *fine* at 16 moments per second; a longer clip is made less sharp.
- It needs about 9 GB free on the graphics card and takes about a minute.
- The files that hold no movement (SPZ, SOG, GLB) show the scene as it begins. **Web page that moves** and **Splat for every frame** hold all of it.

### From a single photo

There are three ways:

- **As it is:** what the photo shows, with its depth, in a few seconds (SHARP). The sharpest, and good for a small camera move; when you go further you see holes.
- **All around:** everything beside and behind the photo is made up to fit it, so that you can turn all the way round (FlashWorld). It takes about a minute. Things from the photo sometimes turn up twice; another seed makes up another place.
- **Walk ahead:** the same, along a way into the photo.

They need about 6 GB on the graphics card. Hold the camera level or let some floor be in the picture: it is found and used to set the place upright. **SHARP is for non-commercial research only and FlashWorld for non-commercial use, and so are the places made with them.**

### In the terminal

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

## Disk space

The small start takes about 10 GB: 6 GB of programs and 4 GB of models. Everything else comes on top of that; the page shows what your choice takes before it downloads anything.

| For | More disk space | While it is set up |
|---|---|---|
| Drawing from a description | 8 to 17 GB for each model | |
| Everyday things with SAM 3D Objects | 11 GB | 19 GB |
| Several photos of one object | 15 GB | |
| People | 14 GB, and 8 GB more to draw the other sides from one photo (FLUX.2 klein 4B) | |
| Moving people: by words, from a video | 8 GB, and 8 GB more | 20 GB with both |
| Heads that talk | 18 GB, 6 of them shared with people | |
| Moving splats | 20 GB, and 37 GB for movements in words | |
| Places | 6 GB of programs, which the next five need too | |
| – from a few photos | 3 GB | 9 GB |
| – from a single photo | 3 GB | 6 GB |
| – with made-up surroundings | 14 GB | 39 GB |
| – scenes that move | 4 GB | 11 GB |
| – people just as filmed | 13 GB, and 14 GB for GEM-X, which finds the movement (8 GB if you already move people by words) | 28 GB |

## Models you already have in ComfyUI

Selenarie also uses the model files of your ComfyUI, so that they are not downloaded again. It only reads them and changes nothing there. It does not use your ComfyUI itself.

- A ComfyUI in `~/ComfyUI`, `~/comfy/ComfyUI` or `~/Documents/ComfyUI` is found by itself. If yours is somewhere else, open **Models** on the page, then *Models you already have in ComfyUI*, and type its folder. Its `models` folder works too.
- The folders in the `extra_model_paths.yaml` in your ComfyUI count as well. If you start ComfyUI with such a file from another place, give that file instead; then only the folders in it are used.
- A file counts when it has the name its publisher gave it and is in the right kind of folder, such as `diffusion_models` or `vae`; up to four folders deeper is fine. Other versions of the same model, such as a GGUF, do not count.
- Selenarie looks again at every start and whenever you open **Models**. If you delete a file from ComfyUI that Selenarie used, it shows as missing there, and you can download it.

```sh
scripts/studio.sh models folder                        # which ComfyUI is used, and what was found in it
scripts/studio.sh models folder /data/ComfyUI          # use this one
scripts/studio.sh models folder auto                   # look in the usual places again
```

## Memory, disk and waiting

When another program is using the graphics card or the memory, a job waits until there is room, for up to 12 hours, and the jobs behind it wait too. Nothing begins with less than 4 GB free on the disk. Each step may use up to 20 GB of memory, and always leaves 3 GB to your other programs.

| Setting | What it changes |
|---|---|
| `STUDIO_WAIT_MINUTES` | how long a job waits for the graphics card and the memory |
| `STUDIO_MIN_FREE_DISK_GB` | how much disk space has to be free |
| `STUDIO_MEM_MAX` | the most memory for one step, such as `12G` |
| `MAIN_COMFY_MODELS` | the ComfyUI whose models are used too; it goes before the one chosen on the page |

Set them in front of the command: `STUDIO_MEM_MAX=12G scripts/studio.sh`.
