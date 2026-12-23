"""Turnaround stage: one cut-out person -> the sides the photo does not show (FLUX.2 klein 4B on the project's ComfyUI).

LHM++ makes better people from several photos, and most users have one. klein turns the camera well, one view at a
time. It first draws the person straight from the front, whatever the angle of the photo, and the other sides from
that. For the right side it is shown the front mirrored and asked for the left once more, and the result is mirrored
back: asked for the right, it mostly draws the left again. The drawn front itself is not passed on: the photo is.

Compared on three characters with 1, 2, 4 and 8 pictures: a drawn back sets hair and clothes right, left and right add
clean sides, and the four in between add nothing but a face a little further from the photo.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
import drawlib  # noqa: E402
from comfylib import Comfy, newest  # noqa: E402
from stagelib import Stage  # noqa: E402

SIZE = 1024
ROOM = 1.1  # width of the picture as a share of the person's height
KEEP = (" Keep the same person, face, hair, body, clothes, colours and pose. One figure, the whole body in frame from head to feet, "
        "plain white background, no shadow, no text.")
FRONT = "Show the person exactly from the front, the camera level with them, facing the camera squarely, standing upright, arms slightly away from the body."
SIDE = "Rotate the camera 90 degrees so the person is seen in exact side profile facing left."
BACK = "Rotate the camera 180 degrees so the person is seen exactly from behind, their back to the camera, the face hidden."
HALF_FRONT = "Rotate the camera 45 degrees so the person is seen in three-quarter view, turned half to the left."
HALF_BACK = "Rotate the camera 135 degrees so the person is seen from behind at an angle, in three-quarter back view, turned half to the left, the face mostly hidden."
# side: what is asked, of which picture, and whether that is shown mirrored (and the answer mirrored back)
VIEWS = {
    "front": (FRONT, "photo", False),
    "left": (SIDE, "front", False),
    "back": (BACK, "front", False),
    "right": (SIDE, "front", True),
    "front-left": (HALF_FRONT, "front", False),
    "front-right": (HALF_FRONT, "front", True),
    "back-left": (HALF_BACK, "back", False),
    "back-right": (HALF_BACK, "back", True),
}
# In the order of a walk around the person.
SIDES = {"back": ["back"], "around": ["left", "back", "right"],
         "all": ["front-left", "left", "back-left", "back", "back-right", "right", "front-right"]}
DRAWN = 0.8  # how far the stage is when the cutting begins
EMPTY = 0.01
LABELS = {"unet": "Loading the drawing model", "clip": "Loading the text encoder"}


def order_of(wanted: list[str]) -> list[str]:
    """What has to be drawn for these sides, everything after what it is drawn from."""
    return [view for view in VIEWS if view in {"front", *wanted, *(VIEWS[w][1] for w in wanted)}]


def on_white(cutout):
    """The person in the middle of a white square."""
    from PIL import Image

    box = cutout.getchannel("A").point(lambda v: 255 * (v > 30)).getbbox()
    if box is None:
        raise SystemExit("turnaround: the cut-out is empty; there is nothing to draw from")
    person = cutout.crop(box)
    side = round(max(person.size) * ROOM)
    out = Image.new("RGB", (side, side), "white")
    out.paste(person, ((side - person.width) // 2, (side - person.height) // 2), person)
    return out.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def draw(stage: Stage, photo, wanted: list[str]) -> dict:
    from PIL import Image, ImageOps

    models = drawlib.klein_models("turnaround")
    stage.require_free_gpu("start")
    work = stage.out_dir / "_comfy"
    shutil.rmtree(work, ignore_errors=True)
    stage.progress("start", 0.0, "Starting ComfyUI")
    comfy, drawn = Comfy(stage, work, stage.out_dir / "comfy.log"), {"photo": photo}
    todo = order_of(wanted)
    try:
        comfy.wait_ready()
        for i, view in enumerate(todo):
            prompt, source, mirrored = VIEWS[view]
            shown = ImageOps.mirror(drawn[source]) if mirrored else drawn[source]
            shown.save(comfy.dirs["input"] / f"{view}.png")
            say = f"Drawing the person from the {view.replace('-', ' ')}"
            comfy.run(drawlib.klein_workflow(models, prompt + KEEP, int(stage.params["seed"]), SIZE, f"{view}-drawn", f"{view}.png"),
                      {**LABELS, "sample": say, "decode": say}, {"UNETLoader": 4.0, "CLIPLoader": 4.0}, int(stage.params["timeout_minutes"]),
                      expected_seconds=10.0, part=(DRAWN * i / len(todo), DRAWN * (i + 1) / len(todo)))
            made = newest(comfy.dirs["output"], f"{view}-drawn", ".png")
            if made is None:
                raise SystemExit(f"turnaround: ComfyUI finished but wrote no picture of the {view} side")
            with Image.open(made) as opened:
                picture = opened.convert("RGB")
            drawn[view] = ImageOps.mirror(picture) if mirrored else picture
    finally:
        comfy.stop()
    shutil.rmtree(work, ignore_errors=True)
    return {view: drawn[view] for view in wanted}


def main() -> None:
    stage = Stage(STAGE_DIR)
    wanted = SIDES.get(stage.params["sides"])
    cutout = stage.optional_result("cutout")
    given = len((cutout or {"metrics": {}})["metrics"].get("views") or [])
    if not wanted or given:
        if wanted:
            stage.log(f"not needed: there are {given + 1} photos")
        stage.finish({}, {"skipped": True})
        return
    if cutout is None:
        raise SystemExit("turnaround: switch the cut-out on; the sides are drawn from it")
    import numpy as np
    from PIL import Image

    from cutlib import FAINT, Cutter
    from peoplelib import shown, side_by_side

    with Image.open(stage.job_path(cutout["outputs"]["cutout"])) as opened:
        photo = opened.convert("RGBA")
    choice = stage.model_choice("cutter")
    drawn = draw(stage, on_white(photo), wanted)
    stage.require_free_gpu("cut", Cutter.NEEDS[choice])
    stage.progress("cut", DRAWN, "Cutting the sides out")
    cutter = Cutter(choice, "turnaround")
    made, empty = {}, []
    for view, picture in drawn.items():
        cut = np.array(cutter(picture))
        cut[cut[:, :, 3] <= FAINT, 3] = 0
        if float((cut[:, :, 3] > 127).mean()) < EMPTY:
            empty.append(view)
            continue
        made[view] = stage.out_dir / f"{view}.png"
        Image.fromarray(cut).save(made[view])
    if not made:
        raise SystemExit("turnaround: nothing usable was drawn; try another seed")
    sheet = stage.out_dir / "sheet.png"
    side_by_side([shown(photo), *(shown(Image.open(path)) for path in made.values())]).save(sheet)
    warning = f"The {' and '.join(empty)} side came out empty and is left out; another seed may work." if empty else None
    stage.finish({"sheet": stage.relative(sheet)},
                 {"model": "flux-klein-4b", "cutter": choice, "seed": int(stage.params["seed"]), "views": [stage.relative(path) for path in made.values()], "warning": warning})


if __name__ == "__main__":
    main()
