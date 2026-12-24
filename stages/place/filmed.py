"""A person as they were filmed, clothes and hair included, as a splat that moves and can be seen from all sides.

GEM-X finds how they move (stages/body), 4DAnyone makes up what twelve cameras around them would have filmed
(filmed_views.py), and splats are fitted to those films moment by moment (filmed_fit.py). What the video does not show,
such as the back, is a guess, but the same one in all views.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
STAGES = STAGE_DIR.parent
FPS, MOMENTS = 24, 121  # what 4DAnyone was trained with: five seconds
FEWEST = 48  # frames; a shorter film than MOMENTS is gone through forwards and backwards, and only the first way is kept
WIDE, HIGH = 704, 1280
EDGE = 0.06  # room around the person, as a share of the picture
SMALL = 300  # pixels: people less tall in the video come out blurred
QUALITY = {"draft": (40, 12000), "standard": (80, 22000), "fine": (160, 40000)}  # steps and splats for each moment
NEEDS, MEMORY = 8000, 12000  # MiB on the graphics card, and of the computer's memory


def helper(stage, home: Path, command: list, step: str, span: tuple[float, float], wanted: Path) -> dict:
    """Runs a program of another stage, or of this one, in its environment. ``span``: which part of the whole it is."""
    log, facts = stage.out_dir / f"{step}.log", {}
    with open(log, "w", buffering=1) as fh:
        run = subprocess.Popen([str(home / ".venv/bin/python"), *map(str, command)], stdout=subprocess.PIPE, stderr=fh, text=True, errors="replace")
        try:
            for line in run.stdout:
                try:
                    told = json.loads(line)
                    share = told.get("share")
                except (ValueError, AttributeError):
                    fh.write(line)
                    continue
                if share is None:
                    facts |= told
                else:
                    stage.progress(step, round(span[0] + (span[1] - span[0]) * share, 4), told["message"])
            failed = run.wait()
        finally:
            if run.poll() is None:
                run.kill()
                run.wait()
    if failed or not wanted.is_file():
        text = log.read_text(errors="replace")
        if "OutOfMemoryError" in text:
            raise SystemExit("place: the graphics card ran out of memory. Close other programs that use it.")
        if "No person track" in text:
            raise SystemExit("place: no person was found in the video. The whole body has to be in view; try another part of it")
        said = [line for line in text.splitlines() if line.strip()] or ["no reason given"]
        raise SystemExit(f"place: the person could not be made: {said[-1][:300]}; see {log.name}")
    return facts


def there_and_back(count: int) -> np.ndarray:
    """Which frame is shown in each of the MOMENTS, when there are only ``count``."""
    return np.pad(np.arange(count), (0, MOMENTS - count), mode="reflect")


def near(solid: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The outline without anybody else: only what is in or close to the box the person was found in."""
    out = np.zeros_like(solid)
    high, wide = solid.shape[1:]
    for t, (left, top, right, bottom) in enumerate(boxes):
        more = 0.2 * max(right - left, bottom - top)
        rows, columns = (slice(max(0, int(a - more)), max(0, min(most, int(b + more)))) for a, b, most in ((top, bottom, high), (left, right, wide)))
        out[t, rows, columns] = solid[t, rows, columns]
    return out


def window(solid: np.ndarray) -> tuple[float, float, float]:
    """Left, top and width of the part of the picture that has the person in it all the time, in the shape of the views
    that are made. It may reach beyond the picture."""
    ever = (solid > 127).any(axis=0)
    rows, columns = np.flatnonzero(ever.any(axis=1)), np.flatnonzero(ever.any(axis=0))
    wide, high = columns[-1] + 1 - columns[0], rows[-1] + 1 - rows[0]
    size = max(wide, high * WIDE / HIGH) / (1 - 2 * EDGE)
    return (columns[0] + wide / 2 - size / 2, rows[0] + high / 2 - size * HIGH / WIDE / 2, size)


def cut(picture, part: tuple[float, float, float], beyond):
    """That part of a picture, in the size of the views."""
    from PIL import Image

    left, top, size = part
    tall = size * HIGH / WIDE
    more = max(0, int(np.ceil(max(-left, -top, left + size - picture.width, top + tall - picture.height))) + 1)
    paper = Image.new(picture.mode, (picture.width + 2 * more, picture.height + 2 * more), beyond)
    paper.paste(picture, (more, more))
    return paper.resize((WIDE, HIGH), Image.Resampling.LANCZOS, box=(left + more, top + more, left + more + size, top + more + tall))


def prepare(files: list[Path], solid: np.ndarray, marks: dict, work: Path) -> float:
    """film.mkv, solid.npy and marks.npz as filmed_views.py wants them. Returns how tall the person is in the video."""
    from PIL import Image

    part = window(solid)
    scale = WIDE / part[2]
    order = there_and_back(len(files))
    shown = work / "shown"
    shown.mkdir()
    outlines = []
    for i, file in enumerate(files):
        with Image.open(file) as opened:
            picture = opened.convert("RGB")
        pixels = np.asarray(picture)
        rim = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
        cut(picture, part, tuple(int(v) for v in np.median(rim, axis=0))).save(shown / f"{i:04d}.png", compress_level=1)
        outlines.append(np.asarray(cut(Image.fromarray(solid[i]), part, 0)))
    (work / "order.txt").write_text("ffconcat version 1.0\n" + "".join(f"file 'shown/{i:04d}.png'\nduration {1 / FPS:.9f}\n" for i in order))
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-r", str(FPS), "-f", "concat", "-i", str(work / "order.txt"), "-r", str(FPS), "-frames:v", str(MOMENTS), "-c:v", "libx264rgb", "-crf", "0",
                           "-preset", "ultrafast", str(work / "film.mkv")], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"place: the film could not be cut to size: {done.stderr.strip()[-300:]}")
    np.save(work / "solid.npy", np.stack(outlines)[order])
    lens, found = marks["lens"].copy(), marks["found"].copy()
    lens[:, :2] *= scale
    lens[:, 0, 2] -= part[0] * scale
    lens[:, 1, 2] -= part[1] * scale
    found[..., 0], found[..., 1] = (found[..., 0] - part[0]) * scale, (found[..., 1] - part[1]) * scale
    np.savez(work / "marks.npz", names=marks["names"], lens=lens[order], found=found[order], marks=marks["marks"][order], before=marks["before"][order])
    rows = (solid > 127).any(axis=2)
    return float(np.median(rows.sum(axis=1)))


def pack_views(work: Path, out: Path, facts: dict) -> None:
    """The views and all that belongs to them in one file, so that they need not be made again for another quality."""
    part = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        for file in (work / "cameras.json", work / "marks.npz", *sorted(work.glob("view_*.mp4")), *sorted((work / "solid").glob("view_*.npy"))):
            bundle.write(file, file.name)
        bundle.comment = json.dumps(facts).encode()
    part.replace(out)


def views_of(stage, video: Path, start: float, seed: int, work: Path) -> tuple[Path, dict]:
    """The packed views, made unless there are some of just this already."""
    import videolib

    out = stage.out_dir / "views.zip"
    key = stage.key_of("4danyone", video, start, seed)
    if stage.earlier(out.name, key):
        with zipfile.ZipFile(out) as pack:
            return out, {**json.loads(pack.comment or b"{}"), "reused": True}
    stage.require_free_gpu("look", needed_mib=NEEDS)
    stage.progress("look", 0.005, "Reading the video")
    files = videolib.frames(video, work / "frames", "place", start, FPS, MOMENTS)
    if len(files) < FEWEST:
        raise SystemExit(f"place: from second {start:g} on the video has only {len(files) / FPS:.1f} seconds left; at least {FEWEST // FPS} are needed, and {MOMENTS // FPS} are best")
    body = STAGES / "body"
    facts = helper(stage, body, [body / "gem_motion.py", work / "frames", "still", work / "found.npz", "marks"], "look", (0.01, 0.04), work / "found.npz")
    with np.load(work / "found.npz") as file:
        marks = dict(file)
    taken = work / "taken.mkv"
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(work / "frames" / "frame_%04d.png"), "-c:v", "libx264rgb", "-crf", "0", "-preset", "ultrafast", str(taken)],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"place: the video could not be prepared: {done.stderr.strip()[-300:]}")
    cutout = STAGES / "cutout"
    helper(stage, cutout, [cutout / "masks.py", work, taken], "look", (0.04, 0.05), work / "taken.npy")
    solid = near(np.load(work / "taken.npy"), marks["boxes"])
    if np.mean((solid > 127).mean(axis=(1, 2)) < 0.002) > 0.05:
        raise SystemExit("place: the person is not in view all the time, or does not stand out from what is behind them. Try another part of the video")
    tall = prepare(files, solid, marks, work)
    facts = {"moments": len(files), "tall": round(tall), **helper(stage, STAGE_DIR, [STAGE_DIR / "filmed_views.py", work, seed], "views", (0.05, 0.7), work / "cameras.json")}
    (work / "solid").mkdir()
    made = sorted(work.glob("view_*.mp4"))
    helper(stage, cutout, [cutout / "masks.py", work / "solid", *made], "outlines", (0.7, 0.75), work / "solid" / f"{made[-1].stem}.npy")
    facts["framing"] = json.loads((work / "cameras.json").read_text())["framing"]["input_framing"]["label"]
    stage.forget(out.name)
    pack_views(work, out, facts)
    stage.keep(out.name, key)
    return out, facts


def facing(cameras: list[dict], middle: list[float]) -> np.ndarray:
    """The matrix that turns the first camera, which looks at the person from the front, to where we are: along z."""
    back = np.linalg.inv(np.array(cameras[0]["world_to_camera"], dtype=np.float64))[:3, 3] - np.asarray(middle, dtype=np.float64)
    turn = -np.arctan2(back[0], back[2])
    out = np.eye(4)
    out[:3, :3] = [[np.cos(turn), 0, np.sin(turn)], [0, 1, 0], [-np.sin(turn), 0, np.cos(turn)]]
    return out


def make(stage):
    """As ``made``, and leaves nothing behind that is only needed on the way; the films in it are large."""
    work = stage.out_dir / "_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        return made(stage, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def made(stage, work: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, int, dict, list[str]]:
    """The splats, the moment of each, the matrix into world axes, how many moments there are, facts, and warnings."""
    p = stage.params
    stage.require_free_memory("look", MEMORY)
    packed, facts = views_of(stage, stage.job_path(p["walk"]), float(p["clip_start"]), int(p["seed"]), work)
    warnings = []
    if facts.pop("framing", "full_body") != "full_body":
        warnings.append("The video does not show the whole body, so neither does the splat.")
    if facts.pop("tall", HIGH) < SMALL:
        warnings.append("The person is small in the video, which leaves them blurred. Film them larger, from head to foot.")
    moments = int(facts.pop("moments"))
    if moments < MOMENTS:
        warnings.append(f"The video ends early, so this lasts only {moments / FPS:.1f} seconds.")
    import filmed_fit

    stage.require_free_gpu("fit", needed_mib=5000)
    stage.progress("fit", 0.75, "Opening the views")
    opened = work / "opened"
    with zipfile.ZipFile(packed) as pack:
        pack.extractall(opened)
    told = json.loads((opened / "cameras.json").read_text())
    cameras = told["cameras"]
    films = np.stack([filmed_fit.video(file)[:moments] for file in sorted(opened.glob("view_*.mp4"))])
    solid = np.stack([np.load(file)[:moments] for file in sorted(opened.glob("view_*.npy"))])
    with np.load(opened / "marks.npz") as file:
        marks, names = file["marks"][:moments], [str(n) for n in file["names"]]
    steps, most = QUALITY[p["quality"]]
    splats, frame, fitted = filmed_fit.fit(films, solid, np.array([c["world_to_camera"] for c in cameras]), np.array([c["K"] for c in cameras]), marks, names, steps, most, int(p["seed"]),
                                         lambda step, share, message: stage.progress(step, round(0.76 + 0.2 * share, 4), message))
    peak = max(facts.pop("peak_mib", 0), fitted.pop("gpu_mib"))
    return splats, frame, facing(cameras, told["ring_center"]), moments, {**facts, **fitted, "gpu_mib": peak}, warnings
