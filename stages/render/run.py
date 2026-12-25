"""Render stage: a camera move around the splat -> a video.

The converter draws the frames on the graphics card (Vulkan), ffmpeg joins them. Frames of a splat that moves are
drawn by stages/tools/film.mjs, with the same renderer.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import sys
import threading
import zipfile
import zlib
from pathlib import Path
from typing import Callable

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
from splatlib import TOOLS, camera_at, convert, film_shape, fitting_distance, graphics_card, graphics_card_name, number, read_ply, write_ply  # noqa: E402
from stagelib import Stage  # noqa: E402

SHAPES = {"square": (1.0, 1.0), "wide": (16 / 9, 1.0), "tall": (1.0, 16 / 9)}
ENDINGS = {"mp4": "mp4", "webm": "webm", "prores": "mov"}
MOST_KEYS = 100


def narrowed(way: list[dict], picture: Path, aspect: float) -> list[dict]:
    """The way through a place for a film of another shape than its pictures: a wider one shows less above and below,
    because beside the pictures there is nothing."""
    from PIL import Image

    with Image.open(picture) as opened:
        less = min(1.0, film_shape(opened.width / opened.height)[1] / aspect)
    return [{**k, "fov": math.degrees(2 * math.atan(math.tan(math.radians(k["fov"] / 2)) * less))} for k in way]


def shape_of(picture: Path) -> str:
    """The shape of a film that suits this picture best."""
    from PIL import Image

    with Image.open(picture) as opened:
        return film_shape(opened.width / opened.height)[0]


def frame_size(shape: str, shorter: int) -> tuple[int, int]:
    return tuple(2 * round(shorter * side / 2) for side in SHAPES[shape])


def colour(text: str) -> tuple[float, float, float] | None:
    """Red, green and blue from 0 to 1, or None for a transparent background."""
    text = text.strip().lower()
    if text in ("transparent", ""):
        return None
    found = re.fullmatch(r"#?([0-9a-f]{3}|[0-9a-f]{6})", text)
    if not found:
        raise SystemExit(f"render: the background {text!r} is neither a colour such as #101014 nor the word transparent")
    digits = found[1] if len(found[1]) == 6 else "".join(2 * c for c in found[1])
    return tuple(int(digits[i:i + 2], 16) / 255 for i in (0, 2, 4))


def read_keys(text: str) -> list[dict]:
    try:
        keys = json.loads(text or "[]")
        assert isinstance(keys, list) and len(keys) <= MOST_KEYS
        for key in keys:
            row = [*key["position"], *key["target"], key["fov"]]
            assert len(key["position"]) == len(key["target"]) == 3 and all(math.isfinite(float(v)) for v in row) and 1 <= key["fov"] <= 150
    except (ValueError, KeyError, TypeError, AssertionError):
        raise SystemExit("render: the saved camera positions cannot be read") from None
    if len(keys) < 2:
        raise SystemExit("render: a move by hand needs at least two saved camera positions; save them in the viewer")
    return keys


def through(rows: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Values on a smooth curve through ``rows``, for places ``at`` from 0 (first) to 1 (last)."""
    padded = np.vstack([2 * rows[0] - rows[1], rows, 2 * rows[-1] - rows[-2]])
    x = np.clip(at, 0, 1) * (len(rows) - 1)
    i = np.minimum(x.astype(int), len(rows) - 2)
    t = (x - i)[:, None]
    a, b, c, d = (padded[i + k] for k in range(4))
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)


def eased(t: np.ndarray) -> np.ndarray:
    return t * t * (3 - 2 * t)


def camera_track(p: dict, about: dict, aspect: float) -> list[dict]:
    count = max(2, round(float(p["seconds"]) * int(p["fps"])))
    t = np.linspace(0, 1, count)
    if p["move"] == "by hand":
        keys = read_keys(p["keys"])
        rows = np.array([[*k["position"], *k["target"], k["fov"]] for k in keys], dtype=np.float64)
        if p["reverse"]:
            rows = rows[::-1]
        return [{"position": list(r[:3]), "target": list(r[3:6]), "fov": float(np.clip(r[6], 1, 150))} for r in through(rows, t)]
    if p["move"] == "walk":
        rows = np.array([[*k["position"], *k["target"], k["fov"]] for k in about["path"]], dtype=np.float64)
        rows = rows[::-1] if p["reverse"] else rows
        return [{"position": list(r[:3]), "target": list(r[3:6]), "fov": float(np.clip(r[6], 1, 150))} for r in through(rows, t)]
    fov, height, middle = float(p["fov"]), float(p["height"]), about["middle"]
    way = -1.0 if p["reverse"] else 1.0
    yaw, pitch, near = np.zeros(count), np.full(count, height), np.ones(count)
    if p["move"] == "turntable":
        yaw = way * 360 * np.arange(count) / count  # the last frame is one step before the first
    elif p["move"] == "swing":
        yaw = way * 35 * np.sin(2 * math.pi * np.arange(count) / count)
    elif p["move"] == "rise":
        yaw = way * (300 * eased(t) - 150)
        pitch = np.clip(height + 40 * eased(t) - 12, -85, 85)
    else:
        near = 1.25 - 0.55 * eased(t)
        near = near[::-1] if p["reverse"] else near
    distance = fitting_distance(about["size"], fov, aspect, {float(pitch.min()), float(pitch.max())}) / float(p["closeness"])
    return [{"position": camera_at(y, x, distance * n, middle), "target": middle, "fov": fov} for y, x, n in zip(yaw, pitch, near)]


def along(track: list[dict], way: np.ndarray, moments: list[list[float]]) -> tuple[list[dict], list[int]]:
    """The camera goes along with someone who walks. ``track``: around the origin. ``way``: where they are in each frame of
    the movement. Also the pictures after which the movement begins anew: there the camera jumps back with them."""
    at = np.array(moments)[:, 1]
    there = np.column_stack([np.interp(at, np.arange(len(way)), row) for row in way.T])
    moved = [{**k, "position": (np.array(k["position"]) + p).tolist(), "target": (np.array(k["target"]) + p).tolist()} for k, p in zip(track, there)]
    return moved, np.flatnonzero(np.diff(at) < -1.5 * np.median(np.abs(np.diff(at)))).tolist() if len(at) > 1 else []


def film(stage: Stage, folder: Path, frames: int, draw: Callable[[], object]) -> None:
    """Draw the frames, reporting how many there are so far."""
    failed: list[BaseException] = []

    def work() -> None:
        try:
            draw()
        except BaseException as error:  # handed to the main thread
            failed.append(error)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(1.0)
        done = sum(1 for _ in folder.glob("frame.*.*"))
        stage.progress("film", 0.05 + 0.75 * min(1.0, done / frames), f"Filming: frame {done} of {frames}")
    if failed:
        raise failed[0]


def pack_of(path: Path) -> tuple[dict, int]:
    """Where the splat of every frame lies in motion/remade.zip, and how many splats the largest has."""
    parts, most = [], 0
    with zipfile.ZipFile(path) as bundle:
        for part in sorted((i for i in bundle.infolist() if i.filename.endswith(".spz")), key=lambda i: i.filename):
            with bundle.open(part) as fh:
                head = fh.read(4096)
            if head[:2] == b"\x1f\x8b":  # packed as a whole, up to version 3 of SPZ
                head = zlib.decompressobj(31).decompress(head, 16)
            most = max(most, struct.unpack_from("<I", head, 8)[0])
            parts.append([part.header_offset, part.compress_size, part.compress_type != zipfile.ZIP_STORED])
    if not parts:
        raise SystemExit("render: the re-made frames are missing; run the motion stage again")
    return {"file": str(path), "parts": parts}, most


def film_moving(plan: dict, folder: Path) -> None:
    """Draw a splat that moves; stops with film.mjs's own message when it fails."""
    if not (TOOLS / "node_modules/playcanvas").exists():
        raise SystemExit("render: the film tool for moving splats is not installed; run scripts/setup-tools.sh")
    (folder / "plan.json").write_text(json.dumps(plan))
    try:
        done = subprocess.run(["node", str(TOOLS / "film.mjs"), str(folder / "plan.json")], capture_output=True, text=True, timeout=4 * 3600)
    except subprocess.TimeoutExpired:
        raise SystemExit("render: filming did not finish within 4 hours") from None
    if done.returncode:
        lines = [line for line in done.stderr.splitlines() if "Error:" in line] or [done.stderr.strip()[-300:]]
        raise SystemExit("render: filming failed: " + lines[0].split("Error:", 1)[-1].strip())


def encode(folder: Path, fps: int, kind: str, clear: bool, out: Path, seconds: float, sound: Path | None = None, every: float = 0.0) -> None:
    """``sound``: what is heard, again from its start ``every`` so many seconds (0: once)."""
    codecs = {
        "mp4": ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        "webm": ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4", "-pix_fmt", "yuva420p" if clear else "yuv420p"],
        "prores": ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le" if clear else "yuv444p10le", "-vendor", "apl0"],
    }
    # Say which colours these are, or players guess and dark tones shift.
    tags = ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    heard = {"mp4": ["-c:a", "aac", "-b:a", "192k"], "webm": ["-c:a", "libopus", "-b:a", "160k"], "prores": ["-c:a", "pcm_s16le"]}
    given, mixed = [], []
    kept = next(folder.glob("frame.0000.*")).suffix  # the converter and film.mjs save different kinds
    if sound:
        # Exactly as long as the movement, so that both start over together.
        again = f",apad=whole_dur={every:.6f},atrim=0:{every:.6f},aloop=-1:{round(every * 48000)}" if every else ",apad"
        given = ["-i", str(sound)]
        mixed = ["-map", "0:v", "-map", "[a]", "-filter_complex", f"[1:a]aresample=48000{again}[a]", *heard[kind], "-t", f"{seconds:.6f}"]
    done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(folder / f"frame.%04d{kept}"), *given, *tags, *codecs[kind], *mixed, str(out)],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"render: ffmpeg could not make the video: {done.stderr.strip()[-300:]}")


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.finish({}, {"skipped": True})
        return
    from PIL import Image

    made = stage.previous_result("finish")["outputs"]
    splat, about = stage.job_path(made["splat"]), json.loads(stage.job_path(made["about"]).read_text())
    first = (stage.optional_result("place") or {"outputs": {}})["outputs"].get("first")
    if p["shape"] == "as filmed":
        p = {**p, "shape": shape_of(stage.job_path(first)) if first else "wide"}
    width, height = frame_size(p["shape"], int(p["resolution"]))
    back = colour(p["background"])
    warning = None
    if back is None and p["format"] == "mp4":
        back, warning = (0.0, 0.0, 0.0), "An MP4 cannot be transparent, so the background is black. Choose webm, prores or png for a transparent one."
    sound = None
    moving = stage.optional_result("motion") if p["version"] != "still" else None
    if moving:
        import movelib

        movement, remade = stage.job_path(moving["outputs"]["tracked"]), moving["outputs"].get("remade")
        if remade and not stage.job_path(remade).is_file():
            remade = None  # deleted by Free space
        way = about.get("path")
        about = movelib.load(movement)[1]  # its size and middle leave room for the whole movement
        if way:
            about["path"] = way
        said = (stage.optional_result("drive") or {"outputs": {}})["outputs"].get("sound")
        if said:
            sound = stage.job_path(said)
            if p["again"] == "back and forth":
                p = {**p, "again": "start over"}  # speech backwards is no speech
        if about.get("moments") and p["move"] == "walk":
            p = {**p, "again": "start over", "seconds": 0.5}  # once: this camera goes along with what happens
        if p["again"] != "stop at the end":
            p = {**p, "seconds": movelib.whole(p["seconds"], movelib.period(about["frames"], about["fps"], p["again"]))}
        if p["version"] == "re-made" and not remade:
            absent = "There are no re-made frames, so your own splat was filmed. Switch them on in the motion step and run it again to have them."
            warning = f"{warning} {absent}" if warning else absent
    elif (made_in := stage.optional_result("motion")) and made_in["metrics"].get("follow") == "moments":
        # Standing still, it is the scene as it begins.
        import movelib

        rig, _ = movelib.load(stage.job_path(made_in["outputs"]["tracked"]))
        whole, splat = splat, stage.out_dir / "_first.ply"
        write_ply(splat, movelib.at_frame(read_ply(whole), rig, 0))
    if p["move"] == "walk" and len(about.get("path") or []) < 2:
        p = {**p, "move": "turntable"}
        absent = "Only a place has a way to walk through, so this is a turntable."
        warning = f"{warning} {absent}" if warning else absent
    if p["move"] == "walk" and first:
        about = {**about, "path": narrowed(about["path"], stage.job_path(first), width / height)}
    shutter, shown, cuts = 0.5 if p["blur"] else 0, None, []
    if moving:
        shown = movelib.moments(max(2, round(float(p["seconds"]) * int(p["fps"]))), int(p["fps"]), about["frames"], about["fps"], p["again"], shutter)
    travels = moving and moving["metrics"].get("follow") == "skeleton" and moving.get("params", {}).get("place") == "travels"
    if travels and p["move"] not in ("walk", "by hand"):
        way, size = movelib.beside(read_ply(splat), movelib.load(movement)[0], about["fps"])
        track, cuts = along(camera_track(p, {**about, "size": size.tolist(), "middle": [0.0, 0.0, 0.0]}, width / height), way, shown)
    else:
        track = camera_track(p, about, width / height)
    folder = stage.out_dir / "_frames"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    for old in ("video.mp4", "video.webm", "video.mov", "frames.zip", "poster.png"):
        (stage.out_dir / old).unlink(missing_ok=True)
    (stage.out_dir / "track.json").write_text(json.dumps({"frameRate": int(p["fps"]), "frames": track}))
    stage.progress("film", 0.02, "Filming")
    # As in the viewer, where moves by hand are planned: what shows there has to show here.
    reach = max(max(about["size"]), 1e-6)
    near = number(max(reach / 500, 1e-6) if not about.get("path") else 0.05)  # inside a place, things are close by
    args = ["--camera-track", str(stage.out_dir / "track.json"), "--resolution", f"{width}x{height}", "--camera-near", near,
            "--background", ",".join(number(v) for v in (*back, 1.0)) if back else "0,0,0,0", *(["--shutter", "0.5"] if p["blur"] else [])]
    if moving:
        # A blurred picture is the mean of many, each with camera and splat where they are at that instant. Re-made
        # splats have nothing in between, so there each picture shows the nearest one and only the camera blurs.
        plan = {"width": width, "height": height, "near": float(near), "background": dict(zip("rgba", (*back, 1.0) if back else (0, 0, 0, 0))), "gpu": graphics_card_name(),
                "track": track, "cuts": cuts, "shutter": shutter, "moments": shown, "out": str(folder / "frame")}
        if p["version"] == "re-made" and remade:
            plan["pack"], plan["most"] = pack_of(stage.job_path(remade))
        else:
            plan |= {"splat": str(splat), "rig": str(movement)}
        film(stage, folder, len(track), lambda: film_moving(plan, folder))
    else:
        gpu = graphics_card()
        film(stage, folder, len(track), lambda: convert(splat, folder / "frame.webp", *args, gpu=gpu, timeout=3600))
    frames = sorted(folder.glob("frame.*.*"))
    if len(frames) != len(track):
        raise SystemExit(f"render: {len(frames)} frames were drawn instead of {len(track)}")
    outputs = {}
    poster = stage.out_dir / "poster.png"
    with Image.open(frames[0]) as first:
        first.convert("RGBA" if back is None else "RGB").save(poster)
    if p["format"] == "png":
        stage.progress("encode", 0.85, "Packing the frames")
        with zipfile.ZipFile(stage.out_dir / "frames.zip", "w", zipfile.ZIP_STORED) as bundle:
            for i, frame in enumerate(frames, 1):
                with Image.open(frame) as picture, bundle.open(f"frame_{i:04d}.png", "w") as fh:
                    picture.convert("RGBA" if back is None else "RGB").save(fh, "PNG", compress_level=3)
        outputs["frames"] = stage.relative(stage.out_dir / "frames.zip")
    else:
        stage.progress("encode", 0.85, "Making the video")
        out = stage.out_dir / f"video.{ENDINGS[p['format']]}"
        every = movelib.period(about["frames"], about["fps"], p["again"]) if sound and p["again"] == "start over" else 0.0
        encode(folder, int(p["fps"]), p["format"], back is None, out, len(track) / int(p["fps"]), sound, every)
        outputs["video"] = stage.relative(out)
    outputs["poster"] = stage.relative(poster)
    shutil.rmtree(folder)
    (stage.out_dir / "_first.ply").unlink(missing_ok=True)
    stage.finish(outputs, {"frames": len(track), "size": [width, height], "transparent": back is None, "warning": warning, **({"sound": True} if sound and p["format"] != "png" else {})})


if __name__ == "__main__":
    main()
