"""Drive stage: a video of the movement, with the subject cut out of every frame.

From words, Wan 2.2 continues a picture of the finished splat, taken from where the photo was taken.
Otherwise it is a video of the user's, which has to start in the pose of the splat.
A person made with LHM++ can follow a skeleton instead. Then only the turns of the joints are written: Kimodo makes them
from words, GEM-X reads them from a video. Both run in stages/body, in an environment of their own.
A head made with UIKA talks: stages/face finds how the face moves from words, which it speaks, from a recording of a
voice, or from a video of a face.

Runs in the shared environment (`.venv` is a link to stages/core/.venv).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
from cutlib import FAINT, Cutter, cut_off, own_transparency  # noqa: E402
from splatlib import camera_at, convert, fitting_distance, graphics_card, number  # noqa: E402
from stagelib import Stage  # noqa: E402
from videolib import frames as frames_of  # noqa: E402

FEWEST = 16  # frames the motion model works on at a time; it takes no shorter video
WAN_FPS, WAN_MOST = 16, 81
SIDE = 480  # of a made video
ROOM = 1.25  # how much farther away the camera stands than it must, so that arms can be raised
VIEW = 35.0  # degrees
GREY = 0.75
KEPT_SIDE = 720  # the motion model looks at 224 pixels
CUT_FROM = {"words": 0.8, "video": 0.05}  # how far the stage is when the cutting begins
EMPTY = 0.002  # a subject covering less of the picture than this was not found


BODY = STAGE_DIR.parent / "body"
JOINT_FPS = 30  # of both skeleton models
LONGEST = {"words": 10.0, "video": 20.0}  # seconds
SKELETON_NEEDS = {"words": 3000, "video": 7000}  # MiB on the graphics card


FACE = STAGE_DIR.parent / "face"
FACE_NEEDS = 1500  # MiB, for a voice; a face in a video is read without the card
SPOKEN_MOST = 90.0  # seconds; about 1400 letters
QUIET = -70.0  # decibels: what is no louder than this all along holds no voice


class FirstPart:
    """The stage, for a helper that reports its own progress from 0 to 1 but does only the first part of the work."""

    def __init__(self, stage: Stage, share: float) -> None:
        self.name, self.log, self.whole, self.share = stage.name, stage.log, stage, share

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        self.whole.progress(step, None if fraction is None else round(fraction * self.share, 3), message)


def frames_for(seconds: float) -> int:
    """Frames of a made video: Wan makes one and then whole groups of four."""
    return min(WAN_MOST, 4 * round(seconds * WAN_FPS / 4) + 1)


def start_of(params: dict, taken: dict | None) -> float:
    """The moment the photo was taken at, when the splat was made from this very video."""
    return float(taken["start"] if taken and taken["video"] == params["video"] else params["start"])


def view_of(about: dict) -> dict[str, float]:
    return about["camera"] or {"yaw": 0.0, "pitch": 5.0}


def unfinished_view(about: dict) -> list[float]:
    """Where the camera stands and what is up in its picture, in the axes of the unfinished splat: the same wherever
    the finished one is put, but not when it is rolled."""
    back = np.linalg.inv(np.array(about["matrix"]).reshape(4, 4).T[:3, :3])
    way = np.array(camera_at(view_of(about)["yaw"], view_of(about)["pitch"], 1.0))
    up = np.array([0.0, 1.0, 0.0]) - way[1] * way
    return [round(float(v), 2) + 0.0 for side in (way, up) for v in back @ side / max(float(np.linalg.norm(back @ side)), 1e-9)]


def picture_of(splat: Path, about: dict, folder: Path) -> Path:
    """The finished splat as the photo showed it, on grey."""
    from PIL import Image

    view = view_of(about)
    distance = fitting_distance(about["size"], VIEW, 1.0, {view["pitch"]}) * ROOM
    shot = {"position": camera_at(view["yaw"], view["pitch"], distance, about["middle"]), "target": about["middle"], "fov": VIEW}
    track = folder / "track.json"
    track.write_text(json.dumps({"frameRate": 1, "frames": [shot, shot]}))
    convert(splat, folder / "still.webp", "--camera-track", track, "--resolution", f"{SIDE}x{SIDE}",
            "--camera-near", number(max(about["size"]) / 500), "--background", f"{GREY},{GREY},{GREY},1", gpu=graphics_card())
    out = folder / "first.png"
    with Image.open(sorted(folder.glob("still*.webp"))[0]) as still:
        still.convert("RGB").save(out)
    return out


def wan(words: str, seed: int, count: int) -> dict:
    """The workflow: two steps with the model for coarse movement, two with the one for detail."""
    from modelfiles import need_model

    def node(kind: str, **inputs) -> dict:
        return {"class_type": kind, "inputs": inputs}

    def file(folder: str, name: str) -> str:
        return need_model("drive", folder, name, "Wan 2.2")

    def half(which: str, first: str) -> dict:
        a, b, c = first, f"{first}l", f"{first}s"
        return {
            a: node("UNETLoader", unet_name=file("diffusion_models", f"wan2.2_i2v_{which}_noise_14B_fp8_scaled.safetensors"), weight_dtype="default"),
            b: node("LoraLoaderModelOnly", model=[a, 0], strength_model=1.0,
                    lora_name=file("loras", f"wan2.2_i2v_lightx2v_4steps_lora_v1_{which}_noise.safetensors")),
            c: node("ModelSamplingSD3", model=[b, 0], shift=5.0),
        }

    def sampler(model: str, latent: list, begin: int, end: int, first: bool) -> dict:
        return node("KSamplerAdvanced", model=[model, 0], latent_image=latent, positive=["start", 0], negative=["start", 1],
                    add_noise="enable" if first else "disable", noise_seed=seed if first else 0, return_with_leftover_noise="enable" if first else "disable",
                    steps=4, cfg=1.0, sampler_name="euler", scheduler="simple", start_at_step=begin, end_at_step=end)

    return {
        "text": node("CLIPLoader", clip_name=file("text_encoders", "umt5_xxl_int8_convrot.safetensors"), type="wan", device="default"),
        "words": node("CLIPTextEncode", clip=["text", 0], text=words),
        "nothing": node("CLIPTextEncode", clip=["text", 0], text=""),
        "vae": node("VAELoader", vae_name=file("vae", "wan_2.1_vae.safetensors")),
        "picture": node("LoadImage", image="first.png"),
        "start": node("WanImageToVideo", positive=["words", 0], negative=["nothing", 0], vae=["vae", 0], start_image=["picture", 0],
                      width=SIDE, height=SIDE, length=count, batch_size=1),
        **half("high", "high"), **half("low", "low"),
        "coarse": sampler("highs", ["start", 2], 0, 2, True),
        "fine": sampler("lows", ["coarse", 0], 2, 4, False),
        "decode": node("VAEDecode", samples=["fine", 0], vae=["vae", 0]),
        "save": node("SaveImage", images=["decode", 0], filename_prefix="frame"),
    }


def film(pictures: Path, pattern: str, fps: int, out: Path, quality: int) -> None:
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-framerate", str(fps), "-start_number", "0", "-i", str(pictures / pattern),
                           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=0xBFBFBF", "-c:v", "libx264", "-crf", str(quality), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(out)], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit("drive: writing the video failed: " + (done.stderr.strip().splitlines() or ["no reason given"])[-1][:200])


def from_words(stage: Stage, work: Path) -> tuple[list[Path], dict]:
    from comfylib import Comfy

    words = (stage.params["words"] or "").strip()
    if not words:
        raise SystemExit("drive: say in a sentence what it does, or choose a video of yours")
    finish = stage.previous_result("finish")
    about = json.loads(stage.job_path(finish["outputs"]["about"]).read_text())
    raw = finish["params"].get("splat") or stage.previous_result("splat")["outputs"]["splat"]
    model, count = stage.model_choice("model"), frames_for(float(stage.params["seconds"]))
    # Cuts, size and position of the finished splat are left out on purpose: they do not change how it moves.
    key = stage.key_of(stage.job_path(raw), unfinished_view(about), words, model, stage.params["seed"], count)
    kept = stage.earlier("made.zip", key)
    if kept is None:
        stage.require_free_memory("video", 9000)
        stage.require_free_gpu("video", 7000)
        stage.progress("still", 0.02, "Taking a picture of the splat")
        first = picture_of(stage.job_path(finish["outputs"]["splat"]), about, work)
        workflow = wan(words, int(stage.params["seed"]), count)
        comfy = Comfy(FirstPart(stage, CUT_FROM["words"]), work / "comfy", stage.out_dir / "comfy.log")
        try:
            shutil.copy(first, comfy.dirs["input"] / "first.png")
            stage.progress("video", 0.04, "Starting ComfyUI")
            comfy.wait_ready()
            comfy.run(workflow, {"text": "Reading your words", "high": "Loading the video model", "coarse": "Making the movement",
                                 "low": "Loading the second half of the video model", "fine": "Adding detail", "decode": "Turning it into pictures"},
                      {"high": 4.0, "low": 4.0, "coarse": 14.0, "fine": 14.0, "decode": 4.0}, int(stage.params["timeout_minutes"]), 200.0)
        finally:
            comfy.stop()
        made = sorted(comfy.dirs["output"].glob("frame_*.png"))
        if len(made) != count:
            raise SystemExit(f"drive: the video has {len(made)} frames instead of {count}; see comfy.log")
        stage.forget("made.zip")
        packed(made, stage.out_dir / "made.zip")
        stage.keep("made.zip", key)
        kept = stage.out_dir / "made.zip"
    folder = work / "made"
    with zipfile.ZipFile(kept) as pack:
        pack.extractall(folder)
    return sorted(folder.glob("*.png")), {"source": "words", "model": model, "fps": WAN_FPS, "key": key}


def from_video(stage: Stage, work: Path) -> tuple[list[Path], dict]:
    if not stage.params["video"]:
        raise SystemExit("drive: choose a video first")
    video = stage.job_path(stage.params["video"])
    if not video.is_file():
        raise SystemExit(f"drive: video not found: {video}")
    cutout = stage.optional_result("cutout")
    taken = cutout and cutout["metrics"].get("taken_from")
    start = start_of(stage.params, taken)
    fps, seconds = int(stage.params["fps"]), float(stage.params["seconds"])
    stage.progress("read", 0.03, "Reading the video")
    found = frames_of(video, work / "video", "drive", start, fps, round(seconds * fps))
    if len(found) < FEWEST:
        same = taken and taken["video"] == stage.params["video"]
        raise SystemExit(f"drive: only {len(found) / fps:.1f} seconds are left from second {start:g} on; the movement needs {FEWEST / fps:.1f} at least. "
                         + ("It begins at the moment the photo was taken: choose an earlier one under Cut-out" if same else "Start earlier") + ", or take more poses per second.")
    return found, {"source": "video", "model": None, "fps": fps, "start": start, "key": stage.key_of(video, start, seconds, fps)}


def helped(stage: Stage, home: Path, command: list[str], done: str, wanted: Path) -> dict:
    """Runs a program of ``home`` in its environment, passing on its progress. Returns what it told about itself."""
    log, facts = stage.out_dir / f"{home.name}.log", {}
    with open(log, "w", buffering=1) as fh:
        run = subprocess.Popen([str(home / ".venv/bin/python"), str(home / command[0]), *command[1:]], stdout=subprocess.PIPE, stderr=fh, text=True)
        try:
            for line in run.stdout:
                fh.write(line)
                told = json.loads(line) if line.startswith("{") else {}
                if "share" in told:
                    stage.progress(home.name, told["share"], told["message"])
                elif told.get("done") == 0:
                    stage.progress(home.name, 0.4, "Making the movement")
                facts["gpu_peak_mib"] = told.get("peak_mib", facts.get("gpu_peak_mib"))
                facts["missed"] = told.get("missed", facts.get("missed"))
            failed = run.wait()
        finally:
            if run.poll() is None:
                run.kill()
                run.wait()
    if failed or not wanted.is_file():
        text = log.read_text(errors="replace")
        if "OutOfMemoryError" in text:
            raise SystemExit("drive: the graphics card ran out of memory. Close other programs that use it.")
        if "No person track" in text:
            raise SystemExit("drive: no person was found in the video. The whole body has to be in view; try another part of it")
        said = [line for line in text.splitlines() if line.strip() and not line.startswith("{")] or ["no reason given"]
        raise SystemExit(f"drive: the movement could not be {done}: {said[-1][:300]}; see {log.name}")
    return {k: v for k, v in facts.items() if v is not None}


def ffmpeg(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-y", *args], capture_output=True, text=True, errors="replace")


def sound_of(file: Path, start: float, seconds: float, out: Path) -> float | None:
    """The sound of a recording or a video as M4A. Returns how loud it is at its loudest, or None when there is none."""
    done = ffmpeg("-ss", f"{start:g}", "-t", f"{seconds:g}", "-i", str(file), "-vn", "-map", "0:a:0", "-af", "volumedetect", "-c:a", "aac", "-b:a", "160k",
                  "-movflags", "+faststart", str(out))
    found = re.search(r"max_volume: (-?[\d.]+|-inf) dB", done.stderr)
    if done.returncode or not found or not out.is_file():
        out.unlink(missing_ok=True)
        return None
    return float(found[1])


def by_face(stage: Stage, work: Path) -> None:
    """How a face moves and what it says, from words, a recording or a video of anyone's face."""
    p, source = stage.params, stage.params["source"]
    if not (stage.optional_result("splat") or {"outputs": {}})["outputs"].get("face"):
        raise SystemExit("drive: this splat has no face that can move. Only a head made with UIKA has one")
    warning, moves, sound, loudest = None, stage.out_dir / "moves.npz", stage.out_dir / "sound.m4a", work / "sound.m4a"
    ask = {"kind": source, "out": str(work), "seed": int(p["seed"])}
    if source == "words":
        words = (p["words"] or "").strip()
        if not words:
            raise SystemExit("drive: write what the head should say, or choose a recording or a video of yours")
        key = stage.key_of("face", source, words, p["speaker"], ask["seed"])
        ask |= {"words": words, "speaker": p["speaker"]}
    else:
        if not p[source]:
            raise SystemExit(f"drive: choose a {'recording' if source == 'voice' else 'video'} first")
        file = stage.job_path(p[source])
        if not file.is_file():
            raise SystemExit(f"drive: {source} not found: {file}")
        cutout = stage.optional_result("cutout")
        start = start_of(p, cutout and cutout["metrics"].get("taken_from")) if source == "video" else float(p["start"])
        seconds = min(float(p["seconds"]), LONGEST["video"]) if source == "video" else SPOKEN_MOST
        key = stage.key_of("face", source, file, start, seconds, ask["seed"])
    kept = [stage.earlier(name, key) for name in ("moves.npz", "sound.m4a")]
    reused = kept[0] is not None and (source == "video" or kept[1] is not None)  # a video can be silent
    facts = {"source": source, "follow": "face", "fps": JOINT_FPS}
    if not reused:
        stage.forget("moves.npz")
        stage.forget("sound.m4a")
        for old in (moves, sound):
            old.unlink(missing_ok=True)
        if source != "video":
            stage.require_free_memory("face", 5000)
            stage.require_free_gpu("face", FACE_NEEDS)
        stage.progress("face", 0.02, {"words": "Loading the voice", "voice": "Listening to the recording", "video": "Reading the video"}[source])
        if source == "voice":
            level = sound_of(file, start, seconds, loudest)
            if level is None or level < QUIET:
                raise SystemExit("drive: there is no sound in this recording" + (" from there on. Start earlier" if start else ""))
            ask["sound"] = str(work / "voice.wav")
            # Quiet recordings are made louder for the model that listens; the film keeps them as they are.
            if ffmpeg("-i", str(loudest), "-ac", "1", "-ar", "16000", "-af", f"volume={min(-level, 30):.1f}dB", ask["sound"]).returncode:
                raise SystemExit("drive: the recording could not be read")
        elif source == "video":
            if len(frames_of(file, work / "video", "drive", start, JOINT_FPS, round(seconds * JOINT_FPS))) < FEWEST:
                raise SystemExit("drive: too little of the video is left from there on. Start earlier")
            ask["frames"] = str(work / "video")
            sound_of(file, start, seconds, loudest)
        (work / "request.json").write_text(json.dumps(ask))
        facts |= helped(stage, FACE, ["moves.py", str(work / "request.json")], "made" if source == "words" else "read", work / "moves.npz")
        if source == "words":
            sound_of(work / "spoken.wav", 0, 600, loudest)
        for made, name in ((work / "moves.npz", moves), (loudest, sound)):
            if made.is_file():
                shutil.move(made, name)
                stage.keep(name.name, key)
        if source == "voice":
            whole = ffmpeg("-i", str(file)).stderr
            length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", whole)
            if length and int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3]) - start > SPOKEN_MOST + 0.5:
                warning = f"The recording is longer than {SPOKEN_MOST:.0f} seconds; what comes after that was left out."
    with np.load(moves) as file:
        count = len(file["values"])
    if facts.get("missed", 0) > 0.05 * count:
        warning = f"In {facts['missed']} of the {count} pictures no face was found; there the head holds still."
    if warning:
        stage.log(warning)
    stage.finish({"moves": stage.relative(moves), **({"sound": stage.relative(sound)} if sound.is_file() else {})},
                 {**facts, "frames": count, "seconds": round(count / JOINT_FPS, 2), "reused": reused, "warning": warning})


def by_skeleton(stage: Stage, work: Path) -> None:
    """The turns of a person's joints, from words or from a video of anyone."""
    p, source = stage.params, stage.params["source"]
    if not (stage.optional_result("splat") or {"outputs": {}})["outputs"].get("skeleton"):
        raise SystemExit("drive: this splat has no skeleton. Only a person made with LHM++ has one; if this is one, run the job again from Splat; otherwise let it follow a film")
    seconds = min(float(p["seconds"]), LONGEST[source])
    work_out, out = work / "moves.npz", stage.out_dir / "moves.npz"
    facts = {"source": source, "follow": "skeleton", "fps": JOINT_FPS}
    if source == "words":
        words = (p["words"] or "").strip()
        if not words:
            raise SystemExit("drive: say in a sentence what the person does, or choose a video of yours")
        key = stage.key_of("kimodo", words, int(p["seed"]), seconds)
        request = work / "request.json"
        request.write_text(json.dumps({"out": str(work), "steps": 100, "guidance": 2.0,
                                       "clips": [{"prompt": words, "frames": round(seconds * JOINT_FPS), "seed": int(p["seed"])}]}))
        command, work_out = ["kimodo_motion.py", str(request)], work / "clip00.npz"
    else:
        if not p["video"]:
            raise SystemExit("drive: choose a video first")
        video = stage.job_path(p["video"])
        if not video.is_file():
            raise SystemExit(f"drive: video not found: {video}")
        cutout = stage.optional_result("cutout")
        start = start_of(p, cutout and cutout["metrics"].get("taken_from"))
        key = stage.key_of("gemx", video, start, seconds, p["camera"])
        command = ["gem_motion.py", str(work / "video"), p["camera"], str(work_out)]
    reused = stage.earlier("moves.npz", key) is not None
    if not reused:
        stage.require_free_memory("skeleton", 8000)
        stage.require_free_gpu("skeleton", SKELETON_NEEDS[source])
        stage.progress("skeleton", 0.02, "Reading the video" if source == "video" else "Loading Kimodo")
        if source == "video" and len(frames_of(video, work / "video", "drive", start, JOINT_FPS, round(seconds * JOINT_FPS))) < FEWEST:
            raise SystemExit("drive: too little of the video is left from there on. Start earlier")
        facts |= helped(stage, BODY, command, "made" if source == "words" else "read", work_out)
        stage.forget("moves.npz")
        shutil.move(work_out, out)
        stage.keep("moves.npz", key)
    with np.load(out) as moves:
        count = len(moves["world"])
    stage.finish({"moves": stage.relative(out)}, {**facts, "frames": count, "seconds": round(count / JOINT_FPS, 2), "reused": reused, "warning": None})


def packed(files: list[Path], out: Path) -> None:
    """A zip that is the same, byte for byte, whenever the pictures are."""
    part = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as pack:
        for i, file in enumerate(files):
            pack.writestr(zipfile.ZipInfo(f"{i:04d}.png"), file.read_bytes())
    part.replace(out)


def cut(stage: Stage, pictures: list[Path], cutter: Cutter | None, folder: Path, begin: float) -> tuple[list[Path], list[str]]:
    """Every frame without its background (without a cutter: that of the video itself), all cropped alike to where the subject is, and the edges it runs into."""
    from PIL import Image

    folder.mkdir()
    out, sides, boxes = [], {}, []
    for i, path in enumerate(pictures):
        stage.progress("cut", round(begin + (0.95 - begin) * i / len(pictures), 3), f"Cutting out frame {i + 1} of {len(pictures)}")
        with Image.open(path) as opened:
            rgba = np.array(cutter(opened.convert("RGB")) if cutter else opened.convert("RGBA"))
        rgba[rgba[:, :, 3] <= FAINT, 3] = 0
        solid = rgba[:, :, 3] > 127
        if solid.mean() < EMPTY:
            raise SystemExit(f"drive: nothing was found to cut out in frame {i + 1}. The subject has to be in view all the time and stand out from what is behind it.")
        sides.update(dict.fromkeys(cut_off(rgba[:, :, 3] / 255.0)))
        rows, columns = np.flatnonzero(rgba[:, :, 3].any(axis=1)), np.flatnonzero(rgba[:, :, 3].any(axis=0))
        boxes.append((columns[0], rows[0], columns[-1] + 1, rows[-1] + 1))
        out.append(folder / f"{i:04d}.png")
        Image.fromarray(rgba).save(out[-1], compress_level=1)
    height, width = rgba.shape[:2]
    low, high = np.min(boxes, axis=0)[:2], np.max(boxes, axis=0)[2:]
    edge = round(0.06 * int((high - low).max()))
    box = (max(0, int(low[0]) - edge), max(0, int(low[1]) - edge), min(width, int(high[0]) + edge), min(height, int(high[1]) + edge))
    for path in out:
        with Image.open(path) as opened:
            picture = opened.crop(box)
        picture.thumbnail((KEPT_SIDE, KEPT_SIDE), Image.Resampling.LANCZOS)
        picture.save(path)
    return out, list(sides)


def is_cut_out(picture: Path) -> bool:
    """True for a frame of a video with a transparent background, such as many a GIF."""
    from PIL import Image

    with Image.open(picture) as opened:
        return own_transparency(opened.convert("RGBA"))


def on_grey(pictures: list[Path], folder: Path) -> None:
    from PIL import Image

    folder.mkdir()
    for i, path in enumerate(pictures):
        with Image.open(path) as opened:
            ground = Image.new("RGBA", opened.size, (round(GREY * 255),) * 3 + (255,))
            Image.alpha_composite(ground, opened.convert("RGBA")).convert("RGB").save(folder / f"{i:04d}.png", compress_level=1)


def main() -> None:
    stage = Stage(STAGE_DIR)
    if stage.params["source"] == "off":
        stage.finish({}, {"skipped": True})
        return
    work = stage.out_dir / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        if stage.params["follow"] == "face":
            return by_face(stage, work)
        if stage.params["source"] == "voice":
            raise SystemExit("drive: only a talking head can follow a voice")
        if stage.params["follow"] == "skeleton":
            return by_skeleton(stage, work)
        pictures, facts = (from_words if stage.params["source"] == "words" else from_video)(stage, work)
        cutter = None if is_cut_out(pictures[0]) else stage.model_choice("cutter")
        key = stage.key_of(facts.pop("key"), cutter)
        frames, video, note = (stage.earlier(name, key) for name in ("frames.zip", "drive.mp4", "cut.json"))
        reused = bool(frames and video and note)
        if not reused:
            frames, video, note = (stage.out_dir / name for name in ("frames.zip", "drive.mp4", "cut.json"))
            for file in (frames, video, note):
                stage.forget(file.name)
            if cutter:
                stage.require_free_gpu("cut", Cutter.NEEDS[cutter])
            begin = CUT_FROM[facts["source"]]
            stage.progress("cut", begin, "Loading the background remover" if cutter else "The video already has a transparent background; using it")
            done, sides = cut(stage, pictures, cutter and Cutter(cutter, "drive"), work / "cut", begin)
            stage.progress("write", 0.96, "Writing the video")
            on_grey(done, work / "grey")
            film(work / "grey", "%04d.png", facts["fps"], video, 18)
            packed(done, frames)
            note.write_text(json.dumps({"sides": sides}))
            for file in (frames, video, note):
                stage.keep(file.name, key)
        sides = json.loads(note.read_text())["sides"]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    warning = None
    made = (stage.optional_result("splat") or {"metrics": {}})["metrics"].get("model")
    if facts["source"] == "video" and made == "lhmpp":
        warning = "The person stands in a pose of its own, not in that of the video, so it cannot follow a film of it well. Let it follow the skeleton instead."
        stage.log(warning)
    elif sides:
        warning = (f"The subject runs into the {' and '.join(sides)} edge of the video. What is out of view there cannot be followed; "
                   "the splat may bend in the wrong place.")
        stage.log(warning)
    stage.finish({"video": stage.relative(video), "frames": stage.relative(frames)},
                 {**facts, "frames": len(pictures), "cutter": cutter, "reused": reused, "warning": warning})


if __name__ == "__main__":
    main()
