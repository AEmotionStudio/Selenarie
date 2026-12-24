"""Export stage: the finished splat in the file types that other programs read."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
from splatlib import camera_at, convert, graphics_card, not_as_spz, number, SPZ_TURN  # noqa: E402
from stagelib import Stage  # noqa: E402

FILES = {"spz": "splat.spz", "sog": "splat.sog", "page": "splat.html", "glb": "splat.glb", "compressed": "splat.compressed.ply",
         "collision": "splat.collision.glb"}
# Only for a splat that moves. The viewer in the page is built together with the studio's own page.
MOVING = {"moving_page": "moving.html", "sequence": "sequence.zip"}
PLAYER = STAGE_DIR.parents[1] / "app/ui/dist/player.js"
OFF = {"enabled": False}
AROUND = 4.0  # metres: the least that a collision mesh of a place reaches


def page_settings(about: dict) -> dict:
    """How the web page shows the splat: from the front, whole, on the studio's dark background."""
    reach = max(max(about["size"]), 1e-6)
    camera = {"position": camera_at(20, 10, 2.4 * reach, about["middle"]), "target": about["middle"], "fov": 40}
    if about.get("path"):  # inside a place, where the first picture was taken
        camera = {key: about["path"][0][key] for key in camera}
    return {
        "version": 2, "tonemapping": "none", "highPrecisionRendering": False, "background": {"color": [0.063, 0.063, 0.078]},
        "postEffectSettings": {
            "sharpness": {**OFF, "amount": 0}, "bloom": {**OFF, "intensity": 1, "blurLevel": 2},
            "grading": {**OFF, "brightness": 0, "contrast": 1, "saturation": 1, "tint": [1, 1, 1]},
            "vignette": {**OFF, "intensity": 0.5, "inner": 0.3, "outer": 0.75, "curvature": 1}, "fringing": {**OFF, "intensity": 0.5},
        },
        "animTracks": [walk(about["path"])] if len(about.get("path") or []) > 1 else [], "annotations": [], "startMode": "animTrack" if len(about.get("path") or []) > 1 else "default",
        "cameras": [{"initial": camera}],
    }


def walk(way: list[dict]) -> dict:
    """The way through a place for the web page, there and back. Without one the viewer circles, which leads through walls."""
    return {"name": "walk", "duration": len(way), "frameRate": 30, "target": "camera", "loopMode": "pingpong", "interpolation": "spline", "smoothness": 1,
            "keyframes": {"times": [30 * i for i in range(len(way))],
                          "values": {"position": [v for key in way for v in key["position"]], "target": [v for key in way for v in key["target"]], "fov": [key["fov"] for key in way]}}}


def ground(splat: Path, about: dict, out: Path) -> float:
    """Writes the part of a place that someone can walk in, without its far background. Returns the size of its cells."""
    from splatlib import read_ply, write_ply

    whole, way = read_ply(splat), np.array([key["position"] for key in about["path"]])
    span = max(float(np.ptp(way, axis=0).max()), AROUND)
    low, high = way.min(axis=0) - span, way.max(axis=0) + span
    points = whole.points()
    write_ply(out, whole.kept(((points > low) & (points < high)).all(axis=1)))
    return max(float((high - low).max()) / 200, 0.05)


def job_name(stage: Stage) -> str:
    try:
        return str(json.loads((stage.job_dir / "job.json").read_text())["name"]) or "Moving splat"
    except (OSError, ValueError, KeyError):
        return "Moving splat"


def write_moving(stage: Stage, motion: dict, splat: Path, about: dict, done: int, steps: int) -> tuple[dict, list[str]]:
    """The files that hold the movement: their paths, and why one of them is missing."""
    import export_moving  # needs more than a still splat does
    from movelib import load
    from splatlib import read_ply

    p, outputs, warnings = stage.params, {}, []
    path = stage.job_path(motion["outputs"]["tracked"])
    rig, moves = load(path)
    whole = read_ply(splat)
    if moves["splats"] != len(whole):
        raise SystemExit("export: the movement belongs to another version of this splat; run the motion stage again")
    # A person made with 4DAnyone comes in moments like a scene, but under other terms.
    filmed = (stage.optional_result("place") or {"metrics": {}})["metrics"].get("model") == "4danyone"
    follow, said = "filmed" if filmed else motion["metrics"].get("follow") or motion.get("params", {}).get("follow", "film"), (stage.optional_result("drive") or {}).get("outputs", {}).get("sound")
    sound = stage.job_path(said) if said else None
    if p["moving_page"]:
        out = stage.out_dir / MOVING["moving_page"]
        if not PLAYER.is_file():
            warnings.append("The web page that moves was left out: its viewer has not been built. Start the studio with scripts/studio.sh, then export again.")
        elif not_as_spz(about):
            warnings.append("The web page that moves was left out: the splat in it would be an SPZ, and this one is too small or too far away for that.")
        else:
            stage.progress("moving_page", done / steps, f"Writing {out.name}")
            export_moving.page(out, STAGE_DIR / "player.html", PLAYER, splat, path, job_name(stage), follow, sound, about.get("path"))
            outputs["moving_page"] = stage.relative(out)
            done += 1
    if p["sequence"] != "off":
        out, count = stage.out_dir / MOVING["sequence"], moves["frames"]
        if p["sequence"] == "spz" and (not_as_spz(about) or not_as_spz(moves)):
            warnings.append("The splat for every frame was left out: it is too small or too far away for SPZ. Choose ply instead.")
        else:
            tell = lambda t: stage.progress("sequence", (done + (steps - done) * t / count) / steps, f"Writing frame {t + 1} of {count}")  # noqa: E731
            export_moving.sequence(out, p["sequence"], whole, rig, moves["fps"], p["spz_version"], tell, follow, sound)
            outputs["sequence"] = stage.relative(out)
    return outputs, warnings


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    made = stage.previous_result("finish")["outputs"]
    splat, about = stage.job_path(made["splat"]), json.loads(stage.job_path(made["about"]).read_text())
    for name in [*FILES.values(), *MOVING.values()]:
        (stage.out_dir / name).unlink(missing_ok=True)
    shutil.rmtree(stage.out_dir / "_moving", ignore_errors=True)
    (stage.out_dir / "_first.ply").unlink(missing_ok=True)
    motion, whole = stage.optional_result("motion"), splat
    if motion and motion["metrics"].get("follow") == "moments":
        # The files that hold no movement show the scene as it begins, and not all its moments at once.
        from movelib import at_frame, load
        from splatlib import read_ply, write_ply

        splat = stage.out_dir / "_first.ply"
        write_ply(splat, at_frame(read_ply(whole), load(stage.job_path(motion["outputs"]["tracked"]))[0], 0))
    if not (p["moving_page"] or p["sequence"] != "off"):
        motion = None
    wanted = [key for key in FILES if p[key]]
    warning = not_as_spz(about) if "spz" in wanted else None
    if warning:
        wanted.remove("spz")
    elif not wanted and not motion:
        (stage.out_dir / "_first.ply").unlink(missing_ok=True)
        stage.finish({}, {"skipped": True})
        return
    gpu = graphics_card() if {"sog", "page", "collision"} & set(wanted) else None
    outputs = {}
    # The frames of a sequence take longer than all the other files.
    steps = len(wanted) + (bool(p["moving_page"]) + 4 * (p["sequence"] != "off") if motion else 0)
    for i, key in enumerate(wanted):
        out = stage.out_dir / FILES[key]
        stage.progress(key, i / steps, f"Writing {FILES[key]}")
        if key == "spz":
            convert("--spz-version", p["spz_version"], splat, *SPZ_TURN, out)
        elif key == "page":
            settings = stage.out_dir / "page.json"
            settings.write_text(json.dumps(page_settings(about)))
            convert("--viewer-settings", settings, splat, out, gpu=gpu)
            settings.unlink()
        elif key == "collision":
            # Cells of 1/64 of its longest side; the filling options are for rooms, not for objects.
            cell, part = max(max(about["size"]) / 64, 1e-6), splat
            if about.get("path"):
                part = stage.out_dir / "splat.voxel.ply"
                cell = ground(splat, about, part)
            convert(part, stage.out_dir / "splat.voxel.json", "--voxel-size", number(cell), "--collision-mesh", "smooth", gpu=gpu)
            for left in stage.out_dir.glob("splat.voxel.*"):
                left.unlink()
        else:
            convert(splat, out, gpu=gpu if key == "sog" else None)
        if not out.is_file():
            raise SystemExit(f"export: {out.name} was not written")
        outputs[key] = stage.relative(out)
    if motion:
        more, warnings = write_moving(stage, motion, whole, about, len(wanted), steps)
        outputs |= more
        warning = " ".join(filter(None, [warning, *warnings])) or None
    (stage.out_dir / "_first.ply").unlink(missing_ok=True)
    stage.finish(outputs, {"bytes": {key: stage.job_path(path).stat().st_size for key, path in outputs.items()}, "warning": warning})


if __name__ == "__main__":
    main()
