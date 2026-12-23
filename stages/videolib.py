"""Videos of the user's: what is in one, and its frames. ffmpeg does the reading. Standard library only."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

# The server named the file after its first bytes. ffmpeg is held to that type, and to the file itself:
# otherwise a file could pass for a playlist that opens others.
TYPES = {".mp4": "mov", ".mov": "mov", ".webm": "matroska", ".gif": "gif"}
LONGEST_SIDE = 1280


def is_video(path: Path) -> bool:
    return path.suffix.lower() in TYPES


def _input(path: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-f", TYPES[path.suffix.lower()]]


def _run(command: list[str], who: str) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{who}: reading the video took too long") from None
    if done.returncode:
        raise SystemExit(f"{who}: the video cannot be read: {(done.stderr.strip().splitlines() or ['no reason given'])[-1][:200]}")
    return done.stdout


def length(path: Path, who: str) -> float:
    """Seconds, 0 when the file does not say."""
    found = json.loads(_run(["ffprobe", "-v", "error", *_input(path), "-select_streams", "v:0", "-show_entries", "stream=index:format=duration", "-of", "json", str(path)], who))
    if not found.get("streams"):
        raise SystemExit(f"{who}: there is no picture in this video")
    return float(found.get("format", {}).get("duration") or 0)


def frames(path: Path, folder: Path, who: str, start: float = 0.0, fps: int = 12, most: int = 1) -> list[Path]:
    """At most ``most`` frames from ``start`` on, as PNG files. The first is the same picture at every ``fps``,
    so the photo of the cut-out stage and the first frame of the drive stage are one and the same."""
    total = length(path, who)
    if total and start >= total:
        raise SystemExit(f"{who}: the video is {total:.1f} seconds long, so nothing is left from second {start:g} on")
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("frame_*.png"):
        old.unlink()
    # Some cameras and discs store pixels that are not square.
    size = f"scale=w='round(iw*sar)':h=ih,setsar=1,scale=w='min(iw,{LONGEST_SIDE})':h='min(ih,{LONGEST_SIDE})':force_original_aspect_ratio=decrease"
    _run(["ffmpeg", "-v", "error", "-nostdin", "-y", *_input(path), "-ss", f"{start:.3f}", "-i", str(path), "-map", "0:v:0", "-an",
          "-vf", f"setpts=PTS-STARTPTS,fps={fps}:start_time=0:round=up,{size}", "-frames:v", str(most), str(folder / "frame_%04d.png")], who)
    found = sorted(folder.glob("frame_*.png"))
    if not found:
        raise SystemExit(f"{who}: no frame could be read from second {start:g} on")
    return found
