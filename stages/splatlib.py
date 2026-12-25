"""Splat files, and the converter that does most of the work on them. Shared by the stages.

Every splat this studio writes is a standard 3DGS ``.ply``, which has y pointing down. The
converter (PlayCanvas splat-transform, MIT), SuperSplat, the page and everything here talk
about it in world axes instead: x right, y up, z towards the viewer. They are half a turn
around z away from the file, so ``world = (-x, -y, z)``.
"""

from __future__ import annotations

import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent / "tools"
STUCK = 20.0  # seconds without computing anything
CONVERTER = TOOLS / "node_modules" / ".bin" / "splat-transform"
TO_WORLD = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
AIR = 1.08  # a little room between the splat and the edge of the picture
SOLID = 0.1  # opacity from which a splat counts as part of the shape
# An SPZ keeps positions in steps of 1/4096, up to 2048 from the origin.
# By its own rules y points up in an SPZ. The converter takes it to point down, as in a PLY, when it reads or writes one.
SPZ_TURN = ("-r", "0,0,180")
SPZ_REACH, SPZ_SMALLEST = 2047.0, 0.1
# The number types a PLY can hold, under both of their names.
KINDS = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
         "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4", "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}
NEEDED = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}


def film_shape(aspect: float) -> tuple[str, float]:
    """The shape of a film that suits pictures of this shape best, and how many times as wide as high it is."""
    return ("wide", 16 / 9) if aspect > 1.2 else ("tall", 9 / 16) if aspect < 0.84 else ("square", 1.0)


def number(value: float) -> str:
    """A number as the converter reads it: never in the 1e-05 form."""
    return f"{float(value):.6f}"


def triple(values) -> str:
    return ",".join(number(v) for v in values)


def _busy(pid: int) -> int:
    """How long a process has been computing, in the system's ticks."""
    try:
        return sum(map(int, Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[11:13]))
    except (OSError, ValueError):
        return -1


def _finished(command: list[str], timeout: float) -> subprocess.CompletedProcess | None:
    """Runs it. None when it got stuck: Node.js very rarely waits for its own threads forever."""
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as run:
        end, before = time.monotonic() + timeout, None
        try:
            while True:
                try:
                    out, err = run.communicate(timeout=STUCK)
                    return subprocess.CompletedProcess(command, run.returncode, out, err)
                except subprocess.TimeoutExpired:
                    if time.monotonic() > end:
                        raise SystemExit(f"the splat converter did not finish within {timeout / 60:.0f} minutes") from None
                now = _busy(run.pid)
                if now == before and now >= 0:
                    return None
                before = now
        finally:
            run.kill()


def convert(*args: str | Path, gpu: str | None = None, timeout: float = 900.0) -> str:
    """Run the converter; stops with its own message when it fails. Returns what it printed."""
    if not CONVERTER.exists():
        raise SystemExit("the splat converter is not installed; run scripts/setup-tools.sh")
    command = [str(CONVERTER), "-q", "-w", *(["-g", gpu] if gpu is not None else []), *map(str, args)]
    for _ in range(3):
        done = _finished(command, timeout)
        if done:
            break
    else:
        raise SystemExit("the splat converter stopped working three times in a row")
    if done.returncode:
        lines = [line.strip() for line in done.stderr.splitlines() if "Error:" in line] or [done.stderr.strip()[-300:]]
        raise SystemExit("the splat converter failed: " + lines[0].split("Error:", 1)[-1].strip())
    return done.stdout


def pick_gpu(listing: str) -> str | None:
    """The NVIDIA card's number in the converter's list of cards, or None to leave the choice to it."""
    for line in listing.splitlines():
        found = re.match(r"\D*(\d+)\D.*nvidia", line, flags=re.IGNORECASE)
        if found:
            return found[1]
    return None


def graphics_card() -> str | None:
    return pick_gpu(convert("--list-gpus", timeout=60))


def graphics_card_name() -> str | None:
    """The same card by its name, as film.mjs asks for it."""
    listing = convert("--list-gpus", timeout=60)
    card = pick_gpu(listing)
    found = re.search(rf"^\[{card}\]\s*(.+?)\s*$", listing, flags=re.MULTILINE)
    return found[1] if found else None


class Splat:
    """The splats of one ``.ply`` as a table of 32-bit floats, one column per property.

    ``comments`` are those of the file's header; one of them tells how the splat has to be drawn.
    """

    def __init__(self, names: list[str], rows: np.ndarray, comments: list[str] | None = None) -> None:
        self.names, self.rows, self.comments = names, rows, comments or []

    def __len__(self) -> int:
        return len(self.rows)

    def column(self, name: str) -> np.ndarray:
        return self.rows[:, self.names.index(name)]

    def points(self) -> np.ndarray:
        """Centres in world axes."""
        return np.stack([self.column(c) for c in "xyz"], axis=1) * TO_WORLD

    def opacity(self) -> np.ndarray:
        if "opacity_linear" in self.names:
            return np.clip(self.column("opacity_linear"), 0.0, 1.0)
        return 1.0 / (1.0 + np.exp(-np.clip(self.column("opacity"), -50.0, 50.0)))

    def kept(self, keep: np.ndarray) -> Splat:
        return Splat(self.names, self.rows[keep], self.comments)

    def is_whole(self) -> bool:
        """False for a point cloud or a mesh, which can be a PLY too."""
        return NEEDED <= set(self.names) and bool({"opacity", "opacity_linear"} & set(self.names))


def read_ply(path: Path) -> Splat:
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise SystemExit(f"{path.name} is not a PLY file")
        fields, comments, count, inside, binary = [], [], 0, False, False
        for _ in range(1000):
            line = fh.readline()
            words = line.decode("ascii", "replace").split()
            if not line or words[:1] == ["end_header"]:
                break
            if words[:1] == ["comment"]:
                comments.append(line.decode("utf-8", "replace").strip())
            elif words[:1] == ["format"]:
                binary = words[1] == "binary_little_endian"
            elif words[:1] == ["element"]:
                inside = words[1] == "vertex"
                count = int(words[2]) if inside else count
            elif words[:1] == ["property"] and inside:
                if words[1] not in KINDS:
                    raise SystemExit(f"{path.name}: the property {words[-1]} is of a kind that splats do not have")
                fields.append((words[2], KINDS[words[1]]))
        # Whole numbers are extras of other programs, such as labels; no part of a splat is stored so.
        names = [name for name, kind in fields if "f" in kind]
        if not binary or not {"x", "y", "z"} <= set(names):
            raise SystemExit(f"{path.name} is not a splat file this studio can read")
        plain = all(kind == "<f4" for _, kind in fields)
        table = np.fromfile(fh, dtype="<f4" if plain else np.dtype(fields), count=count * len(fields) if plain else count)
    if len(table) != (count * len(fields) if plain else count):
        raise SystemExit(f"{path.name} ends too early; it is damaged")
    rows = table.reshape(count, len(fields)) if plain else np.stack([table[name].astype("<f4") for name in names], axis=1)
    return Splat(names, rows, comments)


def write_ply(path: Path, splat: Splat) -> None:
    header = ["ply", "format binary_little_endian 1.0", *splat.comments, f"element vertex {len(splat)}", *(f"property float {n}" for n in splat.names), "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode())
        splat.rows.astype("<f4", copy=False).tofile(fh)


POINT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])


def write_points(path: Path, points: np.ndarray, colours: np.ndarray) -> None:
    """A plain point cloud, which every 3D program reads. The points come in world axes; the file has z pointing up, as those programs do."""
    rows = np.empty(len(points), dtype=POINT)
    rows["x"], rows["y"], rows["z"] = points[:, 0], -points[:, 2], points[:, 1]
    rows["red"], rows["green"], rows["blue"] = colours.T
    header = ["ply", "format binary_little_endian 1.0", "comment metres, z up", f"element vertex {len(rows)}",
              *(f"property {'float' if kind == '<f4' else 'uchar'} {name}" for name, kind in POINT.descr), "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode())
        rows.tofile(fh)


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """What ``write_points`` wrote: points in world axes, and colours."""
    data = path.read_bytes()
    rows = np.frombuffer(data, dtype=POINT, offset=data.index(b"end_header\n") + 11)
    return np.stack([rows["x"], rows["z"], -rows["y"]], axis=1), np.stack([rows["red"], rows["green"], rows["blue"]], axis=1)


def bounds(points: np.ndarray, opacity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest corner of the shape, leaving out the faint splats and the last stray ones."""
    solid = points[opacity >= SOLID]
    solid = solid if len(solid) >= 100 else points
    low, high = np.percentile(solid, [0.05, 99.95], axis=0)
    return low, high


def decode_camera(token: list[float]) -> dict[str, float]:
    """Where the photo was taken from according to Idol or TripoSplat: yaw and pitch in degrees.

    The token starts with a direction with z up. Yaw is given for world axes: 0 looks at the side facing +z.
    The two numbers after it are the distance and the width of the view, but at a scale of their own: used as
    they are, they showed one splat too small and another cut off.
    """
    dx, dy, dz = token[:3]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = (dx / length, dy / length, dz / length) if length > 1e-6 else (0.0, 1.0, 0.0)
    return {"yaw": math.degrees(math.atan2(-dx, dy)), "pitch": math.degrees(math.asin(max(-1.0, min(1.0, dz))))}


def seen_from(way: np.ndarray) -> dict[str, float]:
    """Yaw and pitch of a camera that stands in this direction; the reverse of ``camera_at``."""
    x, y, z = np.asarray(way, dtype=np.float64) / np.linalg.norm(way)
    return {"yaw": math.degrees(math.atan2(x, z)), "pitch": math.degrees(math.asin(max(-1.0, min(1.0, y))))}


def camera_at(yaw: float, pitch: float, distance: float, target=(0.0, 0.0, 0.0)) -> list[float]:
    """World position of a camera looking at ``target``."""
    y, p = math.radians(yaw), math.radians(pitch)
    way = (math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p))
    return [t + distance * w for t, w in zip(target, way)]


def fitting_distance(size, fov: float, aspect: float, pitches) -> float:
    """How far away the camera has to be for a box of this size to fit from every side, at each of these heights."""
    half_v = math.tan(math.radians(fov) / 2)
    half_h = half_v * aspect
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * np.asarray(size)
    # Turning it all the way round is the same as a corner sweeping its circle.
    radius = np.hypot(corners[:, 0], corners[:, 2]).max()
    ring = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    points = np.array([[radius * math.sin(a), y, radius * math.cos(a)] for a in ring for y in (corners[:, 1].min(), corners[:, 1].max())])
    needed = 0.0
    for pitch in pitches:
        p = math.radians(pitch)
        ahead = points[:, 1] * math.sin(p) + points[:, 2] * math.cos(p)  # towards the camera
        up = points[:, 1] * math.cos(p) - points[:, 2] * math.sin(p)
        needed = max(needed, float((ahead + AIR * np.maximum(np.abs(points[:, 0]) / half_h, np.abs(up) / half_v)).max()))
    return needed


def not_as_spz(about: dict) -> str | None:
    """Why an SPZ of this splat would be spoilt, or None when it is fine."""
    if max(about["size"]) < SPZ_SMALLEST:
        return f"No SPZ was written: that format is too coarse for a splat of {100 * max(about['size']):.2g} cm. Set a longest side of at least {100 * SPZ_SMALLEST:.0f} cm under Clean up and place."
    if max(abs(m) + s / 2 for m, s in zip(about["middle"], about["size"])) > SPZ_REACH:
        return "No SPZ was written: that format reaches only 2048 m from the origin. Set Position to stand or centre under Clean up and place, and choose a size."
    return None
