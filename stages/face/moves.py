"""How a face moves, from words that are spoken, a recording of a voice, or the pictures of a video. Started by stages/drive/run.py.

    moves.py <request.json>

The request: ``kind`` (words, voice or video), ``out`` (a folder), and for words ``words`` and ``speaker``, for a voice
``sound`` (a WAV file), for a video ``frames`` (a folder of numbered pictures, 30 for every second); ``seed`` for blinking
and nodding, which a voice does not tell. It writes to ``out``:

    moves.npz    values  [frames, 52]    how far each of the 52 ARKit expressions is on, in the order of their names
                 turns   [frames, 3, 3]  how the head has turned; x to its left, y up, z where it looks
    spoken.wav   the words as Kokoro says them

Lines it prints that start with "{" are JSON with its progress.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GLOG_minloglevel="2", TF_CPP_MIN_LOG_LEVEL="3")
import numpy as np  # noqa: E402

MODELS = Path(__file__).resolve().parents[2] / "models" / "face"
FPS = 30
NAMES = """browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight
eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight
eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel
mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower
mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight tongueOut""".split()
AT = {name: i for i, name in enumerate(NAMES)}

SPEAKERS = {"heart": "af_heart", "bella": "af_bella", "nicole": "af_nicole", "michael": "am_michael", "fenrir": "am_fenrir", "puck": "am_puck",
            "emma": "bf_emma", "isabella": "bf_isabella", "george": "bm_george", "fable": "bm_fable"}
SPEAKER_RATE, LISTENER_RATE = 24000, 16000

# Points of MediaPipe's face: the inner edges of the lips, the outer corners of the eyes, and for each eye its lids and corners.
LIPS, CORNERS, LIDS = (13, 14), (263, 33), ((386, 374, 263, 362), (159, 145, 33, 133))
APART = 0.089  # metres between the outer corners of the eyes, on MediaPipe's own face and on FLAME
UPPER, LOWER = 3533, 3513  # the inner edges of the lips on FLAME
SHUT, WIDE = 0.2, 0.88  # how far an eye is open, as a share of how far it mostly is: closed below, untouched above
WINK = 0.5  # how much more one eye has to be closed than the other


def tell(share: float, message: str) -> None:
    print(json.dumps({"share": share, "message": message}), flush=True)


def softened(rows: np.ndarray, sigma: float) -> np.ndarray:
    """Along the first axis; the ends are held."""
    reach = math.ceil(3 * sigma)
    bell = np.exp(-(np.arange(-reach, reach + 1) / sigma) ** 2 / 2)
    padded = np.concatenate([np.repeat(rows[:1], reach, 0), rows, np.repeat(rows[-1:], reach, 0)])
    return np.stack([np.convolve(column, bell / bell.sum(), "valid") for column in padded.T], 1)


def matrices(turns: np.ndarray) -> np.ndarray:
    """(T, 3, 3) from turns written as axis times angle."""
    angle = np.linalg.norm(turns, axis=1)[:, None, None]
    x, y, z = (turns / np.maximum(angle[:, 0], 1e-9)).T
    o = np.zeros_like(x)
    k = np.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


# ---- words ----

def speak(words: str, speaker: str) -> np.ndarray:
    import torch
    from kokoro import KModel, KPipeline
    from safetensors.torch import load_file

    voice, folder, parts = SPEAKERS[speaker], MODELS / "kokoro", {}
    for name, value in load_file(folder / "model.safetensors").items():
        part, _, rest = name.partition("/")
        parts.setdefault(part, {})[rest] = value
    # Kokoro reads its weights with torch.load; it gets these instead.
    read, torch.load = torch.load, lambda *_, **__: parts
    try:
        model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(folder / "config.json"), model="kokoro")
    finally:
        torch.load = read
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = KPipeline(lang_code=voice[0], repo_id="hexgrad/Kokoro-82M", model=model.to(device).eval(), device=device)
    said = [piece.audio.cpu().numpy() for piece in pipeline(words, voice=load_file(folder / "voices.safetensors")[voice]) if piece.audio is not None]
    if not said:
        raise SystemExit("there is nothing to say in these words")
    return np.concatenate(said)


# ---- a voice ----

def listener():
    """LAM Audio2Expression: wav2vec 2.0 and a few convolutions. Its own code, github.com/aigc3d/LAM_Audio2Expression, brings a training framework along."""
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from torch.nn.functional import interpolate, relu
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    class Layer(nn.Module):
        def __init__(self, wide: int, out: int, around: bool) -> None:
            super().__init__()
            self.conv, self.norm, self.around = nn.Conv1d(wide, out, 3, padding=1), nn.LayerNorm(out), around
            if wide != out:
                self.residual_layer = nn.Sequential(nn.Conv1d(wide, out, 3, padding=1))

        def forward(self, x):
            y = self.norm(self.conv(x).transpose(1, 2)).transpose(1, 2)
            if self.around:
                y = y + (self.residual_layer(x) if hasattr(self, "residual_layer") else x)
            return relu(y)

    class Listener(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.audio_encoder, self.feature_projection = Wav2Vec2Model(Wav2Vec2Config()), nn.Linear(768, 512)
            self.identity_encoder = nn.ModuleDict({"id_mlp": nn.Conv1d(12, 64, 1), "first_net": nn.ModuleDict({
                "conv_layers": nn.Sequential(Layer(576, 512, True), Layer(512, 512, True), Layer(512, 512, True))})})
            self.decoder = nn.ModuleList([nn.Sequential(*(Layer(512, 512, False) for _ in range(3)))])
            self.output_proj = nn.Linear(512, len(NAMES))

        def forward(self, sound, frames: int):
            hear, who = self.audio_encoder, self.identity_encoder
            x = interpolate(hear.feature_extractor(sound), size=frames, align_corners=True, mode="linear").transpose(1, 2)
            x = self.feature_projection(hear.encoder(hear.feature_projection(x)[0])[0]).transpose(1, 2)
            style = torch.zeros(1, 12, 1).to(x)  # one of the twelve speakers it was taught with
            style[0, 0] = 1
            x = who["first_net"]["conv_layers"](torch.cat([x, who["id_mlp"](style).expand(-1, -1, frames)], 1))
            return self.output_proj(self.decoder[0](x).transpose(1, 2)).sigmoid()[0]

    model, state = Listener(), load_file(MODELS / "voice.safetensors")
    new = {"weight_g": "parametrizations.weight.original0", "weight_v": "parametrizations.weight.original1"}
    model.load_state_dict({k.replace("weight_g", new["weight_g"]).replace("weight_v", new["weight_v"]): v for k, v in state.items()})
    return model.eval()


def heard(sound: np.ndarray) -> np.ndarray:
    """(T, 52) for a sound of 16000 numbers a second."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        values = listener().to(device)(torch.from_numpy(sound.astype(np.float32))[None].to(device), math.ceil(len(sound) / LISTENER_RATE * FPS))
    values = softened(values.cpu().numpy().astype(np.float64), 0.6)
    for left in (name for name in NAMES if name.endswith("Left") and name.replace("Left", "Right") in AT and name not in ("mouthLeft", "jawLeft")):
        both = [AT[left], AT[left.replace("Left", "Right")]]  # what differs between the sides is noise
        values[:, both] = values[:, both].mean(1, keepdims=True)
    return values


BLINK = np.array([0.35, 0.9, 1.0, 0.9, 0.45, 0.2, 0.06])


def drift(rng: np.random.Generator, count: int, columns: int, sigma: float) -> np.ndarray:
    """Slow, aimless movement, about 1 in size. Made longer than needed: at its ends the smoothing would swing out."""
    spare = math.ceil(3 * sigma)
    return softened(rng.normal(size=(count + 2 * spare, columns)), sigma)[spare:-spare] * math.sqrt(2 * math.sqrt(math.pi) * sigma)


def alive(values: np.ndarray, sound: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """What a voice does not tell: the eyes blink every few seconds, and the head sways a little, more while it speaks."""
    rng, count = np.random.default_rng(seed), len(values)
    eyes, at = [AT["eyeBlinkLeft"], AT["eyeBlinkRight"]], int(rng.integers(20, 60))
    values = values.copy()
    values[:, eyes] = 0
    while at < count - len(BLINK):
        values[at:at + len(BLINK), eyes] = BLINK[:, None]
        at += len(BLINK) + int(rng.integers(60, 130))
    edges = np.linspace(0, len(sound), count + 1).astype(int)
    loud = np.array([np.sqrt(np.mean(sound[a:b] ** 2)) if b > a else 0.0 for a, b in zip(edges, edges[1:])])
    loud = softened(loud[:, None] / max(float(np.percentile(loud, 95)), 1e-4), 4.0).clip(0, 1)
    slow, nod = drift(rng, count, 3, 14.0), drift(rng, count, 1, 6.0)
    sway = np.radians([1.3, 2.2, 0.9]) * slow * (0.5 + 0.7 * loud)
    sway[:, :1] += math.radians(1.2) * nod * loud
    return values, matrices(sway)


# ---- a video ----

def lip_gap(values: np.ndarray) -> tuple[np.ndarray, float]:
    """How far the lips of FLAME are apart with these expressions, in metres, and what the jaw alone does when it is wide open."""
    from safetensors.numpy import load_file

    shapes = load_file(MODELS / "shapes.safetensors")["_"]
    apart = (shapes[:, UPPER] - shapes[:, LOWER]).astype(np.float64)
    down = apart[AT["jawOpen"]] / np.linalg.norm(apart[AT["jawOpen"]])
    return values @ (apart @ down), float(np.linalg.norm(apart[AT["jawOpen"]]))


def measured(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The expressions with mouth and eyes as far open as the points of the face show. MediaPipe's own numbers for both are timid."""
    far = lambda a, b: np.linalg.norm(points[:, a] - points[:, b], axis=1)  # noqa: E731
    values = values.copy()
    wanted = far(*LIPS) / far(*CORNERS) * APART
    has, jaw = lip_gap(values)
    values[:, AT["jawOpen"]] = (values[:, AT["jawOpen"]] + (wanted - has) / jaw).clip(0, 1)
    closed, clear = [], []
    for top, bottom, outer, inner in LIDS:
        opened = far(top, bottom) / far(outer, inner)
        opened /= max(float(np.percentile(opened, 75)), 1e-6)
        closed.append(((WIDE - opened) / (WIDE - SHUT)).clip(0, 1))
        clear.append(np.linalg.norm(points[:, outer, :2] - points[:, inner, :2], axis=1) ** 4)
    # On a turned head the farther eye is hard to read, so the nearer one counts for both, unless it is a clear wink.
    both = (closed[0] * clear[0] + closed[1] * clear[1]) / (clear[0] + clear[1])
    wink = ((np.abs(closed[0] - closed[1]) - WINK) / (1 - WINK)).clip(0, 1) * (np.minimum(*clear) / np.maximum(*clear))
    for name, own in zip(("eyeBlinkLeft", "eyeBlinkRight"), closed):
        values[:, AT[name]] = both + (own - both) * wink
    return values


def watched(frames: list[Path]) -> tuple[np.ndarray, np.ndarray, int]:
    """Values and turns for every picture, and in how many no face was found; those show the face as it was before."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODELS / "face_landmarker.task")), running_mode=vision.RunningMode.VIDEO,
                                           output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1)
    values, turns, points, seen = [], [], [], []
    with vision.FaceLandmarker.create_from_options(options) as reader:
        for i, frame in enumerate(frames):
            if i % 15 == 0:
                tell(round(0.1 + 0.85 * i / len(frames), 3), f"Reading the face: picture {i + 1} of {len(frames)}")
            picture = mp.Image.create_from_file(str(frame))
            found = reader.detect_for_video(picture, round(i * 1000 / FPS))
            if not found.face_blendshapes:
                continue
            scores = {one.category_name: one.score for one in found.face_blendshapes[0]}
            seen.append(i)
            values.append([scores.get(name, 0.0) for name in NAMES])
            turns.append(np.asarray(found.facial_transformation_matrixes[0])[:3, :3])
            points.append([[p.x * picture.width, p.y * picture.height, p.z * picture.width] for p in found.face_landmarks[0]])
    if len(seen) < max(8, len(frames) / 2):
        raise SystemExit("no face was found in most of the video. It has to be in view, large enough and roughly towards the camera")
    values, turns = measured(np.array(values), np.array(points)), np.array(turns)
    held = np.searchsorted(seen, np.arange(len(frames)), side="right").clip(1) - 1
    values = softened(values[held], 0.6).clip(0, 1)
    # However the camera stood, the head looks ahead on the whole.
    u, _, v = np.linalg.svd(turns.mean(0))
    turns = np.swapaxes(u @ v, 0, 1) @ turns[held]
    u, _, v = np.linalg.svd(softened(turns.reshape(-1, 9), 1.0).reshape(-1, 3, 3))
    return values, u @ v, len(frames) - len(seen)


def main() -> None:
    ask = json.loads(Path(sys.argv[1]).read_text())
    out, facts = Path(ask["out"]), {}
    if ask["kind"] == "video":
        values, turns, facts["missed"] = watched(sorted(Path(ask["frames"]).iterdir()))
    else:
        import soundfile
        import torch

        if ask["kind"] == "words":
            tell(0.1, "Speaking the words")
            said = speak(ask["words"], ask["speaker"])
            soundfile.write(out / "spoken.wav", said, SPEAKER_RATE)
            at = np.arange(0, len(said), SPEAKER_RATE / LISTENER_RATE)
            sound = np.interp(at, np.arange(len(said)), softened(said[:, None].astype(np.float64), 0.6)[:, 0])
        else:
            sound, rate = soundfile.read(ask["sound"])
            assert rate == LISTENER_RATE and sound.ndim == 1
        if len(sound) < LISTENER_RATE / 2:
            raise SystemExit("the sound is shorter than half a second")
        tell(0.7, "Moving the face to the voice")
        values, turns = alive(heard(sound), sound, int(ask["seed"]))
        facts["peak_mib"] = torch.cuda.max_memory_reserved() // 2**20 if torch.cuda.is_available() else None
    np.savez(out / "moves.npz", values=values.astype(np.float32), turns=turns.astype(np.float32))
    print(json.dumps({"share": 1.0, "message": "The face can move", **facts}), flush=True)


if __name__ == "__main__":
    main()
