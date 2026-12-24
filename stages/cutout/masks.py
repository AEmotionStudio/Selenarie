"""How solid the subject is in every frame of some videos, for stages that run in another environment.

    masks.py <folder for the masks> <video> ...

For each video <name>.npy: frames, rows, columns; 0 to 255. BEN3 does the cutting. Lines of JSON tell how far it is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cutlib import Cutter  # noqa: E402


def main() -> None:
    import av
    from PIL import Image

    out, videos = Path(sys.argv[1]), [Path(v) for v in sys.argv[2:]]
    cutter = Cutter("ben3", "masks")
    for i, video in enumerate(videos):
        with av.open(str(video)) as opened:
            solid = [np.asarray(cutter(Image.fromarray(f.to_ndarray(format="rgb24"))))[..., 3] for f in opened.decode(video=0)]
        np.save(out / f"{video.stem}.npy", np.stack(solid))
        print(json.dumps({"share": (i + 1) / len(videos), "message": f"Cutting out view {i + 1} of {len(videos)}"}), flush=True)


if __name__ == "__main__":
    main()
