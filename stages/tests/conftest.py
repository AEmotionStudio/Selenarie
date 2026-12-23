import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

STAGES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGES))
import splatlib  # noqa: E402

NAMES = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def load(stage: str):
    """A stage's run.py as a module."""
    spec = importlib.util.spec_from_file_location(f"{stage}_run", STAGES / stage / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_splat(points, opacity=0.9) -> splatlib.Splat:
    """A splat with these centres, in world axes."""
    points = np.asarray(points, dtype=np.float32)
    rows = np.zeros((len(points), len(NAMES)), dtype=np.float32)
    rows[:, :3] = points * splatlib.TO_WORLD
    opacity = np.broadcast_to(np.asarray(opacity, dtype=np.float32), len(points))
    rows[:, 9] = np.log(opacity / (1 - opacity))
    rows[:, 10:13], rows[:, 13] = -5.0, 1.0
    return splatlib.Splat(list(NAMES), rows)


needs_converter = pytest.mark.skipif(not splatlib.CONVERTER.exists(), reason="scripts/setup-tools.sh was not run")
