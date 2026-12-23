"""LHM++'s support files without pickle: turned into safetensors once, and read from there only.

Pickle files (.pkl, .pth, and .npy or .npz with objects in them) can run code when they are opened.
``convert`` reads them with a reader that knows a handful of number containers and stops at anything
else. ``guard`` then makes numpy, torch and pickle in this process take every support file from its
safetensors version, and refuse the rest, so that LHM++'s own code needs no change.

    .venv/bin/python safefiles.py <original folder> <converted folder> [one file in it]
"""

from __future__ import annotations

import io
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

KINDS = {".npz", ".npy", ".pkl", ".pth"}


class Refused(pickle.UnpicklingError):
    pass


class Chumpy:
    """Stands in for chumpy's array, of which only the numbers count."""

    def __setstate__(self, state) -> None:
        self.x = state.get("x") if isinstance(state, dict) else None


class Sparse:
    """Stands in for scipy's csc_matrix."""

    def __setstate__(self, state) -> None:
        self.state = state

    def dense(self) -> np.ndarray:
        from scipy.sparse import csc_matrix

        s = self.state
        shape = s.get("_shape", s.get("shape"))
        return csc_matrix((s["data"], s["indices"], s["indptr"]), shape=shape).toarray()


def raw_bytes(text: str, encoding: str) -> bytes:
    """How older pickles written by Python 3 spell raw bytes."""
    if encoding != "latin1":
        raise Refused(f"bytes in {encoding}")
    return text.encode("latin1")


def _known() -> dict:
    try:
        from numpy._core import multiarray
    except ImportError:
        from numpy.core import multiarray
    names = {("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype, ("chumpy.ch", "Ch"): Chumpy,
             ("scipy.sparse.csc", "csc_matrix"): Sparse, ("scipy.sparse._csc", "csc_matrix"): Sparse,
             ("__builtin__", "set"): set, ("builtins", "set"): set, ("_codecs", "encode"): raw_bytes}
    for home in ("numpy.core.multiarray", "numpy._core.multiarray"):
        names[home, "_reconstruct"] = multiarray._reconstruct
        names[home, "scalar"] = multiarray.scalar
    return names


class Strict(pickle.Unpickler):
    known = _known()

    def find_class(self, module: str, name: str):
        if (module, name) not in self.known:
            raise Refused(f"the file asks for {module}.{name}, which is not number data")
        return self.known[module, name]


def unpickle(fh):
    return Strict(fh, encoding="latin1").load()


def read_npy(fh):
    """An array, or the objects of an .npy that holds some."""
    version = np.lib.format.read_magic(fh)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
    if dtype.hasobject:
        return unpickle(fh)
    return np.frombuffer(fh.read(), dtype=dtype).reshape(shape, order="F" if fortran else "C")


def numbers(value, name: str, out: dict[str, np.ndarray], left: list[str]) -> None:
    if isinstance(value, Chumpy):
        value = value.x
    elif isinstance(value, Sparse):
        value = value.dense()
    if isinstance(value, np.ndarray) and value.dtype.hasobject and value.shape == ():
        value = value.item()
    if isinstance(value, dict):
        for key, inner in value.items():
            numbers(inner, f"{name}/{key}" if name else str(key), out, left)
        return
    if isinstance(value, (list, tuple, int, float, np.generic)):
        try:
            value = np.asarray(value)
        except ValueError:
            pass
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        out[name] = np.ascontiguousarray(value.astype(value.dtype.newbyteorder("=")))
    else:
        left.append(name)


def convert(source: Path, target: Path) -> list[str]:
    """Writes ``target`` (safetensors). Returns the names of what was not numbers and is left out, such as remarks."""
    from safetensors.numpy import save_file

    out: dict[str, np.ndarray] = {}
    left: list[str] = []
    if source.suffix == ".npz":
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                numbers(read_npy(io.BytesIO(archive.read(name))), name.removesuffix(".npy"), out, left)
    elif source.suffix == ".npy":
        numbers(read_npy(io.BytesIO(source.read_bytes())), "", out, left)
    elif source.suffix == ".pkl":
        with open(source, "rb") as fh:
            numbers(unpickle(fh), "", out, left)
    elif source.suffix == ".pth":
        import torch

        loaded = torch.load(source, map_location="cpu", weights_only=True)
        loaded = loaded if isinstance(loaded, dict) else {"": loaded}
        for name, tensor in loaded.items():
            numbers(tensor.contiguous().numpy(), name, out, left)
    else:
        raise ValueError(f"{source.name}: not a kind of file that needs converting")
    if not out:
        raise Refused(f"{source.name} holds no numbers")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    save_file({name or "_": array for name, array in out.items()}, part)
    part.replace(target)
    return left


def convert_all(source: Path, target: Path, only: str | None = None) -> None:
    for path in [source / only] if only else sorted(p for p in source.rglob("*") if p.is_file() and p.suffix in KINDS):
        name = path.relative_to(source)
        left = convert(path, target / f"{name}.safetensors")
        # LHM++ checks that its files are there and opens them; it finds empty ones.
        (target / name).write_bytes(b"")
        print(f"  {name}" + (f"   (left out: {', '.join(left)})" if left else ""))


def restored(path: str):
    """What the original file held, from its safetensors version."""
    from safetensors.numpy import load_file

    twin = Path(f"{path}.safetensors")
    if not twin.is_file():
        raise Refused(f"{path} has no safetensors version, and is not opened without one")
    flat = load_file(twin)
    if list(flat) == ["_"]:
        return flat["_"]
    out: dict = {}
    for name, array in flat.items():
        *homes, last = name.split("/")
        place = out
        for home in homes:
            place = place.setdefault(home, {})
        place[last] = array
    return out


def guard() -> None:
    """From here on this process reads no pickle: numpy, torch and pickle go through ``restored``."""
    import torch

    def from_numpy(file, *_, **__):
        value = restored(str(file))
        if str(file).endswith(".npy") and isinstance(value, dict):
            holder = np.empty((), dtype=object)
            holder[()] = value
            return holder
        return value

    def from_torch(file, *_, map_location=None, **__):
        value = restored(str(file))
        put = lambda a: torch.from_numpy(a.copy()).to(map_location if isinstance(map_location, (str, torch.device)) else "cpu")  # noqa: E731
        return {k: put(a) for k, a in value.items()} if isinstance(value, dict) else put(value)

    def from_pickle(fh, *_, **__):
        return restored(getattr(fh, "name", "this data"))

    np.load, torch.load, pickle.load = from_numpy, from_torch, from_pickle


if __name__ == "__main__":
    convert_all(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:4])
