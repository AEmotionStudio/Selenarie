import importlib.util
import os
import pickle

import numpy as np
import pytest
from conftest import STAGES

pytest.importorskip("safetensors")
spec = importlib.util.spec_from_file_location("safefiles", STAGES / "people" / "safefiles.py")
safefiles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(safefiles)


class Bad:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_numbers_survive_and_remarks_are_left_out(tmp_path):
    from scipy.sparse import csc_matrix

    data = {"v": np.arange(6.0).reshape(2, 3), "f": np.array([[0, 1, 2]], dtype=np.uint32), "part": {"left": np.array([1, 2])}, "note": "hello"}
    (tmp_path / "a.pkl").write_bytes(pickle.dumps(data, protocol=2))
    np.savez(tmp_path / "b.npz", v=data["v"], names=np.array({"hip": 0}, dtype=object))
    np.save(tmp_path / "c.npy", np.asfortranarray(data["v"]))
    np.save(tmp_path / "d.npy", np.array({"left": data["v"]}, dtype=object))
    assert safefiles.convert(tmp_path / "a.pkl", tmp_path / "a.pkl.safetensors") == ["note"]
    for name in ("b.npz", "c.npy", "d.npy"):
        assert not safefiles.convert(tmp_path / name, tmp_path / f"{name}.safetensors")
    a = safefiles.restored(tmp_path / "a.pkl")
    assert np.array_equal(a["v"], data["v"]) and a["f"].dtype == np.uint32 and np.array_equal(a["part"]["left"], [1, 2])
    b = safefiles.restored(tmp_path / "b.npz")
    assert np.array_equal(b["v"], data["v"]) and b["names"]["hip"] == 0
    assert np.array_equal(safefiles.restored(tmp_path / "c.npy"), data["v"])
    assert np.array_equal(safefiles.restored(tmp_path / "d.npy")["left"], data["v"])
    matrix = safefiles.Sparse()
    real = csc_matrix(np.eye(3)[:2])
    matrix.__setstate__({"data": real.data, "indices": real.indices, "indptr": real.indptr, "_shape": real.shape})
    assert np.array_equal(matrix.dense(), np.eye(3)[:2])


@pytest.mark.parametrize("kind", ["pkl", "npy", "npz"])
def test_a_file_with_code_in_it_is_refused(tmp_path, kind):
    mark, file = tmp_path / "ran", tmp_path / f"bad.{kind}"
    if kind == "pkl":
        file.write_bytes(pickle.dumps({"v": np.zeros(3), "x": Bad(str(mark))}))
    elif kind == "npy":
        np.save(file, np.array(Bad(str(mark)), dtype=object))
    else:
        np.savez(file, x=np.array(Bad(str(mark)), dtype=object))
    with pytest.raises(safefiles.Refused, match="mkdir"):
        safefiles.convert(file, tmp_path / "out.safetensors")
    assert not mark.exists() and not (tmp_path / "out.safetensors").exists()


def test_a_file_without_a_twin_is_refused(tmp_path):
    with pytest.raises(safefiles.Refused, match="no safetensors version"):
        safefiles.restored(tmp_path / "x.pkl")
