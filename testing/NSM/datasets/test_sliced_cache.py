"""The sliced sample cache (``NSM/datasets/sliced_cache.py``), on small subjects."""

import glob
import json
import os

import numpy as np
import pytest
import pyvista as pv

from NSM.datasets import MultiSurfaceSDFSamples, sliced_cache
from NSM.datasets.sdf_dataset import _identity

SHARES = [0.55, 0.25, 0.15, 0.05]  # outside, inside 0, inside 1, inside 2
SURFACES = ["a", "b", "c"]
KEY = {"n_pts": [1, 2, 3], "mesh_paths": [["/data/a.vtk", 10, 1.5]]}


def subject(n=6000, seed=0, missing=None, n_small=None):
    """Samples of a three-surface subject. Each row is inside at most one surface."""
    rng = np.random.default_rng(seed)
    label = rng.choice(len(SHARES), size=n, p=SHARES)
    if n_small is not None:  # make "inside c" exactly n_small rows
        label[label == 3] = 0
        label[:n_small] = 3
    sdfs = np.abs(rng.normal(size=(n, 3))).astype(np.float32) + 0.01
    for k in range(3):
        sdfs[label == k + 1, k] *= -1
    if missing is not None:
        sdfs[:, missing] = np.nan
    return rng.normal(size=(n, 3)).astype(np.float32), sdfs


def written(folder, key=KEY, **kwargs):
    pts, sdfs = subject(**kwargs)
    mesh = {"orig_pts_0": pts[:10], "new_pts_0": pts[:10] + 1}
    file_hash = sliced_cache.write_subject(str(folder), key, pts, sdfs, mesh, SURFACES, {})
    array = np.load(folder / f"{file_hash}.rows.npy")
    return pts, sdfs, array, sliced_cache.read_header(str(folder), file_hash)


def sort_rows(a):
    return a[np.lexsort(a.T[::-1])]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A two-surface dataset of one subject, built and cached by the library."""
    folder = tmp_path_factory.mktemp("built")
    paths = []
    for i, x in enumerate((0, 3)):
        paths.append(str(folder / f"s{i}.vtk"))
        pv.Sphere(center=(x, 0, 0), theta_resolution=16, phi_resolution=16).save(paths[-1])
    dataset = MultiSurfaceSDFSamples(
        list_mesh_paths=[paths],
        subsample=100,
        n_pts=[2000, 2000],
        center_pts=False,
        norm_pts=False,
        scale_jointly=True,
        uniform_pts_bounds=([-2.0, -2.0, -2.0], [5.0, 2.0, 2.0]),
        fix_mesh=False,
        random_seed=0,
        multiprocessing=False,
        store_data_in_memory=True,
        loc_save=str(folder / "cache"),
    )
    return dataset, paths


def test_the_writer_loses_nothing(built, tmp_path):
    """Fails if the three files hold other rows or vertices than the library's ``.npz``."""
    dataset, paths = built
    (npz_path,) = glob.glob(os.path.join(dataset.loc_save, "**", "*.npz"), recursive=True)
    npz = np.load(npz_path)
    mesh = {name: npz[name] for name in npz.files if name.startswith(("orig_pts", "new_pts"))}
    key = dict(dataset.hash_params, mesh_paths=[_identity(path) for path in paths])
    file_hash = sliced_cache.write_subject(
        str(tmp_path), key, npz["pts"], npz["sdfs"], mesh, ["s0", "s1"], {"max_radius": [2.0]}
    )
    array = np.load(tmp_path / f"{file_hash}.rows.npy")
    assert array.dtype == np.float32 and array.shape == (len(npz["pts"]), 5)
    np.testing.assert_array_equal(sort_rows(array), sort_rows(np.hstack([npz["pts"], npz["sdfs"]])))
    saved_mesh = np.load(tmp_path / f"{file_hash}.mesh.npz")
    assert sorted(saved_mesh.files) == ["new_pts_0", "new_pts_1", "orig_pts_0", "orig_pts_1"]
    for name in mesh:
        np.testing.assert_array_equal(saved_mesh[name], mesh[name])
    header = sliced_cache.read_header(str(tmp_path), file_hash)
    assert header["columns"] == ["x", "y", "z", "sdf_s0", "sdf_s1"]
    assert header["surfaces"] == ["s0", "s1"] and header["frame"] == {"max_radius": [2.0]}


def test_the_header_identifies_the_subject(built, tmp_path):
    """Fails if md5 of the stored ``key`` is not the hash ``create_hash`` gives the subject,
    or if ``key`` does not hold the source mesh paths."""
    dataset, paths = built
    key = dict(dataset.hash_params, mesh_paths=[_identity(path) for path in paths])
    pts, sdfs = dataset.data[0]["xyz"], dataset.data[0]["gt_sdf"]
    file_hash = sliced_cache.write_subject(str(tmp_path), key, pts, sdfs, {}, ["s0", "s1"], {})
    assert file_hash == dataset.create_hash(paths)
    assert os.path.exists(os.path.join(dataset.cache_folder, f"{file_hash}.npz"))
    stored = sliced_cache.read_header(str(tmp_path), file_hash)["key"]
    assert sliced_cache.key_hash(stored) == file_hash
    assert [identity[0] for identity in stored["mesh_paths"]] == paths
    assert stored["n_pts"] == [2000, 2000] and "uniform_pts_bounds" in stored


def test_a_key_with_values_json_does_not_know_keeps_its_hash(tmp_path):
    """Fails if a tuple or a numpy scalar in the key hashes differently once it is stored."""
    key = {"sigma": np.float32(0.5), "mesh_paths": [("/data/a.vtk", 10, 1.5)], "seed": None}
    pts, sdfs = subject()
    file_hash = sliced_cache.write_subject(str(tmp_path), key, pts, sdfs, {}, SURFACES, {})
    stored = sliced_cache.read_header(str(tmp_path), file_hash)["key"]
    assert stored != key and sliced_cache.key_hash(stored) == file_hash


def test_groups_are_right(tmp_path):
    """Fails if a row sits in the wrong group, or a group keeps its source order."""
    pts, sdfs, array, header = written(tmp_path)
    lengths = [group["length"] for group in header["groups"]]
    assert [group["name"] for group in header["groups"]] == [
        "outside",
        "inside a",
        "inside b",
        "inside c",
    ]
    assert sum(lengths) == len(array)
    starts = np.cumsum([0] + lengths)
    assert not (array[: lengths[0], 3:] < 0).any()
    for k in range(3):
        negative = array[starts[k + 1] : starts[k + 2], 3:] < 0
        assert lengths[k + 1] > 0 and negative[:, k].all() and negative.sum() == lengths[k + 1]
    source = np.hstack([pts, sdfs])
    for g in range(4):
        in_group = np.where((sdfs < 0).any(axis=1), (sdfs < 0).argmax(axis=1) + 1, 0) == g
        assert not np.array_equal(array[starts[g] : starts[g + 1]], source[in_group])


def test_writing_twice_gives_the_same_rows_and_another_key_another_order(tmp_path):
    """Fails if the shuffle is not seeded from the hash."""
    first = written(tmp_path)[2]
    np.testing.assert_array_equal(written(tmp_path)[2], first)
    other = written(tmp_path, key=dict(KEY, n_pts=[3, 2, 1]))[2]
    assert not np.array_equal(other, first)


def test_one_surface_takes_flat_sdfs(tmp_path):
    pts, sdfs = subject()
    file_hash = sliced_cache.write_subject(str(tmp_path), KEY, pts, sdfs[:, 0], {}, ["bone"], {})
    header = sliced_cache.read_header(str(tmp_path), file_hash)
    assert np.load(tmp_path / f"{file_hash}.rows.npy").shape == (len(pts), 4)
    assert [group["name"] for group in header["groups"]] == ["outside", "inside bone"]
    assert header["groups"][1]["length"] == int((sdfs[:, 0] < 0).sum())


def test_a_row_inside_two_surfaces_raises(tmp_path):
    pts, sdfs = subject()
    sdfs[5, :2] = -1.0
    with pytest.raises(ValueError, match="inside two"):
        sliced_cache.write_subject(str(tmp_path), KEY, pts, sdfs, {}, SURFACES, {})
    assert os.listdir(tmp_path) == []


def test_a_present_surface_with_no_interior_raises_and_a_missing_one_does_not(tmp_path):
    """Fails if the writer accepts a surface with samples but none inside it (#41), or
    refuses a missing surface, whose column is all NaN."""
    pts, sdfs = subject()
    sdfs[:, 1] = np.abs(sdfs[:, 1])
    with pytest.raises(ValueError, match="surface b has no samples inside"):
        sliced_cache.write_subject(str(tmp_path), KEY, pts, sdfs, {}, SURFACES, {})
    assert os.listdir(tmp_path) == []
    header = written(tmp_path, missing=1)[3]
    assert [group["length"] > 0 for group in header["groups"]] == [True, True, False, True]


def test_a_subject_without_its_header_is_not_complete(tmp_path, monkeypatch):
    """Fails if a subject whose writer died between files counts as written, if a file
    appears under its final name before it is whole, or if a finished writer leaves a
    temporary file behind."""
    file_hash = sliced_cache.key_hash(KEY)

    def die(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(sliced_cache.np, "savez", die)
        with pytest.raises(KeyboardInterrupt):
            written(tmp_path)
    left = sorted(os.listdir(tmp_path))
    assert left[1] == f"{file_hash}.rows.npy" and len(left) == 2
    assert left[0].startswith(f"{file_hash}.mesh.npz.tmp.")
    assert sliced_cache.read_header(str(tmp_path), file_hash) is None
    os.remove(tmp_path / left[0])
    written(tmp_path)
    assert sorted(os.listdir(tmp_path)) == [
        f"{file_hash}.mesh.npz",
        f"{file_hash}.rows.json",
        f"{file_hash}.rows.npy",
    ]
    os.remove(tmp_path / f"{file_hash}.rows.json")  # as if the writer died before it
    assert sliced_cache.read_header(str(tmp_path), file_hash) is None


def test_a_header_of_another_layout_version_raises(tmp_path):
    written(tmp_path)
    path = tmp_path / f"{sliced_cache.key_hash(KEY)}.rows.json"
    header = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(header, version=0)), encoding="utf-8")
    with pytest.raises(ValueError, match="layout version"):
        sliced_cache.read_header(str(tmp_path), sliced_cache.key_hash(KEY))
