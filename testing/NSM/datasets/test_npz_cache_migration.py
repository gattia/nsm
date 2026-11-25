"""Conversion of a ``.npz`` cache file from before the sliced cache
(``NSM/datasets/_npz_cache_migration.py``). Delete this file with that module."""

import os

import numpy as np
import pytest
import test_sliced_cache as base

from NSM.datasets import MultiSurfaceSDFSamples, SDFSamples, _npz_cache_migration, sliced_cache

spheres = base.spheres
OLD_FOLDER = "Jan_01_2026"  # a date folder of an earlier day


def old_cache(spheres, cache, single=False, change=None):
    """One subject cached as the library cached it before the sliced cache: the arrays
    ``save_data_to_cache`` wrote at commit 76c37bf, under their names. Returns the file's
    path and the subject's cache key. ``change`` edits the samples before they are saved."""
    sampler = dict(single=single, save_cache=False, store_data_in_memory=True)
    dataset = base.build(spheres, cache, **sampler)  # writes no cache file
    subject = spheres[0] if single else spheres
    sampled = dataset._build_subject(subject)
    if change is not None:
        change(sampled)
    arrays = {"pts": sampled["xyz"], "sdfs": sampled["gt_sdf"]}
    for name in ("orig_pts", "new_pts"):
        for k, pts in enumerate(sampled[name]):
            arrays[f"{name}_{k}"] = pts
    for k, column in enumerate(sampled["gt_sdf"].reshape(len(sampled["xyz"]), -1).T):
        arrays[f"pos_idx_{k}"] = (column > 0).nonzero(as_tuple=True)[0]
        arrays[f"neg_idx_{k}"] = (column < 0).nonzero(as_tuple=True)[0]
        arrays[f"surf_idx_{k}"] = (column == 0).nonzero(as_tuple=True)[0]
    os.makedirs(cache / OLD_FOLDER)
    path = cache / OLD_FOLDER / f"{dataset.create_hash(subject)}.npz"
    np.savez(path, **arrays)
    return path, dataset._cache_key(subject)


def no_build(monkeypatch):
    def refuse(self, loc_mesh):
        raise AssertionError("the subject was sampled again")

    monkeypatch.setattr(SDFSamples, "_build_subject", refuse)
    monkeypatch.setattr(MultiSurfaceSDFSamples, "_build_subject", refuse)


def subject_files(path):
    stem = str(path)[: -len(".npz")]
    return [f"{stem}.{kind}" for kind in ("rows.npy", "mesh.npz", "rows.json")]


@pytest.mark.parametrize("in_memory", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_an_old_npz_converts_on_a_hit_and_is_not_resampled(
    spheres, tmp_path, monkeypatch, single, in_memory
):
    """Fails if a dataset pointed at a ``.npz`` cache samples the subject again, serves
    other rows or vertices than the ``.npz`` held, writes the new files anywhere but
    beside it, leaves the ``.npz``, or converts again on the next construction."""
    path, key = old_cache(spheres, tmp_path, single=single)
    with np.load(path) as old:
        source = np.hstack([old["pts"], old["sdfs"].reshape(len(old["pts"]), -1)])
        old_mesh = {name: old[name] for name in old.files if "_pts_" in name}
    assert len(old_mesh) == (2 if single else 4) and "pos_idx_0" in np.load(path).files
    no_build(monkeypatch)

    options = dict(single=single, load_cache=True, store_data_in_memory=in_memory)
    dataset = base.build(spheres, tmp_path, **options)
    rows_path, mesh_path, header_path = subject_files(path)
    assert not os.path.exists(path) and os.path.exists(header_path)
    np.testing.assert_array_equal(base.sort_rows(np.load(rows_path)), base.sort_rows(source))
    with np.load(mesh_path) as mesh:
        assert sorted(mesh.files) == sorted(old_mesh)
        for name in old_mesh:
            np.testing.assert_array_equal(mesh[name], old_mesh[name])
    header = sliced_cache.read_header(os.path.dirname(path), sliced_cache.key_hash(key))
    assert header["key"]["mesh_paths"][0][0] == spheres[0]
    assert header["surfaces"] == ([0] if single else [0, 1])
    assert sum(dataset.data[0]["group_lengths"]) == len(source)
    assert dataset[0][0]["xyz"].shape == (100, 3)
    if in_memory:
        np.testing.assert_array_equal(dataset.data[0]["rows"], np.load(rows_path))
    else:
        assert dataset.data[0]["rows"] == rows_path

    def refuse(*args):
        raise AssertionError("converted again")

    monkeypatch.setattr(_npz_cache_migration, "convert", refuse)
    again = base.build(spheres, tmp_path, **options)
    assert again.data[0]["group_lengths"] == dataset.data[0]["group_lengths"]


def test_a_missing_surface_converts_without_its_vertices(spheres, tmp_path, monkeypatch):
    """Fails if an old file whose second surface is missing (an all-NaN column, and None
    saved for its vertices, which ``np.load`` refuses to read) does not convert."""

    def without_second_surface(sampled):
        sampled["gt_sdf"][:, 1] = float("nan")
        sampled["orig_pts"][1] = sampled["new_pts"][1] = None

    path, _ = old_cache(spheres, tmp_path, change=without_second_surface)
    no_build(monkeypatch)
    dataset = base.build(spheres, tmp_path, load_cache=True)
    assert not os.path.exists(path)
    assert np.load(dataset.data[0]["mesh"]).files == ["orig_pts_0", "new_pts_0"]
    assert dataset.data[0]["group_lengths"][2] == 0


@pytest.mark.parametrize("content", ["truncated", "not a zip", "empty"])
def test_an_unreadable_npz_is_deleted_and_the_subject_rebuilt(spheres, tmp_path, content):
    """Fails if a ``.npz`` that cannot be read stops the build or is left in the cache.
    The library before the sliced cache deleted such a file and rebuilt the subject."""
    path, _ = old_cache(spheres, tmp_path)
    whole = path.read_bytes()
    bad = {"truncated": whole[: len(whole) // 2], "not a zip": b"x" * 99, "empty": b""}
    path.write_bytes(bad[content])
    dataset = base.build(spheres, tmp_path, load_cache=True)
    assert not os.path.exists(path) and not any(map(os.path.exists, subject_files(path)))
    assert os.path.dirname(dataset.data[0]["rows"]) == dataset.cache_folder
    assert dataset[0][0]["xyz"].shape == (100, 3)


@pytest.mark.parametrize(
    "content, message",
    [("no interior", "Surface 1 has no samples inside"), ("overlap", "inside two surfaces")],
)
def test_an_npz_the_sliced_cache_refuses_raises_and_stays(spheres, tmp_path, content, message):
    """Fails if an old file with a present surface that has no interior row (#41), or with
    a row inside two surfaces, is converted, deleted or rebuilt instead of raising with
    its path.

    No file this module can meet has a row inside two surfaces: ``CACHE_FORMAT`` 2 is in
    its name, and every build since that format dropped those rows before saving."""

    def change(sampled):
        if content == "no interior":
            sampled["gt_sdf"][:, 1] = sampled["gt_sdf"][:, 1].abs()
        else:
            sampled["gt_sdf"][0, :] = -1.0

    path, _ = old_cache(spheres, tmp_path, change=change)
    whole = path.read_bytes()
    with pytest.raises(ValueError, match=message) as raised:
        base.build(spheres, tmp_path, load_cache=True)
    assert str(path) in str(raised.value)
    assert path.read_bytes() == whole and not any(map(os.path.exists, subject_files(path)))


def test_two_processes_may_convert_one_subject(spheres, tmp_path, monkeypatch):
    """Fails if a converter raises when another process deletes the ``.npz`` first: after
    this one wrote its files, or before this one opened the ``.npz``. Also fails if a
    ``.npz`` that vanished with no header behind it counts as a hit."""
    path, key = old_cache(spheres, tmp_path)
    header_path = subject_files(path)[2]
    write_subject = sliced_cache.write_subject

    def write_then_lose_the_race(*args):
        write_subject(*args)
        os.remove(path)

    assert _npz_cache_migration.convert(str(tmp_path / "gone.npz"), key, [0, 1]) == []
    with monkeypatch.context() as patch:
        patch.setattr(sliced_cache, "write_subject", write_then_lose_the_race)
        assert _npz_cache_migration.convert(str(path), key, [0, 1]) == [header_path]
    assert not os.path.exists(path)
    assert _npz_cache_migration.convert(str(path), key, [0, 1]) == [header_path]
    no_build(monkeypatch)
    assert base.build(spheres, tmp_path, load_cache=True)[0][0]["xyz"].shape == (100, 3)


def test_the_npz_outlives_a_writer_that_dies(spheres, tmp_path, monkeypatch):
    """Fails if the ``.npz`` is deleted before the new files are complete."""
    path, key = old_cache(spheres, tmp_path)
    whole = path.read_bytes()

    def die(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(sliced_cache, "_write_atomic", die)
    with pytest.raises(KeyboardInterrupt):
        base.build(spheres, tmp_path, load_cache=True)
    assert path.read_bytes() == whole


def test_load_cache_false_leaves_an_old_npz_alone(spheres, tmp_path):
    """Fails if a dataset that does not load the cache converts or deletes a ``.npz``."""
    path, _ = old_cache(spheres, tmp_path)
    whole = path.read_bytes()
    dataset = base.build(spheres, tmp_path, load_cache=False)
    assert path.read_bytes() == whole and not any(map(os.path.exists, subject_files(path)))
    assert os.path.dirname(dataset.data[0]["rows"]) == dataset.cache_folder
