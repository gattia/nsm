"""The sliced sample cache (``NSM/datasets/sliced_cache.py``), on small subjects."""

import glob
import json
import os

import numpy as np
import pytest
import pyvista as pv
import torch

from NSM.datasets import MultiSurfaceSDFSamples, sliced_cache
from NSM.datasets.sdf_dataset import _draw_sign_share, _identity

SHARES = [0.55, 0.25, 0.15, 0.05]  # outside, inside 0, inside 1, inside 2
SURFACES = ["a", "b", "c"]
KEY = {"n_pts": [1, 2, 3], "mesh_paths": [["/data/a.vtk", 10, 1.5]]}
SAMPLES_PER_SIGN = [100, 100, 100]
SUBSAMPLE = 620  # 600 from the shares, 20 of top-up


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
    """Fails if the writer refuses (n,) distances or gives other than two groups."""
    pts, sdfs = subject()
    file_hash = sliced_cache.write_subject(str(tmp_path), KEY, pts, sdfs[:, 0], {}, ["bone"], {})
    header = sliced_cache.read_header(str(tmp_path), file_hash)
    assert np.load(tmp_path / f"{file_hash}.rows.npy").shape == (len(pts), 4)
    assert [group["name"] for group in header["groups"]] == ["outside", "inside bone"]
    assert header["groups"][1]["length"] == int((sdfs[:, 0] < 0).sum())


def test_a_row_inside_two_surfaces_raises(tmp_path):
    """Fails if the writer accepts a row that is inside two surfaces."""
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
    """Fails if ``read_header`` accepts a header of another layout version."""
    written(tmp_path)
    path = tmp_path / f"{sliced_cache.key_hash(KEY)}.rows.json"
    header = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(dict(header, version=0)), encoding="utf-8")
    with pytest.raises(ValueError, match="layout version"):
        sliced_cache.read_header(str(tmp_path), sliced_cache.key_hash(KEY))


def opened(folder, storage, **kwargs):
    """A written subject's rows, as a memmap or in memory, and its group lengths."""
    pts, sdfs, array, header = written(folder, **kwargs)
    if storage == "memmap":
        array = np.load(folder / f"{sliced_cache.key_hash(KEY)}.rows.npy", mmap_mode="r")
    return array, [group["length"] for group in header["groups"]]


@pytest.mark.parametrize("storage", ["memmap", "memory"])
def test_a_batch_holds_each_surfaces_share_of_inside_rows(tmp_path, storage):
    """Fails if a batch has fewer than ``samples_per_sign[k]`` rows inside surface k, is
    not ``subsample`` rows, or holds a row the subject does not have."""
    array, lengths = opened(tmp_path, storage)
    source = {row.tobytes() for row in np.asarray(array)}
    for _ in range(20):
        batch = sliced_cache.sample_rows(array, lengths, SAMPLES_PER_SIGN, SUBSAMPLE)
        assert type(batch) is np.ndarray and batch.dtype == np.float32
        assert batch.shape == (SUBSAMPLE, 6)
        for k, n in enumerate(SAMPLES_PER_SIGN):
            assert int((batch[:, 3 + k] < 0).sum()) >= n
        assert all(row.tobytes() in source for row in batch)


@pytest.mark.parametrize("subsample", [SUBSAMPLE, None])
def test_a_memmap_and_an_array_in_memory_give_the_same_batch(tmp_path, subsample):
    """Fails if the two storage modes draw different rows from the same generator state.
    ``subsample=None`` returns every row, in memory."""
    batches = []
    for storage in ("memmap", "memory"):
        array, lengths = opened(tmp_path, storage)
        torch.manual_seed(3)
        batches.append(sliced_cache.sample_rows(array, lengths, SAMPLES_PER_SIGN, subsample))
    np.testing.assert_array_equal(*batches)
    assert type(batches[0]) is np.ndarray
    if subsample is None:
        np.testing.assert_array_equal(batches[0], array)


def test_expected_rows_per_group_match_the_current_loader(tmp_path):
    """Fails if ``rows_per_group`` gives a group another mean number of rows than the draw
    of ``MultiSurfaceSDFSamples.__getitem__`` does, over ``n_draws`` batches.

    That draw is rebuilt here from its parts: ``_draw_sign_share`` on each surface's
    positive and negative index lists, then a ``randperm`` top-up. A group's count in one
    batch has a standard deviation of at most ``sqrt(SUBSAMPLE) / 2`` (a binomial bound).
    The test allows 5 standard errors of the difference of two means. A wrong rule moves a
    group by tens of rows: spreading a surface's positives over its own group too moves
    "inside a" by about ``SHARES[1] * SAMPLES_PER_SIGN[0]``.
    """
    pts, sdfs, array, header = written(tmp_path)
    lengths = [group["length"] for group in header["groups"]]
    gt_sdf = torch.from_numpy(sdfs)
    group = torch.where((gt_sdf < 0).any(dim=1), (gt_sdf < 0).int().argmax(dim=1) + 1, 0)
    pos_idx = [(gt_sdf[:, k] > 0).nonzero(as_tuple=True)[0] for k in range(3)]
    neg_idx = [(gt_sdf[:, k] < 0).nonzero(as_tuple=True)[0] for k in range(3)]

    torch.manual_seed(0)
    n_draws = 400
    current, new = torch.zeros(4), torch.zeros(4)
    for _ in range(n_draws):
        idx_ = []
        for k, samples_per_sign in enumerate(SAMPLES_PER_SIGN):
            idx_ += [
                _draw_sign_share(pos_idx[k], samples_per_sign),
                _draw_sign_share(neg_idx[k], samples_per_sign),
            ]
        idx_ = torch.cat(idx_)
        idx_ = torch.cat([idx_, torch.randperm(len(gt_sdf))[: SUBSAMPLE - len(idx_)]])
        current += torch.bincount(group[idx_], minlength=4)
        counts = sliced_cache.rows_per_group(lengths, SAMPLES_PER_SIGN, SUBSAMPLE)
        assert int(counts.sum()) == SUBSAMPLE
        new += counts
    tolerance = 5 * (SUBSAMPLE**0.5 / 2) * (2 / n_draws) ** 0.5
    difference = (current - new) / n_draws
    assert difference.abs().max() < tolerance, (current / n_draws, new / n_draws)


@pytest.mark.parametrize("storage", ["memmap", "memory"])
@pytest.mark.parametrize("runs", [1, 4])
def test_each_row_is_equally_likely(tmp_path, monkeypatch, storage, runs):
    """Fails if a row of a group is drawn more or less often than the others, over many
    draws of ``n`` rows from a group that sits inside a larger array.

    Each row is expected ``n_draws * n / length`` times. Its count is binomial, so its
    standard deviation is below the square root of that. The test allows 5 of those, for
    every row, the group's first and last included. Without the wrap-around
    (``offset = randint(length - size + 1)``) the first and last rows are drawn about
    ``n`` times less often than the rest and the test fails.
    """
    monkeypatch.setattr(sliced_cache, "RUNS_PER_GROUP", runs)
    start, length, n, n_draws = 7, 50, 10, 20000
    array = np.arange(70, dtype=np.float32).reshape(-1, 1) - start  # value = row in group
    if storage == "memmap":
        np.save(tmp_path / "rows.npy", array)
        array = np.load(tmp_path / "rows.npy", mmap_mode="r")
    torch.manual_seed(0)
    hits = np.zeros(length)
    for _ in range(n_draws):
        drawn = sliced_cache.read_group(array, start, length, n)
        assert drawn.shape == (n, 1)
        hits += np.bincount(drawn[:, 0].astype(int), minlength=length)  # raises if outside
    expected = n_draws * n / length
    assert np.abs(hits - expected).max() < 5 * np.sqrt(expected), (hits[0], hits[-1])


def test_a_group_is_read_as_runs_per_group_contiguous_runs(monkeypatch):
    """Fails if ``RUNS_PER_GROUP`` is not 1, the ablation's choice, or if ``read_group``
    reads another number of runs than the constant says."""
    assert sliced_cache.RUNS_PER_GROUP == 1
    array = np.arange(1000, dtype=np.float32).reshape(-1, 1)
    for runs in (1, 4):
        monkeypatch.setattr(sliced_cache, "RUNS_PER_GROUP", runs)
        torch.manual_seed(0)
        draws = [sliced_cache.read_group(array, 0, 1000, 100)[:, 0] for _ in range(20)]
        # Inside a run each row follows the one before it, modulo the wrap.
        assert max(int((np.diff(drawn) % 1000 != 1).sum()) for drawn in draws) == runs - 1


def test_a_small_group_is_read_whole_and_tiled(tmp_path):
    """Fails if a group smaller than its request gives too few rows, misses one of its
    rows, repeats one more than the others need, or always starts at the same row."""
    array, lengths = opened(tmp_path, "memmap", n_small=30)
    assert lengths[3] == 30
    firsts = set()
    for _ in range(20):
        drawn = sliced_cache.read_group(array, sum(lengths[:3]), 30, 100)
        assert drawn.shape == (100, 6) and (drawn[:, 5] < 0).all()
        values, counts = np.unique(drawn[:, 5], return_counts=True)
        assert len(values) == 30 and set(counts) == {3, 4}
        firsts.add(float(drawn[0, 5]))
    assert len(firsts) > 1
    batch = sliced_cache.sample_rows(array, lengths, SAMPLES_PER_SIGN, SUBSAMPLE)
    assert batch.shape == (SUBSAMPLE, 6) and int((batch[:, 5] < 0).sum()) >= 100


def test_a_missing_surface_draws_nothing(tmp_path):
    """Fails if rows are asked of a missing surface's empty group, or if its share does
    not go to the top-up."""
    array, lengths = opened(tmp_path, "memmap", missing=1)
    assert lengths[2] == 0
    for _ in range(20):
        counts = sliced_cache.rows_per_group(lengths, SAMPLES_PER_SIGN, SUBSAMPLE)
        assert counts[2] == 0 and int(counts.sum()) == SUBSAMPLE
        assert counts[1] >= 100 and counts[3] >= 100
    batch = sliced_cache.sample_rows(array, lengths, SAMPLES_PER_SIGN, SUBSAMPLE)
    assert batch.shape == (SUBSAMPLE, 6) and np.isnan(batch[:, 4]).all()


def test_a_subject_with_every_row_inside_fills_the_batch_from_that_group():
    """Fails if a subject with no outside row does not fill the batch from its one group."""
    counts = sliced_cache.rows_per_group([0, 50], [10], 25)
    assert counts.tolist() == [0, 25]


def test_rows_that_do_not_match_the_header_raise(tmp_path):
    """Fails if ``sample_rows`` reads an array whose row count is not the header's."""
    array, lengths = opened(tmp_path, "memory")
    with pytest.raises(ValueError, match="the header says"):
        sliced_cache.sample_rows(array[:-1], lengths, SAMPLES_PER_SIGN, SUBSAMPLE)


class SameSubject(torch.utils.data.Dataset):
    """Four items that read the same group of the same file. They differ only by offset."""

    def __init__(self, path, lengths):
        self.path, self.lengths = path, lengths

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        array = np.load(self.path, mmap_mode="r")
        return sliced_cache.read_group(array, 0, self.lengths[0], 100)


def test_workers_draw_different_offsets_and_so_do_epochs(tmp_path):
    """Fails if two DataLoader workers, or two epochs, read the same rows of a subject."""
    array, lengths = opened(tmp_path, "memmap")
    loader = torch.utils.data.DataLoader(
        SameSubject(array.filename, lengths), batch_size=1, num_workers=2
    )
    epochs = [list(loader) for _ in range(2)]
    assert len(epochs[0]) == 4
    # Items 0 and 1 are the first item of worker 0 and of worker 1.
    assert not torch.equal(epochs[0][0], epochs[0][1])
    for first, second in zip(*epochs):
        assert not torch.equal(first, second)
