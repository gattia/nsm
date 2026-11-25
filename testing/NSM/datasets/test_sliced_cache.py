"""The sliced sample cache (``NSM/datasets/sliced_cache.py``) and the datasets that read it."""

import json
import os

import numpy as np
import pytest
import pyvista as pv
import torch

from NSM.datasets import MultiSurfaceSDFSamples, SDFSamples, sliced_cache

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


def write(folder, key, pts, sdfs, mesh, surfaces):
    """Group a subject's samples and write its three files. Returns their hash."""
    rows, lengths = sliced_cache.group_rows(pts, sdfs)
    return sliced_cache.write_subject(str(folder), key, rows, lengths, mesh, surfaces)


def written(folder, key=KEY, **kwargs):
    pts, sdfs = subject(**kwargs)
    mesh = {"orig_pts_0": pts[:10], "new_pts_0": pts[:10] + 1}
    file_hash = write(folder, key, pts, sdfs, mesh, SURFACES)
    array = np.load(folder / f"{file_hash}.rows.npy")
    return pts, sdfs, array, sliced_cache.read_header(str(folder), file_hash)


def sort_rows(a):
    return a[np.lexsort(a.T[::-1])]


@pytest.fixture(scope="module")
def spheres(tmp_path_factory):
    """Two disjoint unit spheres, as one two-surface subject."""
    folder = tmp_path_factory.mktemp("spheres")
    paths = []
    for i, x in enumerate((0, 3)):
        paths.append(str(folder / f"s{i}.vtk"))
        pv.Sphere(center=(x, 0, 0), theta_resolution=16, phi_resolution=16).save(paths[-1])
    return paths


def build(spheres, cache, single=False, **options):
    """A dataset of one subject: both spheres, or the first one for ``SDFSamples``."""
    options = {
        **dict(
            subsample=100,
            center_pts=False,
            norm_pts=False,
            scale_jointly=True,
            uniform_pts_bounds=([-2.0, -2.0, -2.0], [5.0, 2.0, 2.0]),
            fix_mesh=False,
            random_seed=0,
            multiprocessing=False,
            loc_save=str(cache),
        ),
        **options,
    }
    if single:
        return SDFSamples(list_mesh_paths=spheres[:1], n_pts=2000, **options)
    return MultiSurfaceSDFSamples(list_mesh_paths=[spheres], n_pts=[2000, 2000], **options)


@pytest.fixture(scope="module")
def built(spheres, tmp_path_factory):
    """A disk-backed two-surface dataset of one subject, built and cached by the library."""
    return build(spheres, tmp_path_factory.mktemp("built"), mesh_names=["s0", "s1"])


def test_the_cache_loses_nothing(built, spheres):
    """Fails if a subject's cached files hold other rows or vertices than the dataset
    sampled for it. The build is seeded, so a second ``_build_subject`` gives the same
    samples."""
    sampled = built._build_subject(spheres)
    array = np.load(built.data[0]["rows"])
    assert array.dtype == np.float32 and array.shape == (len(sampled["xyz"]), 5)
    source = np.hstack([sampled["xyz"].numpy(), sampled["gt_sdf"].numpy()])
    np.testing.assert_array_equal(sort_rows(array), sort_rows(source))
    saved_mesh = np.load(built.data[0]["mesh"])
    assert sorted(saved_mesh.files) == ["new_pts_0", "new_pts_1", "orig_pts_0", "orig_pts_1"]
    for name in ("orig_pts", "new_pts"):
        for k in range(2):
            np.testing.assert_array_equal(saved_mesh[f"{name}_{k}"], sampled[name][k])


def test_the_header_identifies_the_subject(built, spheres):
    """Fails if md5 of the stored ``key`` is not the hash ``create_hash`` gives the subject,
    if ``key`` does not hold the source mesh paths and the sampling parameters, or if the
    header does not name the columns and groups."""
    file_hash = built.create_hash(spheres)
    assert os.path.basename(built.data[0]["rows"]) == f"{file_hash}.rows.npy"
    header = sliced_cache.read_header(built.cache_folder, file_hash)
    assert sliced_cache.key_hash(header["key"]) == file_hash
    assert [identity[0] for identity in header["key"]["mesh_paths"]] == spheres
    assert header["key"]["n_pts"] == [2000, 2000] and "uniform_pts_bounds" in header["key"]
    assert header["columns"] == ["x", "y", "z", "sdf_s0", "sdf_s1"]
    assert header["surfaces"] == ["s0", "s1"]
    assert [group["length"] for group in header["groups"]] == built.data[0]["group_lengths"]


def test_a_key_with_values_json_does_not_know_keeps_its_hash(tmp_path):
    """Fails if a tuple or a numpy scalar in the key hashes differently once it is stored."""
    key = {"sigma": np.float32(0.5), "mesh_paths": [("/data/a.vtk", 10, 1.5)], "seed": None}
    file_hash = write(tmp_path, key, *subject(), {}, SURFACES)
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


def test_the_same_samples_give_the_same_rows_under_any_key(tmp_path):
    """Fails if the order of a subject's rows changes between two writes, or with its key.

    The key holds the mesh paths. Rows that followed it would give a moved dataset, and
    every pytest run, other batches for the same seed."""
    first = written(tmp_path)[2]
    np.testing.assert_array_equal(written(tmp_path)[2], first)
    moved = dict(KEY, mesh_paths=[["/elsewhere/a.vtk", 10, 1.5]])
    np.testing.assert_array_equal(written(tmp_path, key=moved)[2], first)


def test_one_surface_takes_flat_sdfs():
    """Fails if ``group_rows`` refuses (n,) distances or gives other than two groups."""
    pts, sdfs = subject()
    rows, lengths = sliced_cache.group_rows(pts, sdfs[:, 0])
    assert rows.shape == (len(pts), 4)
    assert lengths == [int((sdfs[:, 0] >= 0).sum()), int((sdfs[:, 0] < 0).sum())]


def test_a_row_inside_two_surfaces_raises():
    """Fails if ``group_rows`` accepts a row that is inside two surfaces."""
    pts, sdfs = subject()
    sdfs[5, :2] = -1.0
    with pytest.raises(ValueError, match="inside two surfaces"):
        sliced_cache.group_rows(pts, sdfs)


def test_a_present_surface_with_no_interior_raises_and_a_missing_one_does_not(spheres, tmp_path):
    """Fails if ``group_rows`` accepts a surface with samples but none inside it (#41), or
    refuses a missing surface, whose column is all NaN. Also fails if a dataset, in
    memory or on disk, builds a surface nested inside another.

    ``remove_overlapping_points`` drops every row inside both spheres, so the inner one
    keeps no interior row."""
    pts, sdfs = subject()
    sdfs[:, 1] = np.abs(sdfs[:, 1])
    with pytest.raises(ValueError, match="Surface 1 has no samples inside"):
        sliced_cache.group_rows(pts, sdfs)
    lengths = sliced_cache.group_rows(*subject(missing=1))[1]
    assert [length > 0 for length in lengths] == [True, True, False, True]

    inner = str(tmp_path / "inner.vtk")
    pv.Sphere(radius=0.4, theta_resolution=16, phi_resolution=16).save(inner)
    for options in ({}, dict(store_data_in_memory=True, save_cache=False)):
        with pytest.raises(ValueError, match="Surface 1 has no samples inside"):
            MultiSurfaceSDFSamples(
                list_mesh_paths=[[spheres[0], inner]],
                subsample=100,
                n_pts=[2000, 2000],
                fix_mesh=False,
                multiprocessing=False,
                loc_save=str(tmp_path / "cache"),
                **options,
            )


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


def draw_sign_share_before_rows(indices, samples_per_sign):
    """One sign's share of a batch, as the loader before the rows layout drew it.

    A copy of the deleted ``sdf_dataset._draw_sign_share``, kept as the reference that
    ``test_expected_rows_per_group_match_the_loader_before_rows`` measures against.
    """
    if indices.numel() > 0:
        indices = indices.repeat(samples_per_sign // indices.numel() + 1)
    return indices[torch.randperm(indices.size(0))[:samples_per_sign]]


def test_expected_rows_per_group_match_the_loader_before_rows(tmp_path):
    """Fails if ``rows_per_group`` gives a group another mean number of rows than the
    loader before the rows layout did, over ``n_draws`` batches.

    That loader drew ``draw_sign_share_before_rows`` on each surface's positive and
    negative index lists, then a ``randperm`` top-up. A group's count in one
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
                draw_sign_share_before_rows(pos_idx[k], samples_per_sign),
                draw_sign_share_before_rows(neg_idx[k], samples_per_sign),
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


def test_without_equal_pos_neg_rows_are_drawn_from_all_groups_by_size(spheres, tmp_path):
    """Fails if no shares (``equal_pos_neg=False``) is not a uniform draw over all rows:
    the mean rows per group is not proportional to group size, or a dataset's batches
    hold another fraction of inside rows than the subject does.

    A group's count is binomial, so its standard deviation is below ``sqrt(n) / 2``. The
    test allows 5 standard errors. With ``equal_pos_neg`` at least half the rows are
    inside a surface, which is more than this subject has."""
    lengths, n, n_draws = [700, 200, 0, 100], 200, 400
    torch.manual_seed(0)
    mean = sum(sliced_cache.rows_per_group(lengths, [], n) for _ in range(n_draws)) / n_draws
    tolerance = 5 * (n**0.5 / 2) / n_draws**0.5
    assert (mean - torch.tensor(lengths) * n / 1000).abs().max() < tolerance

    uniform = build(spheres, tmp_path, equal_pos_neg=False, subsample=n)
    rows = np.load(uniform.data[0]["rows"])
    in_subject = (rows[:, 3:] < 0).any(axis=1).mean()
    in_batches = np.mean(
        [(uniform[0][0]["gt_sdf"] < 0).any(dim=1).float().mean() for _ in range(n_draws)]
    )
    assert in_subject + tolerance / n < 0.5 and abs(in_batches - in_subject) < tolerance / n
    equal = build(spheres, tmp_path, load_cache=True, subsample=n)
    assert (equal[0][0]["gt_sdf"] < 0).any(dim=1).float().mean() >= 0.5


@pytest.mark.parametrize("in_memory", [False, True])
def test_a_single_surface_batch_has_flat_sdfs(spheres, tmp_path, in_memory):
    """Fails if ``SDFSamples.__getitem__`` returns ``gt_sdf`` of another shape than (n,),
    ``xyz`` of another shape than (n, 3), anything but float32 tensors, or fewer than
    half the rows inside the surface."""
    dataset = build(spheres, tmp_path, single=True, store_data_in_memory=in_memory)
    batch, idx = dataset[0]
    assert idx == 0 and dataset.samples_per_sign_ == [50]
    assert batch["xyz"].shape == (100, 3) and batch["gt_sdf"].shape == (100,)
    assert batch["xyz"].dtype == batch["gt_sdf"].dtype == torch.float32
    assert int((batch["gt_sdf"] < 0).sum()) >= 50


@pytest.mark.parametrize("in_memory", [False, True])
def test_a_dataset_serves_small_groups_and_every_row(spheres, tmp_path, in_memory):
    """Fails if a batch larger than a surface's "inside" group is not ``subsample`` rows
    with that surface's share inside it, or if ``subsample=None`` does not return every
    row of the subject, in the joint frame."""
    dataset = build(spheres, tmp_path, subsample=3000, store_data_in_memory=in_memory)
    lengths = dataset.data[0]["group_lengths"]
    assert dataset.samples_per_sign_ == [750, 750] and max(lengths[1:]) < 750
    batch = dataset[0][0]
    assert batch["xyz"].shape == (3000, 3) and batch["gt_sdf"].shape == (3000, 2)
    assert ((batch["gt_sdf"] < 0).sum(dim=0) >= 750).all()

    dataset.subsample = None
    everything = dataset[0][0]
    rows = np.load(
        sliced_cache.subject_file(dataset.cache_folder, dataset.create_hash(spheres), "rows.npy")
    )
    assert len(rows) == sum(lengths)
    np.testing.assert_allclose(everything["gt_sdf"] * dataset.max_radius, rows[:, 3:], rtol=1e-5)
    np.testing.assert_allclose(
        everything["xyz"] * dataset.max_radius + dataset.center, rows[:, :3], rtol=1e-5, atol=1e-5
    )


def test_a_subject_with_a_missing_surface_is_cached_and_served(spheres, tmp_path, monkeypatch):
    """Fails if a subject whose second surface is missing (an all-NaN column and no
    vertices) cannot be written, found again, put in the joint frame or served, on disk
    or in memory.

    ``_build_subject`` cannot build such a subject from ``[path, None]`` (#67), so the
    test removes the second surface from a built one. ``np.savez`` stores a None entry
    as an object array, which ``np.load`` refuses to read back."""
    build_subject = MultiSurfaceSDFSamples._build_subject

    def without_second_surface(self, loc_meshes):
        data = build_subject(self, loc_meshes)
        data["gt_sdf"][:, 1] = float("nan")
        data["orig_pts"][1] = data["new_pts"][1] = None
        return data

    monkeypatch.setattr(MultiSurfaceSDFSamples, "_build_subject", without_second_surface)
    on_disk = build(spheres, tmp_path)
    monkeypatch.undo()
    in_memory = build(spheres, tmp_path, load_cache=True, store_data_in_memory=True)
    assert np.load(on_disk.data[0]["mesh"]).files == ["orig_pts_0", "new_pts_0"]
    for dataset in (on_disk, in_memory):
        assert dataset.data[0]["group_lengths"][2] == 0
        vertices = dataset._subject_new_pts(dataset.data[0])
        assert vertices[0].shape[1] == 3 and vertices[1] is None
        reach = np.linalg.norm(vertices[0] - dataset.center, axis=1).max()
        assert dataset.max_radius == pytest.approx(reach * (1 + dataset.joint_scale_buffer))
        batch = dataset[0][0]
        assert batch["gt_sdf"].shape == (100, 2) and batch["gt_sdf"][:, 1].isnan().all()
        assert int((batch["gt_sdf"][:, 0] < 0).sum()) >= 25


def test_a_half_written_subject_is_rebuilt_and_truncated_rows_raise(spheres, tmp_path):
    """Fails if a subject with no ``rows.json`` (its writer died before the last file) is
    served instead of rebuilt, if a complete subject is rebuilt or its rows are opened
    when a disk-backed dataset is built, or if a ``rows.npy`` shorter than its header
    says is read instead of raising when it is opened."""
    first = build(spheres, tmp_path)
    rows_path = first.data[0]["rows"]
    header_path = sliced_cache.subject_file(
        first.cache_folder, first.create_hash(spheres), "rows.json"
    )
    whole = open(rows_path, "rb").read()

    def truncate():
        with open(rows_path, "wb") as f:
            f.write(whole[: len(whole) // 2])

    truncate()
    os.remove(header_path)
    again = build(spheres, tmp_path, load_cache=True)
    assert os.path.exists(header_path) and open(rows_path, "rb").read() == whole
    assert again[0][0]["xyz"].shape == (100, 3)

    truncate()
    hit = build(spheres, tmp_path, load_cache=True)  # complete: the header is there
    assert len(open(rows_path, "rb").read()) == len(whole) // 2
    with pytest.raises(ValueError, match="mmap length is greater than file size"):
        hit[0]
    with pytest.raises(ValueError):
        build(spheres, tmp_path, load_cache=True, store_data_in_memory=True)


def test_workers_draw_different_rows_and_so_do_epochs(built):
    """Fails if two DataLoader workers, or two epochs, read the same rows of a subject.

    The four items are the same subject, so they differ only by what the workers draw."""
    four = torch.utils.data.Subset(built, [0, 0, 0, 0])
    loader = torch.utils.data.DataLoader(four, batch_size=1, num_workers=2)
    epochs = [[batch["xyz"] for batch, _ in loader] for _ in range(2)]
    assert len(epochs[0]) == 4
    # Items 0 and 1 are the first item of worker 0 and of worker 1.
    assert not torch.equal(epochs[0][0], epochs[0][1])
    for first, second in zip(*epochs):
        assert not torch.equal(first, second)
