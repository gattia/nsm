"""
The SDF dataset cache: round trip, what reaches the cache key, and what the seed does.

The key is ``md5(json.dumps({name: value}, sort_keys=True))``. Each mesh path contributes
``(path, size, mtime)`` and a loaded ``Mesh`` a digest of its geometry (#19).
"""

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from _harness import (
    build_dataset,
    build_model,
    build_single_surface_dataset,
    quiet,
    run_training,
    training_config,
    write_synthetic_meshes,
)

#: One subject, few points: these tests are about keys and content identity, not numbers.
SMALL = dict(n_pts=[600, 600], subsample=64)

#: The same, for the single-surface parent class, whose ``n_pts`` is a scalar.
SMALL_SINGLE = dict(n_pts=600, subsample=64)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    return write_synthetic_meshes(tmp_path_factory.mktemp("cache_meshes"))[:1]


@pytest.fixture(scope="module")
def dataset(meshes, tmp_path_factory):
    return build_dataset(meshes, tmp_path_factory.mktemp("hash_probe"), **SMALL)


def cached_rows(dataset, index=0):
    """The rows this dataset cached for a subject, ``(n, 3 + n_surfaces)``, sorted.

    The order of a subject's rows on disk follows its cache key, so two builds of the same
    samples under different keys compare equal only once sorted.
    """
    rows = np.load(dataset.data[index]["rows"])
    return rows[np.lexsort(rows.T[::-1])]


def rehash(dataset, mesh_paths, **attributes):
    """
    Recompute the cache key with some constructor parameters changed.

    ``create_hash`` reads ``self.hash_params``, which ``__init__`` fills from
    ``get_hash_params()``. Setting the attributes and refilling it exercises exactly the
    key-derivation path without paying for a rebuild.
    """
    original = {name: getattr(dataset, name) for name in attributes}
    original_params = dataset.hash_params
    try:
        for name, value in attributes.items():
            setattr(dataset, name, value)
        dataset.hash_params = dataset.get_hash_params()
        return dataset.create_hash(mesh_paths)
    finally:
        for name, value in original.items():
            setattr(dataset, name, value)
        dataset.hash_params = original_params


@pytest.fixture(scope="module")
def bone_meshes(tmp_path_factory):
    """``[bone, bone]`` -- single paths, not pairs, which is what ``SDFSamples`` takes."""
    pairs = write_synthetic_meshes(tmp_path_factory.mktemp("single_meshes"))[:2]
    return [pair[0] for pair in pairs]


#: Builds the same subjects pooled into ``sys.argv[1]``, then serially into ``sys.argv[2]``,
#: from meshes the caller wrote to ``sys.argv[3]``. Both builds read the same files, so they
#: produce the same cache filenames. A fresh process, pooled first: forking after the parent
#: has built with VTK hangs.
_BUILD_IN_SUBPROCESS = f"""
import glob
import os
import sys
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
from _harness import build_dataset

bones = sorted(glob.glob(os.path.join(sys.argv[3], "*_bone.vtk")))
subjects = [[bone, bone.replace("_bone.vtk", "_cart.vtk")] for bone in bones]
for cache, pooled in ((sys.argv[1], True), (sys.argv[2], False)):
    build_dataset(
        subjects, cache, random_seed=1234, multiprocessing=pooled, n_processes=2, **{SMALL!r}
    )
"""


def _cached_by_name(cache_dir):
    """``{basename: path}`` for every ``rows.npy`` under a cache directory."""
    found = {}
    for root, _, names in os.walk(cache_dir):
        for name in names:
            if name.endswith(".rows.npy"):
                found[name] = os.path.join(root, name)
    return found


class TestCacheRoundTrip:
    def test_a_reload_serves_the_first_builds_files_byte_for_byte(self, meshes, tmp_path_factory):
        """
        Fails if a ``load_cache=True`` build with the same key re-samples instead of serving
        the cached subject, or ``find_hash`` cannot find its header by name.

        ``random_seed=None`` on both builds keeps the key the same while leaving sampling
        unseeded, and the numpy seeds differ, so a re-sample changes every number. The first
        build's files are read before the second build runs, because a re-sample writes to
        the same paths. ``find_hash`` checks every date folder of ``loc_save``, which is what
        lets a cache written on another day still hit.
        """

        def file_bytes(dataset):
            return [open(dataset.data[0][name], "rb").read() for name in ("rows", "mesh")]

        cache = tmp_path_factory.mktemp("roundtrip")
        first = build_dataset(meshes, cache, seed=0, random_seed=None, **SMALL)
        original = file_bytes(first)
        reloaded = build_dataset(
            meshes, cache, seed=999, random_seed=None, load_cache=True, **SMALL
        )
        assert len(first.data) == len(meshes) and first.data[0]["rows"].endswith(".rows.npy")
        assert reloaded.data[0] == first.data[0], "the cache was not hit"
        assert file_bytes(reloaded) == original

        name = f"{first.create_hash(meshes[0])}.rows.json"
        assert os.path.basename(first.find_hash(filename=name)[0]) == name

    def test_a_lookup_finds_another_days_folder_without_listing_cache_files(
        self, meshes, tmp_path_factory, monkeypatch
    ):
        """
        Fails if a lookup misses a subject cached on another day, or lists the cache files
        to find one: on a 6,000-subject cache that listing, once per subject, took minutes.
        """
        cache = tmp_path_factory.mktemp("lookup")
        dataset = build_dataset(meshes, cache, seed=0, **SMALL)
        name = f"{dataset.create_hash(meshes[0])}.rows.json"
        other_day = os.path.join(str(cache), "Jan_01_2020")
        os.rename(dataset.cache_folder, other_day)

        def refuse(*args, **kwargs):
            raise AssertionError("the lookup listed a folder of cache files")

        monkeypatch.setattr(os, "walk", refuse)
        monkeypatch.setattr(os, "listdir", refuse)
        assert dataset.find_hash(name) == [os.path.join(other_day, name)]
        assert dataset.find_hash("absent.rows.json") == []

    def test_every_storage_mode_serves_the_same_batch(self, meshes, tmp_path_factory):
        """
        Fails if the same seeded subject gives a different batch under the same torch seed
        when it is read from disk, loaded into memory from the cache, or built in memory
        with ``save_cache=False``.
        """
        cache = tmp_path_factory.mktemp("store_modes")
        disk = build_dataset(meshes, cache, **SMALL)
        memory = build_dataset(meshes, cache, load_cache=True, store_data_in_memory=True, **SMALL)
        unsaved = build_dataset(
            meshes,
            tmp_path_factory.mktemp("unsaved"),
            store_data_in_memory=True,
            save_cache=False,
            **SMALL,
        )
        assert isinstance(disk.data[0]["rows"], str)
        torch.manual_seed(0)
        from_disk = disk[0][0]
        for dataset in (memory, unsaved):
            assert isinstance(dataset.data[0]["rows"], np.ndarray)
            torch.manual_seed(0)
            batch = dataset[0][0]
            assert torch.equal(batch["xyz"], from_disk["xyz"])
            assert torch.equal(batch["gt_sdf"], from_disk["gt_sdf"])
        assert os.listdir(unsaved.loc_save) == ["list_meshes_started_loading.log"]

    def test_every_subject_started_is_logged(self, tmp_path_factory):
        """
        Fails if ``MultiSurfaceSDFSamples.get_sample_data_dict`` stops appending each subject
        to ``list_meshes_started_loading.log`` in ``loc_save``, or truncates it on the next build.

        The log exists so a crash mid-build names its subject.
        """
        subjects = write_synthetic_meshes(tmp_path_factory.mktemp("logged_meshes"))[:2]
        cache = tmp_path_factory.mktemp("logged")
        log = os.path.join(str(cache), "list_meshes_started_loading.log")
        build_dataset(subjects, cache, **SMALL)
        with open(log, encoding="utf-8") as f:
            assert f.read().splitlines() == [str(subject) for subject in subjects]
        build_dataset(subjects, cache, load_cache=True, **SMALL)
        with open(log, encoding="utf-8") as f:
            assert len(f.read().splitlines()) == 4


class TestHashedParametersChangeTheKey:
    def test_every_hashed_parameter_changes_the_key(self, dataset, meshes, monkeypatch):
        """
        Fails if ``MultiSurfaceSDFSamples.create_hash`` ignores a change to any entry of
        ``get_hash_params``, ``CACHE_FORMAT`` included, or to the order of a subject's
        surfaces (#19). Also fails if ``get_hash_params`` gains an entry this test does not
        change.
        """
        import NSM.datasets.sdf_dataset as sdf_dataset

        baseline = dataset.create_hash(meshes[0])
        changes = (
            ("center_pts", False),
            ("norm_pts", False),
            ("fix_mesh", True),
            ("scale_jointly", True),
            ("scale_all_meshes", False),
            ("center_all_meshes", True),
            ("reference_object", 1),
            ("reference_mesh", "some/other/mesh.vtk"),
            ("n_pts", [500, 600]),
            ("p_near_surface", [0.3, 0.4]),
            ("p_further_from_surface", [0.3, 0.4]),
            ("sigma_near", [0.01, None]),
            ("sigma_far", [0.2, None]),
            ("rand_function", "laplace"),
            ("random_seed", 7),
            ("scale_method", "other"),
            ("uniform_pts_buffer", 0.5),
            ("mesh_to_scale", 1),
        )
        for attribute, value in changes:
            assert rehash(dataset, meshes[0], **{attribute: value}) != baseline, attribute
        assert dataset.create_hash([meshes[0][1], meshes[0][0]]) != baseline

        monkeypatch.setattr(sdf_dataset, "CACHE_FORMAT", sdf_dataset.CACHE_FORMAT + 1)
        assert rehash(dataset, meshes[0]) != baseline
        tested = {attribute for attribute, _ in changes} | {"cache_format"}
        assert set(dataset.get_hash_params()) == tested


class TestFormerlyCollidingParameters:
    """
    ``mesh_to_scale`` and ``uniform_pts_buffer`` change the cached content, so both must
    change the key (#19a). The premise, that the content differs, is asserted first.

    ``subsample`` is deliberately not in the key: it changes no cached byte.
    """

    @staticmethod
    def _keys_and_differing_content(meshes, tmp_path_factory, label, **override):
        a = build_dataset(meshes, tmp_path_factory.mktemp(f"{label}_a"), **SMALL)
        b = build_dataset(meshes, tmp_path_factory.mktemp(f"{label}_b"), **dict(SMALL, **override))
        differing = not np.array_equal(cached_rows(a), cached_rows(b))
        return a.create_hash(meshes[0]), b.create_hash(meshes[0]), differing

    def test_what_changes_the_content_changes_the_key_and_subsample_does_neither(
        self, meshes, tmp_path_factory
    ):
        """
        Fails if ``mesh_to_scale`` or ``uniform_pts_buffer`` changes the cached samples
        without changing the key, a ``load_cache=True`` run is handed another
        ``mesh_to_scale``'s file, or ``subsample`` changes the key or any cached row (#19).
        """
        for label, override in (
            ("mts", {"mesh_to_scale": 1}),
            ("upb", {"uniform_pts_buffer": 0.5}),
        ):
            key_a, key_b, differing = self._keys_and_differing_content(
                meshes, tmp_path_factory, label, **override
            )
            assert differing, f"premise gone: {label} no longer changes content"
            assert key_a != key_b, label

        key_a, key_b, differing = self._keys_and_differing_content(
            meshes, tmp_path_factory, "sub", subsample=2048
        )
        assert key_a == key_b and not differing

        cache = tmp_path_factory.mktemp("collision")
        first = build_dataset(meshes, cache, **SMALL)
        second = build_dataset(meshes, cache, load_cache=True, mesh_to_scale=1, **SMALL)
        assert second.data[0] != first.data[0], "the second run was handed the first run's file"

    def test_equal_pos_neg_holds_after_a_subsample_change(self, meshes, tmp_path_factory):
        """
        Fails if a cache built at ``subsample=64`` and reused at 4096 draws a surface-1
        interior fraction more than 25% off a fresh 4096 build's (#19).

        Padding cached for the build-time ``subsample`` tops larger batches up with uniform
        points, so ``equal_pos_neg`` stops holding. Measured: 0.20 against 0.32, 1.6x
        under-representation of the small surface's interior.
        """
        base = {k: v for k, v in SMALL.items() if k != "subsample"}
        cache = tmp_path_factory.mktemp("subsample_collision")
        build_dataset(meshes, cache, subsample=64, **base)
        reused = build_dataset(meshes, cache, load_cache=True, subsample=4096, **base)
        fresh = build_dataset(meshes, tmp_path_factory.mktemp("sub_fresh"), subsample=4096, **base)

        def interior_fraction(dataset):
            torch.manual_seed(0)
            return (dataset[0][0]["gt_sdf"][:, 1] < 0).float().mean().item()

        assert interior_fraction(reused) == pytest.approx(interior_fraction(fresh), rel=0.25)


class TestMeshContentInTheKey:
    def test_an_in_place_mesh_edit_changes_the_key(self, tmp_path_factory):
        """
        Fails if ``create_hash`` keys a mesh by its path alone, so overwriting the file in
        place keeps the key and the stale samples (#19b).
        """
        import pyvista as pv

        subject = write_synthetic_meshes(tmp_path_factory.mktemp("editable"))[:1]
        dataset = build_dataset(subject, tmp_path_factory.mktemp("edit_cache"), **SMALL)
        before = dataset.create_hash(subject[0])
        pv.Sphere(radius=0.5, theta_resolution=30, phi_resolution=30).triangulate().save(
            subject[0][0]
        )
        assert dataset.create_hash(subject[0]) != before


class TestReferenceMeshHashing:
    def test_equal_meshes_hash_the_same(self, dataset, meshes):
        """
        Fails if ``create_hash`` keys a ``Mesh``-valued ``reference_mesh`` by object identity,
        so two loads of one file give different keys and the cache never hits (#19c).
        """
        from pymskt.mesh import Mesh

        one, two = Mesh(meshes[0][0]), Mesh(meshes[0][0])
        assert rehash(dataset, meshes[0], reference_mesh=one) == rehash(
            dataset, meshes[0], reference_mesh=two
        )


class TestSeeding:
    """
    A seed makes both sampling paths reproducible from a cold cache. ``random_seed=None``
    leaves the uniform path on numpy's global stream, so an old caller that seeds numpy
    still gets the numbers it always did.
    """

    def test_seeded_builds_reproduce_on_both_paths(self, meshes, tmp_path_factory):
        """
        Fails if two cold ``MultiSurfaceSDFSamples`` builds with the same seed cache different
        points, on the uniform path (``random_seed=None``, numpy seeded) or the near-surface
        path (``random_seed`` set).
        """
        for label, options in (
            ("uniform", dict(sigma_near=[None, None], sigma_far=[None, None], random_seed=None)),
            ("near", dict(sigma_near=[0.05, 0.05], sigma_far=[0.2, 0.2])),
            ("cold", dict(sigma_near=[0.05, 0.05], sigma_far=[0.2, 0.2], random_seed=1234)),
        ):
            a, b = (
                build_dataset(
                    meshes, tmp_path_factory.mktemp(f"seed_{label}"), seed=7, **{**SMALL, **options}
                )
                for _ in range(2)
            )
            assert np.array_equal(cached_rows(a), cached_rows(b)), label


class TestSeedDerivation:
    """
    ``derive_seed`` gives each (subject, sampling combo, surface) its own seed, from the run
    seed and the bytes of the subject's meshes. Each property below is silent when it breaks.
    """

    def test_the_seed_reaches_each_draw_separately(self, meshes, tmp_path_factory):
        """
        Fails if two ``random_seed`` values cache the same points, or the near and far passes
        draw the same base points when given identical parameters (KNOWN_ISSUES History 3).

        Without the first, "reproducible" could just mean a cache hit. Without the second,
        the dataset carries half the surface locations it appears to.
        """
        a, b = (
            build_dataset(meshes, tmp_path_factory.mktemp(f"derive_{s}"), random_seed=s, **SMALL)
            for s in (1234, 5678)
        )
        assert not np.array_equal(cached_rows(a), cached_rows(b))

        identical = dict(
            SMALL,
            sigma_near=[0.02, 0.02],
            sigma_far=[0.02, 0.02],
            p_near_surface=[0.4, 0.4],
            p_further_from_surface=[0.4, 0.4],
            random_seed=99,
        )
        dataset = build_dataset(meshes, tmp_path_factory.mktemp("combos"), **identical)
        near_count, far_count = (sum(combo[0]) for combo in dataset.pt_sample_combos[:2])
        points = dataset._build_subject(meshes[0])["xyz"].numpy()  # in the order drawn
        assert near_count == far_count
        assert not np.array_equal(points[:near_count], points[near_count : 2 * near_count])

    def test_order_and_location_do_not_change_a_subjects_data(self, tmp_path_factory):
        """
        Fails if ``derive_seed``'s subject key follows a subject's list position or file path
        instead of its mesh bytes (KNOWN_ISSUES History 3).

        Keyed on position, adding a subject to the front of a list would resample every other
        subject while their cached files stayed valid. The moved copy has its own cache key,
        so its build is a genuine cold resample.
        """
        two = write_synthetic_meshes(tmp_path_factory.mktemp("order_meshes"))[:2]
        forward = build_dataset(two, tmp_path_factory.mktemp("fwd"), random_seed=321, **SMALL)
        reverse = build_dataset(two[::-1], tmp_path_factory.mktemp("rev"), random_seed=321, **SMALL)
        for index in range(2):
            mine = cached_rows(forward, index)
            assert np.array_equal(mine, cached_rows(reverse, 1 - index))
            assert not np.array_equal(mine, cached_rows(reverse, index))

        moved = write_synthetic_meshes(tmp_path_factory.mktemp("there"))[:1]
        a = build_dataset(two[:1], tmp_path_factory.mktemp("here_a"), random_seed=4242, **SMALL)
        b = build_dataset(moved, tmp_path_factory.mktemp("there_b"), random_seed=4242, **SMALL)
        assert a.create_hash(two[0]) != b.create_hash(moved[0])
        assert np.array_equal(cached_rows(a), cached_rows(b))

    def test_multiprocessing_does_not_change_the_data(self, tmp_path_factory):
        """
        Fails if a seeded ``multiprocessing=True`` build caches different points or file names
        than the same build run serially (KNOWN_ISSUES History 3).

        ``Pool`` forks, so unseeded workers draw from the forked global numpy state. With
        ``random_seed=None`` all three subjects differ (checked 2026-09-23 with this script).
        """
        mesh_dir = str(tmp_path_factory.mktemp("mp_meshes"))
        write_synthetic_meshes(mesh_dir)
        pooled, serial = str(tmp_path_factory.mktemp("mp_on")), str(
            tmp_path_factory.mktemp("mp_off")
        )
        finished = subprocess.run(
            [sys.executable, "-c", _BUILD_IN_SUBPROCESS, pooled, serial, mesh_dir],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert finished.returncode == 0, finished.stderr[-2000:]

        serial, parallel = _cached_by_name(serial), _cached_by_name(pooled)
        assert sorted(serial) == sorted(parallel) and len(serial) == 3
        for name in serial:
            assert np.array_equal(np.load(serial[name]), np.load(parallel[name]))


class TestSingleSurfaceSDFSamples:
    """
    ``SDFSamples`` is not ``MultiSurfaceSDFSamples`` with one surface: it has its own
    ``_build_subject`` and sampler, so the seeding contract is asserted on it separately.
    """

    def test_it_caches_its_scalar_n_pts_and_its_seed_reproduces(
        self, bone_meshes, tmp_path_factory
    ):
        """
        Fails if ``SDFSamples`` caches other than ``n_pts`` rows, two cold builds with the same
        ``random_seed`` cache different points, or a different ``random_seed`` the same ones.

        Each build has its own cache directory, so both are cold.
        """
        first, second = (
            build_single_surface_dataset(
                bone_meshes, tmp_path_factory.mktemp(f"single_{label}"), **SMALL_SINGLE
            )
            for label in ("a", "b")
        )
        assert len(first.data) == len(bone_meshes)
        assert cached_rows(first).shape == (SMALL_SINGLE["n_pts"], 4)
        assert first.data[0] != second.data[0], "the two runs shared a cache file"
        for index in range(len(first.data)):
            assert np.array_equal(cached_rows(first, index), cached_rows(second, index))

        other = build_single_surface_dataset(
            bone_meshes, tmp_path_factory.mktemp("single_other"), seed=5678, **SMALL_SINGLE
        )
        assert not np.array_equal(cached_rows(first), cached_rows(other))


class TestFormerlyUncallableConfigurations:
    """Accepted constructor options that must build, serve batches and train (#22, #23, #69)."""

    def test_a_zero_sampling_probability_samples_nothing(
        self, meshes, bone_meshes, tmp_path_factory
    ):
        """
        Fails if a zero-count sampling pass (``p_near_surface=0``) crashes either class's
        build or leaves all-zero rows in the cached points (#23).

        The other passes fill the whole buffer, so no row is left at zero.
        """
        dataset = build_dataset(
            meshes,
            tmp_path_factory.mktemp("p_zero"),
            p_near_surface=[0.0, 0.0],
            p_further_from_surface=[0.5, 0.5],
            sigma_near=[0.05, 0.05],
            **SMALL,
        )
        assert not np.any(np.all(cached_rows(dataset)[:, :3] == 0, axis=1))
        assert {"xyz", "gt_sdf"} <= set(dataset[0][0])
        single = build_single_surface_dataset(
            bone_meshes[:1],
            tmp_path_factory.mktemp("p_zero_single"),
            p_near_surface=0.0,
            p_further_from_surface=0.5,
            **SMALL_SINGLE,
        )
        assert {"xyz", "gt_sdf"} <= set(single[0][0])

    def test_an_in_memory_dataset_trains_with_or_without_load_timing(
        self, meshes, tmp_path_factory
    ):
        """
        Fails if an in-memory ``MultiSurfaceSDFSamples`` item raises or carries keys besides
        ``xyz``/``gt_sdf`` under either ``test_load_times``, or ``train_deep_sdf`` cannot
        train on one (#22).

        ``train_epoch`` must not require the timing keys, which in-memory items never carry.
        """
        for timing in (True, False):
            dataset = build_dataset(
                meshes,
                tmp_path_factory.mktemp(f"in_memory_{timing}"),
                store_data_in_memory=True,
                test_load_times=timing,
                **SMALL,
            )
            item, index = dataset[0]
            assert set(item) == {"xyz", "gt_sdf"} and index == 0

        config = training_config(tmp_path_factory.mktemp("in_memory_train"))
        config.update(
            {
                "n_epochs": 1,
                "checkpoint_epochs": 1,
                "save_frequency": 1,
                "samples_per_object_per_batch": SMALL["subsample"],
            }
        )
        records, _ = run_training(config, build_model(config), dataset)
        assert len(records) == 1 and "loss" in records[0]

    def test_scale_jointly_works_in_either_storage_mode(self, meshes, tmp_path_factory):
        """
        Fails if ``norm_and_scale_all_meshes`` gives in-memory and disk data different joint
        centres or radii, or ``__getitem__`` does not apply the buffered joint frame (#69).

        ``joint_scale_buffer=9`` puts every batch within ~0.1-0.2 of the origin; an
        unbuffered scale leaves points at ~0.5-1.1, so 0.25 separates them on any draw.
        """
        joint = dict(
            SMALL, scale_jointly=True, center_pts=False, norm_pts=False, joint_scale_buffer=9.0
        )
        disk, memory = (
            build_dataset(
                meshes, tmp_path_factory.mktemp(f"joint_{mode}"), store_data_in_memory=mode, **joint
            )
            for mode in (False, True)
        )
        np.testing.assert_allclose(disk.center, memory.center, rtol=1e-6)
        np.testing.assert_allclose(disk.max_radius, memory.max_radius, rtol=1e-6)
        assert disk[0][0]["xyz"].norm(dim=1).max() < 0.25
        assert memory[0][0]["xyz"].norm(dim=1).max() < 0.25

    @pytest.mark.parametrize("single", [True, False], ids=["single", "multi"])
    def test_scale_jointly_scales_the_sdf_with_the_points(
        self, single, meshes, bone_meshes, tmp_path_factory
    ):
        """
        Fails if ``SDFSamples`` or ``MultiSurfaceSDFSamples`` under ``scale_jointly`` moves a
        batch's points into the joint frame and leaves its ``gt_sdf`` unscaled.

        ``default_config.json`` trains this way. The same seeded batch is drawn with the
        joint frame and without it, so the two must differ by exactly that frame.
        """
        joint = dict(scale_jointly=True, center_pts=False, norm_pts=False)
        cache = tmp_path_factory.mktemp("joint_sdf")
        if single:
            dataset = build_single_surface_dataset(bone_meshes[:1], cache, **SMALL_SINGLE, **joint)
        else:
            dataset = build_dataset(meshes, cache, **SMALL, **joint)
        radius, center = dataset.max_radius, dataset.center

        batches = []
        for frame_radius in (radius, None):
            dataset.max_radius = frame_radius
            torch.manual_seed(0)
            np.random.seed(0)
            batch = dataset[0][0]
            batches.append({key: batch[key].numpy() for key in ("xyz", "gt_sdf")})
        scaled, unscaled = batches
        np.testing.assert_allclose(scaled["gt_sdf"] * radius, unscaled["gt_sdf"], rtol=1e-5)
        np.testing.assert_allclose(scaled["xyz"] * radius + center, unscaled["xyz"], rtol=1e-5)


def test_the_cache_location_is_read_when_the_dataset_is_built(
    meshes, monkeypatch, tmp_path_factory
):
    """
    Fails if ``SDFSamples.__init__`` reads ``LOC_SDF_CACHE`` at import instead of at
    construction, or treats a blank value as a cache root instead of
    ``~/.cache/nsm_sdf_cache`` (#24).

    kneepipeline blanks the variable rather than unsetting it, and an empty ``loc_save``
    would root the cache in the working directory.
    """
    cache_root = tmp_path_factory.mktemp("env_cache")
    monkeypatch.setenv("LOC_SDF_CACHE", str(cache_root))
    dataset = build_dataset(meshes, "ignored-by-override", loc_save=None, **SMALL)
    assert dataset.loc_save == str(cache_root) and dataset.data[0]["rows"].startswith(
        str(cache_root)
    )

    fake_home = tmp_path_factory.mktemp("fake_home")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("LOC_SDF_CACHE", "")
    dataset = build_dataset(meshes, "ignored-by-override", loc_save=None, **SMALL)
    assert dataset.loc_save == os.path.join(str(fake_home), ".cache", "nsm_sdf_cache")


class TestPointCenteringAndScaling:
    def test_centering_and_scaling_still_happen_unconditionally(self):
        """
        Fails if ``get_pts_center_and_scale`` regains ``center``/``scale`` parameters, stops
        centring on the mean and scaling to max radius 1, or modifies its input (#20, #21).

        Honouring a ``scale`` argument would stop scaling on every default run, because
        callers passed ``scale=norm_pts`` and ``norm_pts`` defaults to False: a cloud of
        radius 24.95 would stay 24.95.
        """
        from NSM.datasets.sdf_dataset import get_pts_center_and_scale

        parameters = inspect.signature(get_pts_center_and_scale).parameters
        assert "center" not in parameters and "scale" not in parameters

        points = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
        center, _, normalized = get_pts_center_and_scale(points, return_pts=True)
        assert np.allclose(center, [2.0, 2.0, 2.0])
        assert np.isclose(np.max(np.linalg.norm(normalized, axis=-1)), 1.0)
        assert np.allclose(points, [[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])


class TestUniformSamplingCube:
    def test_both_samplers_draw_from_one_symmetric_cube(self, meshes):
        """
        Fails if ``get_buffered_cube_mins_maxs`` moves the cube's centre or grows it by other
        than ``1 + buffer``, either reader's uniform draw leaves or is clipped inside that
        cube, or either returns ``pts_surface`` as anything but an int64 array (#40).

        With ``norm_pts=True`` and buffer 0.5 the cube is ±1.5, so the 1.4 bounds catch a
        clip at ±(1 + buffer / 2).
        """
        from NSM.datasets.sdf_dataset import (
            get_buffered_cube_mins_maxs,
            get_cube_mins_maxs,
            read_mesh_get_sampled_pts,
            read_meshes_get_sampled_pts,
        )

        pts = np.random.default_rng(0).normal(size=(500, 3)) + [5.0, -2.0, 0.5]
        mins0, maxs0 = get_cube_mins_maxs(pts)
        mins, maxs = get_buffered_cube_mins_maxs(pts, 0.5)
        assert np.allclose((mins + maxs) / 2, (mins0 + maxs0) / 2)
        assert np.allclose(maxs - mins, 1.5 * (maxs0 - mins0))

        path = meshes[0][0]
        kwargs = dict(center_pts=True, norm_pts=True, fix_mesh=False, get_random=True, seed=0)
        with quiet():
            single = read_mesh_get_sampled_pts(
                path, sigma=None, n_pts=4000, uniform_pts_buffer=0.5, **kwargs
            )
            multi = read_meshes_get_sampled_pts(
                [path], sigma=[None], n_pts=[4000], uniform_pts_buffer=0.5, **kwargs
            )
        for label, result in (("single", single), ("multi", multi)):
            points = result["pts"]
            assert -1.5 <= points.min() < -1.4 and 1.4 < points.max() <= 1.5, label
            assert abs(points.max() + points.min()) < 0.1, label
            surface = result["pts_surface"]
            assert isinstance(surface, np.ndarray) and surface.dtype == np.int64, label


class TestEmptySignedSamples:
    @pytest.mark.xfail(
        strict=True, reason="#67: a None surface dies at the preallocated buffer write"
    )
    def test_a_none_surface_subject_must_build(self, meshes, tmp_path_factory):
        """Fails (strict XPASS) once a ``[mesh, None]`` subject builds and serves a batch (#67)."""
        dataset = build_dataset(
            [[meshes[0][0], None]],
            tmp_path_factory.mktemp("none_surface"),
            store_data_in_memory=True,
            save_cache=False,
            **SMALL,
        )
        assert {"xyz", "gt_sdf"} <= set(dataset[0][0])


def test_the_constructor_refuses_no_subsample_and_honours_joint_scale_buffer(
    meshes, tmp_path_factory
):
    """
    Fails if ``SDFSamples.__init__`` accepts ``subsample=None``, or ``MultiSurfaceSDFSamples``
    refuses ``joint_scale_buffer`` or leaves it out of the joint max radius (#43).

    The parent's default equals the production 0.1, so the test uses 0.25 against 0.1. The
    second build reuses the first's cache, since ``joint_scale_buffer`` is not in the key,
    so the two radii differ only by the buffer.
    """
    with pytest.raises(ValueError, match="subsample must be a positive int"):
        build_dataset(meshes, tmp_path_factory.mktemp("none_sub"), **dict(SMALL, subsample=None))

    joint = dict(SMALL, scale_jointly=True, center_pts=False, norm_pts=False)
    cache = tmp_path_factory.mktemp("joint_buffer")
    narrow = build_dataset(meshes, cache, joint_scale_buffer=0.1, **joint)
    wide = build_dataset(meshes, cache, load_cache=True, joint_scale_buffer=0.25, **joint)
    assert wide.max_radius / narrow.max_radius == pytest.approx(1.25 / 1.1, rel=1e-6)


@pytest.mark.xfail(strict=True, reason="a Mesh subject has never built (draft issue, slice PR)")
@pytest.mark.parametrize("single", [True, False], ids=["single", "multi"])
def test_a_mesh_subject_must_build(single, meshes, bone_meshes, tmp_path_factory):
    """
    Fails (strict XPASS) once ``SDFSamples`` or ``MultiSurfaceSDFSamples`` builds a pymskt
    ``Mesh`` subject and serves a batch from it.

    Both classes advertise ``Mesh`` subjects. The readers test ``os.path.exists`` and drop a
    ``Mesh`` as a missing path, silently. Seeded, the single class fails earlier:
    ``mesh_content_key`` iterates the ``Mesh``.
    """
    from pymskt.mesh import Mesh

    options = dict(store_data_in_memory=True, save_cache=False)
    if single:
        subjects, build, small = [Mesh(bone_meshes[0])], build_single_surface_dataset, SMALL_SINGLE
    else:
        subjects, build, small = [[Mesh(p) for p in meshes[0]]], build_dataset, SMALL
    dataset = build(subjects, tmp_path_factory.mktemp("mesh_subject"), **options, **small)
    assert len(dataset) == 1, "the Mesh subject was silently dropped"
    assert {"xyz", "gt_sdf"} <= set(dataset[0][0])


def test_an_integer_reference_with_combined_surfaces_builds(tmp_path_factory):
    """
    Fails if ``MultiSurfaceSDFSamples(reference_mesh=0, mesh_to_scale=[0, 1])`` raises in
    ``load_reference_mesh`` or leaves ``reference_mesh`` as anything but a pymskt ``Mesh``
    (#61).

    That combination registers every subject to subject 0's surfaces combined into one mesh.
    The build is in-process, so the ``save_mesh`` spill under multiprocessing is not reached.
    """
    from pymskt.mesh import Mesh

    subjects = write_synthetic_meshes(tmp_path_factory.mktemp("ref_meshes"))[:2]
    dataset = build_dataset(
        subjects,
        tmp_path_factory.mktemp("ref_cache"),
        mesh_to_scale=[0, 1],
        reference_mesh=0,
        **SMALL,
    )
    assert isinstance(dataset.reference_mesh, Mesh) and len(dataset) == 2
    assert {"xyz", "gt_sdf"} <= set(dataset[0][0])
