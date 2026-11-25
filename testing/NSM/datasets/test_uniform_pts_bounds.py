"""
``uniform_pts_bounds``: the uniform samples cover one fixed box, the same for every subject.

Without it each subject's uniform draw covers only its own (buffered) bounding box. Under
``scale_jointly`` the model's domain is the shared center +/- the joint radius, so every
region outside all the boxes is unsupervised and the model can put surface there. Seen on
ABCT proximal femurs: 26-42 disconnected components per reconstruction.
"""

import numpy as np
import pytest
import pyvista as pv

from NSM.datasets import MultiSurfaceSDFSamples, SDFSamples


@pytest.fixture(scope="module")
def two_spheres(tmp_path_factory):
    """Two subjects of different size and position: the joint frame covers both."""
    d = tmp_path_factory.mktemp("spheres")
    paths = []
    for i, (c, r) in enumerate([((0, 0, 0), 1.0), ((3, 0, 0), 0.5)]):
        p = d / f"s{i}.vtk"
        pv.Sphere(radius=r, center=c, theta_resolution=32, phi_resolution=32).save(p)
        paths.append(str(p))
    return paths


def _dataset(paths, cache, cls=SDFSamples, **kw):
    kw = dict(
        dict(
            subsample=500,
            n_pts=4000,
            p_near_surface=0.0,
            p_further_from_surface=0.0,  # every sample is uniform
            center_pts=False,
            norm_pts=False,
            scale_jointly=True,
            fix_mesh=False,
            random_seed=0,
            multiprocessing=False,
            store_data_in_memory=True,
            loc_save=str(cache),
        ),
        **kw,
    )
    return cls(list_mesh_paths=paths, **kw)


def test_explicit_bounds_replace_each_mesh_box(two_spheres, tmp_path):
    """Fails if the uniform draw ignores the bounds: every sample must lie in the box, and
    the draw must reach well past the small sphere's own box (x in [2.5, 3.5])."""
    box = ([-4.0, -4.0, -4.0], [4.0, 4.0, 4.0])
    ds = _dataset(two_spheres[1:], tmp_path, uniform_pts_bounds=box)
    xyz = ds.data[0]["rows"][:, :3]
    assert np.all(xyz >= -4.0) and np.all(xyz <= 4.0)
    assert xyz[:, 0].min() < -3.0, "premise: without bounds x would stay >= 2.5"


def test_joint_bounds_are_the_scale_jointly_domain(two_spheres, tmp_path):
    """Fails if 'joint' resolves to anything other than the dataset's own frame
    (center +/- max_radius), for the single- and the multi-surface dataset."""
    for cls, paths in ((SDFSamples, two_spheres), (MultiSurfaceSDFSamples, [[p] for p in two_spheres])):
        extra = {} if cls is SDFSamples else dict(
            p_near_surface=[0.0], p_further_from_surface=[0.0], n_pts=[4000],
            sigma_near=[0.01], sigma_far=[0.1],
        )
        kw = dict(uniform_pts_bounds="joint", **extra)
        if cls is SDFSamples:
            ds = _dataset(paths, tmp_path / "single", **kw)
        else:
            ds = _dataset(paths, tmp_path / "multi", cls=cls, **kw)
        mins, maxs = ds.uniform_pts_bounds
        np.testing.assert_allclose(mins, ds.center - ds.max_radius, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(maxs, ds.center + ds.max_radius, rtol=1e-5, atol=1e-5)


def test_joint_bounds_refuse_registration(two_spheres, tmp_path):
    """Fails if 'joint' accepts a reference mesh: with registration the frame is only
    known after every mesh is registered, so the bounds would be wrong."""
    with pytest.raises(ValueError, match="reference_mesh=None"):
        _dataset(two_spheres, tmp_path, uniform_pts_bounds="joint", reference_mesh=0)


def test_bounds_move_the_cache_key_only_when_set(two_spheres, tmp_path):
    """Fails if leaving the option unset changes the key (every old cache would miss), or
    if setting it does not (a run would load samples drawn from the wrong box)."""
    ds_none = _dataset(two_spheres, tmp_path / "a")
    ds_box = _dataset(two_spheres, tmp_path / "b", uniform_pts_bounds="joint")
    assert "uniform_pts_bounds" not in ds_none.get_hash_params()
    assert ds_none.create_hash(two_spheres[0]) != ds_box.create_hash(two_spheres[0])
