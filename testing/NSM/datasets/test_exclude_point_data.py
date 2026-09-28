"""
``SDFSamples(exclude_point_data=...)``: samples nearest a flagged surface are dropped.

The use is a bone cut off by a CT field of view: the mesh is closed with a flat cap at the
cut, the cap vertices are flagged, and the model must never be told the bone ends there.
"""

import numpy as np
import pytest
import pyvista as pv

from NSM.datasets import SDFSamples

CAP_Z = -1.0


@pytest.fixture(scope="module")
def capped_cylinder_path(tmp_path_factory):
    """Closed cylinder along z, radius 0.5, height 2; the bottom cap (z = -1) is flagged."""
    mesh = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=0.5, height=2.0,
                       resolution=64, capping=True).triangulate()
    mesh = mesh.subdivide(3).clean()
    mesh.point_data["is_cap"] = (np.abs(mesh.points[:, 2] - CAP_Z) < 1e-6).astype(np.uint8)
    assert mesh.point_data["is_cap"].sum() > 0, "premise: the bottom cap has vertices"
    path = tmp_path_factory.mktemp("mesh") / "cyl.vtk"
    mesh.save(path)
    return str(path)


def _samples(path, cache_dir, exclude):
    ds = SDFSamples(
        list_mesh_paths=[path],
        subsample=1000,
        n_pts=20000,
        p_near_surface=0.45,
        p_further_from_surface=0.45,
        sigma_near=0.02,
        sigma_far=0.2,
        center_pts=False,
        norm_pts=False,
        fix_mesh=False,
        random_seed=0,
        multiprocessing=False,
        store_data_in_memory=True,
        loc_save=str(cache_dir),
        exclude_point_data=exclude,
    )
    return ds.data[0]["xyz"].numpy(), ds


def test_samples_beyond_the_flagged_cap_are_dropped(capped_cylinder_path, tmp_path):
    """
    Fails if a sample under the flagged cap survives, or if the filter also strips the
    unflagged end.

    Probe: points below the cap plane and within the cylinder's radius are closest to the
    cap. Unfiltered there are hundreds; filtered there must be none. The top end is the
    control: filtering must leave its count unchanged.
    """
    def below_cap(xyz):
        return (xyz[:, 2] < CAP_Z) & (np.linalg.norm(xyz[:, :2], axis=1) < 0.4)

    def above_top(xyz):
        return (xyz[:, 2] > -CAP_Z) & (np.linalg.norm(xyz[:, :2], axis=1) < 0.4)

    xyz_all, _ = _samples(capped_cylinder_path, tmp_path / "a", None)
    xyz_kept, _ = _samples(capped_cylinder_path, tmp_path / "b", "is_cap")

    assert below_cap(xyz_all).sum() > 100, "premise: the unfiltered draw samples the cap"
    assert below_cap(xyz_kept).sum() == 0
    assert above_top(xyz_kept).sum() == above_top(xyz_all).sum()
    assert len(xyz_kept) < len(xyz_all)


def test_samples_beside_and_beyond_the_cap_are_kept(capped_cylinder_path, tmp_path):
    """
    Fails if the filter drops samples past the cap's edge -- beside the cylinder and below
    the cut, outside the cap's normal cone. Their closest face is still a cap face, but
    "outside" is known there, and dropping them leaves that region unsupervised (the model
    then grows floating surface in it).
    """
    def beside_beyond(xyz):
        # below the cut, and further out past the rim (r = 0.5) than twice the depth:
        # outside the drop cone (EXCLUDE_CONE_COS = 0.5, i.e. 60 degrees) with margin
        depth = CAP_Z - xyz[:, 2]
        return (depth > 0) & (np.linalg.norm(xyz[:, :2], axis=1) - 0.5 > 2 * depth)

    xyz_all, _ = _samples(capped_cylinder_path, tmp_path / "a", None)
    xyz_kept, _ = _samples(capped_cylinder_path, tmp_path / "b", "is_cap")
    assert beside_beyond(xyz_all).sum() > 50, "premise: the draw reaches past the cap's edge"
    assert beside_beyond(xyz_kept).sum() == beside_beyond(xyz_all).sum()


def test_the_option_moves_the_cache_key_only_when_set(capped_cylinder_path, tmp_path):
    """Fails if leaving the option unset changes the key (every old cache would miss), or
    if setting it does not (a filtered run would load an unfiltered cache)."""
    _, ds_none = _samples(capped_cylinder_path, tmp_path / "a", None)
    _, ds_cap = _samples(capped_cylinder_path, tmp_path / "b", "is_cap")
    assert "exclude_point_data" not in ds_none.get_hash_params()
    assert ds_none.create_hash(capped_cylinder_path) != ds_cap.create_hash(capped_cylinder_path)
