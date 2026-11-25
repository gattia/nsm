"""
The leaf helpers in ``NSM/datasets/utils.py``: validators and ``combine_meshes``. The cube
and centring arithmetic is covered in ``regression/test_dataset_cache.py``.
"""

import numpy as np
import pytest
from pymskt.mesh import Mesh

from NSM.datasets.sdf_dataset import (
    check_probabilities,
    check_probabilities_sum,
    combine_meshes,
    get_cube_mins_maxs,
    get_pts_center_and_scale,
)


def test_the_validators_refuse_by_name():
    """
    Fails if ``check_probabilities`` or ``check_probabilities_sum`` accepts a value outside
    [0, 1] or a near + far sum above 1, or ``get_cube_mins_maxs`` / ``get_pts_center_and_scale``
    accepts an empty or non-(n, 3) array or an unknown ``scale_method``.
    """
    for ok in (0.0, 0.5, 1.0):
        check_probabilities(ok)
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="between 0 and 1"):
            check_probabilities(bad)
    check_probabilities_sum(0.6, 0.4)
    with pytest.raises(ValueError, match="must be <=1"):
        check_probabilities_sum(0.6, 0.5)

    with pytest.raises(ValueError, match="empty"):
        get_cube_mins_maxs(np.zeros((0, 3)))
    with pytest.raises(ValueError, match=r"\(n_pts, 3\)"):
        get_cube_mins_maxs(np.zeros((4, 2)))
    with pytest.raises(NotImplementedError, match="not_a_method"):
        get_pts_center_and_scale(np.zeros((4, 3)), scale_method="not_a_method")


def test_combine_meshes_returns_one_mesh_or_their_union():
    """
    Fails if ``combine_meshes`` returns a pyvista ``PolyData`` or drops a mesh for two or more
    indices, or anything but the mesh itself for one index (#61).

    pymskt's ``+`` gives a ``PolyData``, and ``load_reference_mesh`` calls ``save_mesh`` on
    the result, which ``PolyData`` lacks.
    """
    meshes = [
        Mesh(np.array([[x, 0, 0], [x + 1, 0, 0], [x, 1, 0]]), np.array([[0, 1, 2]]))
        for x in (0, 2, 4)
    ]
    assert combine_meshes(meshes, 1) is meshes[1]
    assert combine_meshes(meshes, [0]) is meshes[0]
    for indices in ([0, 1], [0, 1, 2]):
        combined = combine_meshes(meshes, indices)
        assert isinstance(combined, Mesh)
        assert combined.point_coords.shape[0] == 3 * len(indices)
