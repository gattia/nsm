"""``_joint_frame`` with a list-valued ``reference_object``."""

import numpy as np

from NSM.datasets.sdf_dataset import _joint_frame


def test_a_list_centers_on_those_surfaces_together():
    """
    Fails if a list-valued ``reference_object`` centers on anything but the centroid of the
    listed surfaces' points pooled, or if the radius stops covering every surface.
    """
    left = np.array([[-3.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    right = np.array([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    far = np.array([[0.0, 10.0, 0.0]])
    subjects = [[left, right, far], [left + 2.0, right + 2.0, far]]

    center, radius = _joint_frame(subjects, [0, 1], buffer=0.0)
    np.testing.assert_allclose(center, [1.0, 1.0, 1.0])
    assert radius == max(np.linalg.norm(xyz - center, axis=-1).max() for s in subjects for xyz in s)

    center_int, _ = _joint_frame(subjects, 0, buffer=0.0)
    np.testing.assert_allclose(center_int, [-1.0, 1.0, 1.0])
