"""
``reconstruct_latent_S3``: a similarity pose fitted jointly with the latent
(``NSM/reconstruct/reconstruct_latent_S3.py``), the ``pose`` hook it uses in
``reconstruct_latent``, and ``reconstruct_mesh(joint_pose=...)``.

The decoder is an ellipsoid with three different axes, so a small pose has one answer.
"""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

import NSM.reconstruct.latent_fit as latent_fit
import NSM.reconstruct.main as recon_main
from NSM.reconstruct import reconstruct_latent, reconstruct_latent_S3
from NSM.reconstruct.reconstruct_latent_S3 import SimilarityPose
from NSM.reconstruct.utils import adjust_learning_rate

AXES = torch.tensor([0.5, 0.35, 0.25])


class Ellipsoid(torch.nn.Module):
    """An ellipsoid SDF. ``latent_weight`` sets how far the latent can grow it."""

    def __init__(self, latent_weight=0.0):
        super().__init__()
        self.latent_weight = latent_weight

    def forward(self, x=None, latent=None, xyz=None, epoch=None):
        return (torch.norm(xyz / AXES, dim=1, keepdim=True) - 1) * 0.25 + (
            self.latent_weight * latent.sum()
        )


def surface_points(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return torch.as_tensor(d * AXES.numpy(), dtype=torch.float32)


def similarity(rotation_deg=2.0, translation=0.017, scale=1.01):
    """A 4x4 similarity: an oblique-axis rotation, a translation of the given norm, a scale.

    0.017 is 1 mm in the frame the femur model fits in (mm -> NSM units is 0.014-0.020).
    """
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    m = np.eye(4)
    m[:3, :3] = scale * Rotation.from_rotvec(np.radians(rotation_deg) * axis).as_matrix()
    m[:3, 3] = translation * np.array([0.6, 0.0, 0.8])
    return m


def observed(true_pose, pts):
    """Points that ``true_pose`` maps onto ``pts``: what a subject off by that pose shows."""
    inv = np.linalg.inv(true_pose)
    return torch.as_tensor(pts.numpy() @ inv[:3, :3].T + inv[:3, 3], dtype=torch.float32)


def fit_kwargs(xyz, **overrides):
    kwargs = dict(
        num_iterations=400,
        latent_size=4,
        xyz=xyz,
        sdf_gt=torch.zeros(xyz.shape[0], 1),
        pts_surface=[0] * xyz.shape[0],
        lr=0.005,
        n_lr_updates=0,
        device="cpu",
    )
    kwargs.update(overrides)
    return kwargs


class TestTheGraph:
    def test_every_pose_parameter_receives_a_gradient(self):
        """
        Fails if any pose parameter gets no gradient, or a zero one, from the SDF loss. The
        axis-angle it replaced built its axis from Python floats and got none (``None``).

        Checked at identity, where a fit starts, and away from it.
        """
        xyz = observed(similarity(), surface_points(200))
        for start in (0.0, 0.05):
            pose = SimilarityPose(center=xyz.mean(0))
            with torch.no_grad():
                for p in pose.parameters():
                    p.fill_(start)
            Ellipsoid()(xyz=pose(xyz), latent=torch.zeros(1, 4)).abs().mean().backward()
            for name, p in pose.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
                assert p.grad.abs().max() > 1e-4, (name, p.grad)

    def test_se3_leaves_scale_out_of_the_fit(self):
        """Fails if ``fit_scale=False`` leaves the scale trainable."""
        pose = SimilarityPose(center=torch.zeros(3), fit_scale=False)
        assert not pose.log_scale.requires_grad

    def test_forward_inverse_and_matrix_agree(self):
        """Fails if ``inverse`` does not undo ``forward``, or ``matrix`` is not ``forward``."""
        pose = SimilarityPose(center=torch.tensor([0.1, -0.2, 0.3]))
        with torch.no_grad():
            pose.rotation.copy_(torch.tensor([0.03, -0.02, 0.05]))
            pose.translation.copy_(torch.tensor([0.01, 0.02, -0.03]))
            pose.log_scale.fill_(0.02)
        x = surface_points(50)
        y = pose(x)
        torch.testing.assert_close(pose.inverse(y), x, atol=1e-6, rtol=0)
        m = torch.as_tensor(pose.matrix(), dtype=torch.float32)
        torch.testing.assert_close(x @ m[:3, :3].T + m[:3, 3], y, atol=1e-6, rtol=0)


class TestTheFit:
    @pytest.mark.parametrize("mode", ["sim3", "se3"])
    def test_a_known_small_pose_is_recovered(self, mode):
        """
        Fails if the joint fit does not undo a 2 degree, 1 mm (0.017), 1% perturbation -- 0%
        for SE(3), which cannot fit scale -- with the latent held by a decoder that ignores
        it.

        Measured at 400 full-cloud Adam steps at pose_lr 1e-3: every matrix entry within
        3.6e-4 (Sim(3)) and 1.9e-4 (SE(3)) of the truth. Identity is off by 0.031.
        """
        truth = similarity(scale=1.01 if mode == "sim3" else 1.0)
        xyz = observed(truth, surface_points())
        torch.manual_seed(0)
        _, _, pose = reconstruct_latent_S3(
            decoders=Ellipsoid(),
            fit_scale=mode == "sim3",
            pose_lr=1e-3,
            convergence="num_iterations",
            **fit_kwargs(xyz),
        )
        np.testing.assert_allclose(pose.matrix(), truth, atol=2e-3)

    def test_an_identity_pose_leaves_the_fit_unchanged(self):
        """
        Fails if fitting with a pose held at identity (``pose_lr=0``) changes the latent or
        the loss of the same fit without a pose, in any bit.
        """
        xyz = observed(similarity(), surface_points(500))
        results = []
        for with_pose in (False, True):
            torch.manual_seed(1)
            kwargs = fit_kwargs(xyz, num_iterations=50, convergence="recon_loss")
            if with_pose:
                loss, latent, pose = reconstruct_latent_S3(
                    decoders=Ellipsoid(latent_weight=0.1), pose_lr=0.0, **kwargs
                )
                assert pose.summary() == {"rotation_deg": 0.0, "translation": 0.0, "scale": 1.0}
            else:
                loss, latent = reconstruct_latent(decoders=Ellipsoid(latent_weight=0.1), **kwargs)
            results.append((float(loss), latent.detach()))
        assert results[0][0] == results[1][0]
        assert torch.equal(results[0][1], results[1][1])

    def test_the_returned_pose_is_the_returned_latent_s(self):
        """
        Fails if the pose returned is not the one the returned loss was measured with. The
        implementation this replaced returned the last step's pose with the best step's
        latent.

        Full cloud, so the loss is deterministic and can be measured again. A pose rate of
        0.05 overshoots, so the last step is not the best one.
        """
        xyz = observed(similarity(), surface_points(500))
        torch.manual_seed(2)
        decoder = Ellipsoid(latent_weight=0.1)
        loss, latent, pose = reconstruct_latent_S3(
            decoders=decoder,
            pose_lr=0.05,
            **fit_kwargs(
                xyz, num_iterations=60, convergence="recon_loss", convergence_patience=100
            ),
        )
        with torch.no_grad():
            again = latent_fit._recon_loss(
                decoders=[decoder],
                latent=latent,
                xyz_input=pose(xyz),
                sdf_gt_=[torch.zeros(xyz.shape[0], 1)],
                loss_fn=torch.nn.L1Loss(reduction="none"),
                loss_weight=1.0,
                clamp_dist=None,
                difficulty_weight=None,
            )
        assert float(again) == pytest.approx(float(loss), abs=1e-7)

    def test_the_penalty_holds_the_pose_at_its_start(self):
        """Fails if ``pose_penalty_weight`` does not shrink how far the pose moves."""
        xyz = observed(similarity(), surface_points(500))
        moved = []
        for weight in (0.0, 10.0):
            torch.manual_seed(3)
            _, _, pose = reconstruct_latent_S3(
                decoders=Ellipsoid(),
                pose_lr=1e-3,
                pose_penalty_weight=weight,
                **fit_kwargs(xyz, num_iterations=200, convergence="num_iterations"),
            )
            moved.append(pose.summary()["rotation_deg"])
        assert moved[1] < 0.5 * moved[0]


def test_the_pose_group_decays_on_the_latent_s_schedule_at_its_own_rate():
    """Fails if a group's ``lr_scale`` is not applied on top of the shared step decay."""
    latent, rotation = torch.zeros(2, requires_grad=True), torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.Adam(
        [{"params": [latent]}, {"params": [rotation], "lr_scale": 0.01}], lr=0.005
    )
    adjust_learning_rate(0.005, optimizer, iteration=20, decreased_by=2, adjust_lr_every=10)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.00125, 1.25e-5])


def test_reconstruct_mesh_returns_the_subject_frame(tmp_path):
    """
    Fails if ``reconstruct_mesh(joint_pose="sim3")`` returns meshes with the fitted pose
    left in, or a pose that is not the perturbation the subject was moved by.

    No registration and ``scale_jointly``, so the subject's frame is the decoder's, off by
    the perturbation. Measured ASSD: 0.0005 with the joint pose, 0.017 without; pose
    entries within 8e-5 of the truth.
    """
    import pyvista as pv

    truth = similarity(rotation_deg=3.0, translation=0.03, scale=1.02)
    surface = pv.Sphere(radius=1.0, theta_resolution=40, phi_resolution=40).triangulate()
    surface.points = observed(truth, torch.as_tensor(surface.points * AXES.numpy())).numpy()
    path = str(tmp_path / "moved.vtk")
    surface.save(path)

    def run(**joint):
        torch.manual_seed(4)
        return recon_main.reconstruct_mesh(
            path=path,
            decoders=Ellipsoid(),
            latent_size=4,
            num_iterations=300,
            lr=0.005,
            n_lr_updates=0,
            scale_jointly=True,
            n_samples_latent_recon=None,
            convergence="num_iterations",
            calc_assd=True,
            return_registration_params=True,
            fix_mesh=False,
            n_pts_per_axis=64,
            device="cpu",
            **joint,
        )

    fixed = run()
    joint = run(joint_pose="sim3", pose_lr=1e-3)
    assert joint["assd_0"] < 0.1 * fixed["assd_0"]
    np.testing.assert_allclose(joint["pose"], truth, atol=1e-3)
    assert joint["pose_scale"] == pytest.approx(1.02, abs=2e-3)
    assert "pose" not in fixed
