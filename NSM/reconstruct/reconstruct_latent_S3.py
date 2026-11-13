"""Joint similarity-pose + latent fitting (DeepSDF x Sim(3), arXiv:2004.09048).

``reconstruct_mesh(register_similarity=True)`` registers a subject to the mean shape with
ICP and then holds that pose fixed while the latent is fitted. Here the pose keeps moving
with the latent, starting from whatever frame the points are already in (identity), so
that registration is the warm start.

The pose is a small correction applied to the points before decoding:
``y = s * R (x - c) + c + t``, with ``R = exp([w]x)`` (so(3)), ``s = exp(log_scale)`` and
the pivot ``c`` fixed at the points' centroid. All parameters start at zero, which is the
identity. ``fit_scale=False`` fits a rigid (SE(3)) correction.
"""

import numpy as np
import torch

from .latent_fit import reconstruct_latent


def _skew(w):
    """The cross-product matrix of ``w``, built from torch ops so it keeps its graph."""
    zero = torch.zeros((), dtype=w.dtype, device=w.device)
    return torch.stack(
        [
            torch.stack([zero, -w[2], w[1]]),
            torch.stack([w[2], zero, -w[0]]),
            torch.stack([-w[1], w[0], zero]),
        ]
    )


class SimilarityPose(torch.nn.Module):
    """``y = s * R (x - c) + c + t``, identity at initialisation.

    ``penalty_weight`` ties the pose to its start:
    ``weight * (|w|^2 + |t|^2 + log_scale^2)``, with ``w`` in radians and ``t`` in the
    points' units.
    """

    def __init__(self, center, fit_scale=True, penalty_weight=0.0):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32).reshape(3))
        self.rotation = torch.nn.Parameter(torch.zeros(3))
        self.translation = torch.nn.Parameter(torch.zeros(3))
        self.log_scale = torch.nn.Parameter(torch.zeros(1), requires_grad=fit_scale)
        self.penalty_weight = penalty_weight

    def rotation_matrix(self):
        """``R = exp([w]x)``."""
        return torch.linalg.matrix_exp(_skew(self.rotation))

    def forward(self, xyz):
        """Map points from the input frame to the decoder's frame."""
        # Written as a correction to ``xyz`` so that identity returns ``xyz`` bitwise.
        delta = torch.exp(self.log_scale) * self.rotation_matrix() - torch.eye(3, device=xyz.device)
        return xyz + (xyz - self.center) @ delta.T + self.translation

    def inverse(self, xyz):
        """Map points from the decoder's frame back to the input frame."""
        R = self.rotation_matrix()
        return (
            (xyz - self.center - self.translation) / torch.exp(self.log_scale)
        ) @ R + self.center

    def penalty(self):
        """The loss term that ties the pose to identity; ``0.0`` at weight 0."""
        if not self.penalty_weight:
            return 0.0
        return self.penalty_weight * (
            self.rotation.square().sum()
            + self.translation.square().sum()
            + self.log_scale.square().sum()
        )

    def matrix(self):
        """The 4x4 homogeneous matrix of ``forward``, as a numpy array."""
        with torch.no_grad():
            sR = torch.exp(self.log_scale) * self.rotation_matrix()
            m = np.eye(4)
            m[:3, :3] = sR.cpu().numpy()
            m[:3, 3] = (self.center + self.translation - sR @ self.center).cpu().numpy()
        return m

    def summary(self):
        """Rotation angle (degrees), translation norm (points' units), scale -- plain floats."""
        with torch.no_grad():
            return {
                "rotation_deg": float(np.degrees(self.rotation.norm().item())),
                "translation": float(self.translation.norm().item()),
                "scale": float(torch.exp(self.log_scale).item()),
            }


def reconstruct_latent_S3(
    decoders,
    xyz,
    fit_scale=True,
    pose_lr=None,
    pose_penalty_weight=0.0,
    center=None,
    **kwargs,
):
    """Fit a latent and a ``SimilarityPose`` jointly.

    Every other keyword goes to ``reconstruct_latent`` unchanged, so the latent is fitted
    with the same optimiser, schedule, sampling and convergence as a fixed-pose fit.
    ``center`` defaults to the centroid of ``xyz``.

    Returns:
        (loss, latent, pose). ``pose`` holds the parameters of the step whose latent is
        returned.
    """
    xyz = torch.as_tensor(xyz)
    pose = SimilarityPose(
        center=xyz.float().mean(dim=0) if center is None else center,
        fit_scale=fit_scale,
        penalty_weight=pose_penalty_weight,
    )
    loss, latent = reconstruct_latent(
        decoders=decoders, xyz=xyz, pose=pose, pose_lr=pose_lr, **kwargs
    )
    return loss, latent, pose
