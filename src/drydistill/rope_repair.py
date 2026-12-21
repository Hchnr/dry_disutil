"""Fit retained rotary coordinates to a deleted bilinear attention map."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PhaseMoments:
    cc: torch.Tensor
    cs: torch.Tensor
    sc: torch.Tensor
    ss: torch.Tensor
    partner: torch.Tensor

    @classmethod
    def causal(cls, frequencies, length, window=None, direction=1):
        """Average over the visible query/key pairs in one causal window."""
        if length < 1 or (window is not None and window < 1):
            raise ValueError("The context and attention span must be positive")
        width = 2 * frequencies.numel()
        partner = (torch.arange(width, device=frequencies.device) + width // 2) % width
        lags = torch.arange(min(length, window or length), device=frequencies.device, dtype=torch.double)
        frequency = frequencies.double().repeat(2)
        sign = torch.where(partner > torch.arange(width, device=partner.device), direction, -direction)
        phase = lags[:, None] * frequency
        weights = (length - lags) / (length - lags).sum()
        cosine = phase.cos()
        sine = phase.sin() * sign
        return cls(cosine.T @ (weights[:, None] * cosine), cosine.T @ (weights[:, None] * sine),
                   sine.T @ (weights[:, None] * cosine), sine.T @ (weights[:, None] * sine), partner)

    def rotate_gram(self, gram):
        columns = gram.index_select(-1, self.partner)
        return (self.cc * gram + self.cs * columns + self.sc * gram.index_select(-2, self.partner)
                + self.ss * columns.index_select(-2, self.partner))


def coefficient_gram(key_gram, masking, qgain, qkeep, phases):
    """Form the masked/teacher inner products between all query coefficients."""
    teacher = qgain.double()
    selector = masking.double()
    kept = teacher * qkeep
    target = phases.rotate_gram(key_gram) * teacher[:, :, None] * teacher[:, None, :]
    cross = phases.rotate_gram(key_gram * selector[:, :, None]) * kept[:, :, None] * teacher[:, None, :]
    student = phases.rotate_gram(key_gram * selector[:, :, None] * selector[:, None, :])
    student = student * kept[:, :, None] * kept[:, None, :]
    return student, cross, target


def fit_rotation(query_gram, student, cross, target, keep, ridge=0.01, strengths=(0., 0.125, 0.25, 0.5, 1.)):
    """Choose a norm-preserving row transform using the analytic logit error."""
    if ridge <= 0 or not strengths or strengths[0] != 0 or any(x < 0 for x in strengths):
        raise ValueError("Include an unmodified control and a positive ridge")
    dim = student.shape[-1]
    eye = torch.eye(dim, dtype=student.dtype, device=student.device).expand_as(student)
    diag = student.diagonal(dim1=-2, dim2=-1)
    regularization = (ridge * diag.sum(-1) / keep.sum(-1).clamp_min(1)).clamp_min(1e-20)
    step = torch.linalg.solve(student + regularization[:, None, None] * eye, cross - student)
    skew = step - step.mT
    # The unused rows can move to maintain orthogonality. A retained-retained
    # change has two constrained entries and is the skew projection of both.
    skew *= torch.where(keep[:, :, None] & keep[:, None, :], 0.5, 1.0)

    def error(rotation):
        quad = rotation.mT @ student @ rotation
        linear = rotation.mT @ cross
        return ((target + quad - linear - linear.mT) * query_gram).sum(dim=(-1, -2)).clamp_min(0)

    best = eye.clone()
    baseline = error(best)
    remainder = baseline.clone()
    used = torch.zeros_like(baseline)
    for strength in strengths[1:]:
        half = skew * (strength / 2)
        rotation = torch.linalg.solve(eye - half, eye + half)
        loss = error(rotation)
        improve = loss < remainder * (1 - 1e-9)
        best = torch.where(improve[:, None, None], rotation, best)
        remainder = torch.where(improve, loss, remainder)
        used = torch.where(improve, strength, used)
    return best, baseline, remainder, used
