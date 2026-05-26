import torch
import torch.nn as nn


class RelativeL2Loss(nn.Module):
    """Relative L2 norm loss: ||pred - target||_2 / ||target||_2

    Standard metric for neural operator papers. Resolution-independent.
    """

    def forward(self, pred, target):
        diff_norm = torch.norm(
            pred.reshape(pred.shape[0], -1) - target.reshape(target.shape[0], -1),
            dim=1
        )
        target_norm = torch.norm(
            target.reshape(target.shape[0], -1), dim=1
        )
        return (diff_norm / target_norm).mean()


class H1Loss(nn.Module):
    """H1 Sobolev loss: combines L2 error with gradient (derivative) error.

    Uses periodic finite differences for domains with periodic boundary
    conditions (e.g., Navier-Stokes on periodic domain), following the
    approach in the official neuraloperator library.
    Falls back to 4th-order central differences for non-periodic domains.
    """

    def __init__(self, alpha=1.0, periodic=True):
        super().__init__()
        self.alpha = alpha
        self.periodic = periodic

    def _grad_periodic(self, f):
        """Central finite differences with periodic wrapping (matches neuraloperator H1Loss)."""
        dx = 0.5 * (torch.roll(f, -1, dims=1) - torch.roll(f, 1, dims=1))
        dy = 0.5 * (torch.roll(f, -1, dims=2) - torch.roll(f, 1, dims=2))
        return dx, dy

    def _grad_4th_order(self, f):
        """4th-order central finite difference for non-periodic domains."""
        dx = (-f[:, 4:, :] + 8*f[:, 3:-1, :] - 8*f[:, 1:-3, :] + f[:, :-4, :]) / 12.0
        dy = (-f[:, :, 4:] + 8*f[:, :, 3:-1] - 8*f[:, :, 1:-3] + f[:, :, :-4]) / 12.0
        return dx, dy

    def forward(self, pred, target):
        l2 = ((pred - target) ** 2).mean()

        if self.periodic:
            pred_dx, pred_dy = self._grad_periodic(pred)
            target_dx, target_dy = self._grad_periodic(target)
        else:
            pred_dx, pred_dy = self._grad_4th_order(pred)
            target_dx, target_dy = self._grad_4th_order(target)

        grad_loss = ((pred_dx - target_dx) ** 2).mean() + \
                    ((pred_dy - target_dy) ** 2).mean()

        return l2 + self.alpha * grad_loss


class SpectralLoss(nn.Module):
    """Spectral loss: penalizes errors in the Fourier domain.

    Compares the Fourier coefficients of prediction vs target, which directly
    targets the representation space of Fourier Neural Operators.
    """

    def __init__(self, weight=1.0):
        super().__init__()
        self.weight = weight

    def forward(self, pred, target):
        pred_ft = torch.fft.rfft2(pred)
        target_ft = torch.fft.rfft2(target)

        # Compare complex Fourier coefficients (magnitude + phase)
        diff = pred_ft - target_ft
        spectral_loss = (torch.abs(diff) ** 2).mean()

        return self.weight * spectral_loss


class CombinedLoss(nn.Module):
    """Combines H1 Sobolev loss with spectral loss for comprehensive supervision."""

    def __init__(self, alpha=1.0, spectral_weight=0.1):
        super().__init__()
        self.h1_loss = H1Loss(alpha=alpha)
        self.spectral_loss = SpectralLoss(weight=spectral_weight)

    def forward(self, pred, target):
        return self.h1_loss(pred, target) + self.spectral_loss(pred, target)


class LpLoss(nn.Module):
    """Lp relative loss. Generalizes RelativeL2Loss to any p-norm.

    With p=2, d=2 this is the standard relative L2 loss used in FNO papers.
    """

    def __init__(self, p=2, reduction='mean'):
        super().__init__()
        self.p = p
        self.reduction = reduction

    def forward(self, pred, target):
        batch_size = pred.shape[0]
        diff = (pred - target).reshape(batch_size, -1)
        tgt = target.reshape(batch_size, -1)

        diff_norm = torch.norm(diff, p=self.p, dim=1)
        tgt_norm = torch.norm(tgt, p=self.p, dim=1)

        loss = diff_norm / tgt_norm

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
