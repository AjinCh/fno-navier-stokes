import torch
import torch.nn as nn

class SpectralConv2d(nn.Module):
    """2D Spectral Convolution as described in Li et al. (2021).

    Processes both positive and negative frequency corners of the 2D FFT,
    using separate learnable complex weights for each corner.
    Supports spectral dropout: randomly zeroing Fourier modes during training.
    """

    def __init__(self, in_channels, out_channels, modes1, modes2, spectral_dropout=0.0):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.spectral_dropout = spectral_dropout

        self.scale = 1 / (in_channels * out_channels)

        # Xavier-style init for complex weights (following neuraloperator library)
        std = (2 / (in_channels + out_channels)) ** 0.5
        self.weights1 = nn.Parameter(
            std * torch.randn(
                in_channels, out_channels, modes1, modes2, dtype=torch.cfloat
            )
        )
        self.weights2 = nn.Parameter(
            std * torch.randn(
                in_channels, out_channels, modes1, modes2, dtype=torch.cfloat
            )
        )

    def compl_mul2d(self, input, weights):
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]

        x_ft = torch.fft.rfft2(x)

        out_ft = torch.zeros(
            batchsize, self.out_channels, x.size(-2), x.size(-1) // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )

        # Upper-left corner (positive frequencies in both dims)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(
                x_ft[:, :, :self.modes1, :self.modes2],
                self.weights1
            )

        # Lower-left corner (negative frequencies in dim1, positive in dim2)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(
                x_ft[:, :, -self.modes1:, :self.modes2],
                self.weights2
            )

        # Spectral dropout: randomly zero out Fourier modes during training
        if self.training and self.spectral_dropout > 0:
            mask = torch.ones_like(out_ft, dtype=torch.float32)
            mask = torch.bernoulli(mask * (1 - self.spectral_dropout))
            out_ft = out_ft * mask / (1 - self.spectral_dropout)

        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))

        return x