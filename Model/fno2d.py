import torch
import torch.nn as nn
from Model.spectral_conv import SpectralConv2d

class FNO2d(nn.Module):
    def __init__(self, modes1, modes2, width, n_layers=4, spectral_dropout=0.0, in_channels=1):
        super().__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        self.n_layers = n_layers
        self.in_channels = in_channels

        # in_channels + 2 grid coordinates
        self.fc0 = nn.Linear(in_channels + 2, self.width)

        self.spectral_convs = nn.ModuleList([
            SpectralConv2d(width, width, modes1, modes2, spectral_dropout=spectral_dropout)
            for _ in range(n_layers)
        ])
        self.skip_convs = nn.ModuleList([
            nn.Conv2d(width, width, 1) for _ in range(n_layers)
        ])

        # 2-layer MLP decoder (following Li et al. original FNO)
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, 1)

        self.activation = nn.GELU()

    def forward(self, x):
        # x: [B, H, W] for single timestep or [B, H, W, T] for multi-timestep
        if x.dim() == 3:
            batchsize, size_x, size_y = x.shape
            x = x.unsqueeze(-1)  # [B, H, W, 1]
        else:
            batchsize, size_x, size_y, _ = x.shape

        grid = self.get_grid(batchsize, size_x, size_y, x.device)
        x = torch.cat((x, grid), dim=-1)  # [B, H, W, T+2]

        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)

        for conv, w in zip(self.spectral_convs, self.skip_convs):
            x1 = conv(x)
            x2 = w(x)
            x = x + self.activation(x1 + x2)  # residual connection (no norm)

        x = x.permute(0, 2, 3, 1)
        x = self.activation(self.fc1(x))
        x = self.fc2(x)

        return x.squeeze(-1)

    def get_grid(self, batchsize, size_x, size_y, device):
        gridx = torch.linspace(0, 1, size_x, device=device)
        gridy = torch.linspace(0, 1, size_y, device=device)

        gridx = gridx.reshape(1, size_x, 1, 1).repeat(batchsize, 1, size_y, 1)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat(batchsize, size_x, 1, 1)

        return torch.cat((gridx, gridy), dim=-1)
