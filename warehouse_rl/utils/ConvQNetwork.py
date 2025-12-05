import torch.nn as nn
import torch


class ConvQNetwork(nn.Module):
    """
    Red convolucional para Q-learning.
    Toma un grid (C,H,W) y saca Q-values para cada acción.
    """
    def __init__(self, in_channels: int, action_dim: int):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
        )

        # Permite 5x5, 6x6, 7x7...
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        """
        x -> tensor [B, C, H, W]
        """
        x = self.conv(x)               # [B, 64, H, W]
        x = self.global_pool(x)        # [B, 64, 1, 1]
        x = x.view(x.size(0), -1)      # [B, 64]
        x = self.fc(x)                 # [B, action_dim]
        return x
