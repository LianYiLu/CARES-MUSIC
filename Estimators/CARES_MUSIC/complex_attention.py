"""Complex-valued attention modules for CNN-MUSIC backbones."""
import torch.nn as nn

from Estimators.CNN_MUSIC.complex_layers import complex_magnitude


class ComplexSEBlock(nn.Module):
    """Squeeze-excitation attention learned from complex magnitudes."""

    def __init__(self, channels, reduction=8, eps=1e-8):
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.eps = eps
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, real, imag):
        magnitude = complex_magnitude(real, imag, eps=self.eps)
        weight = self.excitation(self.pool(magnitude))
        return real * weight, imag * weight
