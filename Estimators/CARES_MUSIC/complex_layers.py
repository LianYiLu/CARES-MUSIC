"""Complex-valued building blocks for CNN-MUSIC feature extractors."""
import torch
import torch.nn as nn


class ComplexConv2d(nn.Module):
    """2D convolution that preserves real/imaginary feature pairs."""

    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            bias=False,
    ):
        super().__init__()
        self.real_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )
        self.imag_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=bias,
        )

    def forward(self, real, imag):
        out_real = self.real_conv(real) - self.imag_conv(imag)
        out_imag = self.real_conv(imag) + self.imag_conv(real)
        return out_real, out_imag


class ComplexBatchNorm2d(nn.Module):
    """Practical complex BN: normalize real and imaginary branches separately."""

    def __init__(self, num_features):
        super().__init__()
        self.real_bn = nn.BatchNorm2d(num_features)
        self.imag_bn = nn.BatchNorm2d(num_features)

    def forward(self, real, imag):
        return self.real_bn(real), self.imag_bn(imag)


class ComplexReLU(nn.Module):
    """Applies ReLU independently to the real and imaginary branches."""

    def __init__(self, inplace=False):
        super().__init__()
        self.real_relu = nn.ReLU(inplace=inplace)
        self.imag_relu = nn.ReLU(inplace=inplace)

    def forward(self, real, imag):
        return self.real_relu(real), self.imag_relu(imag)


def complex_magnitude(real, imag, eps=1e-8):
    """Return the differentiable magnitude of complex feature pairs."""
    return torch.sqrt(real.pow(2) + imag.pow(2) + eps)
