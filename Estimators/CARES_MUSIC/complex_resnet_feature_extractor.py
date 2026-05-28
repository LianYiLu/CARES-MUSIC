"""Complex ResNet + attention feature extractor for CNN-MUSIC."""
import torch
import torch.nn as nn

from Estimators.CNN_MUSIC.complex_attention import ComplexSEBlock
from Estimators.CNN_MUSIC.complex_layers import (
    ComplexBatchNorm2d,
    ComplexConv2d,
    ComplexReLU,
    complex_magnitude,
)


class ComplexBasicBlock(nn.Module):
    """ResNet basic block operating on paired real/imaginary tensors."""

    expansion = 1

    def __init__(
            self,
            in_channels,
            out_channels,
            stride=1,
            use_attention=True,
            attention_reduction=8,
    ):
        super().__init__()
        self.conv1 = ComplexConv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = ComplexBatchNorm2d(out_channels)
        self.relu = ComplexReLU(inplace=False)
        self.conv2 = ComplexConv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = ComplexBatchNorm2d(out_channels)
        self.attention = (
            ComplexSEBlock(out_channels, reduction=attention_reduction)
            if use_attention else None
        )
        if stride != 1 or in_channels != out_channels:
            self.shortcut_conv = ComplexConv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
            )
            self.shortcut_bn = ComplexBatchNorm2d(out_channels)
        else:
            self.shortcut_conv = None
            self.shortcut_bn = None

    def forward(self, real, imag):
        identity_real, identity_imag = real, imag

        out_real, out_imag = self.conv1(real, imag)
        out_real, out_imag = self.bn1(out_real, out_imag)
        out_real, out_imag = self.relu(out_real, out_imag)

        out_real, out_imag = self.conv2(out_real, out_imag)
        out_real, out_imag = self.bn2(out_real, out_imag)

        if self.attention is not None:
            out_real, out_imag = self.attention(out_real, out_imag)

        if self.shortcut_conv is not None:
            identity_real, identity_imag = self.shortcut_conv(identity_real, identity_imag)
            identity_real, identity_imag = self.shortcut_bn(identity_real, identity_imag)

        out_real = out_real + identity_real
        out_imag = out_imag + identity_imag
        return self.relu(out_real, out_imag)


class ComplexAttentionResNetFeatureExtractor(nn.Module):
    """Feature extractor that returns the same real tensor format as the CNN baseline.

    CNN-MUSIC stores IQ as [B, 2M, T]: the first M channels are real parts and
    the next M channels are imaginary parts. Internally this module reshapes to
    [B, 1, M, T], runs a compact complex ResNet over the array/time grid, then
    adapts back to [B, output_channels, T/4].
    """

    _LAYERS_BY_DEPTH = {
        "resnet18": (2, 2, 2),
        "resnet18-like": (2, 2, 2),
        "resnet34": (3, 4, 6),
        "resnet34-like": (3, 4, 6),
    }

    def __init__(
            self,
            input_channels,
            output_channels=64,
            depth="resnet18",
            base_channels=16,
            use_attention=True,
            attention_reduction=8,
    ):
        super().__init__()
        if input_channels % 2 != 0:
            raise ValueError(
                "ComplexAttentionResNetFeatureExtractor expects an even number "
                f"of real-valued IQ channels, got {input_channels}."
            )
        if depth not in self._LAYERS_BY_DEPTH:
            valid_depths = ", ".join(sorted(self._LAYERS_BY_DEPTH))
            raise ValueError(f"depth must be one of {valid_depths}; got {depth!r}")

        self.input_channels = int(input_channels)
        self.number_of_ula_elements = self.input_channels // 2
        self.output_channels = int(output_channels)
        self.depth = depth
        self.use_attention = bool(use_attention)
        self.inplanes = int(base_channels)

        self.stem_conv = ComplexConv2d(
            1,
            self.inplanes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.stem_bn = ComplexBatchNorm2d(self.inplanes)
        self.stem_relu = ComplexReLU(inplace=False)

        layers = self._LAYERS_BY_DEPTH[depth]
        self.layer1 = self._make_layer(
            base_channels,
            layers[0],
            stride=1,
            use_attention=self.use_attention,
            attention_reduction=attention_reduction,
        )
        self.layer2 = self._make_layer(
            base_channels * 2,
            layers[1],
            stride=(1, 2),
            use_attention=self.use_attention,
            attention_reduction=attention_reduction,
        )
        self.layer3 = self._make_layer(
            output_channels,
            layers[2],
            stride=(1, 2),
            use_attention=self.use_attention,
            attention_reduction=attention_reduction,
        )

        # Adapter to the baseline CNN feature interface: [B, 64, T/4].
        self.output_projection = nn.Conv1d(output_channels * 3, output_channels, kernel_size=1)

    def _make_layer(
            self,
            out_channels,
            blocks,
            stride,
            use_attention,
            attention_reduction,
    ):
        layers = [
            ComplexBasicBlock(
                self.inplanes,
                out_channels,
                stride=stride,
                use_attention=use_attention,
                attention_reduction=attention_reduction,
            )
        ]
        self.inplanes = out_channels
        for _ in range(1, blocks):
            layers.append(
                ComplexBasicBlock(
                    self.inplanes,
                    out_channels,
                    stride=1,
                    use_attention=use_attention,
                    attention_reduction=attention_reduction,
                )
            )
        return nn.ModuleList(layers)

    @staticmethod
    def _forward_layer(layer, real, imag):
        for block in layer:
            real, imag = block(real, imag)
        return real, imag

    def _split_iq(self, x):
        if x.ndim == 3:
            if x.shape[1] != self.input_channels:
                raise ValueError(
                    f"Expected input shape [B, {self.input_channels}, T], "
                    f"got {tuple(x.shape)}."
                )
            real = x[:, :self.number_of_ula_elements, :].unsqueeze(1)
            imag = x[:, self.number_of_ula_elements:, :].unsqueeze(1)
            return real, imag

        if x.ndim == 4:
            if x.shape[1] != 2:
                raise ValueError(
                    "4D IQ input must have shape [B, 2, M, T], "
                    f"got {tuple(x.shape)}."
                )
            if x.shape[2] != self.number_of_ula_elements:
                raise ValueError(
                    f"Expected M={self.number_of_ula_elements} array elements, "
                    f"got {x.shape[2]}."
                )
            return x[:, 0:1, :, :], x[:, 1:2, :, :]

        raise ValueError(
            "ComplexAttentionResNetFeatureExtractor expects [B, 2M, T] "
            f"or [B, 2, M, T], got {tuple(x.shape)}."
        )

    def forward(self, x):
        real, imag = self._split_iq(x)
        real, imag = self.stem_conv(real, imag)
        real, imag = self.stem_bn(real, imag)
        real, imag = self.stem_relu(real, imag)

        real, imag = self._forward_layer(self.layer1, real, imag)
        real, imag = self._forward_layer(self.layer2, real, imag)
        real, imag = self._forward_layer(self.layer3, real, imag)

        magnitude = complex_magnitude(real, imag)
        feature = torch.cat([real, imag, magnitude], dim=1)
        feature = feature.mean(dim=2)
        feature = self.output_projection(feature)
        target_length = x.shape[-1] // 4
        if target_length > 0 and feature.shape[-1] != target_length:
            feature = nn.functional.adaptive_avg_pool1d(feature, target_length)
        return feature


ComplexResNetAttentionFeatureExtractor = ComplexAttentionResNetFeatureExtractor
