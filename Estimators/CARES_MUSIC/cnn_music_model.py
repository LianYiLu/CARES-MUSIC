"""CNN-MUSIC regressor with two interchangeable head modes.

* head_mode='legacy'
    Same head as TCN-MUSIC / MUSIC-Base / Trans-MUSIC:
        Linear(360, 32) -> PReLU -> Linear -> PReLU -> Linear -> PReLU -> Linear(32, 7)
    forward returns (peaks_7, feature_128).

* head_mode='detr'  (default)
    DETR-style set-prediction head: a shared MLP trunk followed by two output
    branches, an `angle_head` and a `presence_head`, each producing 7 values:
        trunk: Linear(360, 32) -> PReLU -> Linear -> PReLU -> Linear -> PReLU
        angles_7         = Linear(32, 7)(trunk)
        presence_logits_7= Linear(32, 7)(trunk)
    forward returns (angles_7, presence_logits_7, feature_128).
    Trained jointly with the Hungarian-matching loss in
    `utils.detr_doa_loss.DETRDoALoss`; at inference the K with the highest
    presence scores are selected (K is supplied externally by the standalone
    CNN source-count classifier).
"""
import numpy as np
import torch
import torch.nn as nn

from Estimators.CNN_MUSIC.complex_resnet_feature_extractor import (
    ComplexAttentionResNetFeatureExtractor,
)
from Estimators.CNN_MUSIC.shiftwise_feature_extractor import (
    ShiftWiseConvFeatureExtractor,
)
from utils.music_spectrum import MUSICSpectrum
from utils.uniform_linear_array import UniformLinearArray


def _normalize_feature_extractor_name(feature_extractor):
    return str(feature_extractor).strip().lower().replace("-", "_")


def build_cnn_music_feature_extractor(
        feature_extractor,
        input_channels,
        device,
        complex_resnet_depth="resnet18",
        complex_resnet_base_channels=16,
        complex_attention=True,
        complex_attention_reduction=8,
):
    """Build the CNN-MUSIC signal feature extractor.

    The default branch is the original plain CNN baseline. New feature
    extractors must return [B, 64, T'] so the MUSIC pipeline remains unchanged.
    """
    feature_extractor = _normalize_feature_extractor_name(feature_extractor)
    if feature_extractor == "cnn":
        return nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
        ).to(device)

    if feature_extractor in {
            "complex_attention_resnet",
            "complex_attention_resnet_feature_extractor",
            "complex_resnet_attention",
            "complex_resnet_attention_feature_extractor",
    }:
        return ComplexAttentionResNetFeatureExtractor(
            input_channels=input_channels,
            output_channels=64,
            depth=complex_resnet_depth,
            base_channels=complex_resnet_base_channels,
            use_attention=complex_attention,
            attention_reduction=complex_attention_reduction,
        ).to(device)

    if feature_extractor in {
            "shiftwise_conv",
            "shiftwise_feature_extractor",
            "shift_wise_conv",
    }:
        return ShiftWiseConvFeatureExtractor(
            input_channels=input_channels,
            output_channels=64,
        ).to(device)

    raise ValueError(
        "feature_extractor must be 'cnn', 'complex_attention_resnet', "
        "'complex_attention_resnet_feature_extractor', 'shiftwise_conv', "
        "or 'shiftwise_feature_extractor'; "
        f"got {feature_extractor!r}"
    )


class ConvolutionalNeuralNetworkMUSICModel(nn.Module):
    NUMBER_OF_SLOTS = 7

    def __init__(
            self,
            angle_grids=np.linspace(-np.pi / 2, np.pi / 2, 360, endpoint=False),
            rx_ula=UniformLinearArray(8),
            head_mode="detr",
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            feature_extractor="cnn",
            complex_resnet_depth="resnet18",
            complex_resnet_base_channels=16,
            complex_attention=True,
            complex_attention_reduction=8,
    ):
        super(ConvolutionalNeuralNetworkMUSICModel, self).__init__()
        if head_mode not in ("legacy", "detr"):
            raise ValueError(f"head_mode must be 'legacy' or 'detr', got {head_mode!r}")
        self.head_mode = head_mode
        self.feature_extractor = _normalize_feature_extractor_name(feature_extractor)
        self.device = device
        self.number_of_ula_elements = rx_ula.number_of_elements
        input_channels = 2 * self.number_of_ula_elements  # = 16
        spectrum_size = angle_grids.shape[0]

        # MUSIC bookkeeping (identical to the other three estimators).
        steering_vector_set = torch.from_numpy(rx_ula.steering_vector_radian(angle_grids))
        self.steering_vector_set = torch.complex(
            steering_vector_set.real.float(),
            steering_vector_set.imag.float(),
        ).to(self.device)
        self.music_spectrum = MUSICSpectrum(self.steering_vector_set, self.device)

        # Pre-normalize each of the 2M=16 real/imag channels across snapshots.
        self.batch_norm = nn.BatchNorm1d(input_channels).to(device)

        # Signal feature extractor. Default remains the original plain CNN.
        self.cnn_feature_extractor = build_cnn_music_feature_extractor(
            feature_extractor=self.feature_extractor,
            input_channels=input_channels,
            device=device,
            complex_resnet_depth=complex_resnet_depth,
            complex_resnet_base_channels=complex_resnet_base_channels,
            complex_attention=complex_attention,
            complex_attention_reduction=complex_attention_reduction,
        )

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

        # Linear reshaper to the 128-dim vector that becomes the [16, 8]
        # noise subspace.  Also exported as the optional classification feature.
        self.reshaper_dense = nn.Linear(in_features=64, out_features=128).to(device)

        # ---- output heads ---- #
        if self.head_mode == "legacy":
            self.peak_finder = nn.Sequential(
                nn.Linear(spectrum_size, 32),
                nn.PReLU(),
                nn.Linear(32, 32),
                nn.PReLU(),
                nn.Linear(32, 32),
                nn.PReLU(),
                nn.Linear(32, self.NUMBER_OF_SLOTS),
            ).to(self.device)
            # Avoid unused-attribute confusion in DETR mode.
            self.peak_finder_trunk = None
            self.angle_head = None
            self.presence_head = None
        else:  # 'detr'
            self.peak_finder = None
            self.peak_finder_trunk = nn.Sequential(
                nn.Linear(spectrum_size, 32),
                nn.PReLU(),
                nn.Linear(32, 32),
                nn.PReLU(),
                nn.Linear(32, 32),
                nn.PReLU(),
            ).to(self.device)
            self.angle_head = nn.Linear(32, self.NUMBER_OF_SLOTS).to(self.device)
            self.presence_head = nn.Linear(32, self.NUMBER_OF_SLOTS).to(self.device)

    def _compute_spectrum_and_feature(self, x):
        """Shared part: BatchNorm -> CNN -> GAP -> reshape -> MUSIC spectrum."""
        batch_size = x.shape[0]
        y = self.batch_norm(x)
        y = self.cnn_feature_extractor(y)
        y = self.gap(y)
        y = self.flatten(y)
        y = self.reshaper_dense(y)                                   # [B, 128]
        feature_for_classification = y

        # [B, 128] -> [B, 16, 8] -> complex [B, 8, 8]
        real_noise_subspace = y.reshape(batch_size, 16, 8).to(self.device)
        complex_noise_subspace = torch.complex(
            real_noise_subspace[:, :8, :].to(self.device),
            real_noise_subspace[:, 8:, :].to(self.device),
        )
        spectrum = self.music_spectrum(complex_noise_subspace)       # [B, 360]
        return spectrum, feature_for_classification

    def forward(self, x):
        spectrum, feature_for_classification = self._compute_spectrum_and_feature(x)

        if self.head_mode == "legacy":
            estimated_peaks = self.peak_finder(spectrum)             # [B, 7]
            return estimated_peaks, feature_for_classification

        # 'detr'
        trunk_out = self.peak_finder_trunk(spectrum)                 # [B, 32]
        angles = self.angle_head(trunk_out)                          # [B, 7]
        presence_logits = self.presence_head(trunk_out)              # [B, 7]
        return angles, presence_logits, feature_for_classification


if __name__ == "__main__":
    from thop import profile

    for mode in ("legacy", "detr"):
        model = ConvolutionalNeuralNetworkMUSICModel(head_mode=mode)
        macs, n_params = profile(
            model,
            inputs=(torch.randn(1, 16, 200).to(model.device),),
            verbose=False,
        )
        print(f"[{mode}] MACs={macs:.0f}, params={n_params:.0f}")
