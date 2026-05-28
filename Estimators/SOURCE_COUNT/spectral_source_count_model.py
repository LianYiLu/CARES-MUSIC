import torch
import torch.nn as nn


def split_real_imag_iq(x, number_of_ula_elements):
    real = x[:, :number_of_ula_elements, :]
    imag = x[:, number_of_ula_elements:, :]
    return torch.complex(real, imag)


def normalized_sample_covariance(x, number_of_ula_elements, eps=1e-8):
    signal = split_real_imag_iq(x, number_of_ula_elements)
    snapshots = max(int(signal.shape[-1]), 1)
    covariance = signal @ signal.conj().transpose(-1, -2)
    covariance = covariance / float(snapshots)
    trace = covariance.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
    covariance = covariance / trace.clamp_min(eps).view(-1, 1, 1)
    return covariance


def covariance_to_channels(covariance, eps=1e-8):
    magnitude = torch.abs(covariance)
    log_magnitude = torch.log1p(magnitude / magnitude.amax(dim=(-2, -1), keepdim=True).clamp_min(eps))
    return torch.stack(
        [
            covariance.real,
            covariance.imag,
            magnitude,
            log_magnitude,
        ],
        dim=1,
    )


def _information_criterion_scores(eigenvalues, snapshots, eps=1e-8):
    batch_size, number_of_ula_elements = eigenvalues.shape
    log_eigenvalues = torch.log(eigenvalues.clamp_min(eps))
    mdl_scores = []
    aic_scores = []

    for k in range(number_of_ula_elements):
        noise_count = number_of_ula_elements - k
        noise_log_values = log_eigenvalues[:, k:]
        noise_values = eigenvalues[:, k:]
        log_geometric_mean = noise_log_values.mean(dim=1)
        log_arithmetic_mean = torch.log(noise_values.mean(dim=1).clamp_min(eps))
        log_likelihood = -float(snapshots * noise_count) * (log_geometric_mean - log_arithmetic_mean)
        parameter_count = float(k * (2 * number_of_ula_elements - k))
        mdl_scores.append(log_likelihood + 0.5 * parameter_count * torch.log(eigenvalues.new_tensor(float(snapshots))))
        aic_scores.append(log_likelihood + parameter_count)

    mdl = torch.stack(mdl_scores, dim=1)
    aic = torch.stack(aic_scores, dim=1)
    mdl = (mdl - mdl.mean(dim=1, keepdim=True)) / mdl.std(dim=1, keepdim=True).clamp_min(eps)
    aic = (aic - aic.mean(dim=1, keepdim=True)) / aic.std(dim=1, keepdim=True).clamp_min(eps)
    return mdl, aic


def eigenvalue_source_count_features(covariance, snapshots, eps=1e-8):
    eigenvalues = torch.linalg.eigvalsh(covariance).real.flip(dims=(-1,))
    eigenvalues = eigenvalues.clamp_min(eps)
    eigenvalues = eigenvalues / eigenvalues.sum(dim=1, keepdim=True).clamp_min(eps)
    log_eigenvalues = torch.log(eigenvalues)
    adjacent_log_ratios = log_eigenvalues[:, :-1] - log_eigenvalues[:, 1:]
    adjacent_gaps = eigenvalues[:, :-1] - eigenvalues[:, 1:]
    cumulative_energy = torch.cumsum(eigenvalues, dim=1)
    mdl, aic = _information_criterion_scores(eigenvalues, snapshots=snapshots, eps=eps)
    return torch.cat(
        [
            eigenvalues,
            log_eigenvalues,
            adjacent_log_ratios,
            adjacent_gaps,
            cumulative_energy,
            mdl,
            aic,
        ],
        dim=1,
    )


def eigenvalue_feature_size(number_of_ula_elements):
    return 7 * number_of_ula_elements - 2


class OrdinalSourceCountLoss(nn.Module):
    def __init__(self, source_counts, ordinal_weight=0.15):
        super().__init__()
        self.register_buffer(
            "source_counts",
            torch.tensor([float(value) for value in source_counts], dtype=torch.float32),
        )
        self.ordinal_weight = float(ordinal_weight)
        self.cross_entropy = nn.CrossEntropyLoss()
        self.ordinal_loss = nn.SmoothL1Loss()

    def forward(self, logits, targets):
        ce = self.cross_entropy(logits, targets)
        if self.ordinal_weight <= 0:
            return ce
        probabilities = torch.softmax(logits, dim=1)
        expected_source_count = (probabilities * self.source_counts.view(1, -1)).sum(dim=1)
        target_source_count = self.source_counts[targets]
        return ce + self.ordinal_weight * self.ordinal_loss(expected_source_count, target_source_count)


class EigenvalueSourceCountModel(nn.Module):
    def __init__(
            self,
            number_of_ula_elements=8,
            number_of_classes=4,
            hidden_units=128,
            dropout=0.2,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        super().__init__()
        self.number_of_ula_elements = int(number_of_ula_elements)
        input_size = eigenvalue_feature_size(self.number_of_ula_elements)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(input_size),
            nn.Linear(input_size, hidden_units),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units // 2),
            nn.SiLU(),
            nn.Linear(hidden_units // 2, number_of_classes),
        )
        self.to(device)

    def forward(self, x):
        covariance = normalized_sample_covariance(x, self.number_of_ula_elements)
        features = eigenvalue_source_count_features(covariance, snapshots=x.shape[-1])
        return self.classifier(features)


class CovarianceFusionSourceCountModel(nn.Module):
    def __init__(
            self,
            number_of_ula_elements=8,
            number_of_classes=4,
            hidden_units=128,
            dropout=0.2,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    ):
        super().__init__()
        self.number_of_ula_elements = int(number_of_ula_elements)
        eigenvalue_input_size = eigenvalue_feature_size(self.number_of_ula_elements)

        self.covariance_branch = nn.Sequential(
            nn.BatchNorm2d(4),
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.eigenvalue_branch = nn.Sequential(
            nn.BatchNorm1d(eigenvalue_input_size),
            nn.Linear(eigenvalue_input_size, hidden_units),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 + hidden_units, hidden_units),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, hidden_units // 2),
            nn.SiLU(),
            nn.Linear(hidden_units // 2, number_of_classes),
        )
        self.to(device)

    def forward(self, x):
        covariance = normalized_sample_covariance(x, self.number_of_ula_elements)
        covariance_features = self.covariance_branch(covariance_to_channels(covariance))
        eigenvalue_features = eigenvalue_source_count_features(covariance, snapshots=x.shape[-1])
        eigenvalue_features = self.eigenvalue_branch(eigenvalue_features)
        return self.classifier(torch.cat([covariance_features, eigenvalue_features], dim=1))
