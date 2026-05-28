import torch
import torch.nn as nn


class MUSICSpectrum(nn.Module):
    def __init__(self,
                 steering_vector_set,
                 device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                 denominator_eps=1e-6):
        super(MUSICSpectrum, self).__init__()
        self.device = device
        self.denominator_eps = float(denominator_eps)
        self.steering_vector_set = steering_vector_set.to(self.device)
        self.steering_vector_set_conj = torch.conj(self.steering_vector_set).to(self.device)

    def forward(self, noise_subspace):
        x1 = torch.matmul(noise_subspace @ torch.conj(noise_subspace.permute(0, 2, 1).to(self.device)),
                          self.steering_vector_set).to(self.device)
        x2 = torch.mul(x1, self.steering_vector_set_conj)
        x3 = torch.sum(x2, dim=1)
        denominator = torch.clamp(torch.abs(x3), min=self.denominator_eps)
        spectrum = (1.0 / denominator).to(self.device)
        spectrum = torch.nan_to_num(
            spectrum,
            nan=1.0 / self.denominator_eps,
            posinf=1.0 / self.denominator_eps,
            neginf=0.0,
        )
        return spectrum
