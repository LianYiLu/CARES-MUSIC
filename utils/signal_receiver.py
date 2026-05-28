import numpy as np
from utils.uniform_linear_array import UniformLinearArray


def make_equicorrelation_matrix(num_sources, rho):
    if num_sources < 1:
        raise ValueError("num_sources must be positive.")
    rho = float(rho)
    lower_bound = -1.0 / (num_sources - 1) if num_sources > 1 else 0.0
    if rho < lower_bound or rho > 1.0:
        raise ValueError(
            f"rho={rho} is outside the valid equicorrelation range "
            f"[{lower_bound}, 1] for K={num_sources}."
        )

    covariance_matrix = np.full(
        (num_sources, num_sources),
        rho,
        dtype=np.complex64,
    )
    np.fill_diagonal(covariance_matrix, 1.0 + 0.0j)
    return covariance_matrix


def generate_correlated_sources_from_covariance(Rs, num_snapshots):
    Rs = np.asarray(Rs, dtype=np.complex64)
    if Rs.ndim != 2 or Rs.shape[0] != Rs.shape[1]:
        raise ValueError("Rs must be a square covariance matrix.")
    if num_snapshots < 1:
        raise ValueError("num_snapshots must be positive.")

    Rs = (Rs + Rs.conj().T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(Rs)
    min_eigenvalue = float(np.min(eigenvalues.real))
    if min_eigenvalue < -1e-9:
        raise ValueError(
            f"Rs is not positive semidefinite; minimum eigenvalue={min_eigenvalue}."
        )
    eigenvalues = np.maximum(eigenvalues.real, 0.0)

    num_sources = Rs.shape[0]
    white_sources = (
        np.random.randn(num_sources, num_snapshots)
        + 1j * np.random.randn(num_sources, num_snapshots)
    ) / np.sqrt(2)
    covariance_factor = eigenvectors @ np.diag(np.sqrt(eigenvalues))
    return (covariance_factor @ white_sources).astype(np.complex64)


def generate_fully_coherent_sources(num_sources, num_snapshots):
    if num_sources < 1:
        raise ValueError("num_sources must be positive.")
    if num_snapshots < 1:
        raise ValueError("num_snapshots must be positive.")

    reference_source = (
        np.random.randn(1, num_snapshots)
        + 1j * np.random.randn(1, num_snapshots)
    ) / np.sqrt(2)
    phases = np.random.uniform(0.0, 2 * np.pi, size=(num_sources, 1))
    coefficients = np.exp(1j * phases)
    return (coefficients @ reference_source).astype(np.complex64)


class SignalReceiver:
    def __init__(self,
                 number_of_snapshots=200,
                 rx_ula=UniformLinearArray(8),
                 default_correlation_coefficient=None):
        self.number_of_snapshots = number_of_snapshots
        self.rx_ula = rx_ula
        if default_correlation_coefficient is not None and not -1 <= default_correlation_coefficient <= 1:
            raise ValueError("Correlation coefficient must be between -1 and 1.")
        self.default_correlation_coefficient = default_correlation_coefficient

    def receive(self,
                directions_of_arrival,
                number_of_sources=None,
                seed=None,
                correlation_coefficient=None,
                source_correlation=None,
                rho=None):
        directions_of_arrival = np.atleast_1d(directions_of_arrival)

        explicitly_set = [
            value is not None
            for value in (correlation_coefficient, source_correlation, rho)
        ]
        if sum(explicitly_set) > 1:
            raise ValueError(
                "Only one of correlation_coefficient, source_correlation, or rho can be set."
            )
        if source_correlation is not None:
            correlation_coefficient = source_correlation
        if rho is not None:
            correlation_coefficient = rho

        if correlation_coefficient is None:
            correlation_coefficient = self.default_correlation_coefficient

        if number_of_sources is None:
            number_of_sources = directions_of_arrival.size

        if seed is not None:
            np.random.seed(seed)

        if correlation_coefficient is None:
            emitted_signals = np.random.normal(0, np.sqrt(0.5), (number_of_sources, self.number_of_snapshots)) \
                + 1j * np.random.normal(0, np.sqrt(0.5), (number_of_sources, self.number_of_snapshots))
        elif float(correlation_coefficient) == 1.0:
            emitted_signals = generate_fully_coherent_sources(
                number_of_sources,
                self.number_of_snapshots,
            )
        else:
            covariance_matrix = make_equicorrelation_matrix(
                number_of_sources,
                correlation_coefficient,
            )
            emitted_signals = generate_correlated_sources_from_covariance(
                covariance_matrix,
                self.number_of_snapshots,
            )

        steering_vectors = self.rx_ula.steering_vector_radian(directions_of_arrival)
        received_signal = \
            steering_vectors @ emitted_signals

        received_signal = received_signal.astype(np.complex64)

        return received_signal
